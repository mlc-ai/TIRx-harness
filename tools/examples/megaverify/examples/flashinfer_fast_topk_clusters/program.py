# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2024 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer clustered exact top-k decomposed into Tasks; see records/flashinfer_fast_topk_clusters/plan.md."""

from typing import Any

import tirx_kernels.tirx_lite as txl
from tirx_kernels.ported.flashinfer.utils import topk_radix as R
from tirx_kernels.ported.flashinfer.utils.filtered_topk_ops import st_global_bits
from tirx_kernels.runner import resolve_backend_config

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.topk.fast_topk_clusters import (
    BLOCK_THREADS,
    RADIX,
    _ld_i32,
    _ld_nc_bits,
    _ld_vec4,
    _st_idx,
    _tirx_clusters_for,
    num_cached_for_device,
)

Rd, Wr = mk.permission.R, mk.permission.W


def get_kernel(
    dtype: str = "float32",
    batch: int = 16,
    seq_len: int = 16384,
    k: int = 256,
    mode: str = "plain",
    pattern: str = "unique",
    idx_dtype: str = "int32",
    *,
    backend_config=None,
    **kwargs: Any,
):
    """One PrimFunc per reachable specialization of `fast_topk_cuda_v4`.

    `NClusters`, `TopK`, `num_cached` and the dtype are template parameters and
    launcher constants on the source side (:598-605, :555-576), so they are static
    here too; `mode` and the index width select the wrapper (:407/:451/:496).
    """
    is32 = dtype == "float32"
    rounds = 4 if is32 else 2  # NRemainingRounds + 1 (:90)
    lshift_start = 8 * (4 if is32 else 2) - 8  # (:91)
    nc = _tirx_clusters_for(batch, seq_len, backend_config=backend_config)
    num_cached = num_cached_for_device(k)
    ovf_stride = seq_len // nc  # binding:47, from the row stride
    plain = mode == "plain"
    pt = mode == "page_table"
    ragged = mode == "ragged"
    i64 = plain and idx_dtype == "int64"
    idx_t = "int64" if i64 else "int32"
    val_t = dtype
    bits_t = "uint32" if is32 else "uint16"
    grid = batch * nc
    # Per-thread trip counts of the two element loops. The db entry
    # `scale-a-staged-load-unroll-to-the-trip-count` says a reference's unroll is
    # a statement about how many independent global loads it wants in flight, and
    # the factor must be derived from the trip count rather than copied.
    hist_trips = max(1, seq_len // (BLOCK_THREADS * nc))
    vec_trips = max(1, (seq_len // 4) // (BLOCK_THREADS * nc))
    # The unroll factor must SCALE with the per-thread trip count, not be a
    # single constant: measured on an idle GPU, 3-4 repeats each,
    #   trips  4 -> hu4 1.083/1.032   hu8 0.896/0.955   (small, medium)
    #   trips  8 -> hu4 0.977         hu8 0.995         (pt b200 l16384)
    #   trips 16 -> hu4 0.987/1.006   hu8 1.060/1.011   (rag b300, plain b64 l65536)
    #   trips 32 -> hu4 0.963         hu8 1.009         (plain b200 l65536)
    # hu6 was worse than both neighbours on every shape tested (0.959/0.924/0.969/
    # 0.970), so this is swept rather than interpolated -- the db entry
    # `scale-a-staged-load-unroll-to-the-trip-count` warns against assuming
    # monotonicity and that warning holds here.
    hist_unroll = int(kwargs.get("hist_unroll", 8 if hist_trips >= 8 else min(4, hist_trips)))
    vec_unroll = int(kwargs.get("vec_unroll", min(4, vec_trips)))
    # The trivial branch and the writeback are the two remaining element loops.
    # Both are bounded by TopK rather than seq_len, so their per-thread trip count
    # is k/(1024*nc) -- 4 on the `seq_len == k == 4096` shapes, which are exactly
    # the two worst rows and which never enter the worker at all.
    triv_trips = max(1, k // (BLOCK_THREADS * nc))
    triv_unroll = int(kwargs.get("triv_unroll", min(4, triv_trips)))
    wb_unroll = int(kwargs.get("wb_unroll", min(4, triv_trips)))

    # The 13 tail scalars, in the source's declaration order (:102-106):
    # final_idx_count[1], num_cached_count[2], threshold_bin[1],
    # cum_reduce_buf[8], k_remaining_counter[1].
    FINAL = 0
    NCACHED = 1
    THR = 3
    CUM0 = 4
    KREM = 12
    NSCAL = 13

    # The plain wrapper takes (logits, indices, values, overflow); the transforms
    # take (logits, indices, seq_lens, table_or_offsets, overflow). That arity
    # difference is the source's own (:410-413 vs :454-461 / :499-505), so the
    # entry points differ and the body is emitted by one shared function.
    def _threshold(hist, scal, tid, warp, lane, rank, bank, k_rem, sum_across):
        """`get_threshold_bin` (:116-154). Leaves the bin in `scal[THR]` and
        walks the caller's `k_rem` register down."""
        txl.gpu_storage_sync("shared")

        v = txl.local_scalar("int32", init=txl.int32(0))
        with txl.if_(tid < RADIX), txl.then_():
            txl.assign(v, txl.cast(R.ld_shared_u32(hist, bank * RADIX + tid), "int32"))
            # Five-step warp suffix scan (:21-31), unrolled. `.down` accumulates
            # toward lane 0, so the warp's total over its 32 bins lands THERE.
            # Each shuffle is materialized BEFORE its lane guard, so the
            # collective stays convergent across the whole warp.
            for delta, keep in ((1, 31), (2, 30), (4, 28), (8, 24), (16, 16)):
                peer = R.shfl_down_u32(txl.reinterpret(v, ty="uint32"), delta)
                with txl.if_(lane < keep), txl.then_():
                    txl.assign(v, v + txl.cast(peer, "int32"))
            with txl.if_(lane == 0), txl.then_():
                R.st_shared_u32(scal, CUM0 + warp, txl.reinterpret(v, ty="uint32"))
        txl.gpu_storage_sync("shared")

        with txl.if_(warp == 0), txl.then_():
            w = txl.local_scalar("int32", init=txl.int32(0))
            with txl.if_(lane < 8), txl.then_():
                txl.assign(w, txl.cast(R.ld_shared_u32(scal, CUM0 + lane), "int32"))
            for delta, keep in ((1, 7), (2, 6), (4, 4)):
                peer = R.shfl_down_u32(txl.reinterpret(w, ty="uint32"), delta)
                with txl.if_(lane < keep), txl.then_():
                    txl.assign(w, w + txl.cast(peer, "int32"))
            # `__syncwarp` sits BETWEEN the scan and the write-back into the same
            # buffer (:48). After the store it would protect nothing.
            txl.ptx.bar.warp.sync(txl.uint32(0xFFFFFFFF))
            # The guard is load-bearing: cum_reduce_buf is 8 ints with
            # k_remaining_counter 32 B later, so an unguarded 32-lane store puts
            # 128 B where 32 are allocated (:49-51).
            with txl.if_(lane < 8), txl.then_():
                R.st_shared_u32(scal, CUM0 + lane, txl.reinterpret(w, ty="uint32"))
        txl.gpu_storage_sync("shared")
        with txl.if_(warp < 7), txl.then_():
            txl.assign(v, v + txl.cast(R.ld_shared_u32(scal, CUM0 + warp + 1), "int32"))

        # --- cluster-wide sum of the same bin (:120-138) --------------------
        if nc > 1 and sum_across:
            with txl.if_(tid < RADIX), txl.then_():
                # This IS the DSMEM publication: peers read the PING-PONG bank.
                R.st_shared_u32(hist, bank * RADIX + tid, txl.reinterpret(v, ty="uint32"))
            txl.ptx.barrier.cluster.arrive()
            txl.ptx.barrier.cluster.wait()
            with txl.if_(tid < RADIX), txl.then_():
                with txl.unroll(nc - 1) as c:
                    peer = txl.alloc_local([1], "uint32")
                    txl.ptx.mapa.shared__cluster.u32(
                        peer[0],
                        txl.cuda.cvta_generic_to_shared(hist.ptr_to([bank * RADIX + tid])),
                        txl.cast((c + rank + 1) % nc, "uint32"),
                    )
                    got = txl.local_scalar("uint32")
                    txl.ptx.ld.shared__cluster.b32(got, peer[0])
                    txl.assign(v, v + txl.cast(got, "int32"))
                R.st_shared_u32(hist, 2 * RADIX + tid, txl.reinterpret(v, ty="uint32"))
        else:
            with txl.if_(tid < RADIX), txl.then_():
                R.st_shared_u32(hist, 2 * RADIX + tid, txl.reinterpret(v, ty="uint32"))
        txl.gpu_storage_sync("shared")

        # --- pick the crossing bin (:142-152) --------------------------------
        nxt = txl.local_scalar("int32", init=txl.int32(0))
        with txl.if_(tid < RADIX - 1), txl.then_():
            txl.assign(nxt, txl.cast(R.ld_shared_u32(hist, 2 * RADIX + tid + 1), "int32"))
        with txl.if_(tid < RADIX), txl.then_():
            with txl.if_(txl.And(v > k_rem, nxt <= k_rem)), txl.then_():
                R.st_shared_u32(scal, THR, txl.reinterpret(tid, ty="uint32"))
        txl.gpu_storage_sync("shared")
        bin_ = txl.local_scalar("int32", init=txl.cast(R.ld_shared_u32(scal, THR), "int32"))
        with txl.if_(bin_ < RADIX - 1), txl.then_():
            txl.assign(
                k_rem, k_rem - txl.cast(R.ld_shared_u32(hist, 2 * RADIX + bin_ + 1), "int32")
            )

    def _classify(
        hist,
        scal,
        topk_inds,
        cbits,
        cidx,
        ovf,
        bits,
        index,
        bin_,
        phase,
        shift,
        last,
        k_rem,
        exceeded,
        ring_base,
    ):
        """The three-way split of :189-217, shared by pass 1 and every round.

        The digit is snapshotted rather than re-emitted: it is read by both arms
        of the split, this runs once per element of a row that can be 512K long,
        and the source keeps it in a register too.
        """
        if is32:
            digit = txl.bitwise_and(
                txl.cast(txl.shift_right(bits, txl.uint32(shift)), "int32"), 0xFF
            )
        else:
            digit = txl.bitwise_and(
                txl.cast(txl.shift_right(bits, txl.uint16(shift)), "int32"), 0xFF
            )
        d = txl.local_scalar("int32", init=digit)
        with txl.if_(d > bin_):
            with txl.then_():
                # HAZARD: unguarded. The source's `if (topk_offset < TopK)` is
                # commented out at :195-197; the writeback's `offs < TopK` is what
                # bounds the global store. Reproduce, do not repair.
                slot = R.atom_shared_add_u32(scal, FINAL, txl.uint32(1))
                R.st_shared_u32(
                    topk_inds, txl.cast(slot, "int32"), txl.reinterpret(index, ty="uint32")
                )
            with txl.else_():
                with txl.if_(d == bin_), txl.then_():
                    if not last:
                        # Read five times below: the capacity test, both cache
                        # stores, and the ring offset.  Every boundary-bin
                        # element of the row takes this arm.
                        slot = txl.local_scalar(
                            "int32",
                            init=txl.cast(
                                R.atom_shared_add_u32(scal, NCACHED + phase, txl.uint32(1)), "int32"
                            ),
                        )
                        keep = txl.local_scalar("int32", init=txl.int32(1))
                        with txl.if_(slot < num_cached):
                            with txl.then_():
                                R.st_shared_u32(
                                    cidx,
                                    phase * num_cached + slot,
                                    txl.reinterpret(index, ty="uint32"),
                                )
                                R.st_shared_u32(
                                    cbits, phase * num_cached + slot, txl.cast(bits, "uint32")
                                )
                            with txl.else_():
                                with txl.if_(slot - num_cached < ovf_stride):
                                    with txl.then_():
                                        off = (
                                            ring_base
                                            + phase * ovf_stride * 2
                                            + (slot - num_cached) * 2
                                        )
                                        R.st_global_u32(ovf, off, txl.cast(bits, "uint32"))
                                        R.st_global_u32(
                                            ovf, off + 1, txl.reinterpret(index, ty="uint32")
                                        )
                                    with txl.else_():
                                        # ring full: dropped (:210-214)
                                        txl.assign(keep, txl.int32(0))
                        with txl.if_(keep == 1), txl.then_():
                            if is32:
                                nb = txl.bitwise_and(
                                    txl.cast(txl.shift_right(bits, txl.uint32(shift - 8)), "int32"),
                                    0xFF,
                                )
                            else:
                                nb = txl.bitwise_and(
                                    txl.cast(txl.shift_right(bits, txl.uint16(shift - 8)), "int32"),
                                    0xFF,
                                )
                            R.atom_shared_add_u32(hist, (phase ^ 1) * RADIX + nb, txl.uint32(1))
                    else:
                        # Final-round tie rationing on rank 0's counter (:300-319).
                        # NOT guarded by nc > 1. The source calls
                        # `map_shared_rank(s_k_remaining_counter, 0)`
                        # unconditionally (:309, :360) and its NC==1 export still
                        # carries the cluster atomic (2 at f32, 10 at 16-bit).
                        # Only the peer sum (:121-131) and the epilogue claim
                        # (:379-399) sit inside `if (NClusters > 1)`.
                        # probe_nc1_atom.py confirms the cluster-space atomic
                        # works with no `clusterCtaIdx.x` tag bound, so at one
                        # CTA per cluster rank 0 is this CTA and the mapping is
                        # the identity.
                        with txl.if_(txl.And(k_rem > 0, exceeded == 0)), txl.then_():
                            peer = txl.local_scalar("uint32")
                            txl.ptx.mapa.shared__cluster.u32(
                                peer,
                                txl.cuda.cvta_generic_to_shared(scal.ptr_to([KREM])),
                                txl.uint32(0),
                            )
                            got = txl.local_scalar("uint32")
                            txl.ptx.atom.shared__cluster.add.u32(got, peer, txl.uint32(1))
                            with txl.if_(txl.cast(got, "int32") < k_rem):
                                with txl.then_():
                                    slot = R.atom_shared_add_u32(scal, FINAL, txl.uint32(1))
                                    R.st_shared_u32(
                                        topk_inds,
                                        txl.cast(slot, "int32"),
                                        txl.reinterpret(index, ty="uint32"),
                                    )
                                with txl.else_():
                                    txl.assign(exceeded, txl.int32(1))

    def _round(
        hist,
        scal,
        topk_inds,
        cached_bits,
        cached_idx,
        ovf,
        tid,
        warp,
        lane,
        rank,
        ring_base,
        k_rem,
        exceeded,
        t,
    ):
        """One refinement round (:241-373).

        `t` arrives as a PYTHON int, so `phase`, `shift` and `last` are
        compile-time constants and the round is emitted as straight-line code.
        A `txl.serial` over the rounds instead would make `last` a runtime
        predicate, collapse the four static `threshold()` regions into two, and
        leave the per-round `digit` forms unreachable.
        """
        phase = t % 2
        txl.assign(exceeded, txl.int32(0))  # :268 -- per round, per thread
        if nc > 1:
            txl.ptx.barrier.cluster.wait()
        elif t > 1:
            # Port: thread 0 resets the bank counter every thread read last round (records/flashinfer_fast_topk_clusters/plan.md).
            txl.cuda.cta_sync()
        with txl.if_(tid < RADIX), txl.then_():
            R.st_shared_u32(hist, (phase ^ 1) * RADIX + tid, txl.uint32(0))
        with txl.if_(tid == 0), txl.then_():
            R.st_shared_u32(scal, NCACHED + phase, txl.uint32(0))
        _threshold(hist, scal, tid, warp, lane, rank, phase, k_rem, True)
        bin_t = txl.local_scalar("int32", init=txl.cast(R.ld_shared_u32(scal, THR), "int32"))
        raw = txl.local_scalar(
            "int32", init=txl.cast(R.ld_shared_u32(scal, NCACHED + (phase ^ 1)), "int32")
        )
        n_sh = txl.local_scalar("int32", init=txl.min(txl.int32(num_cached), raw))
        n_gl = txl.local_scalar(
            "int32", init=txl.min(txl.int32(ovf_stride), txl.max(txl.int32(0), raw - num_cached))
        )
        shift = lshift_start - t * 8
        last = t == rounds - 1

        # Stride 1024, NOT 1024*nc: each CTA owns its own candidate slice and
        # the cluster does not re-partition here (:271-273).
        with txl.serial(tid, n_sh, step=BLOCK_THREADS) as i:
            _classify(
                hist,
                scal,
                topk_inds,
                cached_bits,
                cached_idx,
                ovf,
                R.ld_shared_u32(cached_bits, (phase ^ 1) * num_cached + i),
                txl.local_scalar(
                    "int32",
                    init=txl.cast(
                        R.ld_shared_u32(cached_idx, (phase ^ 1) * num_cached + i), "int32"
                    ),
                ),
                bin_t,
                phase,
                shift,
                last,
                k_rem,
                exceeded,
                ring_base,
            )
        with txl.serial(tid, n_gl, step=BLOCK_THREADS) as i2:
            off = ring_base + (phase ^ 1) * ovf_stride * 2 + i2 * 2
            _classify(
                hist,
                scal,
                topk_inds,
                cached_bits,
                cached_idx,
                ovf,
                R.ld_global_u32(ovf, off),
                txl.local_scalar("int32", init=txl.cast(R.ld_global_u32(ovf, off + 1), "int32")),
                bin_t,
                phase,
                shift,
                last,
                k_rem,
                exceeded,
                ring_base,
            )

        if nc > 1 and t < rounds - 1:
            # Skipped on the final round: no further threshold() means no
            # further peer read of this bank (:260-263).  Publish only after
            # every thread has consumed the previous ping-pong bank: arriving
            # immediately after threshold selection lets the next round
            # overwrite that bank while another warp is still reading its
            # cached candidates.
            txl.ptx.barrier.cluster.arrive()

    def row_owns(row, cta, logits, out_idx, out_val, seq_lens_g, aux, ovf, shared):
        """Every thread of the row's CTAs: the row's logits (strided, then gathered by index) and outputs, its
        length and page table or offset, its CTA's overflow ring and shared buffers (the peers' are their own
        threads', in the same Task)."""
        owns = (Rd(logits[row * seq_len : (row + 1) * seq_len]), Wr(out_idx[row * k : (row + 1) * k]),
                Wr(ovf[cta * ovf_stride * 4 : (cta + 1) * ovf_stride * 4]))
        owns += tuple(Wr(buffer[:]) for buffer in shared)
        if plain:
            owns += (Wr(out_val[row * k : (row + 1) * k]),)
        else:
            owns += (Rd(seq_lens_g[row : row + 1]),)
            owns += (Rd(aux[row * seq_len : (row + 1) * seq_len]),) if pt else (Rd(aux[row : row + 1]),)
        return owns

    def _emit(logits, out_idx, out_val, seq_lens_g, aux, ovf):
        cta = txl.cta_id()
        rank = txl.cuda.cluster_cta_id("x") if nc > 1 else txl.int32(0)
        tid = txl.thread_id()
        row = cta // nc
        warp = tid >> 5
        lane = tid & 31

        # Per-CTA invariants that every element loop indexes off; the source
        # holds both in registers rather than recomputing `row * stride`.
        logit_base = txl.local_scalar("int32", init=row * seq_len)
        ind_base = txl.local_scalar("int32", init=row * k)

        # The worker's shared arena is declared for the whole entry rather than
        # inside the `row_len > TopK` arm: a traced kernel owns one pool, and the
        # dynamic request is a launch property either way.  Nothing in the
        # trivial branch touches it.
        pool = txl.smem_pool()
        cached_bits = pool.alloc((2 * num_cached,), "uint32", align=128)
        cached_idx = pool.alloc((2 * num_cached,), "int32")
        topk_inds = pool.alloc((k,), "int32")
        hist = pool.alloc((3 * RADIX,), "int32")
        scal = pool.alloc((NSCAL,), "int32")

        # One Task per row: its nc CTAs' cluster barriers, DSMEM reads and rank-0 atomics stay inside it.
        launcher = mk.link()
        task = mk.task("row", row, scope="cluster" if nc > 1 else "cta")
        task.__enter__()
        mk.take(launcher, row, owns=row_owns(row, cta, logits, out_idx, out_val, seq_lens_g, aux, ovf,
                                             (cached_bits, cached_idx, topk_inds, hist, scal)))

        row_len = txl.local_scalar("int32", init=txl.int32(seq_len))
        if not plain:
            txl.assign(row_len, _ld_i32(seq_lens_g, row))
        rag_off = txl.local_scalar("int32", init=txl.int32(0))
        # `page_table_offset` is hoisted ONCE per CTA in the source (:465) and
        # reused by both the trivial branch (:471) and the writeback (:490).
        # Recomputing `row * pt_stride` inside those loops costs a multiply-add
        # per element on the one path that has no other per-element arithmetic,
        # which is exactly where the page_table trivial shape loses to ragged.
        pt_base = txl.local_scalar("int32", init=txl.int32(0))
        if pt:
            txl.assign(pt_base, row * seq_len)
        if ragged:
            # Hoisted above the trivial branch exactly as the source does (:510)
            # and reused by both it and the writeback.
            txl.assign(rag_off, _ld_i32(aux, row))

        # ---- trivial branch (:417-429 / :467-476 / :511-520) ---------------
        with txl.if_(row_len <= k):
            with txl.then_():
                if pt and triv_trips * BLOCK_THREADS * nc == k:
                    # Stage the page-table loads into DISTINCT registers before
                    # any store. `unroll=N` on a real loop reuses one destination
                    # local across the unrolled copies, so the loads serialize:
                    # each waits for the previous store to consume the register.
                    # Paired NCU on this shape measured long_scoreboard 22.48 vs
                    # the reference's 7.02 at IDENTICAL global load sectors (4352
                    # both) -- exposed load latency, not extra traffic. A
                    # trace-time unrolled body with one register per load lets
                    # all `triv_trips` be in flight.
                    stage = txl.alloc_local([triv_trips], "int32")
                    tbase = tid + (cta % nc) * BLOCK_THREADS
                    for u in range(triv_trips):
                        iu = tbase + u * BLOCK_THREADS * nc
                        with txl.if_(iu < row_len):
                            with txl.then_():
                                txl.assign(stage[u], _ld_i32(aux, pt_base + iu))
                            with txl.else_():
                                txl.assign(stage[u], txl.int32(-1))
                    for u in range(triv_trips):
                        iu = tbase + u * BLOCK_THREADS * nc
                        _st_idx(out_idx, ind_base + iu, stage[u], i64)
                else:
                    with txl.serial(
                        tid + (cta % nc) * BLOCK_THREADS,
                        k,
                        step=BLOCK_THREADS * nc,
                        unroll=triv_unroll,
                    ) as i:
                        with txl.if_(i < row_len):
                            with txl.then_():
                                if plain:
                                    _st_idx(out_idx, ind_base + i, i, i64)
                                    st_global_bits(
                                        out_val,
                                        ind_base + i,
                                        _ld_nc_bits(logits, logit_base + i, is32),
                                        is32,
                                    )
                                elif pt:
                                    _st_idx(out_idx, ind_base + i, _ld_i32(aux, pt_base + i), i64)
                                else:
                                    _st_idx(out_idx, ind_base + i, i + rag_off, i64)
                            with txl.else_():
                                # output_values is left UNTOUCHED over the pad
                                # region (:425-427) -- the port must not zero it.
                                _st_idx(out_idx, ind_base + i, -1, i64)
            with txl.else_():
                # Per-CTA constant, but every spilling element reads it from
                # inside the classification loops.
                ring_base = txl.local_scalar("int32", init=cta * ovf_stride * 4)
                exceeded = txl.local_scalar("int32", init=txl.int32(0))

                # ---- zero banks 0/1 and three scalars (:158-170) ------------
                with txl.if_(tid < RADIX), txl.then_():
                    R.st_shared_u32(hist, tid, txl.uint32(0))
                    R.st_shared_u32(hist, RADIX + tid, txl.uint32(0))
                with txl.if_(tid == 0), txl.then_():
                    R.st_shared_u32(scal, FINAL, txl.uint32(0))
                    R.st_shared_u32(scal, KREM, txl.uint32(0))
                    R.st_shared_u32(scal, NCACHED, txl.uint32(0))
                    # threshold_bin is deliberately NOT initialized (:166-170): a
                    # round whose crossing test selects no lane reads the
                    # previous round's value. Reproduce, do not repair.
                txl.gpu_storage_sync("shared")

                # ---- first histogram pass: SCALAR strided (:174-179) --------
                with txl.serial(
                    tid + rank * BLOCK_THREADS, row_len, step=BLOCK_THREADS * nc, unroll=hist_unroll
                ) as i:
                    xb = _ld_nc_bits(logits, logit_base + i, is32)
                    ob = txl.local_scalar(
                        bits_t, init=R.to_ordered_u32(xb) if is32 else R.to_ordered_u16(xb)
                    )
                    if is32:
                        d0 = txl.bitwise_and(
                            txl.cast(txl.shift_right(ob, txl.uint32(lshift_start)), "int32"), 0xFF
                        )
                    else:
                        d0 = txl.bitwise_and(
                            txl.cast(txl.shift_right(ob, txl.uint16(lshift_start)), "int32"), 0xFF
                        )
                    R.atom_shared_add_u32(hist, d0, txl.uint32(1))

                k_rem = txl.local_scalar("int32", init=txl.int32(k))
                _threshold(hist, scal, tid, warp, lane, rank, 0, k_rem, True)
                bin0 = txl.local_scalar("int32", init=txl.cast(R.ld_shared_u32(scal, THR), "int32"))

                if nc > 1:
                    # SPLIT barrier: the matching wait heads round 1 (:218-225, :248).
                    txl.ptx.barrier.cluster.arrive()

                # Vectorized classification (:227-236): four elements per issue,
                # then a scalar tail (:237-239). Only THIS pass is vectorized --
                # the first histogram pass above is a plain strided scalar read,
                # which is why the row is read from global twice in total.
                vbase = (rank * BLOCK_THREADS + tid) * 4
                # Snapshotted: as a loop bound it is re-evaluated every trip.
                vec_end = txl.local_scalar("int32", init=(row_len // 4) * 4)
                with txl.serial(
                    vbase, vec_end, step=BLOCK_THREADS * nc * 4, unroll=vec_unroll
                ) as i:
                    w = _ld_vec4(logits, logit_base + i, is32)
                    with txl.unroll(4) as j:
                        if is32:
                            eb = w[j]
                        else:
                            eb = txl.cast(
                                txl.bitwise_and(
                                    txl.shift_right(w[j // 2], txl.uint32(16 * (j % 2))),
                                    txl.uint32(0xFFFF),
                                ),
                                "uint16",
                            )
                        _classify(
                            hist,
                            scal,
                            topk_inds,
                            cached_bits,
                            cached_idx,
                            ovf,
                            txl.local_scalar(
                                bits_t, init=R.to_ordered_u32(eb) if is32 else R.to_ordered_u16(eb)
                            ),
                            i + j,
                            bin0,
                            0,
                            lshift_start,
                            False,
                            k_rem,
                            exceeded,
                            ring_base,
                        )
                with txl.serial(
                    vec_end + rank * BLOCK_THREADS + tid, row_len, step=BLOCK_THREADS * nc
                ) as i3:
                    xb3 = _ld_nc_bits(logits, logit_base + i3, is32)
                    _classify(
                        hist,
                        scal,
                        topk_inds,
                        cached_bits,
                        cached_idx,
                        ovf,
                        txl.local_scalar(
                            bits_t, init=R.to_ordered_u32(xb3) if is32 else R.to_ordered_u16(xb3)
                        ),
                        i3,
                        bin0,
                        0,
                        lshift_start,
                        False,
                        k_rem,
                        exceeded,
                        ring_base,
                    )

                # ---- refinement rounds (:241-373), emitted as straight-line
                # code so each round's phase/shift/last stay compile-time,
                # matching the source's `#pragma unroll` (:241).
                for t in range(1, rounds):
                    _round(
                        hist,
                        scal,
                        topk_inds,
                        cached_bits,
                        cached_idx,
                        ovf,
                        tid,
                        warp,
                        lane,
                        rank,
                        ring_base,
                        k_rem,
                        exceeded,
                        t,
                    )

                # ---- epilogue: claim the output range (:374-404) ------------
                txl.gpu_storage_sync("shared")
                n_out = txl.local_scalar("int32", init=txl.int32(k))
                out_start = txl.local_scalar("int32", init=txl.int32(0))
                if nc > 1:
                    # Read own count BEFORE rank 0's cursor absorbs peers (:379-386).
                    my_num = txl.local_scalar(
                        "int32", init=txl.cast(R.ld_shared_u32(scal, FINAL), "int32")
                    )
                    txl.ptx.barrier.cluster.arrive()
                    txl.ptx.barrier.cluster.wait()
                    with txl.if_(rank > 0), txl.then_():
                        with txl.if_(tid == 0), txl.then_():
                            peer = txl.local_scalar("uint32")
                            txl.ptx.mapa.shared__cluster.u32(
                                peer,
                                txl.cuda.cvta_generic_to_shared(scal.ptr_to([FINAL])),
                                txl.uint32(0),
                            )
                            old = txl.local_scalar("uint32")
                            txl.ptx.atom.shared__cluster.add.u32(
                                old, peer, txl.reinterpret(my_num, ty="uint32")
                            )
                            R.st_shared_u32(scal, FINAL, old)  # broadcast (:392)
                        txl.gpu_storage_sync("shared")
                        txl.assign(out_start, txl.cast(R.ld_shared_u32(scal, FINAL), "int32"))
                    txl.ptx.barrier.cluster.arrive()
                    txl.ptx.barrier.cluster.wait()
                    txl.assign(n_out, txl.min(txl.int32(k), my_num))

                # ---- writeback (:438-447 / :486-492 / :530-536) -------------
                with txl.serial(tid, n_out, step=BLOCK_THREADS, unroll=wb_unroll) as i4:
                    offs = i4 + out_start
                    with txl.if_(offs < k), txl.then_():
                        ind = txl.cast(R.ld_shared_u32(topk_inds, i4), "int32")
                        if plain:
                            _st_idx(out_idx, ind_base + offs, ind, i64)
                            # The value is RE-GATHERED from global, never carried
                            # through shared (:444).
                            st_global_bits(
                                out_val,
                                ind_base + offs,
                                _ld_nc_bits(logits, logit_base + ind, is32),
                                is32,
                            )
                        elif pt:
                            _st_idx(out_idx, ind_base + offs, _ld_i32(aux, pt_base + ind), i64)
                        else:
                            _st_idx(out_idx, ind_base + offs, ind + rag_off, i64)
        task.__exit__(None, None, None)

    if plain:

        @txl.kernel()
        def fast_topk_clusters_kernel(
            logits: txl.Tensor((batch * seq_len,), val_t),
            indices: txl.Tensor((batch * k,), idx_t),
            values: txl.Tensor((batch * k,), val_t),
            overflow: txl.Tensor((batch * 4 * ovf_stride * nc,), "int32"),
        ):
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(
                    grid=grid, block=BLOCK_THREADS, cluster=nc if nc > 1 else None
                ),
                backend_config=resolve_backend_config(backend_config),
            )

            _emit(logits, indices, values, None, None, overflow)

    else:

        @txl.kernel()
        def fast_topk_clusters_kernel(
            logits: txl.Tensor((batch * seq_len,), val_t),
            indices: txl.Tensor((batch * k,), idx_t),
            seq_lens: txl.Tensor((batch,), "int32"),
            aux: txl.Tensor((batch * seq_len if pt else batch,), "int32"),
            overflow: txl.Tensor((batch * 4 * ovf_stride * nc,), "int32"),
        ):
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(
                    grid=grid, block=BLOCK_THREADS, cluster=nc if nc > 1 else None
                ),
                backend_config=resolve_backend_config(backend_config),
            )

            _emit(logits, indices, None, seq_lens, aux, overflow)

    return fast_topk_clusters_kernel.func
