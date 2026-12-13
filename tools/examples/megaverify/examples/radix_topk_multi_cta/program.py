# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2024 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Multi-CTA radix top-k (original.py) decomposed into Tiles. records/radix_topk_multi_cta/plan.md: why.

Tiles, one per phase of the source's row loop (g the group, c the CTA in it, G the global radix round):
  between (g, c, phase)  from one meeting to the next outside a row's rounds: short rows straight to the outputs,
                         then the next long row's chunk into s_ordered (entry meeting) or the exit meeting
  begin (g, c, row)      takes the entry meeting; CTA 0 resets the output counter
  histogram (g, c, G)    round G's histogram; gives round G's meeting
  select (g, c, G)       takes round G's meeting; the bin that extends the prefix
  above, equal           non-deterministic emission, around the collection meeting
  counts, emit           deterministic emission, around the counts meeting
  remap (g, c, row)      page table: takes the remap meeting, rewrites the CTA's slice
  cleanup (g, c)         the last arriver only: clears the workspace and resets the word
The group meetings share one Counter on the source's arrival word; the final give elects the last arriver.
At a meeting thread 0 gives what the CTA held of the workspace and takes what it will hold (records/radix_topk_multi_cta/plan.md, "What a CTA holds"); what the CTA keeps
to itself goes back to the launch where a Tile ends and is taken back after the next CTA barrier.
"""
import contextlib

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk  # noqa: F401 -- installs the repo-local extension as txl.mk
from tirx_kernels.ported.flashinfer.topk import radix_topk_multi_cta as O
from tirx_kernels.ported.flashinfer.topk.radix_topk_multi_cta import (
    ARRIVAL_COUNTER_WORD,
    BLOCK_THREADS,
    DET_SCRATCH_WORDS,
    NUM_SCALARS_MULTI_CTA,
    OUTPUT_COUNTER_WORD,
    RADIX,
    RAKING_SEGMENT,
    RAKING_STRIDE,
    RAKING_THREADS,
    ROW_STATE_WORDS,
    STAGING_DEEP_UNROLL_TRIPS,
    WORKSPACE_WORDS,
    _raking_offset,
    atom_global_add_u32,
    atom_shared_add_u32,
    aux_elements,
    bar_sync,
    det_scratch_base_word,
    dtype_bytes,
    emit_selected,
    ld_global_bits,
    ld_global_u32,
    ld_shared_pair_u32,
    ld_shared_quad_u32,
    ld_shared_u16,
    ld_shared_u32,
    ld_shared_u64,
    num_rounds,
    ordered_dtype,
    scan_scratch_elements,
    shfl_down_u32,
    st_global_u16,
    st_global_u32,
    st_release_gpu_s32,
    st_shared_pair_u32,
    st_shared_quad_u32,
    st_shared_u16,
    st_shared_u32,
    stage_vector,
    to_ordered_u16,
    to_ordered_u32,
    u64_hi,
    u64_lo,
    warp_inclusive_sum_u32,
)

R, W, ADD, APPEND = (mk.permission.R, mk.permission.W, mk.permission.ADD,
                     mk.permission.APPEND)


def get_kernel(
    dtype: str = "float32",
    mode: str = "basic",
    num_rows: int = 8,
    length: int = 65536,
    k: int = 256,
    deterministic: bool = False,
    row_starts: bool = False,
    page_table_row_starts: bool = False,
    row_to_batch: bool = False,
    trivial: bool = False,
    short_rows: bool = False,
    reuse_workspace: bool = False,
    *,
    backend_config=None,
    **kwargs,
):
    scalar_addressing = row_starts and mode != "basic"
    plan = O._validate(dtype, mode, num_rows, length, k, deterministic, scalar_addressing)
    ordered = ordered_dtype(dtype)
    is32 = ordered == "uint32"
    obits = 32 if is32 else 16
    rounds = num_rounds(dtype)
    vec = plan["vec_size"]
    chunk = plan["chunk_size"]
    grid = plan["grid"]
    ctas_per_group = plan["ctas_per_group"]
    num_groups = plan["num_groups"]
    load_bytes = vec * dtype_bytes(dtype)
    aux_elems = aux_elements(mode, num_rows, length, row_to_batch)
    scan_elems = scan_scratch_elements(deterministic)
    basic = mode == "basic"
    page_table = mode == "page_table"
    ragged = mode == "ragged"
    basic_trivial = basic and k >= length
    staging_trips = chunk // (BLOCK_THREADS * vec)
    stage_unroll = 4 if staging_trips >= STAGING_DEEP_UNROLL_TRIPS else 2
    total_iterations = (num_rows + num_groups - 1) // num_groups
    det_scratch_base = det_scratch_base_word(num_groups)
    # Meetings a CTA can make: one at row entry, one per round, one for collection, one for the page-table
    # remap, and the exit.  Logical ids are unique per group.
    event_stride = total_iterations * (rounds + 3) + 1

    def to_ordered(bits):
        return to_ordered_u32(bits) if is32 else to_ordered_u16(bits)

    def ld_key(buf, i):
        return ld_shared_u32(buf, i) if is32 else ld_shared_u16(buf, i)

    def st_key(buf, i, v):
        st_shared_u32(buf, i, v) if is32 else st_shared_u16(buf, i, v)

    @txl.kernel()
    def radix_topk_multi_cta(
        inp: txl.Tensor((num_rows * length,), dtype),
        out_idx: txl.Tensor((num_rows * k,), "int32"),
        out_val: txl.Tensor((num_rows * k,), dtype),
        aux: txl.Tensor((aux_elems,), "int32"),
        lengths_g: txl.Tensor((num_rows,), "int32"),
        row_starts_g: txl.Tensor((num_rows,), "int32"),
        pt_starts_g: txl.Tensor((num_rows,), "int32"),
        row_to_batch_g: txl.Tensor((num_rows,), "int32"),
        state: txl.Tensor((WORKSPACE_WORDS,), "uint32"),
        aux_stride: "int64",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=grid, block=BLOCK_THREADS // 32 * 32),
            backend_config=backend_config,
        )

        cta = txl.cta_id()
        tx = txl.thread_id()

        pool = txl.smem_pool()
        s_hist = pool.alloc((RADIX,), "uint32")
        s_suffix = pool.alloc((RADIX,), "uint32")
        s_scalars = pool.alloc((NUM_SCALARS_MULTI_CTA,), "uint32")
        s_ordered = pool.alloc((chunk,), ordered, align=16)
        if deterministic:
            s_scan = pool.alloc((scan_elems,), "uint32", align=16)
        s_last = pool.alloc((1,), "uint32")

        group_id = txl.truncdiv(cta, txl.int32(ctas_per_group))
        cta_in_group = cta - group_id * txl.int32(ctas_per_group)
        st_base = group_id * txl.int32(ROW_STATE_WORDS)
        arrival_word = st_base + txl.int32(ARRIVAL_COUNTER_WORD)
        output_word = st_base + txl.int32(OUTPUT_COUNTER_WORD)
        det_base = txl.int32(det_scratch_base) + group_id * txl.int32(DET_SCRATCH_WORDS)
        phase = txl.local_scalar("int32", init=txl.int32(0))

        meet = mk.link(mk.contracts.Counter, state)
        launcher = mk.link()
        # The CTA barrier through which thread 0's meeting results reach every thread: thread 0 gives what
        # it alone holds before the source's bar_sync(), every thread takes it after.
        cta_join = mk.link(mk.contracts.NamedBarrier, count=BLOCK_THREADS, rendezvous=True)
        # ---- permissions --------------------------------------------------------------------------------
        is_lead = cta_in_group == 0

        def words(start, n, when=True):
            """``n`` workspace words from ``start``; empty on a thread where ``when`` is false."""
            if when is True:
                return state[start:start + n]
            return state[start:start + n * txl.cast(when, "int32")]

        def hist(generation, when=True):
            """Generation ``generation`` of the three-slot histogram ring (-1: the round before the first)."""
            slot = txl.truncmod(generation + txl.int32(3), txl.int32(3))
            return words(st_base + slot * txl.int32(RADIX), RADIX, when)

        counter_at = output_word
        scratch = (s_hist, s_suffix, s_scalars, s_ordered) + ((s_scan,) if deterministic else ())
        inputs = (R(inp), R(aux), R(lengths_g), R(row_starts_g), R(pt_starts_g), R(row_to_batch_g))
        # Deterministic scratch: this CTA's two count cells; every CTA's used cells; the unused tails, which
        # CTA 0 keeps for the whole launch.
        if deterministic:
            unused = RADIX - ctas_per_group
            cells = (W(words(det_base + cta_in_group, 1)), W(words(det_base + RADIX + cta_in_group, 1)))
            used = (R(words(det_base, ctas_per_group)), R(words(det_base + RADIX, ctas_per_group)))
            tails = (W(words(det_base + ctas_per_group, unused, is_lead)),
                     W(words(det_base + RADIX + ctas_per_group, unused, is_lead)))
        else:
            cells, used, tails = (), (), ()

        # What a CTA holds of the group's workspace (records/radix_topk_multi_cta/plan.md, "What a CTA holds").  B, between rows:
        between_rows = (ADD(words(counter_at, 1)), *used, W(words(st_base, 3 * RADIX, is_lead)), *tails)

        def after_round(G, rnd=None, when=True):
            """H(G), from round G's meeting to the next.  With ``rnd``, G is the round before round ``rnd`` of
            the row: before the row's first round (rnd == 0, H(G0-1)) CTA 0 holds the counter whole, and every
            CTA holds an ADD share of it afterwards; one permission each, empty where it does not apply.
            ``when`` empties every permission on a thread where it is false."""
            def both(condition):
                if when is True:
                    return condition
                return when if condition is True else txl.And(condition, when)

            if rnd is None:
                counter = (ADD(words(counter_at, 1, both(True))),)
            else:
                counter = (ADD(words(counter_at, 1, both(rnd != 0))),
                           W(words(counter_at, 1, both(txl.And(rnd == 0, is_lead)))))
            if deterministic:
                unused = RADIX - ctas_per_group
                cells_ = (W(words(det_base + cta_in_group, 1, both(True))),
                          W(words(det_base + RADIX + cta_in_group, 1, both(True))))
                tails_ = (W(words(det_base + ctas_per_group, unused, both(is_lead))),
                          W(words(det_base + RADIX + ctas_per_group, unused, both(is_lead))))
            else:
                cells_, tails_ = (), ()
            return (R(hist(G, both(True))), ADD(hist(G + 1, both(True))), *counter, *cells_,
                    W(hist(G + 2, both(is_lead))), *tails_)

        def meet_id():
            return group_id * txl.int32(event_stride) + phase

        def meet_at():
            return arrival_word, (phase + 1) * ctas_per_group

        def arrive(owns):
            """A meeting's give: thread 0's release-add, after the CTA barrier that ends the Tile."""
            with txl.if_(tx == 0), txl.then_():
                mk.give(meet, meet_id(), at=meet_at(), owns=owns)

        def poll(owns, join=None):
            """A meeting's take: thread 0's poll, then the source's two CTA barriers around ``phase += 1``.
            With ``join=(id, owns)``, the first barrier is the ``cta_join`` take of what thread 0 gave there."""
            with txl.if_(tx == 0), txl.then_():
                mk.take(meet, meet_id(), at=meet_at(), owns=owns)
            if join is None:
                bar_sync()
            else:
                mk.take(cta_join, join[0], at=(0,), owns=join[1])
            txl.assign(phase, phase + txl.int32(1))
            bar_sync()

        def between():
            """From one meeting to the next outside a row's rounds: the short rows are copied, then the next
            long row is staged for its entry meeting, or the rows end with the exit meeting.  One occurrence
            spans the loop iterations in between (phase changes only at a meeting); it takes the CTA's scratch,
            the inputs and B once, where it begins: at the launch, or after a long row's last Tile."""
            return mk.task("between", (group_id, cta_in_group, phase))

        def begin_between():
            with between():
                mk.take(launcher, 0, owns=(*scratch, *inputs, *between_rows))

        # The round's prefix and remaining k: loaded at the top of the round, used by its selection.
        prefix = txl.local_scalar("uint32", init=txl.uint32(0))
        remaining_k = txl.local_scalar("uint32", init=txl.uint32(0))

        begin_between()
        with txl.serial(0, total_iterations) as it:
            row_idx = group_id + it * txl.int32(num_groups)
            with txl.if_(row_idx < num_rows), txl.then_():

                def row_tile(name):
                    return mk.task(name, (group_id, cta_in_group, row_idx))

                # ---- the row's parameters (control code) --------------------------------------------------
                row_start = txl.int32(0)
                page_start = txl.int32(0)
                row_len = length
                if not basic:
                    if row_starts:
                        row_start = txl.reinterpret(ld_global_u32(row_starts_g, row_idx), ty="int32")
                    if page_table:
                        if page_table_row_starts:
                            page_start = txl.reinterpret(ld_global_u32(pt_starts_g, row_idx), ty="int32")
                        else:
                            page_start = row_start
                    row_len = txl.reinterpret(ld_global_u32(lengths_g, row_idx), ty="int32")
                row_in = txl.cast(row_idx, "int64") * txl.int64(length) + txl.cast(row_start, "int64")
                row_out = txl.cast(row_idx, "int64") * txl.int64(k)
                outputs = (APPEND(out_idx[row_out:row_out + k]),)
                if basic:
                    outputs = (*outputs, APPEND(out_val[row_out:row_out + k]))
                # P: what a CTA keeps to itself for the row.
                private = (*scratch, *inputs, *outputs)
                # A row no longer than k (basic: every row when k >= length) is copied straight out; the others
                # take the main path.  Basic rows decide it at build time.
                if basic and not basic_trivial:
                    copies, main = False, True
                elif basic:
                    # As in the source, the main path is still emitted, behind a test no row passes.
                    copies, main = True, txl.int32(length) > txl.int32(k)
                else:
                    copies, main = row_len <= k, row_len > k

                @contextlib.contextmanager
                def where(condition):
                    if condition is True:
                        yield
                    else:
                        with txl.if_(condition), txl.then_():
                            yield

                # ---- copy: a short row goes straight to the outputs ---------------------------------------
                if copies is not False:
                    with where(copies):
                        with between():
                            mk.take(launcher, 0, owns=outputs)
                            if basic:
                                t_start = cta_in_group * txl.int32(chunk)
                                t_actual = txl.local_scalar("int32", init=txl.int32(0))
                                with txl.if_(t_start < row_len), txl.then_():
                                    txl.assign(t_actual, txl.min(txl.int32(chunk), row_len - t_start))
                                with txl.serial(tx, t_actual, step=BLOCK_THREADS) as i0:
                                    g0 = t_start + i0
                                    with txl.if_(g0 < k), txl.then_():
                                        slot0 = row_out + txl.cast(g0, "int64")
                                        st_global_u32(out_idx, slot0, txl.reinterpret(g0, ty="uint32"))
                                        bits0 = ld_global_bits(
                                            inp,
                                            txl.cast(row_idx, "int64") * txl.int64(length)
                                            + txl.cast(g0, "int64"),
                                            is32,
                                        )
                                        if is32:
                                            st_global_u32(out_val, slot0, bits0)
                                        else:
                                            st_global_u16(out_val, slot0, bits0)
                            if page_table:
                                batch_idx = row_idx
                                if row_to_batch:
                                    batch_idx = txl.reinterpret(ld_global_u32(row_to_batch_g, row_idx), ty="int32")
                                src0 = txl.cast(batch_idx, "int64") * aux_stride
                                # CTA 0 alone writes the row: the source's every-CTA copy races (records/radix_topk_multi_cta/plan.md).
                                with txl.if_(cta_in_group == 0), txl.then_():
                                    with txl.serial(tx, k, step=BLOCK_THREADS) as i1:
                                        page_id = txl.local_scalar("int32", init=txl.int32(-1))
                                        with txl.if_(i1 < row_len), txl.then_():
                                            txl.assign(
                                                page_id,
                                                txl.reinterpret(
                                                    ld_global_u32(aux, src0 + txl.cast(page_start + i1, "int64")),
                                                    ty="int32",
                                                ),
                                            )
                                        st_global_u32(
                                            out_idx,
                                            row_out + txl.cast(i1, "int64"),
                                            txl.reinterpret(page_id, ty="uint32"),
                                        )
                            if ragged:
                                offset = txl.reinterpret(ld_global_u32(aux, txl.cast(row_idx, "int64")), ty="int32")
                                with txl.if_(cta_in_group == 0), txl.then_():
                                    with txl.serial(tx, k, step=BLOCK_THREADS) as i2:
                                        val2 = txl.local_scalar("int32", init=txl.int32(-1))
                                        with txl.if_(i2 < row_len), txl.then_():
                                            txl.assign(val2, i2 + offset)
                                        st_global_u32(
                                            out_idx,
                                            row_out + txl.cast(i2, "int64"),
                                            txl.reinterpret(val2, ty="uint32"),
                                        )
                            if not basic:
                                # The next row's first histogram generation, which its stage expects zeroed.
                                next_first = txl.truncmod((it + txl.int32(1)) * txl.int32(rounds), txl.int32(3))
                                with txl.if_(is_lead), txl.then_():
                                    with txl.serial(tx, RADIX, step=BLOCK_THREADS) as bz:
                                        st_global_u32(
                                            state, st_base + next_first * txl.int32(RADIX) + bz, txl.uint32(0)
                                        )

                with where(main):
                    row_gen = it * txl.int32(rounds)
                    last = row_gen + txl.int32(rounds - 1)
                    chunk_start = cta_in_group * txl.int32(chunk)
                    actual = txl.local_scalar("int32", init=txl.int32(0))
                    with txl.if_(chunk_start < row_len), txl.then_():
                        txl.assign(actual, txl.min(txl.int32(chunk), row_len - chunk_start))
                    chunk_in = row_in + txl.cast(chunk_start, "int64")

                    # ---- stage: the chunk into s_ordered as keys -----------------------------------------
                    with between():
                        mk.take(launcher, 0, owns=outputs)
                        aligned = txl.local_scalar(
                            "int32", init=txl.truncdiv(actual, txl.int32(vec)) * txl.int32(vec)
                        )
                        with txl.serial(
                            tx * vec, aligned, step=BLOCK_THREADS * vec, unroll=stage_unroll
                        ) as iv:
                            stage_vector(
                                inp, s_ordered, chunk_in, iv, vec, load_bytes, is32, to_ordered, st_key
                            )
                        with txl.serial(aligned + tx, actual, step=BLOCK_THREADS) as it_tail:
                            st_key(
                                s_ordered,
                                it_tail,
                                to_ordered(
                                    ld_global_bits(inp, chunk_in + txl.cast(it_tail, "int64"), is32)
                                ),
                            )
                        bar_sync()
                        with txl.if_(tx == 0), txl.then_():
                            st_shared_pair_u32(s_scalars, 0, txl.uint32(0), txl.uint32(k))
                        bar_sync()
                        arrive(between_rows)
                        mk.give(launcher, 0, owns=private)

                    # ---- begin: CTA 0 resets the output counter ---
                    entry = after_round(row_gen - txl.int32(1), rnd=0)
                    with row_tile("begin"):
                        poll(entry)
                        with txl.if_(tx == 0), txl.then_():
                            with txl.if_(is_lead), txl.then_():
                                st_release_gpu_s32(state, output_word, txl.int32(0))
                            # Thread 0 alone holds the entry; the first histogram's barrier hands it to all.
                            mk.give(cta_join, row_gen, at=(0,), owns=entry)

                    with txl.serial(0, rounds) as rnd:
                        G = row_gen + rnd
                        cur_hist = st_base + txl.truncmod(G, txl.int32(3)) * txl.int32(RADIX)
                        next_hist = st_base + txl.truncmod(
                            G + txl.int32(1), txl.int32(3)
                        ) * txl.int32(RADIX)
                        shift = txl.int32(obits) - (rnd + 1) * 8

                        # ---- histogram: the chunk's keys under the prefix, counted into generation G -----
                        held = after_round(G - txl.int32(1), rnd=rnd)
                        with mk.task("histogram", (group_id, cta_in_group, G)):
                            mk.take(launcher, 0, owns=private)
                            mask = txl.local_scalar("uint32", init=txl.uint32(0))
                            with txl.if_(rnd != 0), txl.then_():
                                txl.assign(
                                    mask,
                                    txl.shift_left(
                                        txl.uint32(0xFFFFFFFF),
                                        txl.cast(txl.int32(obits) - rnd * 8, "uint32"),
                                    ),
                                )
                            packed = ld_shared_u64(s_scalars, 0)
                            txl.assign(prefix, u64_lo(packed))
                            txl.assign(remaining_k, u64_hi(packed))

                            with txl.serial(tx, RADIX, step=BLOCK_THREADS) as bh:
                                st_shared_u32(s_hist, bh, txl.uint32(0))
                            # The source's bar_sync(): round 0 receives the entry from thread 0.
                            mk.take(cta_join, G, at=(0,), owns=after_round(G - txl.int32(1), rnd=rnd, when=rnd == 0))
                            mk.take(launcher, 0, owns=after_round(G - txl.int32(1), rnd=rnd, when=rnd != 0))
                            with txl.serial(tx, actual, step=BLOCK_THREADS, unroll=2) as ih:
                                key = txl.cast(ld_key(s_ordered, ih), "uint32")
                                with txl.if_(txl.bitwise_and(key, mask) == prefix), txl.then_():
                                    bucket = txl.bitwise_and(
                                        txl.shift_right(key, txl.cast(shift, "uint32")), txl.uint32(0xFF)
                                    )
                                    atom_shared_add_u32(s_hist, txl.cast(bucket, "int32"), txl.uint32(1))
                            bar_sync()

                            with txl.serial(tx, RADIX, step=BLOCK_THREADS) as ba:
                                hval = ld_shared_u32(s_hist, ba)
                                with txl.if_(hval > txl.uint32(0)), txl.then_():
                                    atom_global_add_u32(state, cur_hist + ba, hval)
                            with txl.if_(is_lead), txl.then_():
                                with txl.serial(tx, RADIX, step=BLOCK_THREADS) as bc:
                                    st_global_u32(state, next_hist + bc, txl.uint32(0))
                            bar_sync()
                            arrive(held)
                            mk.give(launcher, 0, owns=private)

                        # ---- select: the bin of merged generation G that crosses the remaining k ---------
                        with mk.task("select", (group_id, cta_in_group, G)):
                            poll(after_round(G))
                            mk.take(launcher, 0, owns=private)
                            with txl.serial(tx, RADIX, step=BLOCK_THREADS) as bs:
                                st_shared_u32(s_suffix, bs, ld_global_u32(state, cur_hist + bs))
                            bar_sync()

                            with txl.unroll(8) as step:
                                stride = txl.shift_left(txl.int32(1), step)
                                acc = txl.local_scalar("uint32", init=txl.uint32(0))
                                with txl.if_(tx < RADIX), txl.then_():
                                    txl.assign(acc, ld_shared_u32(s_suffix, tx))
                                    with txl.if_(tx + stride < RADIX), txl.then_():
                                        txl.assign(acc, acc + ld_shared_u32(s_suffix, tx + stride))
                                bar_sync()
                                with txl.if_(tx < RADIX), txl.then_():
                                    st_shared_u32(s_suffix, tx, acc)
                                bar_sync()

                            with txl.if_(tx == 0), txl.then_():
                                st_shared_pair_u32(s_scalars, 2, txl.uint32(0), remaining_k)
                            bar_sync()
                            with txl.if_(tx < RADIX), txl.then_():
                                count_ge = ld_shared_u32(s_suffix, tx)
                                count_gt = txl.local_scalar("uint32", init=txl.uint32(0))
                                with txl.if_(tx + 1 < RADIX), txl.then_():
                                    txl.assign(count_gt, ld_shared_u32(s_suffix, tx + 1))
                                with (
                                    txl.if_(txl.And(count_ge >= remaining_k, count_gt < remaining_k)),
                                    txl.then_(),
                                ):
                                    st_shared_pair_u32(
                                        s_scalars, 2, txl.cast(tx, "uint32"), remaining_k - count_gt
                                    )
                            bar_sync()
                            with txl.if_(tx == 0), txl.then_():
                                found = ld_shared_pair_u32(s_scalars, 2)
                                st_shared_pair_u32(
                                    s_scalars,
                                    0,
                                    txl.bitwise_or(
                                        prefix, txl.shift_left(found[0], txl.cast(shift, "uint32"))
                                    ),
                                    found[1],
                                )
                            bar_sync()
                            mk.give(launcher, 0, owns=(*private, *after_round(G)))
                            mk.give(cta_join, G + txl.int32(1), at=(0,), owns=())

                    def pivot_and_counts():
                        """The pivot the last selection left in s_scalars, and the chunk's count above
                        it (and, deterministic, equal to it) in s_suffix."""
                        pivot = ld_shared_u32(s_scalars, 0)
                        if not is32:
                            pivot = txl.local_scalar(
                                "uint32", init=txl.bitwise_and(pivot, txl.uint32(0xFFFF))
                            )
                        with txl.if_(tx == 0), txl.then_():
                            if deterministic:
                                st_shared_pair_u32(s_suffix, 0, txl.uint32(0), txl.uint32(0))
                            else:
                                st_shared_u32(s_suffix, 0, txl.uint32(0))
                        bar_sync()
                        my_gt = txl.local_scalar("uint32", init=txl.uint32(0))
                        my_eq = txl.local_scalar("uint32", init=txl.uint32(0))
                        with txl.serial(tx, actual, step=BLOCK_THREADS, unroll=2) as ic:
                            key2 = txl.cast(ld_key(s_ordered, ic), "uint32")
                            txl.assign(
                                my_gt, my_gt + txl.Select(key2 > pivot, txl.uint32(1), txl.uint32(0))
                            )
                            if deterministic:
                                txl.assign(
                                    my_eq, my_eq + txl.Select(key2 == pivot, txl.uint32(1), txl.uint32(0))
                                )
                        with txl.unroll(5) as step:
                            delta = txl.shift_right(txl.int32(16), step)
                            txl.assign(my_gt, my_gt + shfl_down_u32(my_gt, delta))
                            if deterministic:
                                txl.assign(my_eq, my_eq + shfl_down_u32(my_eq, delta))
                        lane = txl.bitwise_and(tx, txl.int32(31))
                        with txl.if_(txl.And(lane == 0, my_gt > txl.uint32(0))), txl.then_():
                            atom_shared_add_u32(s_suffix, 0, my_gt)
                        if deterministic:
                            with txl.if_(txl.And(lane == 0, my_eq > txl.uint32(0))), txl.then_():
                                atom_shared_add_u32(s_suffix, 1, my_eq)
                        bar_sync()
                        # Only thread 0 uses the count (the claim, or the deterministic cell).
                        gt_count = txl.local_scalar("uint32")
                        with txl.if_(tx == 0), txl.then_():
                            txl.assign(gt_count, ld_shared_u32(s_suffix, 0))
                        return pivot, gt_count

                    src_base = txl.int64(0)
                    offset = txl.int32(0)
                    if page_table:
                        batch = row_idx
                        if row_to_batch:
                            batch = txl.reinterpret(ld_global_u32(row_to_batch_g, row_idx), ty="int32")
                        src_base = txl.cast(batch, "int64") * aux_stride
                    if ragged:
                        offset = txl.reinterpret(ld_global_u32(aux, txl.cast(row_idx, "int64")), ty="int32")

                    if page_table:
                        # The remap meeting turns the row's appends into disjoint slices, one per CTA.
                        elems = txl.truncdiv(
                            txl.int32(k) + txl.int32(ctas_per_group) - 1, txl.int32(ctas_per_group)
                        )
                        my_start = cta_in_group * elems
                        my_stop = txl.min(my_start + elems, txl.int32(k))
                        my_slice = (W(out_idx[row_out + my_start:row_out + my_stop]),)
                        unshared = (*scratch, *inputs)

                    def end_row():
                        """The row's last emission Tile ends: a page-table row meets for the remap,
                        the others return everything to the launch."""
                        if page_table:
                            arrive((*between_rows, *outputs))
                            mk.give(launcher, 0, owns=unshared)
                        else:
                            mk.give(launcher, 0, owns=(*private, *between_rows))

                    if not deterministic:
                        # ---- above: the pivot, the above-pivot claims and their emission -----------------
                        with row_tile("above"):
                            mk.take(launcher, 0, owns=(*private, *after_round(last)))
                            pivot, gt_count = pivot_and_counts()
                            with txl.if_(tx == 0), txl.then_():
                                st_shared_u32(s_hist, 0, txl.uint32(0))
                                with txl.if_(gt_count > txl.uint32(0)), txl.then_():
                                    st_shared_u32(
                                        s_hist, 1, atom_global_add_u32(state, output_word, gt_count)
                                    )
                            bar_sync()
                            with txl.serial(tx, actual, step=BLOCK_THREADS, unroll=2) as i:
                                key3 = txl.cast(ld_key(s_ordered, i), "uint32")
                                with txl.if_(key3 > pivot), txl.then_():
                                    local_pos = atom_shared_add_u32(s_hist, 0, txl.uint32(1))
                                    pos = txl.cast(ld_shared_u32(s_hist, 1) + local_pos, "int32")
                                    emit_selected(out_idx, out_val, row_out, chunk_start + i, key3, pos,
                                                  offset, basic, ragged, is32, dtype)
                            bar_sync()
                            arrive(after_round(last))
                            mk.give(launcher, 0, owns=private)
                        # ---- equal: the equal-value claims and their emission ---
                        with row_tile("equal"):
                            poll(between_rows)
                            mk.take(launcher, 0, owns=private)
                            with txl.serial(tx, actual, step=BLOCK_THREADS, unroll=2) as i:
                                key4 = txl.cast(ld_key(s_ordered, i), "uint32")
                                with txl.if_(key4 == pivot), txl.then_():
                                    pos2 = txl.cast(
                                        atom_global_add_u32(state, output_word, txl.uint32(1)), "int32"
                                    )
                                    with txl.if_(pos2 < k), txl.then_():
                                        emit_selected(out_idx, out_val, row_out, chunk_start + i, pivot,
                                                      pos2, offset, basic, ragged, is32, dtype)
                            # The source has this barrier only before the page-table remap (records/radix_topk_multi_cta/plan.md).
                            bar_sync()
                            end_row()
                    else:
                        # ---- counts: the pivot and the chunk's counts into this CTA's cells ---
                        with row_tile("counts"):
                            mk.take(launcher, 0, owns=(*private, *after_round(last)))
                            pivot, gt_count = pivot_and_counts()
                            eq_count = txl.local_scalar("uint32")
                            with txl.if_(tx == 0), txl.then_():
                                txl.assign(eq_count, ld_shared_u32(s_suffix, 1))
                                st_shared_u32(s_hist, 1, txl.uint32(0))
                                st_shared_u32(s_hist, 4, txl.uint32(0))
                                st_global_u32(state, det_base + cta_in_group, gt_count)
                                st_global_u32(state, det_base + txl.int32(RADIX) + cta_in_group, eq_count)
                            arrive(after_round(last))
                            # Thread 0 used s_hist and s_suffix after the last barrier; emit's first barrier
                            # hands them to every thread.
                            with txl.if_(tx == 0), txl.then_():
                                mk.give(cta_join, -1 - row_idx, at=(0,), owns=(s_hist, s_suffix))
                            mk.give(launcher, 0, owns=(s_scalars, s_ordered, s_scan, *inputs, *outputs))
                        # ---- emit: prefixes over the group's counts, then the emission in CTA order ---
                        with row_tile("emit"):
                            poll(between_rows, join=(-1 - row_idx, (s_hist, s_suffix)))
                            mk.take(launcher, 0, owns=(s_scalars, s_ordered, s_scan, *inputs, *outputs))
                            with txl.if_(tx == 0), txl.then_():
                                gt_prefix = txl.local_scalar("uint32", init=txl.uint32(0))
                                row_total_gt = txl.local_scalar("uint32", init=txl.uint32(0))
                                eq_prefix = txl.local_scalar("uint32", init=txl.uint32(0))
                                with txl.serial(0, ctas_per_group) as c:
                                    c_gt = ld_global_u32(state, det_base + c)
                                    c_eq = ld_global_u32(state, det_base + txl.int32(RADIX) + c)
                                    with txl.if_(c < cta_in_group), txl.then_():
                                        txl.assign(gt_prefix, gt_prefix + c_gt)
                                        txl.assign(eq_prefix, eq_prefix + c_eq)
                                    txl.assign(row_total_gt, row_total_gt + c_gt)
                                eq_needed = txl.local_scalar("uint32", init=txl.uint32(0))
                                with txl.if_(txl.uint32(k) > row_total_gt), txl.then_():
                                    txl.assign(eq_needed, txl.uint32(k) - row_total_gt)
                                st_shared_quad_u32(s_hist, 0, gt_prefix, eq_prefix, row_total_gt, eq_needed)
                                st_shared_u32(s_hist, 4, txl.uint32(0))
                                with txl.if_(eq_needed > eq_prefix), txl.then_():
                                    st_shared_u32(s_hist, 4, txl.min(eq_count, eq_needed - eq_prefix))
                            bar_sync()
                            plan_v = ld_shared_quad_u32(s_hist, 0)
                            gt_base = txl.local_scalar("uint32", init=plan_v[0])
                            eq_base = txl.local_scalar("uint32", init=plan_v[2] + plan_v[1])
                            eq_limit = ld_shared_u32(s_hist, 4)
                            gt_limit = txl.local_scalar("uint32", init=txl.uint32(0))
                            with txl.if_(txl.uint32(k) > gt_base), txl.then_():
                                txl.assign(gt_limit, txl.uint32(k) - gt_base)

                            with txl.if_(eq_limit == txl.uint32(0)):
                                with txl.then_():
                                    sel = txl.local_scalar("uint32", init=txl.uint32(0))
                                    with txl.serial(tx, actual, step=BLOCK_THREADS) as id1:
                                        key5 = txl.cast(ld_key(s_ordered, id1), "uint32")
                                        txl.assign(
                                            sel, sel + txl.Select(key5 > pivot, txl.uint32(1), txl.uint32(0))
                                        )
                                    rake_off = _raking_offset(tx)
                                    st_shared_u32(s_scan, rake_off, sel)
                                    bar_sync()
                                    with txl.if_(tx < RAKING_THREADS), txl.then_():
                                        rake_base = tx * RAKING_STRIDE
                                        cache = txl.alloc_local([RAKING_SEGMENT], "uint32")
                                        total = txl.local_scalar("uint32", init=txl.uint32(0))
                                        with txl.unroll(RAKING_SEGMENT) as j:
                                            txl.assign(cache[j], ld_shared_u32(s_scan, rake_base + j))
                                            txl.assign(total, total + cache[j])
                                        run = txl.local_scalar(
                                            "uint32", init=warp_inclusive_sum_u32(total, tx) - total
                                        )
                                        with txl.unroll(RAKING_SEGMENT) as j:
                                            st_shared_u32(s_scan, rake_base + j, run)
                                            txl.assign(run, run + cache[j])
                                    bar_sync()
                                    pre = ld_shared_u32(s_scan, rake_off)
                                    with txl.if_(txl.And(sel > txl.uint32(0), pre < gt_limit)), txl.then_():
                                        emit_pos = txl.local_scalar("uint32", init=pre)
                                        emit_end = txl.local_scalar("uint32", init=pre + sel)
                                        with txl.if_(emit_end > gt_limit), txl.then_():
                                            txl.assign(emit_end, gt_limit)
                                        done = txl.local_scalar("int32", init=txl.int32(0))
                                        with txl.serial(tx, actual, step=BLOCK_THREADS) as id3:
                                            with txl.if_(done == 0), txl.then_():
                                                key6 = txl.cast(ld_key(s_ordered, id3), "uint32")
                                                with txl.if_(key6 > pivot), txl.then_():
                                                    emit_selected(out_idx, out_val, row_out, chunk_start + id3,
                                                                  key6, txl.cast(gt_base + emit_pos, "int32"),
                                                                  offset, basic, ragged, is32, dtype)
                                                    txl.assign(emit_pos, emit_pos + txl.uint32(1))
                                                    with txl.if_(emit_pos == emit_end), txl.then_():
                                                        txl.assign(done, 1)
                                    bar_sync()
                                with txl.else_():
                                    sel_gt = txl.local_scalar("uint32", init=txl.uint32(0))
                                    sel_eq = txl.local_scalar("uint32", init=txl.uint32(0))
                                    with txl.serial(tx, actual, step=BLOCK_THREADS) as id4:
                                        key7 = txl.cast(ld_key(s_ordered, id4), "uint32")
                                        txl.assign(
                                            sel_gt,
                                            sel_gt + txl.Select(key7 > pivot, txl.uint32(1), txl.uint32(0)),
                                        )
                                        txl.assign(
                                            sel_eq,
                                            sel_eq + txl.Select(key7 == pivot, txl.uint32(1), txl.uint32(0)),
                                        )
                                    rake_off2 = _raking_offset(tx) * 2
                                    st_shared_pair_u32(s_scan, rake_off2, sel_gt, sel_eq)
                                    bar_sync()
                                    with txl.if_(tx < RAKING_THREADS), txl.then_():
                                        rake_base2 = tx * RAKING_STRIDE * 2
                                        cache_gt = txl.alloc_local([RAKING_SEGMENT], "uint32")
                                        cache_eq = txl.alloc_local([RAKING_SEGMENT], "uint32")
                                        total_gt = txl.local_scalar("uint32", init=txl.uint32(0))
                                        total_eq = txl.local_scalar("uint32", init=txl.uint32(0))
                                        with txl.unroll(RAKING_SEGMENT) as j:
                                            seg = ld_shared_pair_u32(s_scan, rake_base2 + j * 2)
                                            txl.assign(cache_gt[j], seg[0])
                                            txl.assign(cache_eq[j], seg[1])
                                            txl.assign(total_gt, total_gt + cache_gt[j])
                                            txl.assign(total_eq, total_eq + cache_eq[j])
                                        run_gt = txl.local_scalar(
                                            "uint32", init=warp_inclusive_sum_u32(total_gt, tx) - total_gt,
                                        )
                                        run_eq = txl.local_scalar(
                                            "uint32", init=warp_inclusive_sum_u32(total_eq, tx) - total_eq,
                                        )
                                        with txl.unroll(RAKING_SEGMENT) as j:
                                            st_shared_pair_u32(s_scan, rake_base2 + j * 2, run_gt, run_eq)
                                            txl.assign(run_gt, run_gt + cache_gt[j])
                                            txl.assign(run_eq, run_eq + cache_eq[j])
                                    bar_sync()
                                    seg_out = ld_shared_pair_u32(s_scan, rake_off2)
                                    cur_gt = txl.local_scalar("uint32", init=seg_out[0])
                                    cur_eq = txl.local_scalar("uint32", init=seg_out[1])
                                    with txl.serial(tx, actual, step=BLOCK_THREADS) as i8:
                                        key8 = txl.cast(ld_key(s_ordered, i8), "uint32")
                                        with txl.if_(txl.And(key8 > pivot, cur_gt < gt_limit)):
                                            with txl.then_():
                                                emit_selected(out_idx, out_val, row_out, chunk_start + i8, key8,
                                                              txl.cast(gt_base + cur_gt, "int32"), offset,
                                                              basic, ragged, is32, dtype)
                                                txl.assign(cur_gt, cur_gt + txl.uint32(1))
                                            with txl.else_():
                                                with (
                                                    txl.if_(txl.And(key8 == pivot, cur_eq < eq_limit)),
                                                    txl.then_(),
                                                ):
                                                    emit_selected(out_idx, out_val, row_out, chunk_start + i8,
                                                                  key8, txl.cast(eq_base + cur_eq, "int32"),
                                                                  offset, basic, ragged, is32, dtype)
                                                    txl.assign(cur_eq, cur_eq + txl.uint32(1))
                                    bar_sync()
                            end_row()

                    if page_table:
                        # ---- remap: each CTA rewrites its slice of the row's indices through aux ---
                        my_end = txl.local_scalar("int32", init=txl.min(my_start + elems, txl.int32(k)))
                        with row_tile("remap"):
                            poll((*between_rows, *my_slice))
                            mk.take(launcher, 0, owns=unshared)
                            with txl.serial(my_start + tx, my_end, step=BLOCK_THREADS) as ig:
                                out_slot = row_out + txl.cast(ig, "int64")
                                gidx = txl.reinterpret(ld_global_u32(out_idx, out_slot), ty="int32")
                                st_global_u32(
                                    out_idx,
                                    out_slot,
                                    ld_global_u32(aux, src_base + txl.cast(page_start + gidx, "int64")),
                                )
                            # The inputs and the slice, read and written by every thread with no barrier after,
                            # stay with the Tile until the launch ends.
                            mk.give(launcher, 0, owns=(*scratch, *between_rows))

                    begin_between()

        # ---- exit: one more arrival with the group permissions; the last arriver cleans up ------------------
        is_last = txl.local_scalar("int32", init=txl.int32(0))
        with between():
            mk.take(launcher, 0, owns=(s_last,))
            bar_sync()
            with txl.if_(tx == 0), txl.then_():
                last_arrival = mk.give(meet, meet_id(), at=meet_at(), owns=between_rows)
                st_shared_u32(s_last, 0, txl.Select(last_arrival, txl.uint32(1), txl.uint32(0)))
            bar_sync()
            # Every thread reads s_last with no barrier after; it stays with the Tile until the launch ends.
            txl.assign(is_last, txl.cast(ld_shared_u32(s_last, 0), "int32"))
        with txl.if_(is_last != 0), txl.then_():
            with mk.task("cleanup", (group_id, cta_in_group)):
                cleared = (W(words(st_base, 3 * RADIX)), W(words(output_word, 1))) + (
                    (W(words(det_base, DET_SCRATCH_WORDS)),) if deterministic else ())
                with txl.if_(tx == 0), txl.then_():
                    mk.take(meet, meet_id(), at=meet_at(), owns=cleared)
                bar_sync()
                with txl.serial(0, 3) as bufi:
                    with txl.serial(tx, RADIX, step=BLOCK_THREADS) as br:
                        st_global_u32(state, st_base + bufi * txl.int32(RADIX) + br, txl.uint32(0))
                if deterministic:
                    with txl.serial(tx, DET_SCRATCH_WORDS, step=BLOCK_THREADS) as dw:
                        st_global_u32(state, det_base + dw, txl.uint32(0))
                bar_sync()
                with txl.if_(tx == 0), txl.then_():
                    mk.init(meet, at=arrival_word)
                    mk.give(launcher, 0, owns=cleared)

    return radix_topk_multi_cta.func
