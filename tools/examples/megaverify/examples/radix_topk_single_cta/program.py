# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2024 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Single-CTA radix top-k (original.py) decomposed into Tasks. records/radix_topk_single_cta/plan.md: why.

One 1024-thread CTA owns a row. Tasks, one per phase of the source's row loop:
  copy_row (element)        rows no longer than k: each element straight to the outputs
  stage_keys (row)          the row into s_ordered as ordered keys; the select state reset
  histogram (row, round)    round's 256-bin histogram of the keys matching the prefix
  select_digit (row, round) the suffix sum and the digit that extends the prefix
  count_selected (row)      deterministic collect: per-warp counts of keys above and equal to the pivot
  emit_selected (row)       the winners to the outputs
Every task is the whole CTA; each ends with the source's CTA barrier and returns its bytes to the launch, and the
next task's threads, the same threads, take them back.
"""

from contextlib import nullcontext

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk  # noqa: F401 -- installs the repo-local extension as txl.mk
from tirx_kernels.ported.flashinfer.topk.radix_topk_single_cta import (
    BLOCK_THREADS,
    NUM_SCALARS_SINGLE_CTA,
    RADIX,
    RAKING_SEGMENT,
    RAKING_STRIDE,
    RAKING_THREADS,
    _emit,
    _ld_global_bits,
    _raking_offset,
    _stage_vector,
    _validate,
    atom_shared_add_u32,
    aux_elements,
    bar_sync,
    dtype_bytes,
    from_ordered_u16,
    from_ordered_u32,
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
    st_shared_pair_u32,
    st_shared_quad_u32,
    st_shared_u16,
    st_shared_u32,
    to_ordered_u16,
    to_ordered_u32,
    u64_hi,
    u64_lo,
    warp_inclusive_sum_u32,
)

R, W, ADD, APPEND = (mk.permission.R, mk.permission.W, mk.permission.ADD, mk.permission.APPEND)


def get_kernel(
    dtype: str = "float32",
    mode: str = "basic",
    num_rows: int = 16,
    length: int = 32000,
    k: int = 256,
    deterministic: bool = False,
    row_starts: bool = False,
    page_table_row_starts: bool = False,
    row_to_batch: bool = False,
    trivial: bool = False,
    *,
    backend_config=None,
    **kwargs,
):
    """Return the TIRx specialization for one launcher dispatch cell."""
    scalar_addressing = row_starts and mode != "basic"
    plan = _validate(dtype, mode, num_rows, length, k, deterministic, scalar_addressing)
    ordered = ordered_dtype(dtype)
    is32 = ordered == "uint32"
    obits = 32 if is32 else 16
    rounds = num_rounds(dtype)
    vec = plan["vec_size"]
    chunk = plan["chunk_size"]
    grid = plan["grid"]
    load_bytes = vec * dtype_bytes(dtype)
    aux_elems = aux_elements(mode, num_rows, length, row_to_batch)
    scan_elems = scan_scratch_elements(deterministic)
    basic = mode == "basic"
    page_table = mode == "page_table"
    ragged = mode == "ragged"
    basic_trivial = basic and k >= length

    def to_ordered(bits):
        return to_ordered_u32(bits) if is32 else to_ordered_u16(bits)

    def from_ordered(key):
        return from_ordered_u32(key) if is32 else from_ordered_u16(key)

    def ld_key(buf, i):
        return ld_shared_u32(buf, i) if is32 else ld_shared_u16(buf, i)

    def st_key(buf, i, v):
        st_shared_u32(buf, i, v) if is32 else st_shared_u16(buf, i, v)

    def ld_i32(buf, i):
        return txl.reinterpret(ld_global_u32(buf, i), ty="int32")

    def st_i32(buf, i, v):
        st_global_u32(buf, i, txl.reinterpret(v, ty="uint32"))

    def copy_value(dst, dst_i, src, src_i):
        bits = _ld_global_bits(src, src_i, is32)
        if is32:
            st_global_u32(dst, dst_i, bits)
        else:
            st_global_u16(dst, dst_i, bits)

    @txl.kernel()
    def radix_topk_single_cta(
        inp: txl.Tensor((num_rows * length,), dtype),
        out_idx: txl.Tensor((num_rows * k,), "int32"),
        out_val: txl.Tensor((num_rows * k,), dtype),
        aux: txl.Tensor((aux_elems,), "int32"),
        lengths_g: txl.Tensor((num_rows,), "int32"),
        row_starts_g: txl.Tensor((num_rows,), "int32"),
        pt_starts_g: txl.Tensor((num_rows,), "int32"),
        row_to_batch_g: txl.Tensor((num_rows,), "int32"),
        aux_stride: "int64",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=grid, block=BLOCK_THREADS // 32 * 32),
            backend_config=backend_config,
        )
        group_id = txl.cta_id()
        tx = txl.thread_id()
        launcher = mk.link()
        # The source's CTA barrier before the page-table remap: the row's indices, appended by any thread,
        # reach every thread there.
        cta_join = mk.link(mk.contracts.NamedBarrier, count=BLOCK_THREADS, rendezvous=True)
        pool = txl.smem_pool()
        s_hist = pool.alloc((RADIX,), "uint32")
        s_suffix = pool.alloc((RADIX,), "uint32")
        s_scalars = pool.alloc((NUM_SCALARS_SINGLE_CTA,), "uint32")
        s_ordered = pool.alloc((chunk,), ordered, align=16)
        if deterministic:
            s_scan = pool.alloc((scan_elems,), "uint32", align=16)
        row_idx = txl.local_scalar("int32", init=group_id)
        with txl.while_(row_idx < num_rows):
            row_start = txl.int32(0)
            page_start = txl.int32(0)
            row_len = length
            if not basic:
                if row_starts:
                    row_start = ld_i32(row_starts_g, row_idx)
                if page_table:
                    if page_table_row_starts:
                        page_start = ld_i32(pt_starts_g, row_idx)
                    else:
                        page_start = row_start
                row_len = ld_i32(lengths_g, row_idx)
            row_in = txl.cast(row_idx, "int64") * txl.int64(length) + txl.cast(row_start, "int64")
            row_out = txl.cast(row_idx, "int64") * txl.int64(k)
            take_main = None
            if not (basic and (not basic_trivial)):
                take_main = txl.alloc_local([1], "int32")
                txl.assign(take_main[0], txl.int32(1))
            if basic:
                if basic_trivial:
                    txl.assign(take_main[0], txl.int32(0))
                    item = row_idx
                    owned = (
                        R(inp[row_idx * length : row_idx * length + row_len]),
                        W(out_idx[row_out : row_out + row_len]),
                        W(out_val[row_out : row_out + row_len]),
                    )
                    with txl.serial(tx, row_len, step=BLOCK_THREADS) as i0:
                        owned = (
                            R(inp[row_idx * length + i0 : row_idx * length + i0 + 1]),
                            W(out_idx[row_out + i0 : row_out + i0 + 1]),
                            W(out_val[row_out + i0 : row_out + i0 + 1]),
                        )
                        with mk.task("copy_row", row_idx * k + i0):
                            mk.take(launcher, row_idx * k + i0, owns=owned)
                            with txl.if_(i0 < k), txl.then_():
                                out_i = row_out + txl.cast(i0, "int64")
                                st_i32(out_idx, out_i, i0)
                                copy_value(
                                    out_val,
                                    out_i,
                                    inp,
                                    txl.cast(row_idx, "int64") * txl.int64(length) + txl.cast(i0, "int64"),
                                )
                            mk.give(launcher, row_idx * k + i0, owns=owned)
            batch_idx = row_idx
            offset = txl.int32(0)
            if page_table:
                if row_to_batch:
                    batch_idx = ld_i32(row_to_batch_g, row_idx)
                with txl.if_(row_len <= k), txl.then_():
                    txl.assign(take_main[0], txl.int32(0))
                    src0 = txl.cast(batch_idx, "int64") * aux_stride
                    item = row_idx
                    owned = (R(aux[src0 + page_start : src0 + page_start + row_len]), W(out_idx[row_out : row_out + k]))
                    with txl.serial(tx, k, step=BLOCK_THREADS) as i1:
                        owned = (
                            W(out_idx[row_out + i1 : row_out + i1 + 1]),
                            R(
                                aux[
                                    src0 + page_start + txl.min(i1, row_len) : src0
                                    + page_start
                                    + txl.min(i1 + 1, row_len)
                                ]
                            ),
                        )
                        with mk.task("copy_row", row_idx * k + i1):
                            mk.take(launcher, row_idx * k + i1, owns=owned)
                            page_id = txl.local_scalar("int32", init=txl.int32(-1))
                            with txl.if_(i1 < row_len), txl.then_():
                                txl.assign(page_id, ld_i32(aux, src0 + txl.cast(page_start + i1, "int64")))
                            st_i32(out_idx, row_out + txl.cast(i1, "int64"), page_id)
                            mk.give(launcher, row_idx * k + i1, owns=owned)
            if ragged:
                offset = ld_i32(aux, txl.cast(row_idx, "int64"))
                with txl.if_(row_len <= k), txl.then_():
                    txl.assign(take_main[0], txl.int32(0))
                    item = row_idx
                    owned = (W(out_idx[row_out : row_out + k]),)
                    with txl.serial(tx, k, step=BLOCK_THREADS) as i2:
                        owned = (W(out_idx[row_out + i2 : row_out + i2 + 1]),)
                        with mk.task("copy_row", row_idx * k + i2):
                            mk.take(launcher, row_idx * k + i2, owns=owned)
                            val2 = txl.local_scalar("int32", init=txl.int32(-1))
                            with txl.if_(i2 < row_len), txl.then_():
                                txl.assign(val2, i2 + offset)
                            st_i32(out_idx, row_out + txl.cast(i2, "int64"), val2)
                            mk.give(launcher, row_idx * k + i2, owns=owned)
            static_main = basic and (not basic_trivial)
            with (
                nullcontext() if static_main else txl.if_(take_main[0] == 1),
                nullcontext() if static_main else txl.then_(),
            ):
                item = row_idx
                owned = (R(inp[row_in : row_in + row_len]), W(s_ordered[0:row_len]), W(s_scalars))
                with mk.task("stage_keys", item):
                    mk.take(launcher, item, owns=owned)
                    if basic:
                        aligned = length // vec * vec
                    else:
                        aligned = txl.truncdiv(row_len, txl.int32(vec)) * txl.int32(vec)
                    with txl.serial(tx * vec, aligned, step=BLOCK_THREADS * vec, unroll=2) as iv:
                        _stage_vector(inp, s_ordered, row_in, iv, vec, load_bytes, is32, to_ordered, st_key)
                    with txl.serial(aligned + tx, row_len, step=BLOCK_THREADS) as it_tail:
                        st_key(
                            s_ordered,
                            it_tail,
                            to_ordered(_ld_global_bits(inp, row_in + txl.cast(it_tail, "int64"), is32)),
                        )
                    bar_sync()
                    with txl.if_(tx == 0), txl.then_():
                        st_shared_pair_u32(s_scalars, 0, txl.uint32(0), txl.uint32(k))
                        st_shared_u32(s_scalars, 4, txl.uint32(0))
                    bar_sync()
                    mk.give(launcher, item, owns=owned)
                with txl.serial(0, rounds) as rnd:
                    item = row_idx * rounds + rnd
                    owned = (R(s_ordered[0:row_len]), R(s_scalars[0:2]), W(s_hist))
                    with mk.task("histogram", item):
                        mk.take(launcher, item, owns=owned)
                        shift = txl.int32(obits) - (rnd + 1) * 8
                        mask = txl.local_scalar("uint32", init=txl.uint32(0))
                        with txl.if_(rnd != 0), txl.then_():
                            txl.assign(
                                mask,
                                txl.shift_left(txl.uint32(4294967295), txl.cast(txl.int32(obits) - rnd * 8, "uint32")),
                            )
                        packed = ld_shared_u64(s_scalars, 0)
                        prefix = u64_lo(packed)
                        remaining_k = u64_hi(packed)
                        with txl.serial(tx, RADIX, step=BLOCK_THREADS) as bh:
                            st_shared_u32(s_hist, bh, txl.uint32(0))
                        bar_sync()
                        with txl.serial(tx, row_len, step=BLOCK_THREADS, unroll=2) as ih:
                            key = txl.cast(ld_key(s_ordered, ih), "uint32")
                            with txl.if_(txl.bitwise_and(key, mask) == prefix), txl.then_():
                                bucket = txl.bitwise_and(
                                    txl.shift_right(key, txl.cast(shift, "uint32")), txl.uint32(255)
                                )
                                atom_shared_add_u32(s_hist, txl.cast(bucket, "int32"), txl.uint32(1))
                        bar_sync()
                        mk.give(launcher, item, owns=owned)
                    item = row_idx * rounds + rnd
                    owned = (R(s_hist), W(s_suffix), W(s_scalars[0:4]))
                    with mk.task("select_digit", item):
                        mk.take(launcher, item, owns=owned)
                        with txl.serial(tx, RADIX, step=BLOCK_THREADS) as bs:
                            st_shared_u32(s_suffix, bs, ld_shared_u32(s_hist, bs))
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
                            with txl.if_(txl.And(count_ge >= remaining_k, count_gt < remaining_k)), txl.then_():
                                st_shared_pair_u32(s_scalars, 2, txl.cast(tx, "uint32"), remaining_k - count_gt)
                        bar_sync()
                        with txl.if_(tx == 0), txl.then_():
                            found = ld_shared_pair_u32(s_scalars, 2)
                            st_shared_pair_u32(
                                s_scalars,
                                0,
                                txl.bitwise_or(prefix, txl.shift_left(found[0], txl.cast(shift, "uint32"))),
                                found[1],
                            )
                        bar_sync()
                        mk.give(launcher, item, owns=owned)
                item = row_idx
                owned = (R(s_ordered[0:row_len]), R(s_scalars[0:1]), W(s_suffix[0:2]))
                with mk.task("count_selected", item):
                    mk.take(launcher, item, owns=owned)
                    pivot = ld_shared_u32(s_scalars, 0)
                    if not is32:
                        pivot = txl.bitwise_and(pivot, txl.uint32(65535))
                    with txl.if_(tx == 0), txl.then_():
                        if deterministic:
                            st_shared_pair_u32(s_suffix, 0, txl.uint32(0), txl.uint32(0))
                        else:
                            st_shared_u32(s_suffix, 0, txl.uint32(0))
                    bar_sync()
                    my_gt = txl.local_scalar("uint32")
                    my_eq = txl.local_scalar("uint32")
                    txl.assign(my_gt, txl.uint32(0))
                    txl.assign(my_eq, txl.uint32(0))
                    with txl.serial(tx, row_len, step=BLOCK_THREADS, unroll=2) as ic:
                        key2 = txl.cast(ld_key(s_ordered, ic), "uint32")
                        txl.assign(my_gt, my_gt + txl.Select(key2 > pivot, txl.uint32(1), txl.uint32(0)))
                        if deterministic:
                            txl.assign(my_eq, my_eq + txl.Select(key2 == pivot, txl.uint32(1), txl.uint32(0)))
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
                    mk.give(launcher, item, owns=owned)
                item = row_idx
                indices = APPEND(out_idx[row_out : row_out + k])
                owned = (
                    (
                        R(s_ordered[0:row_len]),
                        R(s_suffix[0:2]),
                        W(s_hist[0 : 5 if deterministic else 2]),
                        indices,
                    )
                    + ((ADD(s_scalars[4:5]),) if not deterministic else ())
                    + ((APPEND(out_val[row_out : row_out + k]),) if basic else ())
                    + ((W(s_scan),) if deterministic else ())
                    + ((R(row_to_batch_g[row_idx : row_idx + 1]),) if page_table and row_to_batch else ())
                    + ((R(aux[row_idx : row_idx + 1]),) if ragged else ())
                )
                with mk.task("emit_selected", item):
                    mk.take(launcher, item, owns=owned)
                    gt_count = ld_shared_u32(s_suffix, 0)
                    src_base = txl.int64(0)
                    if page_table:
                        if row_to_batch:
                            batch_idx = ld_i32(row_to_batch_g, row_idx)
                        src_base = txl.cast(batch_idx, "int64") * aux_stride
                    if ragged:
                        offset = ld_i32(aux, txl.cast(row_idx, "int64"))
                    if not deterministic:
                        with txl.if_(tx == 0), txl.then_():
                            st_shared_u32(s_hist, 0, txl.uint32(0))
                            with txl.if_(gt_count > txl.uint32(0)), txl.then_():
                                st_shared_u32(s_hist, 1, atom_shared_add_u32(s_scalars, 4, gt_count))
                        bar_sync()
                        with txl.serial(tx, row_len, step=BLOCK_THREADS, unroll=2) as i:
                            key3 = txl.cast(ld_key(s_ordered, i), "uint32")
                            with txl.if_(key3 > pivot), txl.then_():
                                local_pos = atom_shared_add_u32(s_hist, 0, txl.uint32(1))
                                pos = txl.cast(ld_shared_u32(s_hist, 1) + local_pos, "int32")
                                _emit(out_idx, out_val, row_out, i, key3, pos, offset, basic, ragged, is32, dtype)
                        bar_sync()
                    else:
                        eq_count = ld_shared_u32(s_suffix, 1)
                        with txl.if_(tx == 0), txl.then_():
                            need = txl.local_scalar("uint32", init=txl.uint32(0))
                            with txl.if_(txl.uint32(k) > gt_count), txl.then_():
                                txl.assign(need, txl.uint32(k) - gt_count)
                            st_shared_quad_u32(s_hist, 0, txl.uint32(0), txl.uint32(0), gt_count, need)
                            st_shared_u32(s_hist, 4, txl.uint32(0))
                        bar_sync()
                        collect_plan = ld_shared_quad_u32(s_hist, 0)
                        gt_base = collect_plan[0]
                        eq_base = collect_plan[2]
                        eq_limit = collect_plan[3]
                        gt_limit = txl.local_scalar("uint32", init=txl.uint32(0))
                        with txl.if_(txl.uint32(k) > gt_base), txl.then_():
                            txl.assign(gt_limit, txl.uint32(k) - gt_base)
                        with txl.if_(eq_limit == txl.uint32(0)):
                            with txl.then_():
                                sel = txl.local_scalar("uint32", init=txl.uint32(0))
                                with txl.serial(tx, row_len, step=BLOCK_THREADS) as id1:
                                    key5 = txl.cast(ld_key(s_ordered, id1), "uint32")
                                    txl.assign(sel, sel + txl.Select(key5 > pivot, txl.uint32(1), txl.uint32(0)))
                                rake_off = _raking_offset(tx)
                                st_shared_u32(s_scan, rake_off, sel)
                                bar_sync()
                                with txl.if_(tx < RAKING_THREADS), txl.then_():
                                    rake_base = tx * RAKING_STRIDE
                                    cache = txl.alloc_local([RAKING_SEGMENT], "uint32")
                                    total = txl.local_scalar("uint32", init=txl.uint32(0))
                                    with txl.unroll(RAKING_SEGMENT) as j:
                                        txl.ptx.mov.b32(cache[j], ld_shared_u32(s_scan, rake_base + j))
                                        txl.assign(total, total + cache[j])
                                    scan_run = txl.local_scalar("uint32")
                                    txl.assign(scan_run, warp_inclusive_sum_u32(total, tx) - total)
                                    with txl.unroll(RAKING_SEGMENT) as j:
                                        st_shared_u32(s_scan, rake_base + j, scan_run)
                                        txl.assign(scan_run, scan_run + cache[j])
                                bar_sync()
                                pre = ld_shared_u32(s_scan, rake_off)
                                with txl.if_(txl.And(sel > txl.uint32(0), pre < gt_limit)), txl.then_():
                                    emit_pos = txl.local_scalar("uint32")
                                    emit_end = txl.local_scalar("uint32")
                                    done = txl.local_scalar("int32")
                                    txl.assign(emit_pos, pre)
                                    txl.assign(emit_end, pre + sel)
                                    with txl.if_(emit_end > gt_limit), txl.then_():
                                        txl.assign(emit_end, gt_limit)
                                    txl.assign(done, 0)
                                    with txl.serial(tx, row_len, step=BLOCK_THREADS) as id3:
                                        with txl.if_(done == 0), txl.then_():
                                            key6 = txl.cast(ld_key(s_ordered, id3), "uint32")
                                            with txl.if_(key6 > pivot), txl.then_():
                                                _emit(
                                                    out_idx,
                                                    out_val,
                                                    row_out,
                                                    id3,
                                                    key6,
                                                    txl.cast(gt_base + emit_pos, "int32"),
                                                    offset,
                                                    basic,
                                                    ragged,
                                                    is32,
                                                    dtype,
                                                )
                                                txl.assign(emit_pos, emit_pos + txl.uint32(1))
                                                with txl.if_(emit_pos == emit_end), txl.then_():
                                                    txl.assign(done, 1)
                                bar_sync()
                            with txl.else_():
                                sel_gt = txl.local_scalar("uint32")
                                sel_eq = txl.local_scalar("uint32")
                                txl.assign(sel_gt, txl.uint32(0))
                                txl.assign(sel_eq, txl.uint32(0))
                                with txl.serial(tx, row_len, step=BLOCK_THREADS) as id4:
                                    key7 = txl.cast(ld_key(s_ordered, id4), "uint32")
                                    txl.assign(sel_gt, sel_gt + txl.Select(key7 > pivot, txl.uint32(1), txl.uint32(0)))
                                    txl.assign(sel_eq, sel_eq + txl.Select(key7 == pivot, txl.uint32(1), txl.uint32(0)))
                                rake_off2 = _raking_offset(tx) * 2
                                st_shared_pair_u32(s_scan, rake_off2, sel_gt, sel_eq)
                                bar_sync()
                                with txl.if_(tx < RAKING_THREADS), txl.then_():
                                    rake_base2 = tx * RAKING_STRIDE * 2
                                    cache_gt = txl.alloc_local([RAKING_SEGMENT], "uint32")
                                    cache_eq = txl.alloc_local([RAKING_SEGMENT], "uint32")
                                    total_gt = txl.local_scalar("uint32")
                                    total_eq = txl.local_scalar("uint32")
                                    txl.assign(total_gt, txl.uint32(0))
                                    txl.assign(total_eq, txl.uint32(0))
                                    with txl.unroll(RAKING_SEGMENT) as j:
                                        seg = ld_shared_pair_u32(s_scan, rake_base2 + j * 2)
                                        txl.ptx.mov.b32(cache_gt[j], seg[0])
                                        txl.ptx.mov.b32(cache_eq[j], seg[1])
                                        txl.assign(total_gt, total_gt + cache_gt[j])
                                        txl.assign(total_eq, total_eq + cache_eq[j])
                                    run_gt = txl.local_scalar("uint32")
                                    run_eq = txl.local_scalar("uint32")
                                    txl.assign(run_gt, warp_inclusive_sum_u32(total_gt, tx) - total_gt)
                                    txl.assign(run_eq, warp_inclusive_sum_u32(total_eq, tx) - total_eq)
                                    with txl.unroll(RAKING_SEGMENT) as j:
                                        st_shared_pair_u32(s_scan, rake_base2 + j * 2, run_gt, run_eq)
                                        txl.assign(run_gt, run_gt + cache_gt[j])
                                        txl.assign(run_eq, run_eq + cache_eq[j])
                                bar_sync()
                                seg_out = ld_shared_pair_u32(s_scan, rake_off2)
                                cur_gt = txl.local_scalar("uint32")
                                cur_eq = txl.local_scalar("uint32")
                                txl.assign(cur_gt, seg_out[0])
                                txl.assign(cur_eq, seg_out[1])
                                with txl.serial(tx, row_len, step=BLOCK_THREADS) as i8:
                                    key8 = txl.cast(ld_key(s_ordered, i8), "uint32")
                                    with txl.if_(txl.And(key8 > pivot, cur_gt < gt_limit)):
                                        with txl.then_():
                                            _emit(
                                                out_idx,
                                                out_val,
                                                row_out,
                                                i8,
                                                key8,
                                                txl.cast(gt_base + cur_gt, "int32"),
                                                offset,
                                                basic,
                                                ragged,
                                                is32,
                                                dtype,
                                            )
                                            txl.assign(cur_gt, cur_gt + txl.uint32(1))
                                        with txl.else_():
                                            with txl.if_(txl.And(key8 == pivot, cur_eq < eq_limit)), txl.then_():
                                                _emit(
                                                    out_idx,
                                                    out_val,
                                                    row_out,
                                                    i8,
                                                    key8,
                                                    txl.cast(eq_base + cur_eq, "int32"),
                                                    offset,
                                                    basic,
                                                    ragged,
                                                    is32,
                                                    dtype,
                                                )
                                                txl.assign(cur_eq, cur_eq + txl.uint32(1))
                                bar_sync()
                    if page_table and deterministic:
                        # The last emission: the indices go to the remap.
                        mk.give(cta_join, row_idx, at=(0,), owns=(indices,))
                        mk.give(launcher, item, owns=tuple(p for p in owned if p is not indices))
                    else:
                        mk.give(launcher, item, owns=owned)
                if not deterministic:
                    item = row_idx
                    tie_scratch = (R(s_ordered[0:row_len]), ADD(s_scalars[4:5]))
                    owned = (*tie_scratch, APPEND(out_idx[row_out : row_out + k])) + (
                        (APPEND(out_val[row_out : row_out + k]),) if basic else ()
                    )
                    with mk.task("emit_ties", item):
                        mk.take(launcher, item, owns=owned)
                        with txl.serial(tx, row_len, step=BLOCK_THREADS, unroll=2) as i:
                            key4 = txl.cast(ld_key(s_ordered, i), "uint32")
                            with txl.if_(key4 == pivot), txl.then_():
                                pos2 = txl.cast(atom_shared_add_u32(s_scalars, 4, txl.uint32(1)), "int32")
                                with txl.if_(pos2 < k), txl.then_():
                                    _emit(out_idx, out_val, row_out, i, pivot, pos2, offset, basic, ragged, is32, dtype)
                        if page_table:
                            # The last emission: the indices and the scratch go to the remap's barrier.
                            mk.give(cta_join, row_idx, at=(0,), owns=owned)
                        else:
                            # Not in the source: the next row's staging rewrites s_ordered, which
                            # slower threads may still read here.
                            bar_sync()
                            mk.give(launcher, item, owns=owned)
                if page_table:
                    # The source's barrier: every thread receives the row's indices, then rewrites its slots.
                    # No barrier follows; the indices and the page-table row stay with the task. The
                    # non-deterministic collection's scratch, ordered by the barrier, goes back to the launch.
                    scratch = () if deterministic else tie_scratch
                    with mk.task("remap_selected", row_idx):
                        mk.take(cta_join, row_idx, at=(0,), owns=(W(out_idx[row_out : row_out + k]), *scratch))
                        if scratch:
                            mk.give(launcher, row_idx, owns=scratch)
                        mk.take(
                            launcher, row_idx, owns=(R(aux[src_base + page_start : src_base + page_start + row_len]),)
                        )
                        with txl.serial(tx, k, step=BLOCK_THREADS) as ig:
                            out_i = row_out + txl.cast(ig, "int64")
                            gidx = ld_i32(out_idx, out_i)
                            st_i32(
                                out_idx,
                                out_i,
                                ld_i32(aux, src_base + txl.cast(page_start + gidx, "int64")),
                            )
            txl.assign(row_idx, row_idx + grid)

    return radix_topk_single_cta.func
