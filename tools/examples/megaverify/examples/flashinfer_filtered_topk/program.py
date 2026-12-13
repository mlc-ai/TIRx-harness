# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2024 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer filtered top-k (unified kernel and finalizer) decomposed into Tasks; see records/flashinfer_filtered_topk/plan.md."""

from contextlib import nullcontext

import tirx_kernels.tirx_lite as txl
from tirx_kernels.ported.flashinfer.utils.block_radix_sort import exchange_elements, rank_words

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.topk.filtered_topk import (
    FILTERED_TOPK_BLOCK_THREADS,
    FILTERED_TOPK_MAX_K,
    FILTERED_TOPK_SMEM_INPUT_SIZE,
    FIRST_REFINE_SHIFT,
    FilteredCfg,
    NUM_REFINE_ROUNDS,
    NUM_SCALARS,
    RADIX,
    SCAN_DEEP_UNROLL,
    SCAN_DEEP_UNROLL_TRIPS,
    TIE_NONE,
    _validate,
    alloc_sort_smem,
    aux_elements,
    dtype_bytes,
    effective_page_table_row_starts,
    emit_block_radix_sort,
    emit_filtered_topk_main,
    filtered_vec_size,
    ld_global_bits,
    ld_global_nc_bits,
    ld_global_nc_u32,
    ld_global_u32,
    resolve_backend_config,
    scan_elements,
    st_global_bits,
    st_global_u16,
    st_global_u32,
)

R, W = mk.permission.R, mk.permission.W


def get_kernel(
    dtype: str = "float32",
    mode: str = "basic",
    num_rows: int = 16,
    length: int = 8192,
    k: int = 256,
    deterministic: bool = False,
    tie_break: int = TIE_NONE,
    dsa_graph_safe: bool = False,
    row_starts: bool = False,
    page_table_row_starts: bool = False,
    row_to_batch: bool = False,
    trivial: bool = False,
    pattern: str = "random",
    *,
    backend_config=None,
    **kwargs,
):
    """Return the TIRx specialization of `FilteredTopKUnifiedKernel` for one cell."""
    scalar_addressing = row_starts and mode != "basic"
    plan = _validate(dtype, mode, num_rows, length, k, deterministic, tie_break, dsa_graph_safe)
    vec = filtered_vec_size(dtype, length, scalar_addressing, dsa_graph_safe)
    aux_elems = aux_elements(mode, num_rows, length, row_to_batch)
    grid = plan["grid"]

    basic = mode == "basic"
    page_table = mode == "page_table"
    ragged = mode == "ragged"
    is32 = dtype == "float32"
    # DETERMINISTIC is not the user's `deterministic` flag: it is
    # `deterministic || tie_break != None` (:3181), and it is what swaps the
    # racing tie back-fill for a CUB-scan collector and defers the transform.
    det = deterministic or tie_break != TIE_NONE
    num_rounds = NUM_REFINE_ROUNDS[dtype]
    first_shift = FIRST_REFINE_SHIFT[dtype]
    load_bytes = vec * dtype_bytes(dtype)
    smem_input = FILTERED_TOPK_SMEM_INPUT_SIZE
    hist_stride = RADIX + 128  # s_histogram_buf[2][RADIX + 128] (:2432)
    # `length <= top_k` (:2409) tests the *per-row* length.  On the transform
    # modes that is a runtime value, so the branch must always be emitted there;
    # only Plain, whose row length is the static kernel stride, can fold it away.
    trivial_path = (not basic) or length <= k
    # Per-thread trips through the row-scan vector loop.  The source's literal
    # `#pragma unroll 2` (:2469) encodes an intent -- keep independent loads in
    # flight -- not a portable constant, so the factor is derived from the trip
    # count and swept rather than assumed.
    scan_trips = max(1, (length // vec) // FILTERED_TOPK_BLOCK_THREADS)
    scan_unroll = SCAN_DEEP_UNROLL if scan_trips >= SCAN_DEEP_UNROLL_TRIPS else 2
    cfg = FilteredCfg(
        top_k=k,
        vec=vec,
        load_bytes=load_bytes,
        is32=is32,
        det=det,
        tie_break=tie_break,
        num_rounds=num_rounds,
        first_shift=first_shift,
        smem_input=smem_input,
        hist_stride=hist_stride,
        scan_unroll=scan_unroll,
        basic=basic,
        page_table=page_table,
        ragged=ragged,
        block=FILTERED_TOPK_BLOCK_THREADS,
        radix=RADIX,
    )

    def row_metadata(lengths_g, row_starts_g, pt_starts_g, row_to_batch_g, aux, row):
        """The row metadata the header reads (none on Plain)."""
        owns = ()
        if not basic:
            owns += (R(lengths_g[row : row + 1]),)
            if row_starts:
                owns += (R(row_starts_g[row : row + 1]),)
            if page_table:
                if page_table_row_starts:
                    owns += (R(pt_starts_g[row : row + 1]),)
                if row_to_batch:
                    owns += (R(row_to_batch_g[row : row + 1]),)
        if ragged:
            owns += (R(aux[row : row + 1]),)
        return owns

    def row_owns(inp, out_idx, out_val, aux, row_in, row_out, row_len, batch_idx, page_start, aux_stride, shared):
        """The row's input, its outputs, the shared arena and, for a page table, the batch's page row."""
        n = txl.int64(row_len) if isinstance(row_len, int) else txl.cast(row_len, "int64")
        owns = (
            R(inp[row_in : row_in + n]),
            W(out_idx[row_out : row_out + k]),
            W(out_val[row_out : row_out + k]),
        ) + tuple(W(buffer[:]) for buffer in shared)
        if page_table:
            lo = txl.cast(batch_idx, "int64") * aux_stride + txl.cast(page_start, "int64")
            owns += (R(aux[lo : lo + n]),)
        return owns

    @txl.kernel()
    def filtered_topk(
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
            launch=txl.cuda.LaunchConfig(grid=grid, block=FILTERED_TOPK_BLOCK_THREADS // 32 * 32),
            backend_config=resolve_backend_config(backend_config),
        )
        launcher = mk.link()

        row = txl.cta_id()
        tx = txl.thread_id()

        # --- shared layout (:2431-2446) --------------------------------------
        pool = txl.smem_pool()
        s_hist2 = pool.alloc((2 * hist_stride,), "uint32", align=128)
        s_indices = pool.alloc((FILTERED_TOPK_MAX_K,), "uint32", align=128)
        s_scal = pool.alloc((NUM_SCALARS,), "uint32")
        if det:
            s_scan = pool.alloc((scan_elements(),), "uint32", align=16)
        # The candidate arena is a fixed 128 KiB, never scaled by max_len or k
        # (:2343-2344); that constant is exactly what CanImplementFilteredTopK
        # gates on (:3285-3294).
        s_input = pool.alloc((2 * smem_input,), "uint32", align=128)

        # One task per CTA (a row): its metadata first, then (once read) the row, its outputs and the shared
        # arena. Its last stores have no barrier after them, so the bytes stay with it until the launch ends.
        with mk.task("select_row", row):
            mk.take(launcher, row, owns=row_metadata(lengths_g, row_starts_g, pt_starts_g, row_to_batch_g, aux, row))
            # --- per-row header (:2384-2406) --------------------------------------
            # Basic's row length is the static kernel stride, so `row_len` stays a
            # Python constant there and `aligned_length` folds to a literal exactly
            # as in the source; on the transform modes it is a runtime read.
            row_start = txl.int32(0)
            page_start = txl.int32(0)
            row_len = length
            if not basic:
                # Snapshotted: it is the bound of every full-row loop below, and a
                # loop condition re-evaluates its expression each trip.
                row_len = txl.local_scalar(
                    "int32", init=txl.reinterpret(ld_global_nc_u32(lengths_g, row), ty="int32")
                )
                if row_starts:
                    row_start = txl.reinterpret(ld_global_nc_u32(row_starts_g, row), ty="int32")
                if page_table:
                    if page_table_row_starts:
                        page_start = txl.reinterpret(ld_global_nc_u32(pt_starts_g, row), ty="int32")
                    else:
                        page_start = row_start
            # The two row base addresses are materialized, not re-emitted per use.
            # Left lazy, the simplifier proves each element index fits in 32 bits and
            # narrows every address, which trades one reused 64-bit base for a
            # sign-extend on every access -- 32 `(int64_t)` casts in the source
            # become 74.
            row_in = txl.local_scalar(
                "int64", init=txl.cast(row, "int64") * txl.int64(length) + txl.cast(row_start, "int64")
            )
            row_out = txl.local_scalar("int64", init=txl.cast(row, "int64") * txl.int64(k))

            batch_idx = row
            offset_val = txl.int32(0)
            if page_table:
                if row_to_batch:
                    batch_idx = txl.reinterpret(ld_global_nc_u32(row_to_batch_g, row), ty="int32")
            if ragged:
                offset_val = txl.reinterpret(ld_global_nc_u32(aux, txl.cast(row, "int64")), ty="int32")

            mk.take(launcher, row, owns=row_owns(
                inp, out_idx, out_val, aux, row_in, row_out, row_len, batch_idx, page_start, aux_stride,
                (s_hist2, s_indices, s_scal, s_input) + ((s_scan,) if det else ()),
            ))

            def emit_trivial():
                """The ``length <= top_k`` early-out (:2409-2429)."""
                with txl.serial(tx, k, step=FILTERED_TOPK_BLOCK_THREADS) as i0:
                    slot0 = txl.local_scalar("int64", init=row_out + txl.cast(i0, "int64"))
                    if basic:
                        with txl.if_(i0 < row_len):
                            with txl.then_():
                                st_global_u32(out_idx, slot0, txl.reinterpret(i0, ty="uint32"))
                                st_global_bits(
                                    out_val,
                                    slot0,
                                    ld_global_nc_bits(inp, row_in + txl.cast(i0, "int64"), is32),
                                    is32,
                                )
                            with txl.else_():
                                # A literal -1 is written as its bit pattern:
                                # reinterpreting an immediate lowers to an
                                # address-of-literal, which is not an lvalue.
                                st_global_u32(out_idx, slot0, txl.uint32(0xFFFFFFFF))
                                st_global_bits(
                                    out_val, slot0, txl.uint32(0) if is32 else txl.uint16(0), is32
                                )
                    elif det:
                        # Local index; the transform is deferred to the finalizer.
                        st_global_u32(
                            out_idx,
                            slot0,
                            txl.reinterpret(txl.Select(i0 < row_len, i0, txl.int32(-1)), ty="uint32"),
                        )
                    elif page_table:
                        page0 = txl.local_scalar("int32", init=txl.int32(-1))
                        with txl.if_(i0 < row_len), txl.then_():
                            txl.assign(
                                page0,
                                txl.reinterpret(
                                    ld_global_nc_u32(
                                        aux,
                                        txl.cast(batch_idx, "int64") * aux_stride
                                        + txl.cast(page_start + i0, "int64"),
                                    ),
                                    ty="int32",
                                ),
                            )
                        st_global_u32(out_idx, slot0, txl.reinterpret(page0, ty="uint32"))
                    else:
                        st_global_u32(
                            out_idx,
                            slot0,
                            txl.reinterpret(
                                txl.Select(i0 < row_len, i0 + offset_val, txl.int32(-1)), ty="uint32"
                            ),
                        )

            # --- trivial early-out, length <= top_k (:2409-2429) ------------------
            # Plain decides it at trace time; the transform modes read the row length
            # at run time, so there the choice is a real branch and `take_main` the
            # mutable flag the source keeps in a register.
            take_main = None
            run_main = True
            if trivial_path:
                if basic:
                    emit_trivial()
                    run_main = False
                else:
                    take_main = txl.local_scalar("int32", init=txl.int32(1))
                    with txl.if_(row_len <= k), txl.then_():
                        txl.assign(take_main, txl.int32(0))
                        emit_trivial()

            if run_main:
                with (
                    nullcontext() if take_main is None else txl.if_(take_main == 1),
                    nullcontext() if take_main is None else txl.then_(),
                ):
                    emit_filtered_topk_main(
                        inp,
                        out_idx,
                        out_val,
                        aux,
                        s_hist2,
                        s_indices,
                        s_scal,
                        s_input,
                        s_scan if det else s_scal,
                        tx,
                        row_in,
                        row_out,
                        row_len,
                        batch_idx,
                        page_start,
                        offset_val,
                        aux_stride,
                        cfg,
                    )

    return filtered_topk.func


def get_finalize_kernel(
    dtype: str = "float32",
    mode: str = "basic",
    num_rows: int = 16,
    length: int = 8192,
    k: int = 256,
    deterministic: bool = False,
    tie_break: int = TIE_NONE,
    dsa_graph_safe: bool = False,
    row_starts: bool = False,
    page_table_row_starts: bool = False,
    row_to_batch: bool = False,
    trivial: bool = False,
    pattern: str = "random",
    *,
    backend_config=None,
    **kwargs,
):
    """Return the TIRx specialization of `FinalizeTopKIndicesKernel`, or None.

    ``None`` means the dispatcher issues no second launch for this config, in
    which case the harness must launch only the unified kernel.
    """
    plan = _validate(dtype, mode, num_rows, length, k, deterministic, tie_break, dsa_graph_safe)
    fin = plan["finalize"]
    if fin is None:
        return None
    block_threads, items_per_thread = plan["finalize_block"]
    end_bit = plan["end_bit"]
    do_sort = fin["sort_local_indices"]
    basic = mode == "basic"
    page_table = mode == "page_table"
    ragged = mode == "ragged"
    is32 = dtype == "float32"
    # Plain keeps the scores paired with the keys through the sort; the transform
    # modes instantiate the keys-only specialization (:2993-2999).
    sort_values = do_sort and basic
    val_bytes = dtype_bytes(dtype)
    aux_elems = aux_elements(mode, num_rows, length, row_to_batch)

    def finalize_owns(out_idx, out_val, aux, pt_starts_g, row_to_batch_g, row, sort_smem):
        """The row's outputs, the sort's shared union (its largest view) and scan scratch, the row metadata."""
        row_out = txl.cast(row, "int64") * k
        owns = (W(out_idx[row_out : row_out + k]),)
        if sort_values:
            owns += (W(out_val[row_out : row_out + k]),)
        if sort_smem is not None:
            c32, xk, xv, sscan = sort_smem
            xchg = exchange_elements(block_threads, items_per_thread)
            sizes = (rank_words(block_threads) * 4, xchg * 4, xchg * val_bytes)
            union = (c32, xk, xv)[sizes.index(max(sizes))]
            owns += (W(union[:]), W(sscan[:]))
        if page_table:
            if row_to_batch:
                owns += (R(row_to_batch_g[row : row + 1]),)
            if effective_page_table_row_starts(mode, page_table_row_starts, row_starts):
                owns += (R(pt_starts_g[row : row + 1]),)
        if ragged:
            owns += (R(aux[row : row + 1]),)
        return owns

    def page_row(aux, batch_idx, page_start, aux_stride, aux_elems):
        """The batch's page row from the row's page start: the local indices are below the row length."""
        lo = txl.cast(batch_idx, "int64") * aux_stride + txl.cast(page_start, "int64")
        return R(aux[lo : txl.min(lo + length, txl.int64(aux_elems))])

    @txl.kernel()
    def filtered_topk_finalize(
        out_idx: txl.Tensor((num_rows * k,), "int32"),
        out_val: txl.Tensor((num_rows * k,), dtype),
        aux: txl.Tensor((aux_elems,), "int32"),
        pt_starts_g: txl.Tensor((num_rows,), "int32"),
        row_to_batch_g: txl.Tensor((num_rows,), "int32"),
        aux_stride: "int64",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=num_rows, block=block_threads // 32 * 32),
            backend_config=resolve_backend_config(backend_config),
        )
        launcher = mk.link()

        row = txl.cta_id()
        tx = txl.thread_id()

        smem = txl.smem_pool()
        if do_sort:
            # The sort's shared union is laid out by absolute offset, so the
            # emitters take the in-tree pool the tirx-lite wrapper carries.
            c32, c16, xk, xv, sscan = alloc_sort_smem(
                smem.pool, block_threads, items_per_thread, dtype, val_bytes
            )

        # Materialized for the same reason as the unified kernel's bases.
        # One task per CTA (a row): its outputs, the sort's shared union and the row metadata, then (once the
        # batch is read) the page-table row. Nothing follows its last stores.
        with mk.task("finalize_row", row):
            mk.take(launcher, row, owns=finalize_owns(out_idx, out_val, aux, pt_starts_g, row_to_batch_g, row,
                                                      (c32, xk, xv, sscan) if do_sort else None))
            row_out = txl.local_scalar("int64", init=txl.cast(row, "int64") * txl.int64(k))
            keys = txl.alloc_local([items_per_thread], "uint32")
            values = txl.alloc_local([items_per_thread], "uint32")

            # --- blocked load with ~0u padding (:2976-2991) --------------------
            with txl.unroll(items_per_thread) as i:
                pos = tx * items_per_thread + i
                txl.assign(keys[i], txl.uint32(0xFFFFFFFF))
                txl.assign(values[i], txl.uint32(0))
                with txl.if_(pos < k), txl.then_():
                    slot = txl.local_scalar("int64", init=row_out + txl.cast(pos, "int64"))
                    idx = txl.reinterpret(ld_global_u32(out_idx, slot), ty="int32")
                    # `(idx >= 0) ? idx : ~0u` -- nvcc folds the clamp to a single
                    # max.s32 against immediate -1 (:2981).
                    txl.assign(keys[i], txl.reinterpret(txl.max(idx, txl.int32(-1)), ty="uint32"))
                    if sort_values:
                        txl.assign(values[i], ld_global_bits(out_val, slot, is32))

            # --- ascending block radix sort over [0, end_bit) (:2993-2999) -----
            # `~0u` truncated to end_bit bits is 2**end_bit - 1 while every real
            # index is <= max_len - 1 < 2**end_bit - 1, so padding is strictly
            # maximal in every digit pass and lands at the tail.
            if do_sort:
                ranks = txl.alloc_local([items_per_thread], "int32")
                emit_block_radix_sort(
                    c32,
                    c16,
                    sscan,
                    xk,
                    xv,
                    keys,
                    values,
                    ranks,
                    tx,
                    block_threads,
                    items_per_thread,
                    end_bit,
                    sort_values,
                    is32,
                )

            # --- deferred transform + writeback (:3002-3029) -------------------
            batch_idx = row
            page_start = txl.int32(0)
            offset = txl.int32(0)
            if page_table:
                if row_to_batch:
                    batch_idx = txl.reinterpret(ld_global_u32(row_to_batch_g, row), ty="int32")
                # `:3008` falls back to 0, but the dispatcher already substituted
                # row_starts for a null pointer at `:3379-3380`.
                if effective_page_table_row_starts(mode, page_table_row_starts, row_starts):
                    page_start = txl.reinterpret(ld_global_u32(pt_starts_g, row), ty="int32")
            if ragged:
                offset = txl.reinterpret(ld_global_u32(aux, txl.cast(row, "int64")), ty="int32")

            if page_table:
                mk.take(launcher, row, owns=page_row(aux, batch_idx, page_start, aux_stride, aux_elems))
            with txl.unroll(items_per_thread) as i2:
                pos2 = tx * items_per_thread + i2
                with txl.if_(pos2 < k), txl.then_():
                    slot2 = txl.local_scalar("int64", init=row_out + txl.cast(pos2, "int64"))
                    key = keys[i2]
                    if basic:
                        # `~0u` reinterprets to -1 for free, so both stores are
                        # unguarded (:3010-3014).
                        st_global_u32(out_idx, slot2, key)
                        if sort_values:
                            # The exchange keeps values in uint32 registers; narrow
                            # them back on the way out for the 16-bit dtypes.
                            if is32:
                                st_global_u32(out_val, slot2, values[i2])
                            else:
                                st_global_u16(out_val, slot2, txl.cast(values[i2], "uint16"))
                    elif page_table:
                        page_id = txl.local_scalar("int32", init=txl.int32(-1))
                        with txl.if_(key != txl.uint32(0xFFFFFFFF)), txl.then_():
                            src = txl.local_scalar(
                                "int64", init=txl.cast(batch_idx, "int64") * aux_stride
                            )
                            txl.assign(
                                page_id,
                                txl.reinterpret(
                                    ld_global_u32(
                                        aux,
                                        src
                                        + txl.cast(
                                            page_start + txl.reinterpret(key, ty="int32"), "int64"
                                        ),
                                    ),
                                    ty="int32",
                                ),
                            )
                        st_global_u32(out_idx, slot2, txl.reinterpret(page_id, ty="uint32"))
                    else:
                        val2 = txl.local_scalar("int32", init=txl.int32(-1))
                        with txl.if_(key != txl.uint32(0xFFFFFFFF)), txl.then_():
                            txl.assign(val2, txl.reinterpret(key, ty="int32") + offset)
                        st_global_u32(out_idx, slot2, txl.reinterpret(val2, ty="uint32"))

    return filtered_topk_finalize.func
