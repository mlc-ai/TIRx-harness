# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2024 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer stable top-k value sort decomposed into Tasks; see records/flashinfer_stable_sort_topk_by_value/plan.md."""

from typing import Any

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.topk.stable_sort_topk_by_value import (
    RADIX_BITS,
    _validate,
    alloc_sort_smem_static,
    emit_block_radix_sort_rolled,
    ld_global_bits,
    ld_global_u32,
    resolve_backend_config,
    sort_key_u16,
    sort_key_u32,
    st_global_u16,
    st_global_u32,
)

R, W = mk.permission.R, mk.permission.W


def get_kernel(
    dtype: str = "float32",
    num_rows: int = 16,
    k: int = 256,
    pattern: str = "unique",
    *,
    backend_config=None,
    **kwargs,
):
    """Return the TIRx specialization of `StableSortTopKByValueKernel` for one cell."""
    plan = _validate(dtype, num_rows, k)
    block_threads = plan["block_threads"]
    items_per_thread = plan["items_per_thread"]
    end_bit = plan["end_bit"]
    is32 = dtype == "float32"

    @txl.kernel()
    def stable_sort_topk_by_value(
        out_idx: txl.Tensor((num_rows * k,), "int32"), out_val: txl.Tensor((num_rows * k,), dtype)
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=num_rows, block=block_threads // 32 * 32),
            backend_config=resolve_backend_config(backend_config),
        )
        launcher = mk.link()

        row = txl.cta_id()
        tx = txl.thread_id()

        # --- shared layout: the cub TempStorage union only (:3097) ----------
        # Static `__shared__`, as the source declares it -- not the dynamic pool.
        # The pool hands out offsets from a runtime `extern __shared__` base,
        # which puts address arithmetic on every shared access; static offsets
        # are compile-time constants.
        c32, c16, xchg_keys, xchg_vals, scan = alloc_sort_smem_static(
            block_threads, items_per_thread
        )

        # Row bases (:3102-3103).  The kernel is entirely in place.
        row_base = txl.cast(row, "int64") * txl.int64(k)
        # One base per thread, so each item's address is that base plus a
        # compile-time offset, as the source does -- it keeps two address
        # registers for the whole prologue and reaches the other items by
        # displacement (`[%rd3+2]`, `[%rd3+4]`, ..., `[%rd4+12]`).  The
        # displacement itself is not reachable from here, since these intrinsics
        # take the address as a register operand, so this only removes the
        # repeated 64-bit arithmetic (17 ops to 12) and measured neutral.
        #
        # It has to be a snapshot rather than a lazy expression.  Left lazy, the
        # simplifier proves `row * k + tx * IPT + i` fits in 32 bits and narrows
        # every one of the 32 item addresses to an int index, which puts a
        # sign-extend on each access instead of reusing one 64-bit base.  That
        # costs 1.4% at k=300 -- the one rung where the `pos < k` branch does not
        # fold, so nothing else absorbs it (f32/f16/bf16 all 1.014x).
        thread_base = txl.local_scalar(
            "int64", init=row_base + txl.cast(tx * items_per_thread, "int64")
        )

        keys = txl.alloc_local([items_per_thread], "uint32")
        values = txl.alloc_local([items_per_thread], "uint32")
        ranks = txl.alloc_local([items_per_thread], "int32")

        # One task per CTA (a row, sorted in place): the row and the sort's shared storage. Its last stores
        # have no barrier after them, so the bytes stay with it until the launch ends.
        with mk.task("sort_row", row):
            mk.take(launcher, row, owns=(
                W(out_idx[row_base : row_base + k]),
                W(out_val[row_base : row_base + k]),
                W(c32[:]),
                W(scan[:]),
            ))
            # --- blocked load, descending key, ~0u padding (:3108-3119) --------
            # Item order follows the source: load the value, complement it, then load
            # the index (:3108-3115, and the export shows exactly that sequence under
            # a branch around each pair).  Issuing all the loads ahead of all the
            # conversions instead was measured on the shapes that reproduce to
            # +/-0.001 and is the same speed, so the source's order stands.
            with txl.unroll(items_per_thread) as i:
                # `pos < k` stays a runtime predicate: pos depends on %tid.x, so a
                # static k only turns the operand into an immediate.  It folds away
                # only at the six rungs where k == BLOCK_THREADS * ITEMS_PER_THREAD.
                pos = tx * items_per_thread + i
                with txl.if_(pos < k):
                    with txl.then_():
                        slot = thread_base + txl.cast(i, "int64")
                        # Source order (:3108-3115): load the value, complement it,
                        # then load the index.
                        if is32:
                            txl.assign(keys[i], sort_key_u32(ld_global_bits(out_val, slot, is32)))
                        else:
                            txl.assign(
                                keys[i],
                                txl.cast(
                                    sort_key_u16(
                                        txl.cast(ld_global_bits(out_val, slot, is32), "uint16")
                                    ),
                                    "uint32",
                                ),
                            )
                        txl.assign(values[i], ld_global_u32(out_idx, slot))
                    with txl.else_():
                        # ~0u is maximal within [0, end_bit) and every real key fits
                        # in end_bit bits, so padding sorts to the tail and is never
                        # written.
                        txl.assign(keys[i], txl.uint32(0xFFFFFFFF))
                        txl.assign(values[i], txl.uint32(0xFFFFFFFF))

            # --- ascending, stable, blocked -> blocked (:3121-3122) -------------
            # Descending-by-value already lives in the complemented key, so this is
            # cub's plain `Sort`, not `SortDescending`.
            emit_block_radix_sort_rolled(
                c32,
                c16,
                scan,
                xchg_keys,
                xchg_vals,
                keys,
                values,
                ranks,
                tx,
                block_threads,
                items_per_thread,
                end_bit // RADIX_BITS,
                True,  # the indices ride as satellite values
                True,  # both keys and values are 32-bit
            )

            # --- blocked writeback (:3124-3132) --------------------------------
            with txl.unroll(items_per_thread) as i3:
                pos3 = tx * items_per_thread + i3
                with txl.if_(pos3 < k), txl.then_():
                    slot3 = thread_base + txl.cast(i3, "int64")
                    st_global_u32(out_idx, slot3, values[i3])
                    # The same helper as the load: the map is an involution.
                    if is32:
                        st_global_u32(out_val, slot3, sort_key_u32(keys[i3]))
                    else:
                        st_global_u16(out_val, slot3, sort_key_u16(txl.cast(keys[i3], "uint16")))

    return stable_sort_topk_by_value.func
