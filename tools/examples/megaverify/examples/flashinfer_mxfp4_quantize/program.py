# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer MXFP4 quantization decomposed into Tasks; see records/flashinfer_mxfp4_quantize/plan.md."""

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.quantization.mxfp4_quantize import (
    MXFP4_SF_VEC_SIZE,
    WARP_SIZE,
    _4T_THREADS_PER_SF,
    _BLOCKS_PER_SM,
    _MAX_THREADS,
    _finish_block_4t,
    _linear_launch,
    _load_block_4t,
    _materialize,
    _padded_sf_cols,
    _process_block,
    _process_block_4t,
    _process_block_4t_scale_first,
    _st_scale_4t,
    _swizzled_launch,
    _use_4t,
    _validate,
    resolve_backend_config,
    sf_offset_128x4,
    sf_offset_8x4,
    st_global_u64,
    st_global_u8,
)

R, W = mk.permission.R, mk.permission.W


def get_kernel(
    dtype: str,
    m: int,
    k: int,
    sf_layout: str = "128x4",
    enable_pdl: bool = False,
    *,
    backend_config=None,
    **kwargs,
):
    """Return the TIRx specialization for one (dtype, m, k, sf_layout) config."""
    _validate(dtype, m, k, sf_layout)
    use_4t = _use_4t()
    thor = resolve_backend_config(backend_config)["cuda"]["arch"] == "sm_110a"
    optimized_fp16 = thor and dtype == "float16"
    packed_fp16 = sf_layout == "linear" or (m == 1024 and k == 2048)
    fp16_mode = 2 if optimized_fp16 and packed_fp16 else int(optimized_fp16)
    if optimized_fp16 and (m, k, sf_layout) == (128, 1024, "linear"):
        fp16_mode = 0
    if thor and dtype == "bfloat16":
        fp16_mode = 3
    threads_per_sf = _4T_THREADS_PER_SF if use_4t else 1
    max_threads = _MAX_THREADS
    grid_blocks_per_sm = _BLOCKS_PER_SM
    min_blocks_per_sm = _BLOCKS_PER_SM
    if resolve_backend_config(backend_config)["cuda"]["arch"] == "sm_110a":
        if (sf_layout == "linear" and m >= 4096) or (sf_layout != "linear" and m >= 1024):
            max_threads = 1024
            grid_blocks_per_sm = 2
            min_blocks_per_sm = 2
        elif (dtype, m, k, sf_layout) == ("float16", 1024, 2048, "linear"):
            max_threads = 448
        elif (dtype, m, k, sf_layout) == ("float16", 128, 1024, "linear"):
            min_blocks_per_sm = 2
    nsb = k // MXFP4_SF_VEC_SIZE
    pad_cols = _padded_sf_cols(k)

    def sf_offset(row, col):
        if sf_layout == "8x4":
            return sf_offset_8x4(row, col, pad_cols)
        return sf_offset_128x4(row, col, pad_cols)

    def span(lo, n, present=None):
        """[lo, lo + n); [0, 0) when ``present`` is false (``lo`` may then lie past the buffer)."""
        if present is None:
            return (lo, lo + n)
        lo = txl.if_then_else(present, lo, txl.int64(0))
        return (lo, lo + txl.if_then_else(present, txl.int64(n), txl.int64(0)))

    def owns_1t(in_global, out_global, sf_out, row, col, sf_index):
        """`_process_block` and its three stores: one whole SF block."""
        base = txl.cast(row, "int64") * k + col * MXFP4_SF_VEC_SIZE
        out = txl.cast(row, "int64") * (k // 2) + col * 16
        return (
            R(in_global[base : base + MXFP4_SF_VEC_SIZE]),
            W(out_global[out : out + 16]),
            W(sf_out[sf_index : sf_index + 1]),
        )

    def owns_4t(in_global, out_global, sf_out, row, col, thread_in_sf, sf_index, present=None):
        """One thread's fourth of an SF block (`_load_block_4t`, `_store_block_4t`) and, for the leader, the
        scale byte (`_st_scale_4t`). The four threads exchange registers only (shuffles)."""
        base = txl.cast(row, "int64") * k + col * MXFP4_SF_VEC_SIZE + thread_in_sf * 8
        out = txl.cast(row, "int64") * (k // 2) + col * 16 + thread_in_sf * 4
        lead = thread_in_sf == 0 if present is None else txl.And(present, thread_in_sf == 0)
        lo, hi = span(base, 8, present)
        olo, ohi = span(out, 4, present)
        slo, shi = span(sf_index, 1, lead)
        return (R(in_global[lo:hi]), W(out_global[olo:ohi]), W(sf_out[slo:shi]))

    def owns_block(in_global, out_global, sf_out, row, col, thread_in_sf, present=None):
        """A swizzled-layout block: the thread's fourth (4T) or the whole block (1T), with its scale byte."""
        if threads_per_sf == _4T_THREADS_PER_SF:
            return owns_4t(in_global, out_global, sf_out, row, col, thread_in_sf, sf_offset(row, col), present)
        return owns_1t(in_global, out_global, sf_out, row, col, sf_offset(row, col))

    def block_item(row, col, thread_in_sf):
        return (txl.cast(row, "int64") * nsb + col) * threads_per_sf + thread_in_sf

    if sf_layout == "linear":
        grid_x, block_x, total_sf_blocks = _linear_launch(
            m, k, threads_per_sf, max_threads, grid_blocks_per_sm
        )
        sf_blocks_per_tb = block_x // threads_per_sf
        sf_stride = grid_x * sf_blocks_per_tb
        pipeline_two = (
            threads_per_sf == _4T_THREADS_PER_SF and m == 4096 and total_sf_blocks > sf_stride
        )
        direct_one_batch = (
            threads_per_sf == _4T_THREADS_PER_SF and total_sf_blocks == grid_x * sf_blocks_per_tb
        )
        unroll_all_batches = threads_per_sf == _4T_THREADS_PER_SF and m == 1024 and k == 2048

        @txl.kernel()
        def mxfp4_quantize_linear(
            in_global: txl.Tensor((txl.int64(),), dtype),
            out_global: txl.Tensor((txl.int64(),), "uint8"),
            sf_out: txl.Tensor((txl.int64(),), "uint8"),
        ):
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(grid=grid_x, block=(block_x + 31) // 32 * 32),
                kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=min_blocks_per_sm),
                backend_config=resolve_backend_config(backend_config),
            )
            launcher = mk.link()

            bx = txl.cta_id()
            tx = txl.thread_id()

            if enable_pdl:
                txl.ptx.griddepcontrol.wait()

            if threads_per_sf > 1:
                warp_idx = txl.truncdiv(tx, txl.int32(WARP_SIZE))
                lane_idx = txl.truncmod(tx, txl.int32(WARP_SIZE))
                sf_per_warp = WARP_SIZE // threads_per_sf
                sf_idx_in_warp = txl.truncdiv(lane_idx, txl.int32(threads_per_sf))
                thread_in_sf = txl.truncmod(lane_idx, txl.int32(threads_per_sf))
                sf_in_block = warp_idx * sf_per_warp + sf_idx_in_warp
            else:
                thread_in_sf = txl.int32(0)
                sf_in_block = tx

            def process_one(sf_idx):
                if threads_per_sf == _4T_THREADS_PER_SF:
                    owns = owns_4t(in_global, out_global, sf_out, txl.int32(0), sf_idx, thread_in_sf, sf_idx)
                    if pipeline_two:
                        second = sf_idx + sf_stride
                        owns += owns_4t(
                            in_global, out_global, sf_out, txl.int32(0), second, thread_in_sf, second,
                            present=second < total_sf_blocks,
                        )
                    item = txl.cast(sf_idx, "int64") * _4T_THREADS_PER_SF + thread_in_sf
                    with mk.task("quantize", item):
                        mk.take(launcher, item, owns=owns)
                        if pipeline_two:
                            # Load two independent grid-stride iterations before
                            # consuming either, increasing the cold-cache miss window
                            # on low-SM devices without changing the one-iteration case.
                            words0 = txl.alloc_local((4,), "uint32")
                            words1 = txl.alloc_local((4,), "uint32")
                            _load_block_4t(words0, in_global, txl.int32(0), sf_idx, thread_in_sf, k=k)
                            sf_idx1 = txl.local_scalar("int32", init=sf_idx + sf_stride)
                            with txl.if_(sf_idx1 < total_sf_blocks), txl.then_():
                                _load_block_4t(
                                    words1, in_global, txl.int32(0), sf_idx1, thread_in_sf, k=k
                                )
                            scale_ue8m0_u32 = _finish_block_4t(
                                words0,
                                out_global,
                                txl.int32(0),
                                sf_idx,
                                thread_in_sf,
                                dtype=dtype,
                                k=k,
                                fp16_mode=fp16_mode,
                            )
                        else:
                            scale_ue8m0_u32 = _process_block_4t(
                                in_global,
                                out_global,
                                txl.int32(0),
                                sf_idx,
                                thread_in_sf,
                                dtype=dtype,
                                k=k,
                                fp16_mode=fp16_mode,
                            )
                        _st_scale_4t(txl.address_of(sf_out[sf_idx]), scale_ue8m0_u32, thread_in_sf)
                        if pipeline_two:
                            with txl.if_(sf_idx1 < total_sf_blocks), txl.then_():
                                scale_ue8m0_u32_1 = _finish_block_4t(
                                    words1,
                                    out_global,
                                    txl.int32(0),
                                    sf_idx1,
                                    thread_in_sf,
                                    dtype=dtype,
                                    k=k,
                                    fp16_mode=fp16_mode,
                                )
                                _st_scale_4t(
                                    txl.address_of(sf_out[sf_idx1]), scale_ue8m0_u32_1, thread_in_sf
                                )
                        mk.give(launcher, item, owns=owns)
                else:
                    row_idx = txl.truncdiv(sf_idx, txl.int32(nsb))
                    col_idx = txl.truncmod(sf_idx, txl.int32(nsb))
                    owns = owns_1t(in_global, out_global, sf_out, row_idx, col_idx, sf_idx)
                    with mk.task("quantize", sf_idx):
                        mk.take(launcher, sf_idx, owns=owns)
                        scale_ue8m0_u32, packed64_0, packed64_1 = _process_block(
                            in_global, row_idx, col_idx, dtype=dtype, k=k
                        )
                        st_global_u8(txl.address_of(sf_out[sf_idx]), txl.cast(scale_ue8m0_u32, "uint8"))
                        out_off = txl.cast(row_idx, "int64") * (k // 2) + col_idx * 16
                        st_global_u64(txl.address_of(out_global[out_off]), packed64_0)
                        st_global_u64(txl.address_of(out_global[out_off + 8]), packed64_1)
                        mk.give(launcher, sf_idx, owns=owns)

            if unroll_all_batches:
                sf_base = bx * sf_blocks_per_tb + sf_in_block
                for batch in range(total_sf_blocks // sf_stride):
                    process_one(sf_base + batch * sf_stride)
                tail_idx = sf_base + (total_sf_blocks // sf_stride) * sf_stride
                if total_sf_blocks % sf_stride:
                    with txl.if_(tail_idx < total_sf_blocks), txl.then_():
                        process_one(tail_idx)
            elif direct_one_batch:
                process_one(bx * sf_blocks_per_tb + sf_in_block)
            else:
                sf_idx = txl.local_scalar("int32", init=bx * sf_blocks_per_tb + sf_in_block)
                with txl.while_(sf_idx < total_sf_blocks):
                    process_one(sf_idx)
                    txl.assign(sf_idx, sf_idx + sf_stride * (2 if pipeline_two else 1))
            if enable_pdl:
                txl.ptx.griddepcontrol.launch_dependents()

        return mxfp4_quantize_linear.func

    grid_x, block_x, padded_m = _swizzled_launch(
        m, k, sf_layout, threads_per_sf, max_threads, grid_blocks_per_sm
    )
    threads_per_row = nsb * threads_per_sf
    col_units_per_block = block_x // threads_per_sf
    needs_col_loop = nsb > col_units_per_block
    rows_per_block = 1 if needs_col_loop else col_units_per_block // nsb
    pipeline_two_rows = (
        threads_per_sf == _4T_THREADS_PER_SF
        and not needs_col_loop
        and m >= 4096
        and m == padded_m
        and nsb == pad_cols
    )
    direct_one_batch = (
        threads_per_sf == _4T_THREADS_PER_SF
        and not needs_col_loop
        and m == padded_m
        and nsb == pad_cols
        and m == grid_x * rows_per_block
    )
    unroll_all_batches = False
    static_rows = (
        threads_per_sf == _4T_THREADS_PER_SF
        and not needs_col_loop
        and m >= 4096
        and m == padded_m
        and nsb == pad_cols
    )

    @txl.kernel()
    def mxfp4_quantize_swizzled(
        in_global: txl.Tensor((txl.int64(),), dtype),
        out_global: txl.Tensor((txl.int64(),), "uint8"),
        sf_out: txl.Tensor((txl.int64(),), "uint8"),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=grid_x, block=(block_x + 31) // 32 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=min_blocks_per_sm),
            backend_config=resolve_backend_config(backend_config),
        )
        launcher = mk.link()

        bx = txl.cta_id()
        tx = txl.thread_id()

        if enable_pdl:
            txl.ptx.griddepcontrol.wait()

        def body():
            col_unit_idx = _materialize(txl.truncdiv(tx, txl.int32(threads_per_sf)))
            thread_in_sf = _materialize(txl.truncmod(tx, txl.int32(threads_per_sf)))
            row_idx = txl.local_scalar("int32", init=bx)
            with txl.while_(row_idx < padded_m):
                with txl.if_(row_idx >= m):
                    with txl.then_():
                        sc_pad = txl.local_scalar("int32", init=col_unit_idx)
                        with txl.while_(sc_pad < pad_cols):
                            with txl.if_(thread_in_sf == 0), txl.then_():
                                pad_index = sf_offset(row_idx, sc_pad)
                                pad_item = txl.cast(row_idx, "int64") * pad_cols + sc_pad
                                with mk.task("pad_scale", pad_item):
                                    mk.take(launcher, pad_item, owns=W(sf_out[pad_index : pad_index + 1]))
                                    st_global_u8(
                                        txl.address_of(sf_out[sf_offset(row_idx, sc_pad)]), txl.uint8(0)
                                    )
                                    mk.give(launcher, pad_item, owns=W(sf_out[pad_index : pad_index + 1]))
                            txl.assign(sc_pad, sc_pad + col_units_per_block)
                    with txl.else_():
                        sc = txl.local_scalar("int32", init=col_unit_idx)
                        with txl.while_(sc < nsb):
                            owns = owns_block(in_global, out_global, sf_out, row_idx, sc, thread_in_sf)
                            if threads_per_sf == _4T_THREADS_PER_SF and needs_col_loop:
                                owns += owns_block(
                                    in_global, out_global, sf_out, row_idx, sc + col_units_per_block, thread_in_sf,
                                    present=sc + col_units_per_block < nsb,
                                )
                            item = block_item(row_idx, sc, thread_in_sf)
                            with mk.task("quantize", item):
                                mk.take(launcher, item, owns=owns)
                                if threads_per_sf == _4T_THREADS_PER_SF and needs_col_loop:
                                    words0 = txl.alloc_local((4,), "uint32")
                                    words1 = txl.alloc_local((4,), "uint32")
                                    _load_block_4t(words0, in_global, row_idx, sc, thread_in_sf, k=k)
                                    sc1 = txl.local_scalar("int32", init=sc + col_units_per_block)
                                    with txl.if_(sc1 < nsb), txl.then_():
                                        _load_block_4t(
                                            words1, in_global, row_idx, sc1, thread_in_sf, k=k
                                        )
                                    scale_ue8m0_u32 = _finish_block_4t(
                                        words0,
                                        out_global,
                                        row_idx,
                                        sc,
                                        thread_in_sf,
                                        dtype=dtype,
                                        k=k,
                                        fp16_mode=fp16_mode,
                                    )
                                elif threads_per_sf == _4T_THREADS_PER_SF:
                                    scale_ue8m0_u32 = _process_block_4t(
                                        in_global,
                                        out_global,
                                        row_idx,
                                        sc,
                                        thread_in_sf,
                                        dtype=dtype,
                                        k=k,
                                        fp16_mode=fp16_mode,
                                    )
                                else:
                                    scale_ue8m0_u32, packed64_0, packed64_1 = _process_block(
                                        in_global, row_idx, sc, dtype=dtype, k=k
                                    )
                                    out_off = txl.cast(row_idx, "int64") * (k // 2) + sc * 16
                                    st_global_u64(txl.address_of(out_global[out_off]), packed64_0)
                                    st_global_u64(txl.address_of(out_global[out_off + 8]), packed64_1)
                                _st_scale_4t(
                                    txl.address_of(sf_out[sf_offset(row_idx, sc)]),
                                    scale_ue8m0_u32,
                                    thread_in_sf,
                                )
                                if threads_per_sf == _4T_THREADS_PER_SF and needs_col_loop:
                                    with txl.if_(sc1 < nsb), txl.then_():
                                        scale_ue8m0_u32_1 = _finish_block_4t(
                                            words1,
                                            out_global,
                                            row_idx,
                                            sc1,
                                            thread_in_sf,
                                            dtype=dtype,
                                            k=k,
                                            fp16_mode=fp16_mode,
                                        )
                                        _st_scale_4t(
                                            txl.address_of(sf_out[sf_offset(row_idx, sc1)]),
                                            scale_ue8m0_u32_1,
                                            thread_in_sf,
                                        )
                                mk.give(launcher, item, owns=owns)
                            if threads_per_sf == _4T_THREADS_PER_SF and needs_col_loop:
                                txl.assign(sc, sc + 2 * col_units_per_block)
                            else:
                                txl.assign(sc, sc + col_units_per_block)
                        sc_tail = txl.local_scalar("int32", init=nsb + col_unit_idx)
                        with txl.while_(sc_tail < pad_cols):
                            with txl.if_(thread_in_sf == 0), txl.then_():
                                pad_index = sf_offset(row_idx, sc_tail)
                                pad_item = txl.cast(row_idx, "int64") * pad_cols + sc_tail
                                with mk.task("pad_scale", pad_item):
                                    mk.take(launcher, pad_item, owns=W(sf_out[pad_index : pad_index + 1]))
                                    st_global_u8(
                                        txl.address_of(sf_out[sf_offset(row_idx, sc_tail)]),
                                        txl.uint8(0),
                                    )
                                    mk.give(launcher, pad_item, owns=W(sf_out[pad_index : pad_index + 1]))
                            txl.assign(sc_tail, sc_tail + col_units_per_block)
                txl.assign(row_idx, row_idx + grid_x)

        def small_body():
            row_in_block = _materialize(txl.truncdiv(tx, txl.int32(threads_per_row)))
            local_tidx = _materialize(txl.truncmod(tx, txl.int32(threads_per_row)))
            sf_idx_in_row = _materialize(txl.truncdiv(local_tidx, txl.int32(threads_per_sf)))
            thread_in_sf = _materialize(txl.truncmod(local_tidx, txl.int32(threads_per_sf)))

            row_batch_idx = txl.local_scalar("int32")
            row_idx2 = txl.local_scalar("int32")
            txl.assign(row_batch_idx, bx)
            txl.assign(row_idx2, row_batch_idx * rows_per_block + row_in_block)
            with txl.while_(row_batch_idx * rows_per_block < padded_m):
                with txl.if_(row_idx2 < padded_m), txl.then_():
                    with txl.if_(row_idx2 >= m):
                        with txl.then_():
                            with txl.if_(thread_in_sf == 0), txl.then_():
                                local_sf = txl.local_scalar("int32", init=sf_idx_in_row)
                                with txl.while_(local_sf < pad_cols):
                                    pad_index = sf_offset(row_idx2, local_sf)
                                    pad_item = txl.cast(row_idx2, "int64") * pad_cols + local_sf
                                    with mk.task("pad_scale", pad_item):
                                        mk.take(launcher, pad_item, owns=W(sf_out[pad_index : pad_index + 1]))
                                        st_global_u8(
                                            txl.address_of(sf_out[sf_offset(row_idx2, local_sf)]),
                                            txl.uint8(0),
                                        )
                                        mk.give(launcher, pad_item, owns=W(sf_out[pad_index : pad_index + 1]))
                                    txl.assign(local_sf, local_sf + nsb)
                        with txl.else_():
                            with txl.if_(sf_idx_in_row < nsb), txl.then_():
                                owns = owns_block(in_global, out_global, sf_out, row_idx2, sf_idx_in_row, thread_in_sf)
                                item = block_item(row_idx2, sf_idx_in_row, thread_in_sf)
                                with mk.task("quantize", item):
                                    mk.take(launcher, item, owns=owns)
                                    if threads_per_sf == _4T_THREADS_PER_SF:
                                        scale_ue8m0_u32 = _process_block_4t(
                                            in_global,
                                            out_global,
                                            row_idx2,
                                            sf_idx_in_row,
                                            thread_in_sf,
                                            dtype=dtype,
                                            k=k,
                                            fp16_mode=fp16_mode,
                                        )
                                    else:
                                        scale_ue8m0_u32, packed64_0, packed64_1 = _process_block(
                                            in_global, row_idx2, sf_idx_in_row, dtype=dtype, k=k
                                        )
                                        out_off = txl.cast(row_idx2, "int64") * (k // 2) + (
                                            sf_idx_in_row * 16
                                        )
                                        st_global_u64(txl.address_of(out_global[out_off]), packed64_0)
                                        st_global_u64(
                                            txl.address_of(out_global[out_off + 8]), packed64_1
                                        )
                                    _st_scale_4t(
                                        txl.address_of(sf_out[sf_offset(row_idx2, sf_idx_in_row)]),
                                        scale_ue8m0_u32,
                                        thread_in_sf,
                                    )
                                    mk.give(launcher, item, owns=owns)
                            if pad_cols != nsb:
                                with txl.if_(thread_in_sf == 0), txl.then_():
                                    pad_col = txl.local_scalar("int32", init=nsb + sf_idx_in_row)
                                    with txl.while_(pad_col < pad_cols):
                                        pad_index = sf_offset(row_idx2, pad_col)
                                        pad_item = txl.cast(row_idx2, "int64") * pad_cols + pad_col
                                        with mk.task("pad_scale", pad_item):
                                            mk.take(launcher, pad_item, owns=W(sf_out[pad_index : pad_index + 1]))
                                            st_global_u8(
                                                txl.address_of(sf_out[sf_offset(row_idx2, pad_col)]),
                                                txl.uint8(0),
                                            )
                                            mk.give(launcher, pad_item, owns=W(sf_out[pad_index : pad_index + 1]))
                                        txl.assign(pad_col, pad_col + nsb)
                txl.assign(row_batch_idx, row_batch_idx + grid_x)
                txl.assign(row_idx2, row_batch_idx * rows_per_block + row_in_block)

        def small_body_direct():
            row_in_block = _materialize(txl.truncdiv(tx, txl.int32(threads_per_row)))
            local_tidx = _materialize(txl.truncmod(tx, txl.int32(threads_per_row)))
            sf_idx_in_row = _materialize(txl.truncdiv(local_tidx, txl.int32(threads_per_sf)))
            thread_in_sf = _materialize(txl.truncmod(local_tidx, txl.int32(threads_per_sf)))
            row_idx = bx * rows_per_block + row_in_block
            owns = owns_block(in_global, out_global, sf_out, row_idx, sf_idx_in_row, thread_in_sf)
            item = block_item(row_idx, sf_idx_in_row, thread_in_sf)
            with mk.task("quantize", item):
                mk.take(launcher, item, owns=owns)
                _process_block_4t_scale_first(
                    in_global,
                    out_global,
                    txl.address_of(sf_out[sf_offset(row_idx, sf_idx_in_row)]),
                    row_idx,
                    sf_idx_in_row,
                    thread_in_sf,
                    dtype=dtype,
                    k=k,
                    fp16_mode=fp16_mode,
                )
                mk.give(launcher, item, owns=owns)

        def small_body_unrolled():
            row_in_block = _materialize(txl.truncdiv(tx, txl.int32(threads_per_row)))
            local_tidx = _materialize(txl.truncmod(tx, txl.int32(threads_per_row)))
            sf_idx_in_row = _materialize(txl.truncdiv(local_tidx, txl.int32(threads_per_sf)))
            thread_in_sf = _materialize(txl.truncmod(local_tidx, txl.int32(threads_per_sf)))
            row_stride = grid_x * rows_per_block
            row_base = bx * rows_per_block + row_in_block

            def process_row(row_idx):
                owns = owns_block(in_global, out_global, sf_out, row_idx, sf_idx_in_row, thread_in_sf)
                item = block_item(row_idx, sf_idx_in_row, thread_in_sf)
                with mk.task("quantize", item):
                    mk.take(launcher, item, owns=owns)
                    scale = _process_block_4t(
                        in_global,
                        out_global,
                        row_idx,
                        sf_idx_in_row,
                        thread_in_sf,
                        dtype=dtype,
                        k=k,
                        fp16_mode=fp16_mode,
                    )
                    _st_scale_4t(
                        txl.address_of(sf_out[sf_offset(row_idx, sf_idx_in_row)]), scale, thread_in_sf
                    )
                    mk.give(launcher, item, owns=owns)

            for batch in range(m // row_stride):
                process_row(row_base + batch * row_stride)
            tail_row = row_base + (m // row_stride) * row_stride
            if m % row_stride:
                with txl.if_(tail_row < m), txl.then_():
                    process_row(tail_row)

        def small_body_static():
            row_in_block = _materialize(txl.truncdiv(tx, txl.int32(threads_per_row)))
            local_tidx = _materialize(txl.truncmod(tx, txl.int32(threads_per_row)))
            sf_idx_in_row = _materialize(txl.truncdiv(local_tidx, txl.int32(threads_per_sf)))
            thread_in_sf = _materialize(txl.truncmod(local_tidx, txl.int32(threads_per_sf)))
            row_idx = txl.local_scalar("int32", init=bx * rows_per_block + row_in_block)
            with txl.while_(row_idx < m):
                owns = owns_block(in_global, out_global, sf_out, row_idx, sf_idx_in_row, thread_in_sf)
                item = block_item(row_idx, sf_idx_in_row, thread_in_sf)
                with mk.task("quantize", item):
                    mk.take(launcher, item, owns=owns)
                    scale = _process_block_4t(
                        in_global,
                        out_global,
                        row_idx,
                        sf_idx_in_row,
                        thread_in_sf,
                        dtype=dtype,
                        k=k,
                        fp16_mode=fp16_mode,
                    )
                    _st_scale_4t(
                        txl.address_of(sf_out[sf_offset(row_idx, sf_idx_in_row)]), scale, thread_in_sf
                    )
                    mk.give(launcher, item, owns=owns)
                txl.assign(row_idx, row_idx + grid_x * rows_per_block)

        def small_body_pipelined():
            row_in_block = _materialize(txl.truncdiv(tx, txl.int32(threads_per_row)))
            local_tidx = _materialize(txl.truncmod(tx, txl.int32(threads_per_row)))
            sf_idx_in_row = _materialize(txl.truncdiv(local_tidx, txl.int32(threads_per_sf)))
            thread_in_sf = _materialize(txl.truncmod(local_tidx, txl.int32(threads_per_sf)))
            row_stride = grid_x * rows_per_block
            row_idx = txl.local_scalar("int32", init=bx * rows_per_block + row_in_block)
            with txl.while_(row_idx < m):
                owns = owns_block(in_global, out_global, sf_out, row_idx, sf_idx_in_row, thread_in_sf)
                owns += owns_block(
                    in_global, out_global, sf_out, row_idx + row_stride, sf_idx_in_row, thread_in_sf,
                    present=row_idx + row_stride < m,
                )
                item = block_item(row_idx, sf_idx_in_row, thread_in_sf)
                with mk.task("quantize", item):
                    mk.take(launcher, item, owns=owns)
                    words0 = txl.alloc_local((4,), "uint32")
                    words1 = txl.alloc_local((4,), "uint32")
                    _load_block_4t(words0, in_global, row_idx, sf_idx_in_row, thread_in_sf, k=k)
                    row_idx1 = txl.local_scalar("int32", init=row_idx + row_stride)
                    with txl.if_(row_idx1 < m), txl.then_():
                        _load_block_4t(words1, in_global, row_idx1, sf_idx_in_row, thread_in_sf, k=k)
                    scale0 = _finish_block_4t(
                        words0,
                        out_global,
                        row_idx,
                        sf_idx_in_row,
                        thread_in_sf,
                        dtype=dtype,
                        k=k,
                        fp16_mode=fp16_mode,
                    )
                    _st_scale_4t(
                        txl.address_of(sf_out[sf_offset(row_idx, sf_idx_in_row)]), scale0, thread_in_sf
                    )
                    with txl.if_(row_idx1 < m), txl.then_():
                        scale1 = _finish_block_4t(
                            words1,
                            out_global,
                            row_idx1,
                            sf_idx_in_row,
                            thread_in_sf,
                            dtype=dtype,
                            k=k,
                            fp16_mode=fp16_mode,
                        )
                        _st_scale_4t(
                            txl.address_of(sf_out[sf_offset(row_idx1, sf_idx_in_row)]),
                            scale1,
                            thread_in_sf,
                        )
                    mk.give(launcher, item, owns=owns)
                txl.assign(row_idx, row_idx + 2 * row_stride)

        if block_x % 32:
            with txl.if_(tx < block_x), txl.then_():
                body() if needs_col_loop else (
                    small_body_direct()
                    if direct_one_batch
                    else (
                        small_body_pipelined()
                        if pipeline_two_rows
                        else (
                            small_body_unrolled()
                            if unroll_all_batches
                            else (small_body_static() if static_rows else small_body())
                        )
                    )
                )
        elif needs_col_loop:
            body()
        elif direct_one_batch:
            small_body_direct()
        elif pipeline_two_rows:
            small_body_pipelined()
        elif unroll_all_batches:
            small_body_unrolled()
        elif static_rows:
            small_body_static()
        else:
            small_body()

        if enable_pdl:
            txl.ptx.griddepcontrol.launch_dependents()

    return mxfp4_quantize_swizzled.func
