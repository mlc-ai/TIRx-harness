# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer MXFP8 quantization decomposed into Tasks; see records/flashinfer_mxfp8_quantize/plan.md."""

import tirx_kernels.tirx_lite as txl
from tirx_kernels.ported.flashinfer.utils.fp_quant_tirx_lite import (
    sf_offset_8x4,
    sf_offset_128x4,
    st_global_u8,
)

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.quantization.mxfp8_quantize import (
    _BLOCKS_PER_SM,
    _LINEAR_WARPS,
    SF_VEC_SIZE,
    WARP_SIZE,
    _linear_launch,
    _materialize,
    _padded_sf_cols,
    _quantize_block,
    _swizzled_launch,
    _thread_config,
    _use_2t,
    _validate,
)

R, W = mk.permission.R, mk.permission.W


def get_kernel(
    dtype: str,
    m: int,
    k: int,
    sf_layout: str = "linear",
    enable_pdl: bool = False,
    *,
    backend_config=None,
    **kwargs,
):
    """Return the TIRx specialization for one (dtype, m, k, sf_layout) config."""
    _validate(dtype, m, k, sf_layout)
    use_2t = _use_2t(m, k)
    elts, tps, sfbpw = _thread_config(use_2t)
    nsb = k // SF_VEC_SIZE
    pad_cols = _padded_sf_cols(k)

    def sf_offset(row, col):
        if sf_layout == "8x4":
            return sf_offset_8x4(row, col, pad_cols)
        return sf_offset_128x4(row, col, pad_cols)

    def thread_owns(in_global, out_global, sf_out, row, sf_col, thread_in_unit, sf_index):
        """One thread's part of an SF block (`_quantize_block`): its elements in and out, and the scale byte for
        the unit's first thread. The threads of a block exchange registers only (shuffles)."""
        offset = txl.cast(row, "int64") * k + sf_col * SF_VEC_SIZE + thread_in_unit * elts
        scale_end = txl.if_then_else(thread_in_unit == 0, sf_index + 1, sf_index)
        return (
            R(in_global[offset : offset + elts]),
            W(out_global[offset : offset + elts]),
            W(sf_out[sf_index:scale_end]),
        )

    if sf_layout == "linear":
        grid_x, block_x, _ = _linear_launch(m, k, use_2t)
        sfbpt = _LINEAR_WARPS * sfbpw

        @txl.kernel()
        def mxfp8_quantize_linear(
            in_global: txl.Tensor((txl.int64(),), dtype),
            out_global: txl.Tensor((txl.int64(),), "uint8"),
            sf_out: txl.Tensor((txl.int64(),), "uint8"),
            total_sf: "int32",
        ):
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(grid=grid_x, block=block_x // 32 * 32),
                kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=_BLOCKS_PER_SM),
                backend_config=backend_config,
            )
            launcher = mk.link()

            bx = txl.cta_id()
            tx = txl.thread_id()

            if enable_pdl:
                txl.ptx.griddepcontrol.wait()

            warp_idx = txl.truncdiv(tx, txl.int32(WARP_SIZE))
            lane_idx = txl.truncmod(tx, txl.int32(WARP_SIZE))
            sf_idx_in_warp = txl.truncdiv(lane_idx, txl.int32(tps))
            thread_in_sf = txl.truncmod(lane_idx, txl.int32(tps))

            # Grid-stride loop over flat SF blocks (mxfp8_quantize.py:248-326).
            sf_idx = txl.local_scalar("int32", init=bx * sfbpt + warp_idx * sfbpw + sf_idx_in_warp)
            with txl.while_(sf_idx < total_sf):
                row_idx = txl.truncdiv(sf_idx, txl.int32(nsb))
                col_idx = txl.truncmod(sf_idx, txl.int32(nsb))
                owns = thread_owns(in_global, out_global, sf_out, row_idx, col_idx, thread_in_sf, sf_idx)
                item = txl.cast(sf_idx, "int64") * tps + thread_in_sf
                with mk.task("quantize", item):
                    mk.take(launcher, item, owns=owns)
                    scale_ue8m0_u32 = _quantize_block(
                        in_global,
                        out_global,
                        row_idx,
                        col_idx,
                        thread_in_sf,
                        dtype=dtype,
                        use_2t=use_2t,
                        k=k,
                    )
                    with txl.if_(thread_in_sf == 0), txl.then_():
                        st_global_u8(txl.address_of(sf_out[sf_idx]), txl.cast(scale_ue8m0_u32, "uint8"))
                    mk.give(launcher, item, owns=owns)
                txl.assign(sf_idx, sf_idx + grid_x * sfbpt)

            if enable_pdl:
                txl.ptx.griddepcontrol.launch_dependents()

        return mxfp8_quantize_linear.func

    grid_x, block_x, padded_m = _swizzled_launch(m, k, sf_layout, use_2t)
    threads_per_row = nsb * tps
    col_units_per_block = block_x // tps
    needs_col_loop = nsb > col_units_per_block
    rows_per_block = 1 if needs_col_loop else col_units_per_block // nsb

    @txl.kernel()
    def mxfp8_quantize_swizzled(
        in_global: txl.Tensor((txl.int64(),), dtype),
        out_global: txl.Tensor((txl.int64(),), "uint8"),
        sf_out: txl.Tensor((txl.int64(),), "uint8"),
        m_rows: "int32",
        padded_rows: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=grid_x, block=block_x // 32 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=_BLOCKS_PER_SM),
            backend_config=backend_config,
        )
        launcher = mk.link()

        bx = txl.cta_id()
        tx = txl.thread_id()

        if enable_pdl:
            txl.ptx.griddepcontrol.wait()

        def zero_scale(row, col):
            """One padding SF byte: its own Task."""
            index = sf_offset(row, col)
            item = txl.cast(row, "int64") * pad_cols + col
            with mk.task("pad_scale", item):
                mk.take(launcher, item, owns=W(sf_out[index : index + 1]))
                st_global_u8(txl.address_of(sf_out[sf_offset(row, col)]), txl.uint8(0))
                mk.give(launcher, item, owns=W(sf_out[index : index + 1]))

        def quantize(row, sf_col, thread_in_unit):
            """One thread's part of an SF block and, for the unit's first thread, its scale byte."""
            index = sf_offset(row, sf_col)
            owns = thread_owns(in_global, out_global, sf_out, row, sf_col, thread_in_unit, index)
            item = (txl.cast(row, "int64") * nsb + sf_col) * tps + thread_in_unit
            with mk.task("quantize", item):
                mk.take(launcher, item, owns=owns)
                scale_ue8m0_u32 = _quantize_block(
                    in_global,
                    out_global,
                    row,
                    sf_col,
                    thread_in_unit,
                    dtype=dtype,
                    use_2t=use_2t,
                    k=k,
                )
                with txl.if_(thread_in_unit == 0), txl.then_():
                    st_global_u8(
                        txl.address_of(sf_out[sf_offset(row, sf_col)]),
                        txl.cast(scale_ue8m0_u32, "uint8"),
                    )
                mk.give(launcher, item, owns=owns)

        if needs_col_loop:
            # Large K: one row per block iteration with a column loop
            # (mxfp8_quantize.py:469-589).
            col_unit_idx = txl.truncdiv(tx, txl.int32(tps))
            thread_in_unit = txl.truncmod(tx, txl.int32(tps))

            row_idx = txl.local_scalar("int32", init=bx)
            with txl.while_(row_idx < padded_rows):
                with txl.if_(row_idx >= m_rows):
                    with txl.then_():
                        # Padding row: zero out scale factors only (:481-489).
                        sc_pad = txl.local_scalar("int32", init=col_unit_idx)
                        with txl.while_(sc_pad < pad_cols):
                            with txl.if_(thread_in_unit == 0), txl.then_():
                                zero_scale(row_idx, sc_pad)
                            txl.assign(sc_pad, sc_pad + col_units_per_block)
                    with txl.else_():
                        # Data row: quantize each SF block in the column loop.
                        sc = txl.local_scalar("int32", init=col_unit_idx)
                        with txl.while_(sc < nsb):
                            quantize(row_idx, sc, thread_in_unit)
                            txl.assign(sc, sc + col_units_per_block)
                        # Padding SF columns of a data row (:580-587).
                        sc_tail = txl.local_scalar("int32", init=nsb + col_unit_idx)
                        with txl.while_(sc_tail < pad_cols):
                            with txl.if_(thread_in_unit == 0), txl.then_():
                                zero_scale(row_idx, sc_tail)
                            txl.assign(sc_tail, sc_tail + col_units_per_block)
                txl.assign(row_idx, row_idx + grid_x)
        else:
            # Small K: multi-row processing (mxfp8_quantize.py:590-727).
            row_in_block = _materialize(txl.truncdiv(tx, txl.int32(threads_per_row)))
            local_tidx = _materialize(txl.truncmod(tx, txl.int32(threads_per_row)))
            sf_col_idx = _materialize(txl.truncdiv(local_tidx, txl.int32(tps)))
            thread_in_unit = _materialize(txl.truncmod(local_tidx, txl.int32(tps)))

            row_batch_idx = txl.local_scalar("int32")
            row_idx2 = txl.local_scalar("int32")
            txl.assign(row_batch_idx, bx)
            txl.assign(row_idx2, row_batch_idx * rows_per_block + row_in_block)
            # Repair: when the CTA has more threads than whole rows take, the extra threads (row_in_block ==
            # rows_per_block) would redo the next batch's first row, racing with its threads (write/write).
            row_valid = row_idx2 < padded_rows
            if rows_per_block * threads_per_row != block_x:
                row_valid = txl.And(row_in_block < rows_per_block, row_valid)
            with txl.while_(row_batch_idx * rows_per_block < padded_rows):
                with txl.if_(row_valid), txl.then_():
                    with txl.if_(row_idx2 >= m_rows):
                        with txl.then_():
                            # Padding row: zero ALL padded SF columns; the stride is
                            # num_sf_blocks_per_row (:609-620).
                            with txl.if_(thread_in_unit == 0), txl.then_():
                                pad_col = txl.local_scalar("int32", init=sf_col_idx)
                                with txl.while_(pad_col < pad_cols):
                                    zero_scale(row_idx2, pad_col)
                                    txl.assign(pad_col, pad_col + nsb)
                        with txl.else_():
                            with txl.if_(sf_col_idx < nsb), txl.then_():
                                quantize(row_idx2, sf_col_idx, thread_in_unit)
                            # Padding SF columns of a data row (:711-723).
                            if pad_cols != nsb:
                                with txl.if_(thread_in_unit == 0), txl.then_():
                                    pad_col2 = txl.local_scalar("int32", init=nsb + sf_col_idx)
                                    with txl.while_(pad_col2 < pad_cols):
                                        zero_scale(row_idx2, pad_col2)
                                        txl.assign(pad_col2, pad_col2 + nsb)
                txl.assign(row_batch_idx, row_batch_idx + grid_x)
                txl.assign(row_idx2, row_batch_idx * rows_per_block + row_in_block)

        if enable_pdl:
            txl.ptx.griddepcontrol.launch_dependents()

    return mxfp8_quantize_swizzled.func
