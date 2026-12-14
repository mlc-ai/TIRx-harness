# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer NVFP4 quantization decomposed into Tasks; see records/flashinfer_nvfp4_quantize/plan.md."""

import tirx_kernels.tirx_lite as txl
from tirx_kernels.ported.flashinfer.utils.fp_quant_tirx_lite import (
    ld_global_f32,
    opaque_i32,
    sf_offset_8x4,
    sf_offset_128x4,
    st_global_u8,
    st_global_u64,
)

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.quantization.nvfp4_quantize import (
    _LINEAR_SF_BLOCKS_PER_TB,
    NVFP4_SF_VEC_SIZE,
    _linear_launch,
    _materialize,
    _padded_sf_cols,
    _process_block,
    _swizzled_launch,
    _validate,
)

R, W = mk.permission.R, mk.permission.W


def get_kernel(
    dtype: str,
    m: int,
    k: int,
    sf_layout: str = "128x4",
    fuse_silu: bool = False,
    enable_pdl: bool = False,
    *,
    backend_config=None,
    **kwargs,
):
    """Return the TIRx specialization for one (dtype, m, k, sf_layout, fuse_silu)."""
    _validate(dtype, m, k, sf_layout, fuse_silu)
    nsb = k // NVFP4_SF_VEC_SIZE
    pad_cols = _padded_sf_cols(k)
    in_cols = 2 * k if fuse_silu else k

    def sf_offset(row, col):
        if sf_layout == "8x4":
            return sf_offset_8x4(row, col, pad_cols)
        return sf_offset_128x4(row, col, pad_cols)

    def block_owns(in_global, out_global, sf_out, row, col, sf_index):
        """The bytes one SF block reads and writes (`_process_block` and its two stores)."""
        base = row * in_cols + col * NVFP4_SF_VEC_SIZE
        inputs = (R(in_global[base : base + NVFP4_SF_VEC_SIZE]),)
        if fuse_silu:
            inputs += (R(in_global[base + k : base + k + NVFP4_SF_VEC_SIZE]),)
        out_off = row * (k // 2) + col * 8
        return inputs + (W(out_global[out_off : out_off + 8]), W(sf_out[sf_index : sf_index + 1]))

    if sf_layout == "linear":
        grid_x, block_x, total_sf_blocks = _linear_launch(m, k)

        @txl.kernel()
        def nvfp4_quantize_linear(
            in_global: txl.Tensor((txl.int64(),), dtype),
            out_global: txl.Tensor((txl.int64(),), "uint8"),
            sf_out: txl.Tensor((txl.int64(),), "uint8"),
            m_rows: "int32",
            total_sf: "int32",
            gs: txl.Tensor((txl.int64(),), "float32"),
        ):
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(grid=grid_x, block=block_x // 32 * 32),
                kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=2),
                backend_config=backend_config,
            )
            launcher = mk.link()

            bx = txl.cta_id()
            tx = txl.thread_id()

            if enable_pdl:
                txl.ptx.griddepcontrol.wait()

            # Device global scale: one broadcast load per thread (:322-325).
            gs_val = ld_global_f32(gs, 0)

            # Flat SF-block grid-stride loop (nvfp4_quantize.py:330-359).
            # The opaque stride keeps nvcc from strength-reducing the loop
            # into up-front pointer-induction chains; the source binary
            # recomputes addresses per iteration.
            stride = opaque_i32(grid_x * _LINEAR_SF_BLOCKS_PER_TB)
            sf_idx = txl.local_scalar("int32", init=bx * _LINEAR_SF_BLOCKS_PER_TB + tx)
            with txl.while_(sf_idx < total_sf):
                row_idx = txl.truncdiv(sf_idx, txl.int32(nsb))
                col_idx = txl.truncmod(sf_idx, txl.int32(nsb))
                owns = block_owns(in_global, out_global, sf_out, row_idx, col_idx, sf_idx)
                with mk.task("quantize", sf_idx):
                    mk.take(launcher, sf_idx, owns=owns)
                    scale_fp8, packed64 = _process_block(
                        in_global, row_idx, col_idx, gs_val, dtype=dtype, k=k, fuse_silu=fuse_silu
                    )
                    # Source order: SF byte store, then the output store (:351/:357).
                    st_global_u8(txl.address_of(sf_out[sf_idx]), scale_fp8)
                    out_off = row_idx * (k // 2) + col_idx * 8
                    st_global_u64(txl.address_of(out_global[out_off]), packed64)
                    mk.give(launcher, sf_idx, owns=owns)
                txl.assign(sf_idx, sf_idx + stride)

            if enable_pdl:
                txl.ptx.griddepcontrol.launch_dependents()

        return nvfp4_quantize_linear.func

    grid_x, block_x, padded_m = _swizzled_launch(m, k, sf_layout)
    needs_col_loop = nsb > block_x
    rows_per_block = 1 if needs_col_loop else block_x // nsb

    @txl.kernel()
    def nvfp4_quantize_swizzled(
        in_global: txl.Tensor((txl.int64(),), dtype),
        out_global: txl.Tensor((txl.int64(),), "uint8"),
        sf_out: txl.Tensor((txl.int64(),), "uint8"),
        m_rows: "int32",
        padded_rows: "int32",
        gs: txl.Tensor((txl.int64(),), "float32"),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=grid_x, block=(block_x + 31) // 32 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=2),
            backend_config=backend_config,
        )
        launcher = mk.link()

        bx = txl.cta_id()
        tx = txl.thread_id()

        if enable_pdl:
            txl.ptx.griddepcontrol.wait()

        gs_val = ld_global_f32(gs, 0)

        def zero_scale(row, col):
            """One padding SF byte: its own Task."""
            index = sf_offset(row, col)
            item = row * pad_cols + col
            with mk.task("pad_scale", item):
                mk.take(launcher, item, owns=W(sf_out[index : index + 1]))
                st_global_u8(txl.address_of(sf_out[sf_offset(row, col)]), txl.uint8(0))
                mk.give(launcher, item, owns=W(sf_out[index : index + 1]))

        def col_body():
            # Large K (K/16 > 512): one row per block iteration with a column
            # loop (nvfp4_quantize.py:523-576).
            row_idx = txl.local_scalar("int32", init=bx)
            with txl.while_(row_idx < padded_rows):
                with txl.if_(row_idx >= m_rows):
                    with txl.then_():
                        # Padding row: zero-fill by ALL threads, stride block_x.
                        sc_pad = txl.local_scalar("int32", init=tx)
                        with txl.while_(sc_pad < pad_cols):
                            zero_scale(row_idx, sc_pad)
                            txl.assign(sc_pad, sc_pad + block_x)
                    with txl.else_():
                        sc = txl.local_scalar("int32", init=tx)
                        with txl.while_(sc < nsb):
                            index = sf_offset(row_idx, sc)
                            owns = block_owns(in_global, out_global, sf_out, row_idx, sc, index)
                            item = row_idx * nsb + sc
                            with mk.task("quantize", item):
                                mk.take(launcher, item, owns=owns)
                                scale_fp8, packed64 = _process_block(
                                    in_global,
                                    row_idx,
                                    sc,
                                    gs_val,
                                    dtype=dtype,
                                    k=k,
                                    fuse_silu=fuse_silu,
                                )
                                # Source order: SF byte store, then output (:557/:563).
                                st_global_u8(txl.address_of(sf_out[sf_offset(row_idx, sc)]), scale_fp8)
                                out_off = row_idx * (k // 2) + sc * 8
                                st_global_u64(txl.address_of(out_global[out_off]), packed64)
                                mk.give(launcher, item, owns=owns)
                            txl.assign(sc, sc + block_x)
                        # Padding SF columns of a data row (:568-574).
                        sc_tail = txl.local_scalar("int32", init=nsb + tx)
                        with txl.while_(sc_tail < pad_cols):
                            zero_scale(row_idx, sc_tail)
                            txl.assign(sc_tail, sc_tail + block_x)
                txl.assign(row_idx, row_idx + grid_x)

        def small_body():
            # Small K: multi-row processing (nvfp4_quantize.py:577-642).
            row_in_block = _materialize(txl.truncdiv(tx, txl.int32(nsb)))
            sf_idx_in_row = _materialize(txl.truncmod(tx, txl.int32(nsb)))

            row_batch_idx = txl.local_scalar("int32")
            row_idx2 = txl.local_scalar("int32")
            txl.assign(row_batch_idx, bx)
            txl.assign(row_idx2, row_batch_idx * rows_per_block + row_in_block)
            with txl.while_(row_batch_idx * rows_per_block < padded_rows):
                with txl.if_(row_idx2 < padded_rows), txl.then_():
                    with txl.if_(row_idx2 >= m_rows):
                        with txl.then_():
                            # Padding row: zero ALL padded SF columns; stride is
                            # threads_per_row == nsb (:597-603).
                            local_sf = txl.local_scalar("int32", init=sf_idx_in_row)
                            with txl.while_(local_sf < pad_cols):
                                zero_scale(row_idx2, local_sf)
                                txl.assign(local_sf, local_sf + nsb)
                        with txl.else_():
                            with txl.if_(sf_idx_in_row < nsb), txl.then_():
                                index = sf_offset(row_idx2, sf_idx_in_row)
                                owns = block_owns(in_global, out_global, sf_out, row_idx2, sf_idx_in_row, index)
                                item = row_idx2 * nsb + sf_idx_in_row
                                with mk.task("quantize", item):
                                    mk.take(launcher, item, owns=owns)
                                    scale_fp8, packed64 = _process_block(
                                        in_global,
                                        row_idx2,
                                        sf_idx_in_row,
                                        gs_val,
                                        dtype=dtype,
                                        k=k,
                                        fuse_silu=fuse_silu,
                                    )
                                    # Source order: SF byte store, then output (:619/:625).
                                    st_global_u8(
                                        txl.address_of(sf_out[sf_offset(row_idx2, sf_idx_in_row)]),
                                        scale_fp8,
                                    )
                                    out_off = row_idx2 * (k // 2) + sf_idx_in_row * 8
                                    st_global_u64(txl.address_of(out_global[out_off]), packed64)
                                    mk.give(launcher, item, owns=owns)
                            # Padding SF columns of a data row (:627-638).
                            if pad_cols != nsb:
                                pad_col = txl.local_scalar("int32", init=nsb + sf_idx_in_row)
                                with txl.while_(pad_col < pad_cols):
                                    zero_scale(row_idx2, pad_col)
                                    txl.assign(pad_col, pad_col + nsb)
                txl.assign(row_batch_idx, row_batch_idx + grid_x)
                txl.assign(row_idx2, row_batch_idx * rows_per_block + row_in_block)

        if block_x % 32:
            with txl.if_(tx < block_x), txl.then_():
                col_body() if needs_col_loop else small_body()
        elif needs_col_loop:
            col_body()
        else:
            small_body()

        if enable_pdl:
            txl.ptx.griddepcontrol.launch_dependents()

    return nvfp4_quantize_swizzled.func
