# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer NVFP4 per-token quantization decomposed into Tasks; see records/flashinfer_nvfp4_quantize_per_token/plan.md."""

import tirx_kernels.tirx_lite as txl
from tirx_kernels.ported.flashinfer.utils.fp_quant_tirx_lite import (
    absmax_8,
    fmax_f32,
    ld_global_f32,
    ld_global_v4_u32,
    mul_f32,
    pair_max_to_f32,
    rcp_approx_ftz,
    sf_offset_8x4,
    sf_offset_128x4,
    st_global_u8,
    st_global_u64,
    warp_reduce_max,
)

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.quantization.nvfp4_quantize_per_token import (
    _PER_TOKEN_THREADS,
    _PER_TOKEN_WARPS,
    FLOAT32_MAX,
    NVFP4_SF_VEC_SIZE,
    _padded_sf_cols,
    _process_block_pt,
    _validate,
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
    nsb = k // NVFP4_SF_VEC_SIZE
    pad_cols = _padded_sf_cols(k, sf_layout)

    def sf_offset(row, col):
        if sf_layout == "8x4":
            return sf_offset_8x4(row, col, pad_cols)
        if sf_layout == "linear":
            return row * pad_cols + col  # compute_sf_index_linear_gpu
        return sf_offset_128x4(row, col, pad_cols)

    @txl.kernel()
    def nvfp4_quantize_per_token(
        in_global: txl.Tensor((txl.int64(),), dtype),
        out_global: txl.Tensor((txl.int64(),), "uint8"),
        sf_out: txl.Tensor((txl.int64(),), "uint8"),
        pts_out: txl.Tensor((txl.int64(),), "float32"),
        m_rows: "int32",
        gsi: txl.Tensor((txl.int64(),), "float32"),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=m, block=_PER_TOKEN_WARPS * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=2),
            backend_config=backend_config,
        )
        launcher = mk.link()

        bx = txl.cta_id()
        tx = txl.thread_id()

        if enable_pdl:
            txl.ptx.griddepcontrol.wait()

        smem = txl.smem_pool()
        red_buf = smem.alloc([_PER_TOKEN_WARPS], "float32")

        # One CTA per row; 64-bit row bases (kernel:786-817).
        row_idx = bx
        in_row = txl.cast(row_idx, "int64") * k
        out_row = txl.cast(row_idx, "int64") * (k // 2)

        # The row's scale: every thread of the CTA, between the launch and the second CTA barrier.
        row_owns = (
            R(in_global[in_row : in_row + k]),
            W(red_buf[0:_PER_TOKEN_WARPS]),
            W(pts_out[row_idx : row_idx + 1]),
            R(gsi[0:1]),
        )
        with mk.task("row_scale", row_idx):
            mk.take(launcher, row_idx, owns=row_owns)
            # Pass 1: row amax (kernel:819-834).
            local_amax = txl.local_scalar("float32")
            sf_col = txl.local_scalar("int32")
            txl.assign(local_amax, txl.float32(0.0))
            txl.assign(sf_col, tx)
            with txl.while_(sf_col < nsb):
                elem_off = in_row + sf_col * NVFP4_SF_VEC_SIZE
                v0 = ld_global_v4_u32(txl.address_of(in_global[elem_off]))
                v1 = ld_global_v4_u32(txl.address_of(in_global[elem_off + 8]))
                words = [v0[i] for i in range(4)] + [v1[i] for i in range(4)]
                block_max = pair_max_to_f32(absmax_8(words, dtype), dtype)
                txl.assign(local_amax, fmax_f32(local_amax, block_max))
                txl.assign(sf_col, sf_col + _PER_TOKEN_THREADS)

            # Warp + block max reduction (kernel:836-837; fp4_common:1356-1391).
            warp_amax = warp_reduce_max(local_amax)
            lane = txl.truncmod(tx, txl.int32(32))
            warp = txl.truncdiv(tx, txl.int32(32))
            with txl.if_(lane == 0), txl.then_():
                txl.ptx.st.shared.f32(red_buf.ptr_to([warp]), warp_amax)
            txl.ptx.bar.sync(txl.uint32(0), txl.uint32(_PER_TOKEN_THREADS))
            block_val = txl.local_scalar("float32", init=txl.float32(0.0))
            with txl.if_(lane < _PER_TOKEN_WARPS), txl.then_():
                txl.ptx.ld.shared.f32(block_val, red_buf.ptr_to([lane]))
            row_amax = warp_reduce_max(block_val)

            gs_inv = ld_global_f32(gsi, 0)
            # _row_scales, fast-math path (kernel:729-738).
            encode_scale = txl.local_scalar("float32")
            token_scale = txl.local_scalar("float32")
            txl.assign(encode_scale, txl.float32(0.0))
            txl.assign(token_scale, txl.float32(0.0))
            with txl.if_(row_amax == txl.float32(0.0)):
                with txl.then_():
                    txl.assign(encode_scale, txl.float32(FLOAT32_MAX))
                    txl.assign(token_scale, txl.float32(0.0))
                with txl.else_():
                    txl.assign(token_scale, mul_f32(row_amax, gs_inv))
                    txl.assign(encode_scale, rcp_approx_ftz(token_scale))

            with txl.if_(tx == 0), txl.then_():
                txl.ptx.st.global_.f32(pts_out.ptr_to([row_idx]), token_scale)
            txl.ptx.bar.sync(txl.uint32(0), txl.uint32(_PER_TOKEN_THREADS))
            mk.give(launcher, row_idx, owns=row_owns)

        # Pass 2: quantize with the row encode scale (kernel:846-875).
        sf_col2 = txl.local_scalar("int32", init=tx)
        with txl.while_(sf_col2 < nsb):
            block_off = in_row + sf_col2 * NVFP4_SF_VEC_SIZE
            sf_index = sf_offset(row_idx, sf_col2)
            block_owns = (
                R(in_global[block_off : block_off + NVFP4_SF_VEC_SIZE]),
                W(out_global[out_row + sf_col2 * 8 : out_row + sf_col2 * 8 + 8]),
                W(sf_out[sf_index : sf_index + 1]),
            )
            block_item = txl.cast(row_idx, "int64") * nsb + sf_col2
            with mk.task("quantize", block_item):
                mk.take(launcher, block_item, owns=block_owns)
                scale_fp8, packed64 = _process_block_pt(
                    in_global, in_row + sf_col2 * NVFP4_SF_VEC_SIZE, encode_scale, dtype=dtype
                )
                # Source order: SF byte store, then output store (:869/:873).
                st_global_u8(txl.address_of(sf_out[sf_offset(row_idx, sf_col2)]), scale_fp8)
                st_global_u64(txl.address_of(out_global[out_row + sf_col2 * 8]), packed64)
                mk.give(launcher, block_item, owns=block_owns)
            txl.assign(sf_col2, sf_col2 + _PER_TOKEN_THREADS)

        # Padding SF columns for swizzled layouts (kernel:877-882).
        if sf_layout != "linear":
            sf_pad = txl.local_scalar("int32", init=nsb + tx)
            with txl.while_(sf_pad < pad_cols):
                pad_index = sf_offset(row_idx, sf_pad)
                pad_item = txl.cast(row_idx, "int64") * pad_cols + sf_pad
                with mk.task("pad_scale", pad_item):
                    mk.take(launcher, pad_item, owns=W(sf_out[pad_index : pad_index + 1]))
                    st_global_u8(txl.address_of(sf_out[sf_offset(row_idx, sf_pad)]), txl.uint8(0))
                    mk.give(launcher, pad_item, owns=W(sf_out[pad_index : pad_index + 1]))
                txl.assign(sf_pad, sf_pad + _PER_TOKEN_THREADS)

        if enable_pdl:
            txl.ptx.griddepcontrol.launch_dependents()

    return nvfp4_quantize_per_token.func
