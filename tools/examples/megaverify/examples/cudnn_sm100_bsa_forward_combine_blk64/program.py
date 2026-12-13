# Copyright (c) 2025, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar,
# Pradeep Ramani, Tri Dao.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2025, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
# SPDX-License-Identifier: Apache-2.0 AND MIT AND BSD-3-Clause
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 blk64 split-attention forward combine decomposed into Tasks; see records/cudnn_sm100_bsa_forward_combine_blk64/plan.md."""

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.cudnn.bsa.block_sparse_attention_forward_combine_sm100_blk64 import (
    KERNEL_META,
    _HEAD_DIM,
    _K_BLOCK,
    _LN_2,
    _LOG2_E,
    _STAGES,
    _TILE_M,
    _ceil_log2,
    _shfl_bfly_f32,
    _shfl_bfly_i32,
)

R, W = mk.permission.R, mk.permission.W


def _make_kernel(log_max_splits, *, backend_config=None):
    if not 1 <= log_max_splits <= 8:
        raise ValueError(f"log_max_splits must be in [1, 8], got {log_max_splits}")

    physical_splits = max(8, 1 << log_max_splits)
    slots = physical_splits // 8
    lse_bytes = physical_splits * _TILE_M * 4
    max_split_offset = (lse_bytes + 127) // 128 * 128
    o_ring_offset = (max_split_offset + _TILE_M * 4 + 127) // 128 * 128
    smem_bytes = o_ring_offset + _STAGES * _TILE_M * _K_BLOCK * 4

    def kernel_body(
        o_partial: txl.Tensor((txl.int64(),), "float32"),
        lse_partial: txl.Tensor((txl.int64(),), "float32"),
        out: txl.Tensor((txl.int64(),), "bfloat16"),
        lse: txl.Tensor((txl.int64(),), "float32"),
        batch: "int32",
        num_heads: "int32",
        seqlen_q: "int32",
        num_splits: "int32",
        seqlen_div_mul: "int32",
        seqlen_div_s1: "int32",
        seqlen_div_s2: "int32",
    ):
        # CUDA TRANSCRIPTION START
        row_tiles = txl.ceildiv(seqlen_q * num_heads, _TILE_M)
        row_tile, dim_tile, batch_idx = (
            txl.cuda.block_idx("x"),
            txl.cuda.block_idx("y"),
            txl.cuda.block_idx("z"),
        )
        tid = txl.thread_id()

        arena = txl.alloc_tensor((smem_bytes,), "uint8", scope="shared.dyn", align=1024)

        def _view(shape, dtype, byte_offset):
            return txl.decl_tensor(
                shape,
                dtype,
                data=txl.ptr_byte_offset(arena.data, byte_offset, ty=txl.Ptr(dtype, "shared.dyn")),
                scope="shared.dyn",
                align=128,
            )

        s_lse = _view((physical_splits * _TILE_M,), "float32", 0)
        s_max_valid = _view((_TILE_M,), "int32", max_split_offset)
        s_o = _view((_STAGES * _TILE_M * _K_BLOCK,), "float32", o_ring_offset)

        def _lse_index(split, row):
            linear = split * _TILE_M + row
            return txl.bitwise_xor(
                linear, txl.bitwise_and(txl.shift_right(linear, 4), txl.int32(15))
            )

        def _o_index(stage, row, col):
            return stage * (_TILE_M * _K_BLOCK) + row * _K_BLOCK + col

        def _decode_row(flat):
            q0 = txl.local_scalar("uint32")
            txl.ptx.mul.hi.u32(
                q0, txl.reinterpret(flat, ty="uint32"), txl.reinterpret(seqlen_div_mul, ty="uint32")
            )
            delta = txl.local_scalar("uint32", init=txl.reinterpret(flat, ty="uint32") - q0)
            mixed = txl.local_scalar(
                "uint32",
                init=txl.shift_right(delta, txl.reinterpret(seqlen_div_s1, ty="uint32")) + q0,
            )
            head = txl.local_scalar(
                "int32",
                init=txl.reinterpret(
                    txl.shift_right(mixed, txl.reinterpret(seqlen_div_s2, ty="uint32")), ty="int32"
                ),
            )
            query = txl.local_scalar("int32", init=flat - head * seqlen_q)
            return head, query

        def _partial_row_index(split, flat):
            head, query = _decode_row(flat)
            return (
                batch_idx * (num_splits * num_heads) + split * num_heads + head
            ) * seqlen_q + query

        def out_row(flat):
            """The BSHD output position of tile row ``flat`` (the source's magic division is exact)."""
            head = flat // seqlen_q
            return (batch_idx * seqlen_q + flat - head * seqlen_q) * num_heads + head

        def thread_owns(row0, row1, col0, row_extent):
            """The partials (read at data-dependent splits), the CTA's shared arena, the thread's two output
            fragments and, for a stats thread of the first dim tile, its row's log-sum-exp."""
            owns = (R(o_partial[:]), R(lse_partial[:]), W(arena[:]))
            for row in (row0, row1):
                flat = row_tile * _TILE_M + row
                at = txl.if_then_else(flat < row_extent, out_row(flat) * _HEAD_DIM + dim_tile * _K_BLOCK + col0, 0)
                owns += (W(out[at : at + txl.if_then_else(flat < row_extent, 4, 0)]),)
            stats_flat = row_tile * _TILE_M + txl.shift_right(tid, 3)
            stores = (txl.bitwise_and(tid, txl.int32(7)) == 0) & (dim_tile == 0) & (stats_flat < row_extent)
            at = txl.if_then_else(stores, out_row(stats_flat), 0)
            return owns + (W(lse[at : at + txl.if_then_else(stores, 1, 0)]),)

        row0 = txl.local_scalar("int32", init=txl.shift_right(tid, 4))
        row1 = txl.local_scalar("int32", init=row0 + 8)
        col0 = txl.local_scalar("int32", init=txl.bitwise_and(tid, txl.int32(15)) * 4)
        row_extent = txl.local_scalar("int32", init=seqlen_q * num_heads)

        def _load_o_stage(split, stage):
            for row in (row0, row1):
                flat = txl.local_scalar("int32", init=row_tile * _TILE_M + row)
                with txl.if_(flat < row_extent):
                    with txl.then_():
                        partial_row = _partial_row_index(split, flat)
                        txl.ptx["cp.async.cg.shared.global"](
                            s_o.ptr_to([_o_index(stage, row, col0)]),
                            o_partial.ptr_to(
                                [partial_row * _HEAD_DIM + dim_tile * _K_BLOCK + col0]
                            ),
                            16,
                            16,
                        )

        # One Task per CTA (row tile, dim tile, batch): its cp.async groups and CTA barriers stay inside it.
        launcher = mk.link()
        item = (batch_idx * (_HEAD_DIM // _K_BLOCK) + dim_tile) * row_tiles + row_tile
        task = mk.task("combine", item)
        task.__enter__()
        mk.take(launcher, item, owns=thread_owns(row0, row1, col0, row_extent))

        # LSE stage: 16 contiguous row lanes crossed with eight split lanes.
        lse_row = txl.local_scalar("int32", init=txl.bitwise_and(tid, txl.int32(15)))
        lse_split0 = txl.local_scalar("int32", init=txl.shift_right(tid, 4))
        lse_flat = txl.local_scalar("int32", init=row_tile * _TILE_M + lse_row)
        with txl.unroll(slots) as slot:
            split = txl.local_scalar("int32", init=lse_split0 + slot * 8)
            dst = s_lse.ptr_to([_lse_index(split, lse_row)])
            with txl.if_((lse_flat < row_extent) & (split < num_splits)):
                with txl.then_():
                    txl.ptx["cp.async.ca.shared.global"](
                        dst, lse_partial.ptr_to([_partial_row_index(split, lse_flat)]), 4, 4
                    )
                with txl.else_():
                    txl.ptx.st.shared.b32(dst, txl.uint32(0xFF800000))
        txl.ptx.cp.async_.commit_group()

        # Prime three generations of the four-stage partial-O ring.
        for stage in range(_STAGES - 1):
            with txl.if_(txl.int32(stage) < num_splits):
                with txl.then_():
                    _load_o_stage(txl.int32(stage), txl.int32(stage))
            txl.ptx.cp.async_.commit_group()

        txl.ptx.cp.async_.wait_group(_STAGES - 1)
        txl.ptx.bar.sync(txl.uint32(0))

        # Transposed LSE read: eight lanes cooperate on each stats row.
        stats_row = txl.local_scalar("int32", init=txl.shift_right(tid, 3))
        stats_split0 = txl.local_scalar("int32", init=txl.bitwise_and(tid, txl.int32(7)))
        lse_regs = txl.alloc_local((slots,), "float32")
        with txl.unroll(slots) as slot:
            txl.ptx.ld.shared.b32(
                lse_regs[slot], s_lse.ptr_to([_lse_index(stats_split0 + slot * 8, stats_row)])
            )

        # The source code generator uses one max.NaN site per pair of local
        # slots.  Its association is immaterial for finite/-inf LSE values, but
        # the instruction family and exact site count are preserved.
        if slots == 1:
            local_max = lse_regs[0]
        elif slots == 2:
            local_max = txl.local_scalar("float32")
            txl.ptx["max.NaN.f32"](local_max, lse_regs[0], lse_regs[1])
        else:
            local_max = txl.local_scalar("float32")
            txl.ptx["max.NaN.f32"](local_max, lse_regs[0], lse_regs[1], lse_regs[2])
            for pair in range(1, slots // 2):
                nxt = txl.local_scalar("float32")
                if pair == slots // 2 - 1:
                    txl.ptx["max.NaN.f32"](nxt, local_max, lse_regs[2 * pair + 1])
                else:
                    txl.ptx["max.NaN.f32"](
                        nxt, local_max, lse_regs[2 * pair + 1], lse_regs[2 * pair + 2]
                    )
                local_max = nxt

        peer4 = _shfl_bfly_f32(local_max, 4)
        le4 = txl.local_scalar("uint32")
        txl.ptx.setp.le.f32(le4, local_max, peer4)
        nan4 = txl.local_scalar("uint32")
        txl.ptx.setp.nan.f32(nan4, peer4, peer4)
        selected4 = txl.local_scalar("float32")
        txl.ptx.selp.f32(selected4, peer4, local_max, txl.ptx.pred(le4))
        max4 = txl.local_scalar("float32")
        txl.ptx.selp.f32(max4, peer4, selected4, txl.ptx.pred(nan4))
        peer2 = _shfl_bfly_f32(max4, 2)
        max2 = txl.local_scalar("float32")
        txl.ptx.max.f32(max2, max4, peer2)
        peer1 = _shfl_bfly_f32(max2, 1)
        lse_max = txl.local_scalar("float32")
        txl.ptx.max.f32(lse_max, max2, peer1)

        local_last = txl.local_scalar("int32", init=txl.int32(-1))
        with txl.unroll(slots) as slot:
            live = txl.local_scalar("uint32")
            txl.ptx.setp.neu.f32(live, lse_regs[slot], txl.float32(-float("inf")))
            coordinate = stats_split0 + slot * 8
            selected = txl.local_scalar("int32")
            txl.ptx.selp.b32(selected, coordinate, local_last, txl.ptx.pred(live))
            txl.assign(local_last, selected)
        for lane_mask in (4, 2, 1):
            peer = _shfl_bfly_i32(local_last, lane_mask)
            reduced = txl.local_scalar("int32")
            txl.ptx.max.s32(reduced, local_last, peer)
            txl.assign(local_last, reduced)

        neg_inf = txl.reinterpret(txl.uint32(0xFF800000), ty="float32")
        is_neg_inf = txl.local_scalar("uint32")
        txl.ptx.setp.eq.f32(is_neg_inf, lse_max, neg_inf)
        safe_max = txl.local_scalar("float32")
        txl.ptx.selp.f32(safe_max, txl.float32(0.0), lse_max, txl.ptx.pred(is_neg_inf))
        safe_max_log2 = txl.local_scalar("float32")
        txl.ptx.mul.f32(safe_max_log2, safe_max, txl.float32(_LOG2_E))

        local_sum = txl.local_scalar("float32", init=txl.float32(0.0))
        with txl.unroll(slots) as slot:
            scaled = txl.local_scalar("float32")
            txl.ptx.mul.f32(scaled, lse_regs[slot], txl.float32(_LOG2_E))
            delta = txl.local_scalar("float32")
            txl.ptx.sub.f32(delta, scaled, safe_max_log2)
            txl.ptx.ex2.approx.ftz.f32(lse_regs[slot], delta)
            summed = txl.local_scalar("float32")
            txl.ptx.add.f32(summed, local_sum, lse_regs[slot])
            txl.assign(local_sum, summed)
        for lane_mask in (4, 2, 1):
            peer = _shfl_bfly_f32(local_sum, lane_mask)
            summed = txl.local_scalar("float32")
            txl.ptx.add.f32(summed, local_sum, peer)
            txl.assign(local_sum, summed)

        log_sum = txl.local_scalar("float32")
        txl.ptx.lg2.approx.ftz.f32(log_sum, local_sum)
        final_lse = txl.local_scalar("float32")
        txl.ptx.fma.rn.f32(final_lse, log_sum, txl.float32(_LN_2), lse_max)
        bad_sum = txl.local_scalar("uint32")
        txl.ptx.setp.equ.f32(bad_sum, local_sum, txl.float32(0.0))
        reciprocal = txl.local_scalar("float32")
        txl.ptx.rcp.rn.f32(reciprocal, local_sum)
        inv_sum = txl.local_scalar("float32")
        txl.ptx.selp.f32(inv_sum, txl.float32(0.0), reciprocal, txl.ptx.pred(bad_sum))

        if slots == 1:
            normalized = txl.local_scalar("float32")
            txl.ptx.mul.f32(normalized, lse_regs[0], inv_sum)
            txl.assign(lse_regs[0], normalized)
        else:
            for pair in range(slots // 2):
                packed_scale = txl.local_scalar("uint64")
                packed_inv = txl.local_scalar("uint64")
                packed_result = txl.local_scalar("uint64")
                txl.ptx.mov.b64(packed_scale, lse_regs[2 * pair], lse_regs[2 * pair + 1])
                txl.ptx.mov.b64(packed_inv, inv_sum, inv_sum)
                txl.ptx.mul.f32x2(packed_result, packed_scale, packed_inv)
                txl.ptx.mov.b64(lse_regs[2 * pair], lse_regs[2 * pair + 1], packed_result)

        with txl.unroll(slots) as slot:
            txl.ptx.st.shared.b32(
                s_lse.ptr_to([_lse_index(stats_split0 + slot * 8, stats_row)]),
                txl.reinterpret(lse_regs[slot], ty="uint32"),
            )
        with txl.if_(stats_split0 == 0):
            with txl.then_():
                txl.ptx.st.shared.b32(
                    s_max_valid.ptr_to([stats_row]), txl.reinterpret(local_last, ty="uint32")
                )
                stats_flat = txl.local_scalar("int32", init=row_tile * _TILE_M + stats_row)
                with txl.if_((dim_tile == 0) & (stats_flat < row_extent)):
                    with txl.then_():
                        head, query = _decode_row(stats_flat)
                        out_index = (batch_idx * seqlen_q + query) * num_heads + head
                        txl.ptx.st.global_.b32(
                            lse.ptr_to([out_index]), txl.reinterpret(final_lse, ty="uint32")
                        )

        txl.ptx.bar.sync(txl.uint32(0))

        max0_bits = txl.local_scalar("uint32")
        max1_bits = txl.local_scalar("uint32")
        txl.ptx.ld.shared.b32(max0_bits, s_max_valid.ptr_to([row0]))
        txl.ptx.ld.shared.b32(max1_bits, s_max_valid.ptr_to([row1]))
        thread_max = txl.local_scalar("int32")
        txl.ptx.max.s32(
            thread_max,
            txl.reinterpret(max0_bits, ty="int32"),
            txl.reinterpret(max1_bits, ty="int32"),
        )

        acc0 = txl.alloc_local((4,), "float32")
        acc1 = txl.alloc_local((4,), "float32")
        with txl.unroll(4) as value:
            txl.assign(acc0[value], txl.float32(0.0))
            txl.assign(acc1[value], txl.float32(0.0))

        load_stage = txl.local_scalar("int32", init=txl.int32(_STAGES - 1))
        compute_stage = txl.local_scalar("int32", init=txl.int32(0))
        with txl.serial(thread_max + 1, unroll=4) as split:
            weight0_bits = txl.local_scalar("uint32")
            weight1_bits = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(weight0_bits, s_lse.ptr_to([_lse_index(split, row0)]))
            txl.ptx.ld.shared.b32(weight1_bits, s_lse.ptr_to([_lse_index(split, row1)]))
            weight0 = txl.reinterpret(weight0_bits, ty="float32")
            weight1 = txl.reinterpret(weight1_bits, ty="float32")

            next_split = txl.local_scalar("int32", init=split + (_STAGES - 1))
            with txl.if_(next_split <= thread_max):
                with txl.then_():
                    _load_o_stage(next_split, load_stage)
            txl.ptx.cp.async_.commit_group()
            txl.assign(load_stage, txl.bitwise_and(load_stage + 1, txl.int32(_STAGES - 1)))
            txl.ptx.cp.async_.wait_group(_STAGES - 1)

            part0 = txl.alloc_local((4,), "float32")
            part1 = txl.alloc_local((4,), "float32")
            p0_lo = txl.local_scalar("uint64")
            p0_hi = txl.local_scalar("uint64")
            p1_lo = txl.local_scalar("uint64")
            p1_hi = txl.local_scalar("uint64")
            txl.ptx["ld.shared.v2.b64"](
                p0_lo, p0_hi, s_o.ptr_to([_o_index(compute_stage, row0, col0)])
            )
            txl.ptx.mov.b64(part0[0], part0[1], p0_lo)
            txl.ptx.mov.b64(part0[2], part0[3], p0_hi)
            txl.ptx["ld.shared.v2.b64"](
                p1_lo, p1_hi, s_o.ptr_to([_o_index(compute_stage, row1, col0)])
            )
            txl.ptx.mov.b64(part1[0], part1[1], p1_lo)
            txl.ptx.mov.b64(part1[2], part1[3], p1_hi)
            txl.assign(compute_stage, txl.bitwise_and(compute_stage + 1, txl.int32(_STAGES - 1)))

            for row, weight, part, accum in (
                (row0, weight0, part0, acc0),
                (row1, weight1, part1, acc1),
            ):
                flat = txl.local_scalar("int32", init=row_tile * _TILE_M + row)
                with txl.if_((flat < row_extent) & (weight > txl.float32(0.0))):
                    with txl.then_():
                        for pair in range(2):
                            packed_weight = txl.local_scalar("uint64")
                            packed_part = txl.local_scalar("uint64")
                            packed_acc = txl.local_scalar("uint64")
                            packed_product = txl.local_scalar("uint64")
                            packed_sum = txl.local_scalar("uint64")
                            txl.ptx.mov.b64(packed_weight, weight, weight)
                            txl.ptx.mov.b64(packed_part, part[2 * pair], part[2 * pair + 1])
                            txl.ptx.mul.f32x2(packed_product, packed_part, packed_weight)
                            txl.ptx.mov.b64(packed_acc, accum[2 * pair], accum[2 * pair + 1])
                            txl.ptx.add.f32x2(packed_sum, packed_acc, packed_product)
                            txl.ptx.mov.b64(accum[2 * pair], accum[2 * pair + 1], packed_sum)

        packed = [txl.local_scalar("uint32") for _ in range(4)]
        txl.ptx.cvt.rn.bf16x2.f32(packed[0], acc0[1], acc0[0])
        txl.ptx.cvt.rn.bf16x2.f32(packed[1], acc0[3], acc0[2])
        txl.ptx.cvt.rn.bf16x2.f32(packed[2], acc1[1], acc1[0])
        txl.ptx.cvt.rn.bf16x2.f32(packed[3], acc1[3], acc1[2])

        for row, word0, word1 in ((row0, packed[0], packed[1]), (row1, packed[2], packed[3])):
            flat = txl.local_scalar("int32", init=row_tile * _TILE_M + row)
            with txl.if_(flat < row_extent):
                with txl.then_():
                    head, query = _decode_row(flat)
                    out_index = (
                        ((batch_idx * seqlen_q + query) * num_heads + head) * _HEAD_DIM
                        + dim_tile * _K_BLOCK
                        + col0
                    )
                    txl.ptx.st.global_.v2.b32(out.ptr_to([out_index]), word0, word1)
        task.__exit__(None, None, None)
        # CUDA TRANSCRIPTION END

    @txl.kernel()
    def combine(
        o_partial: txl.Tensor((txl.int64(),), "float32"),
        lse_partial: txl.Tensor((txl.int64(),), "float32"),
        out: txl.Tensor((txl.int64(),), "bfloat16"),
        lse: txl.Tensor((txl.int64(),), "float32"),
        batch: "int32",
        num_heads: "int32",
        seqlen_q: "int32",
        num_splits: "int32",
        seqlen_div_mul: "int32",
        seqlen_div_s1: "int32",
        seqlen_div_s2: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=[txl.ceildiv(seqlen_q * num_heads, _TILE_M), _HEAD_DIM // _K_BLOCK, batch],
                block=4 * 32,
            ),
            kernel_attrs=txl.cuda.KernelAttributes(required_block_size=True),
            backend_config=backend_config,
        )

        kernel_body(
            o_partial,
            lse_partial,
            out,
            lse,
            batch,
            num_heads,
            seqlen_q,
            num_splits,
            seqlen_div_mul,
            seqlen_div_s1,
            seqlen_div_s2,
        )

    return combine


def get_kernel(
    *, batch, num_heads, seqlen_q, kv_splits, seed=0, data_pattern="mixed", backend_config=None
):
    del batch, num_heads, seqlen_q, seed, data_pattern
    return _make_kernel(_ceil_log2(kv_splits), backend_config=backend_config).func.with_attr(
        "global_symbol", KERNEL_META["name"]
    )
