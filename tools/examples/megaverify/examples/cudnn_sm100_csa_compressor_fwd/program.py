# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 CSA compressor forward kernel decomposed into Tasks; see records/cudnn_sm100_csa_compressor_fwd/plan.md."""

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.cudnn.csa.compressor_fwd_sm100 import (
    _load4_bf16x2,
    _ordered_max,
    _source_exp,
    _validate,
)

R, W = mk.permission.R, mk.permission.W


def get_kernel(head_dim: int, coff: int, *, backend_config=None, **kwargs):
    """Return the static ``(head_dim, coff)`` specialization."""
    _validate(head_dim, coff)
    vec = 2 if head_dim % 2 == 0 else 1
    ncol = head_dim // vec
    width = coff * head_dim
    win = 8 if coff == 2 else 4

    @txl.kernel()
    def compressor_fwd(
        kv: txl.Tensor((txl.int64(),), "bfloat16"),
        score: txl.Tensor((txl.int64(),), "bfloat16"),
        ape: txl.Tensor((txl.int64(),), "float32"),
        cu_seqlens: txl.Tensor((txl.int64(),), "int32"),
        cu_seqlens_comp: txl.Tensor((txl.int64(),), "int32"),
        out: txl.Tensor((txl.int64(),), "bfloat16"),
        nb_total: "int32",
        n_seq: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=[nb_total, txl.ceildiv(ncol, 64), 1], block=2 * 32),
            backend_config=backend_config,
        )

        bb, block_y, _ = txl.cta_id()

        def thread_owns(column):
            """The window's ape slices, both prefix arrays and the thread's out slice."""
            owns = (R(cu_seqlens_comp[0 : n_seq + 1]), R(cu_seqlens[0 : n_seq + 1]),
                    W(out[bb * txl.int32(head_dim) + column : bb * txl.int32(head_dim) + column + vec]))
            for k in range(win):
                column_base = column
                if coff == 2 and k >= 4:
                    column_base = txl.int32(head_dim) + column
                lo = txl.int32((k % 4) * width) + column_base
                owns += (R(ape[lo : lo + vec]),)
            return owns

        def window_owns(column, token, block_in_sequence):
            """The window's score and kv slices: with coff 2, rows ``token - 4 ..`` (only after a sequence's first
            block) at the first half of the row and rows ``token ..`` at the second; with coff 1, rows ``token ..``."""
            owns = ()
            for k in range(win):
                if coff == 2 and k < 4:
                    present = block_in_sequence > 0
                    lo = txl.if_then_else(present, (token - txl.int32(4) + txl.int32(k)) * txl.int32(width) + column,
                                          txl.int32(0))
                    n = txl.if_then_else(present, vec, 0)
                elif coff == 2:
                    lo = (token + txl.int32(k - 4)) * txl.int32(width) + txl.int32(head_dim) + column
                    n = vec
                else:
                    lo = (token + txl.int32(k)) * txl.int32(width) + column
                    n = vec
                owns += (R(score[lo : lo + n]), R(kv[lo : lo + n]))
            return owns
        thread = txl.thread_id()
        col = block_y * txl.int32(64) + thread
        launcher = mk.link()
        item = (bb * txl.ceildiv(ncol, 64) + block_y) * 64 + thread
        with txl.if_(col < ncol), txl.then_(), mk.task("compress", item):
            column = col * txl.int32(vec)
            mk.take(launcher, item, owns=thread_owns(column))

            # The source hoists all APE traffic ahead of row validity checks.
            ape_values = txl.alloc_local([win * vec], "float32")
            for k in range(win):
                column_base = column
                if coff == 2 and k >= 4:
                    column_base = txl.int32(head_dim) + column
                ape_offset = txl.int32((k % 4) * width) + column_base
                if vec == 1:
                    txl.ptx.ld.global_.b32(ape_values[k], ape.ptr_to([ape_offset]))
                else:
                    txl.ptx.ld.global_.v2.b32(
                        ape_values[k * 2], ape_values[k * 2 + 1], ape.ptr_to([ape_offset])
                    )

            nb_valid = txl.local_scalar("int32")
            txl.ptx.ld.global_.b32(nb_valid, cu_seqlens_comp.ptr_to([n_seq]))

            with txl.if_(bb < nb_total), txl.then_():
                seq_idx = txl.local_scalar("int32", init=txl.int32(0))
                block_in_sequence = txl.local_scalar("int32", init=txl.int32(0))
                with txl.if_(bb < nb_valid), txl.then_():
                    txl.assign(block_in_sequence, bb)
                    sequence = txl.local_scalar("int32", init=txl.int32(0))

                    sequence_begin = txl.local_scalar("int32")
                    txl.ptx.ld.global_.b32(sequence_begin, cu_seqlens_comp.ptr_to([txl.int32(0)]))

                    def scan_boundary(sequence_number):
                        sequence_end = txl.local_scalar("int32")
                        txl.ptx.ld.global_.b32(
                            sequence_end, cu_seqlens_comp.ptr_to([sequence_number + 1])
                        )
                        before_begin = txl.local_scalar("uint32")
                        before_end = txl.local_scalar("uint32")
                        candidate_sequence = txl.local_scalar("int32")
                        candidate_block = txl.local_scalar("int32")
                        txl.ptx.setp.lt.s32(before_begin, bb, sequence_begin)
                        txl.ptx.setp.lt.s32(before_end, bb, sequence_end)
                        txl.ptx.selp.b32(
                            candidate_sequence, sequence_number, seq_idx, txl.ptx.pred(before_end)
                        )
                        txl.ptx.sub.s32(candidate_block, bb, sequence_begin)
                        txl.ptx.selp.b32(
                            candidate_block,
                            candidate_block,
                            block_in_sequence,
                            txl.ptx.pred(before_end),
                        )
                        txl.ptx.selp.b32(
                            seq_idx, seq_idx, candidate_sequence, txl.ptx.pred(before_begin)
                        )
                        txl.ptx.selp.b32(
                            block_in_sequence,
                            block_in_sequence,
                            candidate_block,
                            txl.ptx.pred(before_begin),
                        )
                        txl.assign(sequence_begin, sequence_end)

                    # Preserve the source compiler's nounroll 8/4/2/1 boundary
                    # grouping rather than a scalar two-load loop.
                    with txl.while_(sequence + 8 <= n_seq):
                        for offset in range(8):
                            scan_boundary(sequence + txl.int32(offset))
                        txl.assign(sequence, sequence + 8)
                    with txl.if_(sequence + 4 <= n_seq), txl.then_():
                        txl.ptx.ld.global_.b32(sequence_begin, cu_seqlens_comp.ptr_to([sequence]))
                        for offset in range(4):
                            scan_boundary(sequence + txl.int32(offset))
                        txl.assign(sequence, sequence + 4)
                    with txl.if_(sequence + 2 <= n_seq), txl.then_():
                        txl.ptx.ld.global_.b32(sequence_begin, cu_seqlens_comp.ptr_to([sequence]))
                        for offset in range(2):
                            scan_boundary(sequence + txl.int32(offset))
                        txl.assign(sequence, sequence + 2)
                    with txl.if_(sequence < n_seq), txl.then_():
                        txl.ptx.ld.global_.b32(sequence_begin, cu_seqlens_comp.ptr_to([sequence]))
                        scan_boundary(sequence)

                token_base = txl.local_scalar("int32")
                txl.ptx.ld.global_.b32(token_base, cu_seqlens.ptr_to([seq_idx]))
                token = token_base + block_in_sequence * txl.int32(4)
                mk.take(launcher, item, owns=window_owns(column, token, block_in_sequence))

                scores = txl.alloc_local([win * vec], "float32")
                values = txl.alloc_local([win * vec], "float32")
                if coff == 2 and vec == 2:
                    score_words = txl.alloc_local([win], "uint32")
                    value_words = txl.alloc_local([win], "uint32")
                    own_offset = token * txl.int32(width) + txl.int32(head_dim) + column
                    _load4_bf16x2(
                        score_words,
                        value_words,
                        4,
                        score.ptr_to([own_offset]),
                        kv.ptr_to([own_offset]),
                        width * 2,
                    )
                for k in range(win):
                    score_bits = txl.alloc_local([vec], "uint16")
                    value_bits = txl.alloc_local([vec], "uint16")
                    if coff == 2 and k < 4:
                        with txl.if_(block_in_sequence > 0), txl.then_():
                            offset = (token - txl.int32(4) + txl.int32(k)) * txl.int32(
                                width
                            ) + column
                            if vec == 1:
                                txl.ptx.ld.global_.b16(score_bits[0], score.ptr_to([offset]))
                                txl.ptx.ld.global_.b16(value_bits[0], kv.ptr_to([offset]))
                            else:
                                if k == 0:
                                    _load4_bf16x2(
                                        score_words,
                                        value_words,
                                        0,
                                        score.ptr_to([offset]),
                                        kv.ptr_to([offset]),
                                        width * 2,
                                    )
                                txl.ptx.mov.b32(score_bits[0], score_bits[1], score_words[k])
                                txl.ptx.mov.b32(value_bits[0], value_bits[1], value_words[k])
                        for lane in range(vec):
                            txl.ptx.mov.b32(scores[k * vec + lane], txl.float32(float("-inf")))
                            txl.ptx.mov.b32(values[k * vec + lane], txl.float32(0.0))
                            with txl.if_(block_in_sequence > 0), txl.then_():
                                txl.ptx.add.rn.f32.bf16(
                                    scores[k * vec + lane],
                                    score_bits[lane],
                                    ape_values[k * vec + lane],
                                )
                                txl.ptx.cvt.f32.bf16(values[k * vec + lane], value_bits[lane])
                    else:
                        if coff == 2:
                            offset = (
                                (token + txl.int32(k - 4)) * txl.int32(width)
                                + txl.int32(head_dim)
                                + column
                            )
                        else:
                            offset = (token + txl.int32(k)) * txl.int32(width) + column
                        if vec == 1:
                            txl.ptx.ld.global_.b16(score_bits[0], score.ptr_to([offset]))
                            txl.ptx.ld.global_.b16(value_bits[0], kv.ptr_to([offset]))
                        else:
                            if coff == 2:
                                txl.ptx.mov.b32(score_bits[0], score_bits[1], score_words[k])
                                txl.ptx.mov.b32(value_bits[0], value_bits[1], value_words[k])
                            else:
                                txl.ptx.ld.global_.v2.b16(
                                    score_bits[0], score_bits[1], score.ptr_to([offset])
                                )
                                txl.ptx.ld.global_.v2.b16(
                                    value_bits[0], value_bits[1], kv.ptr_to([offset])
                                )
                        for lane in range(vec):
                            txl.ptx.add.rn.f32.bf16(
                                scores[k * vec + lane], score_bits[lane], ape_values[k * vec + lane]
                            )
                            txl.ptx.cvt.f32.bf16(values[k * vec + lane], value_bits[lane])

                # CuTe materializes these two constants once and shares them across
                # every scalar exponential expansion in the thread.
                magic_bias = txl.local_scalar("float32")
                magic_scale = txl.local_scalar("float32")
                txl.ptx.mov.b32(magic_bias, txl.uint32(0x4B400001))
                txl.ptx.mov.b32(magic_scale, txl.uint32(0x437C0000))

                outputs = txl.alloc_local([vec], "float32")
                for lane in range(vec):
                    maximum = txl.local_scalar("float32")
                    txl.ptx.mov.b32(maximum, scores[lane])
                    for k in range(1, win):
                        txl.assign(maximum, _ordered_max(scores[k * vec + lane], maximum))

                    denominator = txl.local_scalar("float32")
                    txl.ptx.mov.b32(denominator, txl.float32(0.0))
                    exponentials = txl.alloc_local([win], "float32")
                    for k in range(win):
                        difference = txl.local_scalar("float32")
                        txl.ptx["sub.f32"](difference, scores[k * vec + lane], maximum)
                        txl.assign(
                            exponentials[k], _source_exp(difference, magic_bias, magic_scale)
                        )
                        txl.ptx["add.f32"](denominator, denominator, exponentials[k])

                    accumulator = txl.local_scalar("float32")
                    txl.ptx.mov.b32(accumulator, txl.float32(0.0))
                    for k in range(win):
                        probability = txl.local_scalar("float32")
                        txl.ptx.div.rn.f32(probability, exponentials[k], denominator)
                        product = txl.local_scalar("float32")
                        txl.ptx.mul.rn.f32(product, values[k * vec + lane], probability)
                        txl.ptx["add.f32"](accumulator, accumulator, product)
                    txl.ptx.mov.b32(outputs[lane], accumulator)

                output_offset = bb * txl.int32(head_dim) + column
                if vec == 1:
                    output_bits = txl.local_scalar("uint16")
                    txl.ptx.cvt.rn.bf16.f32(output_bits, outputs[0])
                    txl.ptx.st.global_.b16(out.ptr_to([output_offset]), output_bits)
                else:
                    output_word = txl.local_scalar("uint32")
                    txl.ptx.cvt.rn.bf16x2.f32(output_word, outputs[1], outputs[0])
                    txl.ptx.st.global_.b32(out.ptr_to([output_offset]), output_word)

    return compressor_fwd.func
