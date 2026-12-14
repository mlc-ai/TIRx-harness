# This file is a TIRx port of code from FlashMLA
# (https://github.com/deepseek-ai/FlashMLA @ 9241ae3e), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashMLA sparse prefill head128 small-topk phase 1 decomposed into tasks; see records/flashmla_sparse_prefill_head128_small_topk_phase1/plan.md."""

import copy
import math
from typing import Any

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import cache_backend_config

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashmla.sparse_prefill_head128_small_topk_phase1 import (
    B_H,
    BF16_BYTES,
    D_QK,
    D_V,
    KERNEL_META,
    LOG_2_E,
    _add_smem_desc_offset,
    _cfg,
)

R, W = mk.permission.R, mk.permission.W


@cache_backend_config
def make_kernel(
    s_q,
    s_kv,
    topk,
    stride_kv_s_kv,
    stride_indices_s_q,
    have_attn_sink,
    have_topk_length,
    sm_scale_div_log2,
    *,
    enable_pdl=True,
    backend_config=None,
):
    def prepare_host(params):
        q = params["q"]
        kv = params["kv"]
        out = params["out"]

        def encode(data, rank, *shape):
            descriptor = txl.stack_alloca("tensormap", 1)
            txl.call_packed(
                "runtime.cuTensorMapEncodeTiled", descriptor, "bfloat16", rank, data, *shape
            )
            return descriptor

        kv_tma = encode(
            txl.handle_add_byte_offset(kv.data, 0),
            2,
            D_QK,
            s_kv,
            stride_kv_s_kv * BF16_BYTES,
            64,
            1,
            1,
            1,
            0,
            3,
            3,
            0,
        )
        # Both output descriptors encode the same tiling; the kernel keeps two so the
        # steady-state and drain stores address separate tensormaps.
        out_shape = (
            64,
            B_H,
            D_V // 64,
            s_q,
            D_V * BF16_BYTES,
            64 * BF16_BYTES,
            B_H * D_V * BF16_BYTES,
            64,
            B_H // 2,
            D_V // 64,
            1,
            1,
            1,
            1,
            1,
            0,
            3,
            3,
            0,
        )
        out_tma = encode(txl.handle_add_byte_offset(out.data, 0), 4, *out_shape)
        out_tma_1 = encode(txl.handle_add_byte_offset(out.data, 0), 4, *out_shape)
        q_tma = encode(
            txl.handle_add_byte_offset(q.data, 0),
            5,
            64,
            B_H,
            2,
            4,
            s_q,
            D_QK * BF16_BYTES,
            256 * BF16_BYTES,
            64 * BF16_BYTES,
            B_H * D_QK * BF16_BYTES,
            64,
            B_H // 2,
            2,
            4,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            3,
            3,
            0,
        )
        return kv_tma, out_tma, out_tma_1, q_tma

    @txl.kernel()
    def sparse_flashmla_prefill_head128_small_topk_phase1_kernel(
        q: txl.Tensor((s_q, B_H, D_QK), "bfloat16"),
        kv: txl.Tensor((s_kv * stride_kv_s_kv,), "bfloat16"),
        indices: txl.Tensor((s_q * stride_indices_s_q,), "int32"),
        attn_sink: txl.Tensor((B_H,), "float32"),
        topk_length: txl.Tensor((s_q,), "int32"),
        out: txl.Tensor((s_q, B_H, D_V), "bfloat16"),
        max_logits: txl.Tensor((s_q, B_H), "float32"),
        lse: txl.Tensor((s_q, B_H), "float32"),
    ):
        host = prepare_host(
            {
                "q": q,
                "kv": kv,
                "indices": indices,
                "attn_sink": attn_sink,
                "topk_length": topk_length,
                "out": out,
                "max_logits": max_logits,
                "lse": lse,
            }
        )
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=2 * s_q,
                block=16 * 32,
                cluster=(2,),
                preferred_cluster=[2],
                programmatic_stream_serialization=enable_pdl,
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        kv_tma_tensormap, out_tensormap, out_tensormap_1, q_tma_tensormap = host
        block_idx = txl.cta_id()
        thread_idx = txl.thread_id()
        warp_idx = txl.warp_id()
        lane_idx = txl.lane_id()
        idx_in_warpgroup = txl.cuda.thread_in_warpgroup()
        cta_idx = block_idx % 2

        def prefetch(tensor_map):
            with txl.if_(warp_idx == 0), txl.then_():
                with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                    txl.ptx.prefetch.tensormap(txl.address_of(tensor_map))

        prefetch(q_tma_tensormap)
        prefetch(out_tensormap_1)
        prefetch(out_tensormap)
        prefetch(kv_tma_tensormap)

        def iket_range(name):
            token = txl.alloc_local((1,), "uint32")
            txl.assign(token[0], txl.cuda.iket.range_start(name))
            return token

        smem = txl.smem_pool()
        pool = smem.pool
        q_smem = smem.alloc((64, 512), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM).buf
        k_smem = smem.alloc((256, 256), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM).buf
        s_smem_gemm = smem.alloc((64, 64), "bfloat16", align=1024)
        p_exchange = pool.alloc((4, 1024), "uint32")
        rowwise_max_buf = pool.alloc((128,), "float32")
        rowwise_li_buf = pool.alloc((128,), "float32")
        is_k_valid = pool.alloc((4, 8), "int8", align=16)

        q_full = txl.TMABar(pool, 1)
        tq_ready = txl.TCGen05Bar(pool, 1)
        q_consumed = txl.MBarrier(pool, 1)
        q_released = txl.MBarrier(pool, 1)
        t_out_empty = txl.MBarrier(pool, 1)
        k_ready = txl.TMABar(pool, 4)
        k_empty = txl.TCGen05Bar(pool, 4)
        p_empty = txl.MBarrier(pool, 1)
        umma_ready = txl.MBarrier(pool, 1)
        softmax_ready = txl.MBarrier(pool, 1)
        so_full = txl.MBarrier(pool, 1)
        li_full = txl.MBarrier(pool, 1)
        li_empty = txl.MBarrier(pool, 1)
        valid_full = txl.MBarrier(pool, 4)
        valid_empty = txl.MBarrier(pool, 4)
        clc_response_ready = txl.TMABar(pool, 1)
        clc_empty = txl.MBarrier(pool, 1)
        tq_consumed = txl.MBarrier(pool, 1)

        clc_response = pool.alloc((4,), "uint32", align=16)
        tmem_start_addr = pool.alloc((1,), "uint32", align=4)
        assert pool.offset == 222500
        # Flat views of the Q/output staging and K arena: permissions name physical bytes, not the swizzled views.
        mk_end = pool.offset
        pool.move_base_to(0)
        q_phys = pool.alloc((32768,), "bfloat16")
        k_phys = pool.alloc((65536,), "bfloat16")
        pool.move_base_to(mk_end)
        smem.commit()

        buffer_11 = k_smem.view(4, 64, 4, 64)
        buffer_12 = txl.decl_tensor(
            (4, 64, 4, 64), "bfloat16", data=buffer_11.data, scope="shared.dyn", align=1024
        )
        k_smem_gemm = buffer_12.view(4, 64, 256)

        # ---- links on the source's barriers (records/flashmla_sparse_prefill_head128_small_topk_phase1/plan.md) ----
        launcher = mk.link()

        def committed(bar):
            # The source declares these as plain MBarriers and commits to them: the same barrier, typed for the
            # contract's commit (no code).
            view = copy.copy(bar)
            view.__class__ = txl.TCGen05Bar
            return view

        reader_id = warp_idx * 32 + lane_idx
        q_full_l = mk.link(mk.contracts.Mbarrier, q_full, domain="cluster")
        tq_ready_l = mk.link(mk.contracts.Mbarrier, tq_ready, cta_group=2)
        q_consumed_l = mk.link(mk.contracts.Mbarrier, committed(q_consumed), cta_group=2, cta_mask=3)
        q_released_l = mk.link(mk.contracts.Mbarrier, committed(q_released), cta_group=2, cta_mask=3)
        t_out_empty_l = mk.link(mk.contracts.Mbarrier, t_out_empty, remote=0)
        k_ready_l = mk.link(mk.contracts.Mbarrier, k_ready, domain="cluster")
        k_empty_l = mk.link(mk.contracts.Mbarrier, k_empty, cta_group=2, cta_mask=3)
        p_empty_l = mk.link(mk.contracts.Mbarrier, p_empty, remote=0)
        umma_ready_l = mk.link(mk.contracts.Mbarrier, committed(umma_ready), cta_group=2, cta_mask=3)
        softmax_ready_l = mk.link(mk.contracts.Mbarrier, committed(softmax_ready), cta_group=2, cta_mask=3)
        so_full_l = mk.link(mk.contracts.Mbarrier, so_full, remote=0)
        # The CLC response: CTA 0's try_cancel writes it into both CTAs (clc_response_ready), every reader reads its
        # own CTA's copy and returns it to CTA 0 (clc_empty).
        clc_ready_l = mk.link(mk.contracts.Mbarrier, clc_response_ready, domain="cluster")
        clc_empty_l = mk.link(mk.contracts.Mbarrier, clc_empty, remote=0)
        tq_consumed_l = mk.link(mk.contracts.Mbarrier, tq_consumed, remote=0)
        li_full_l = mk.link(mk.contracts.Mbarrier, li_full)
        li_empty_l = mk.link(mk.contracts.Mbarrier, li_empty)
        valid_full_l = mk.link(mk.contracts.Mbarrier, valid_full)
        valid_empty_l = mk.link(mk.contracts.Mbarrier, valid_empty)
        # The output boxes the stores write, returned after the final store's wait.
        stored_boxes = mk.permission.collection()

        def tm(col, width, own=W, warp=None, group=False, active=True):
            rows = range(0, 128, 32) if warp is None else (warp * 32,)
            count = width if active is True else txl.if_then_else(active, width, 0)
            ctas = (0, 2) if group else None
            return tuple(own((tmem_start_addr, r, r + 32, col, col + count), ctas=ctas) for r in rows)

        def kv_slot(stage, group=False):
            return W(k_phys[stage * 16384:(stage + 1) * 16384], ctas=(0, 2) if group else None)

        def kv_piece(stage, producer):
            # One gather lane's sixteen 4-row x 64-column boxes of a stage.
            pieces = ()
            for rg in range(4):
                for atom in range(4):
                    lo = stage * 16384 + producer * 512 + rg // 2 * 2048 + rg % 2 * 256 + atom * 4096
                    pieces += (W(k_phys[lo:lo + 256]),)
            return pieces

        def q_all(group=False, active=True):
            count = 32768 if active is True else txl.if_then_else(active, 32768, 0)
            return W(q_phys[0:count], ctas=(0, 2) if group else None)

        def s_all():
            return W(s_smem_gemm[0:64, 0:64], ctas=(0, 2))

        def s_piece():
            base = idx_in_warpgroup // 64 * 2048 + idx_in_warpgroup % 64 * 8
            return tuple(W(s_smem_gemm.view(4096)[base + f * 512:base + f * 512 + 8]) for f in range(4))

        def output_rows():
            # A thread's eight XOR-swizzled 16-byte stores of one chunk fill one 128-byte row.
            base = idx_in_warpgroup // 64 * 16384 + idx_in_warpgroup % 64 * 64
            return tuple(W(q_phys[base + part * 4096:base + part * 4096 + 64]) for part in range(4))

        def exchange_slots(warp):
            return tuple(W(p_exchange[warp, i * 128 + lane_idx * 4:i * 128 + lane_idx * 4 + 4]) for i in range(8))

        def valid_word(stage, local_warp):
            lo = txl.if_then_else(local_warp >= 2, 4, 0)
            return R(is_k_valid[stage, lo:lo + 4])

        def gather_source(rows):
            pieces = ()
            for j in range(16):
                row = rows[j]
                lo = txl.min(txl.max(row, 0), s_kv)
                hi = txl.if_then_else((row >= 0) & (row < s_kv), lo + 1, lo)
                pieces += (R((kv_tma_tensormap, (cta_idx * 256, cta_idx * 256 + 256), (lo, hi))),)
            return pieces

        def load_topk_length(dst, query):
            # The source's per-role length load: a read-only input, from the launch (kept, as head64's).
            cell = R(topk_length[query:query + 1])
            mk.take(launcher, reader_id, owns=cell)
            txl.ptx.ld.global_.s32(dst, topk_length.ptr_to([query]))

        class CLCJobScheduler:
            """One role-local walk over the shared CLC job stream."""

            def __init__(self):
                self.valid = txl.local_scalar("int32")
                self.block_idx = txl.local_scalar("int32")
                self.epoch = txl.PipelineState(1, phase=0)
                self.init()

            def init(self):
                txl.assign(self.valid, 1)
                txl.assign(self.block_idx, block_idx)

            def issue_cancel(self):
                both = W(clc_response[:], ctas=(0, 2))
                with mk.task("clc_issue", 0):
                    with txl.if_(cta_idx == 0):
                        with txl.then_():
                            mk.take(clc_empty_l, 0, at=(0, txl.bitwise_xor(self.epoch.phase, 1)), owns=both)
                            txl.ptx[
                                "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128"
                            ](
                                txl.cuda.cvta_generic_to_shared(txl.address_of(clc_response[0])),
                                txl.cuda.cvta_generic_to_shared(txl.address_of(clc_response_ready.buf[0])),
                            )
                            mk.give(clc_ready_l, 0, at=(0,), completion="target", tx=16, owns=both)
                        with txl.else_():
                            mk.give(clc_ready_l, 0, at=(0,), completion="target", tx=16, owns=())

            def advance(self):
                with mk.task("clc_response", 0):
                    mk.take(clc_ready_l, 0, at=(0, self.epoch.phase), owns=R(clc_response[:]))
                    next_job = txl.local_scalar("uint32")
                    txl.query_cancel_first_ctaid_x(next_job, txl.address_of(clc_response[0]))
                    mk.give(clc_empty_l, 0, at=(0,), owns=R(clc_response[:]))
                with txl.if_(next_job == txl.uint32(4294967295)):
                    with txl.then_():
                        txl.assign(self.valid, 0)
                    with txl.else_():
                        txl.assign(self.block_idx, txl.cast(next_job, "int32"))
                self.epoch.advance()

        def initialize_protocol():
            with txl.if_(warp_idx == 1):
                with txl.then_():
                    with txl.if_(txl.cuda.elect_sync()):
                        with txl.then_():
                            for init_bar, arrive_count in (
                                (q_full, 1),
                                (tq_ready, 1),
                                (q_consumed, 1),
                                (q_released, 1),
                                (t_out_empty, 256),
                                (p_empty, 256),
                                (umma_ready, 1),
                                (softmax_ready, 1),
                                (so_full, 256),
                                (li_full, 64),
                                (li_empty, 128),
                                (clc_response_ready, 1),
                                (clc_empty, 539),
                                # One elected arrival from each WG0 warp in both CTAs.
                                (tq_consumed, 8),
                            ):
                                with txl.unroll(1) as i:
                                    txl.ptx["mbarrier.init.shared.b64"](
                                        txl.cuda.cvta_generic_to_shared(
                                            txl.address_of(init_bar.buf[i])
                                        ),
                                        txl.uint32(arrive_count),
                                    )
                            txl.ptx["fence.mbarrier_init.release.cluster"]()
                with txl.else_():
                    with txl.if_(warp_idx == 2):
                        with txl.then_():
                            txl.ptx["tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32"](
                                txl.cuda.cvta_generic_to_shared(txl.address_of(tmem_start_addr[0])),
                                txl.uint32(512),
                            )
                            allocated_tmem_addr = txl.local_scalar("uint32")
                            txl.ptx.ld.shared.u32(allocated_tmem_addr, tmem_start_addr.ptr_to([0]))
                            txl.cuda.trap_when_assert_failed(allocated_tmem_addr == txl.uint32(0))
                            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned"]()
                        with txl.else_():
                            with txl.if_(warp_idx == 3), txl.then_():
                                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                    with txl.unroll(4) as init_stage:
                                        txl.ptx["mbarrier.init.shared.b64"](
                                            txl.cuda.cvta_generic_to_shared(
                                                txl.address_of(k_ready.buf[init_stage])
                                            ),
                                            txl.uint32(1),
                                        )
                                        txl.ptx["mbarrier.init.shared.b64"](
                                            txl.cuda.cvta_generic_to_shared(
                                                txl.address_of(k_empty.buf[init_stage])
                                            ),
                                            txl.uint32(1),
                                        )
                                    with txl.unroll(4) as init_stage:
                                        txl.ptx["mbarrier.init.shared.b64"](
                                            txl.cuda.cvta_generic_to_shared(
                                                txl.address_of(valid_full.buf[init_stage])
                                            ),
                                            txl.uint32(8),
                                        )
                                        txl.ptx["mbarrier.init.shared.b64"](
                                            txl.cuda.cvta_generic_to_shared(
                                                txl.address_of(valid_empty.buf[init_stage])
                                            ),
                                            txl.uint32(128),
                                        )
                                    txl.ptx["fence.mbarrier_init.release.cluster"]()
            txl.cuda.cluster_sync()

        initialize_protocol()

        # The launch's gives of the pre-completed first phases (records/flashmla_sparse_prefill_head128_small_topk_phase1/plan.md): on CTA 0's barrier for the pair's Tensor
        # Memory, on each CTA's own barrier for its shared memory.
        leader = cta_idx == 0
        mk.give(tq_ready_l, 0, at=(0, 1), owns=tm(256, 128, group=True, active=leader), completion="init")
        mk.give(t_out_empty_l, 0, at=(0, 1), owns=tm(0, 256, group=True, active=leader), completion="init")
        mk.give(p_empty_l, 0, at=(0, 1), owns=tm(384, 64, group=True, active=leader), completion="init")
        mk.give(softmax_ready_l, 0, at=(0, 1), owns=W(s_smem_gemm[0:64, 0:64]), completion="init")
        mk.give(clc_empty_l, 0, at=(0, 1), owns=W(clc_response[:], ctas=(0, 2)), completion="init")
        mk.give(li_empty_l, 0, at=(0, 1), owns=W(rowwise_li_buf[0:64]), completion="init")
        for init_stage in range(4):
            mk.give(k_empty_l, init_stage, at=(init_stage, 1), owns=kv_slot(init_stage), completion="init")
            mk.give(valid_empty_l, init_stage, at=(init_stage, 1), owns=W(is_k_valid[init_stage, 0:8]),
                    completion="init")

        def store_output(
            output_epoch,
            q_epoch,
            tensor_map,
            s_q_idx,
            signal_q_consumed: txl.constexpr,
            launch_dependents: txl.constexpr,
        ):
          with mk.task("query_output", 0):
            scale_read = R(rowwise_li_buf[idx_in_warpgroup % 64:idx_in_warpgroup % 64 + 1])
            mk.take(li_full_l, 0, at=(0, output_epoch), owns=scale_read)
            output_scale = txl.local_scalar("float32")
            txl.ptx.ld.shared.f32(output_scale, rowwise_li_buf.ptr_to([idx_in_warpgroup % 64]))
            mk.give(li_empty_l, 0, at=(0,), owns=scale_read)
            # Port: the take's tcgen05.fence::after_thread_sync before the O loads (records/flashmla_sparse_prefill_head128_small_topk_phase1/plan.md).
            mk.take(q_released_l, 0, at=(0, output_epoch), owns=tm(0, 256, warp=warp_idx))
            txl.ptx.tcgen05.fence__after_thread_sync()
            if launch_dependents:
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    txl.ptx["griddepcontrol.launch_dependents"]()

            output_storage = txl.alloc_local((64,))
            bf16_storage = txl.alloc_local((32,), "uint32")
            q_smem_win = q_smem.view(64, 2, 256).view(2, 64, 256).view(128, 256)
            with txl.unroll(4) as epi_k:
                local_storage = output_storage
                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x64.b32"](
                    *[local_storage[i] for i in range(64)],
                    txl.cuda.get_tmem_addr(txl.uint32(0), 0, epi_k * 64),
                )
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                with txl.if_(epi_k == 0), txl.then_():
                    if signal_q_consumed:
                        mk.take(q_consumed_l, 0, at=(0, q_epoch), owns=output_rows())
                    else:
                        # The final drain: the rows came from the drained store; this generation was taken.
                        mk.take(q_consumed_l, 0, at=(0, q_epoch), owns=())
                    txl.ptx["fence.proxy.async.shared::cta"]()
                    if signal_q_consumed:
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(tq_consumed_l, 0, at=(0,), owns=(), completion="thread")
                with txl.if_(epi_k == 3), txl.then_():
                    # Port: the last O loads are fenced before the arrival (records/flashmla_sparse_prefill_head128_small_topk_phase1/plan.md).
                    txl.ptx["tcgen05.fence::before_thread_sync"]()
                    mk.give(t_out_empty_l, 0, at=(0,), owns=tm(0, 256, warp=warp_idx))

                scaled = output_storage
                unscaled = output_storage
                for f in range(32):
                    packed_values = txl.local_scalar("uint64")
                    packed_scale = txl.local_scalar("uint64")
                    txl.ptx.mov.b64(packed_values, unscaled[f * 2], unscaled[f * 2 + 1])
                    txl.ptx.mov.b64(packed_scale, output_scale, output_scale)
                    txl.ptx["mul.rz.ftz.f32x2"](packed_values, packed_values, packed_scale)
                    txl.ptx.mov.b64(scaled[f * 2], scaled[f * 2 + 1], packed_values)

                bf16_words = bf16_storage
                scaled_for_convert = output_storage
                for f in range(32):
                    txl.ptx.cvt.rn.bf16x2.f32(
                        bf16_words[f], scaled_for_convert[f * 2 + 1], scaled_for_convert[f * 2]
                    )

                r_words = bf16_storage
                for f in range(8):
                    s_off: txl.int32 = (
                        idx_in_warpgroup // 64 * 16384
                        + epi_k % 4 * 4096
                        + idx_in_warpgroup % 64 * 64
                        + txl.bitwise_xor(
                            f * 8,
                            txl.shift_left(
                                txl.bitwise_and(
                                    idx_in_warpgroup // 64 * 256
                                    + epi_k % 4 * 64
                                    + idx_in_warpgroup % 64,
                                    7,
                                ),
                                3,
                            ),
                        )
                    )
                    s_ptr = txl.ptr_byte_offset(
                        txl.address_of(q_smem_win[0, 0]),
                        s_off * BF16_BYTES,
                        ty=txl.Ptr("bfloat16", (txl.address_of(q_smem_win[0, 0])).ty.scope),
                    )
                    r_w: txl.int32 = f * 4
                    txl.ptx["st.shared.v4.u32"](
                        txl.cuda.cvta_generic_to_shared(s_ptr),
                        r_words[r_w],
                        r_words[r_w + 1],
                        r_words[r_w + 2],
                        r_words[r_w + 3],
                    )

            txl.ptx["fence.proxy.async.shared::cta"]()
            storer = (warp_idx == 0) & (lane_idx == 0)
            txl.ptx.bar.sync(txl.cast(0, "uint32"), txl.uint32(128))
            with txl.if_(warp_idx == 0), txl.then_():
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    box = W((tensor_map, (0, 64), (cta_idx * 64, cta_idx * 64 + 64), (0, 8), (s_q_idx, s_q_idx + 1)))
                    mk.take(launcher, s_q_idx, owns=box)
                    mk.permission.collect(stored_boxes, box)
                    txl.ptx["cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group"](
                        txl.reinterpret(txl.address_of(tensor_map), ty=txl.handle().ty),
                        0,
                        cta_idx * 64,
                        0,
                        s_q_idx,
                        txl.cuda.cvta_generic_to_shared(q_smem.ptr_to([0, 0])),
                    )
                txl.ptx["cp.async.bulk.commit_group"]()
                if launch_dependents:
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        # Port: the last stores complete before the output returns to the launch (records/flashmla_sparse_prefill_head128_small_topk_phase1/plan.md).
                        txl.ptx["cp.async.bulk.wait_group"](0)
                        mk.give(launcher, 0, owns=stored_boxes)
                        mk.give(launcher, 1, owns=q_all())

        def q_load_output():
            q_o_token = iket_range("h128-small-q-load-output")
            jobs = CLCJobScheduler()
            last_valid = txl.local_scalar("int32", init=0)
            last_s_q_idx = txl.local_scalar("int32", init=0)
            with txl.while_(jobs.valid != 0):
                wg0_s_q_idx = jobs.block_idx // 2
                previous_epoch = txl.bitwise_xor(jobs.epoch.phase, 1)
                with txl.if_(warp_idx == 0), txl.then_():
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        with mk.task("query_output", 0):
                            txl.ptx["cp.async.bulk.wait_group"](0)
                            q_source = R((q_tma_tensormap, (0, 64), (cta_idx * 64, cta_idx * 64 + 64), (0, 2), (0, 4),
                                          (wg0_s_q_idx, wg0_s_q_idx + 1)))
                            mk.take(launcher, wg0_s_q_idx, owns=q_source)
                            # The first Q load writes staging nobody wrote before; later ones hold it already.
                            mk.take(launcher, 1, owns=q_all(active=last_valid == 0))
                            buffer_17 = txl.local_scalar("uint64")
                            txl.ptx["mapa.u64"](buffer_17, txl.address_of(q_full.buf[0]), txl.uint32(0))
                            txl.ptx[
                                "cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                            ](
                                txl.cuda.cvta_generic_to_shared(q_smem.ptr_to([0, 0])),
                                txl.reinterpret(txl.address_of(q_tma_tensormap), ty=txl.handle().ty),
                                0,
                                cta_idx * 64,
                                0,
                                0,
                                jobs.block_idx // 2,
                                txl.cuda.cvta_generic_to_shared(
                                    txl.reinterpret(buffer_17, ty=txl.handle().ty)
                                ),
                                txl.uint64(1364590687093260288),
                            )
                            mk.give(q_full_l, 0, at=(0,), owns=q_all(), completion="target")
                        with txl.if_(cta_idx == 0), txl.then_():
                            # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                            # belong to different Tile occurrences).
                            with mk.task("copy_query_arrive", wg0_s_q_idx):
                                # Do not republish tQ-full until both CTAs consumed its prior phase.
                                with txl.if_(last_valid != 0), txl.then_():
                                    mk.take(tq_consumed_l, 0, at=(0, previous_epoch), owns=())
                                mk.give(q_full_l, 0, at=(0,), owns=(), completion="target", tx=131072)
                            with mk.task("copy_query", wg0_s_q_idx):
                                mk.take(q_full_l, 0, at=(0, jobs.epoch.phase), owns=q_all(group=True))
                                mk.take(tq_ready_l, 0, at=(0, previous_epoch), owns=tm(256, 128, group=True))
                                txl.ptx["tcgen05.fence::after_thread_sync"]()
                                cp_desc = txl.local_scalar("uint64")
                                txl.cuda.tcgen05.encode_matrix_descriptor(
                                    cp_desc.source.data,
                                    txl.reinterpret(txl.uint64(0), ty=txl.handle().ty),
                                    1,
                                    64,
                                    3,
                                )
                                with txl.unroll(16) as flat:
                                    txl.ptx["tcgen05.cp.cta_group::2.128x256b"](
                                        txl.cast(256 + (flat % 4 * 32 + flat // 4 % 4 * 8), "uint32"),
                                        txl.bitwise_or(
                                            txl.bitwise_and(
                                                cp_desc, txl.bitwise_not(txl.uint64(16383))
                                            ),
                                            txl.cast(
                                                txl.bitwise_and(
                                                    txl.shift_right(
                                                        txl.cuda.cvta_generic_to_shared(
                                                            txl.ptr_byte_offset(
                                                                q_smem.ptr_to([0, 0]),
                                                                (flat % 4 * 1024 + flat // 4 % 4 * 2)
                                                                * 16,
                                                                ty=txl.Ptr(
                                                                    "bfloat16",
                                                                    (q_smem.ptr_to([0, 0])).ty.scope,
                                                                ),
                                                            )
                                                        ),
                                                        txl.uint32(4),
                                                    ),
                                                    txl.uint32(16383),
                                                ),
                                                "uint64",
                                            ),
                                        ),
                                    )
                                mk.give(q_consumed_l, 0, at=(0,), owns=(q_all(group=True),) + tm(256, 128, group=True),
                                        completion="tcgen05")
                with txl.if_(last_valid != 0):
                    with txl.then_():
                        store_output(
                            previous_epoch,
                            jobs.epoch.phase,
                            out_tensormap_1,
                            last_s_q_idx,
                            signal_q_consumed=True,
                            launch_dependents=False,
                        )
                    with txl.else_():
                        with mk.task("query_output", 0):
                            # The first query: warp 0's storing lane keeps Q's staging for the next Q load.
                            mk.take(q_consumed_l, 0, at=(0, jobs.epoch.phase),
                                    owns=q_all(active=(warp_idx == 0) & (lane_idx == 0)))
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                mk.give(tq_consumed_l, 0, at=(0,), owns=(), completion="thread")
                txl.assign(last_valid, 1)
                txl.assign(last_s_q_idx, wg0_s_q_idx)
                jobs.advance()
            with txl.if_(last_valid != 0), txl.then_():
                last_epoch = txl.bitwise_xor(jobs.epoch.phase, 1)
                with txl.if_(warp_idx == 0), txl.then_():
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        with mk.task("query_output", 0):
                            txl.ptx["cp.async.bulk.wait_group"](0)
                with mk.task("query_output", 0):
                    storer = (warp_idx == 0) & (lane_idx == 0)
                    txl.ptx.bar.sync(txl.cast(0, "uint32"), txl.uint32(128))
                store_output(
                    last_epoch,
                    last_epoch,
                    out_tensormap,
                    last_s_q_idx,
                    signal_q_consumed=False,
                    launch_dependents=True,
                )
            # Port: the deallocation moves after the final cluster_sync (records/flashmla_sparse_prefill_head128_small_topk_phase1/plan.md).
            txl.cuda.iket.range_end(q_o_token[0])

        def kv_gather():
            kv_gather_token = iket_range("h128-small-kv-load")
            wg1_warp_idx = thread_idx // 32 - 4
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                jobs = CLCJobScheduler()
                k_pipe = txl.PipelineState(4, phase=0)
                with txl.while_(jobs.valid != 0):
                    with mk.task("gather_kv", 0):
                        wg1_s_q_idx = jobs.block_idx // 2
                        wg1_topk_len = txl.local_scalar("int32", init=topk)
                        with txl.if_(have_topk_length), txl.then_():
                            load_topk_length(wg1_topk_len, wg1_s_q_idx)
                        wg1_num_k_blocks = txl.max((wg1_topk_len + 64 - 1) // 64, 1)
                        wg1_g_indices_base = wg1_s_q_idx * stride_indices_s_q
                        with txl.serial(wg1_num_k_blocks, unroll=False) as k:
                            reads = tuple(R(indices[wg1_g_indices_base + k * 64 + r * 32 + wg1_warp_idx * 8:
                                                    wg1_g_indices_base + k * 64 + r * 32 + wg1_warp_idx * 8 + 8])
                                          for r in range(2))
                            mk.take(launcher, reader_id, owns=reads)
                            cur_indices = txl.alloc_local((16,), "int32")
                            with txl.unroll(2) as local_row:
                                row = local_row * 32 + wg1_warp_idx * 8
                                row_base = wg1_g_indices_base + k * 64 + row
                                buffer_13 = txl.decl_tensor(
                                    (16,), "int32", data=cur_indices.data, scope="local"
                                )
                                buffer_14 = buffer_13.view("uint32")
                                txl.ptx["ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v8.u32"](
                                    *[buffer_14[local_row * 8 + i] for i in range(8)],
                                    txl.address_of(indices[row_base]),
                                )
                            mk.take(k_empty_l, k_pipe.stage, at=(k_pipe.stage, txl.bitwise_xor(k_pipe.phase, 1)),
                                    owns=kv_piece(k_pipe.stage, wg1_warp_idx))
                            # The gathered rows' source windows stay with this lane (it never observes the copies).
                            mk.take(launcher, reader_id, owns=gather_source(cur_indices))
                            # Port (records/flashmla_sparse_prefill_head128_small_topk_phase1/plan.md): the stage's arm, which the source's MMA thread made before its wait, by the
                            # leader's first loader warp before its copies; the MMA only waits (a give and its take
                            # belong to different Tile occurrences).
                            with txl.if_(txl.And(cta_idx == 0, wg1_warp_idx == 0)), txl.then_():
                                mk.give(k_ready_l, k_pipe.stage, at=(k_pipe.stage,), owns=(), completion="target",
                                        tx=65536)
                            src_col = cta_idx * 256
                            with txl.unroll(4) as row_group:
                                with txl.unroll(4) as col_atom:
                                    buffer_16 = txl.local_scalar("uint64")
                                    txl.ptx["mapa.u64"](
                                        buffer_16,
                                        txl.address_of(k_ready.buf[k_pipe.stage]),
                                        txl.uint32(0),
                                    )
                                    kv_dst_offset = (
                                        k_pipe.stage * 16384
                                        + wg1_warp_idx * 512
                                        + row_group // 2 * 2048
                                        + row_group % 2 * 256
                                        + col_atom * 4096
                                    ) * BF16_BYTES
                                    txl.ptx[
                                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                                    ](
                                        txl.cuda.cvta_generic_to_shared(
                                            txl.ptr_byte_offset(
                                                txl.address_of(k_smem[0, 0]),
                                                kv_dst_offset,
                                                ty=txl.Ptr(
                                                    "bfloat16", (txl.address_of(k_smem[0, 0])).ty.scope
                                                ),
                                            )
                                        ),
                                        txl.reinterpret(
                                            txl.address_of(kv_tma_tensormap), ty=txl.handle().ty
                                        ),
                                        src_col + col_atom * 64,
                                        cur_indices[row_group * 4],
                                        cur_indices[row_group * 4 + 1],
                                        cur_indices[row_group * 4 + 2],
                                        cur_indices[row_group * 4 + 3],
                                        txl.cuda.cvta_generic_to_shared(
                                            txl.reinterpret(buffer_16, ty=txl.handle().ty)
                                        ),
                                        txl.uint64(1508705875169116160),
                                    )
                            mk.give(k_ready_l, k_pipe.stage, at=(k_pipe.stage,), owns=kv_piece(k_pipe.stage, wg1_warp_idx),
                                    completion="target")
                            mk.give(launcher, reader_id, owns=reads)
                            k_pipe.advance()
                    jobs.advance()
            txl.cuda.iket.range_end(kv_gather_token[0])

        def producer_role(role: txl.constexpr):
            with txl.if_(role == 0):
                with txl.then_():
                    mma_token = iket_range("h128-small-qk-pv-issue")
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        jobs = CLCJobScheduler()
                        k_pipe = txl.PipelineState(4, phase=0)
                        with txl.while_(jobs.valid != 0):
                            with mk.task("attention_mma", 0):
                                umma_s_q_idx = jobs.block_idx // 2
                                umma_topk_len = txl.local_scalar("int32", init=topk)
                                with txl.if_(have_topk_length), txl.then_():
                                    load_topk_length(umma_topk_len, umma_s_q_idx)
                                umma_num_k_blocks = txl.max((umma_topk_len + 64 - 1) // 64, 1)
                                mk.take(q_consumed_l, 0, at=(0, jobs.epoch.phase), owns=tm(256, 128, group=True))
                                with txl.serial(umma_num_k_blocks + 1, unroll=False) as k:
                                    with txl.if_(k < umma_num_k_blocks), txl.then_():
                                        mk.take(p_empty_l, 0, at=(0, txl.bitwise_xor(txl.bitwise_and(k_pipe.stage, 1), 1)),
                                                owns=tm(384, 64, group=True))
                                        mk.take(k_ready_l, k_pipe.stage, at=(k_pipe.stage, k_pipe.phase),
                                                owns=kv_slot(k_pipe.stage, group=True))
                                        txl.ptx["tcgen05.fence::after_thread_sync"]()
                                        qk_accumulate = txl.local_scalar("uint32", init=txl.uint32(0))
                                        descB_local = txl.local_scalar("uint64")
                                        txl.cuda.tcgen05.encode_matrix_descriptor(
                                            txl.address_of(descB_local),
                                            txl.address_of(k_smem_gemm[0, 0, 0]),
                                            512,
                                            64,
                                            3,
                                        )
                                        with txl.unroll(1) as mi:
                                            with txl.unroll(1) as ni:
                                                with txl.unroll(16) as ki:
                                                    descB_off = txl.local_scalar("uint64")
                                                    _add_smem_desc_offset(
                                                        descB_off,
                                                        descB_local,
                                                        (
                                                            ki // 1024 * 16384
                                                            + ni * 16384
                                                            + k_pipe.stage * 16384
                                                            + ki % 16 // 4 * 4096
                                                            + ki % 1024 // 16 * 64
                                                            + ki % 4 * 16
                                                        )
                                                        // 8,
                                                    )
                                                    txl.ptx["tcgen05.mma.cta_group::2.kind::f16"](
                                                        txl.cast(ni * 64 + 384, "uint32"),
                                                        txl.cast(ki * 8 + 256, "uint32"),
                                                        descB_off,
                                                        txl.uint32(136316048),
                                                        txl.uint32(0),
                                                        txl.uint32(0),
                                                        txl.uint32(0),
                                                        txl.uint32(0),
                                                        txl.uint32(0),
                                                        txl.uint32(0),
                                                        txl.uint32(0),
                                                        txl.uint32(0),
                                                        txl.Or(
                                                            ki != 0, txl.cast(qk_accumulate, "bool")
                                                        ),
                                                    )
                                        txl.assign(qk_accumulate, txl.uint32(1))
                                        mk.give(umma_ready_l, 0, at=(0,), owns=tm(384, 64, group=True), completion="tcgen05")
                                        with txl.if_(k == umma_num_k_blocks - 1), txl.then_():
                                            mk.give(tq_ready_l, 0, at=(0,), owns=tm(256, 128, group=True),
                                                    completion="tcgen05")
                                    with txl.if_(k > 0), txl.then_():
                                        prev_k = k - 1
                                        prev_buf = (k_pipe.stage + 3) % 4
                                        prev_s_o_phase = txl.bitwise_and(prev_buf, 1)
                                        mk.take(so_full_l, 0, at=(0, txl.bitwise_xor(prev_s_o_phase, 0)),
                                                owns=(s_all(),) + tm(0, 256, group=True, active=prev_k > 0))
                                        with txl.if_(prev_k == 0), txl.then_():
                                            mk.take(t_out_empty_l, 0, at=(0, txl.bitwise_xor(jobs.epoch.phase, 1)),
                                                    owns=tm(0, 256, group=True))
                                        txl.ptx["tcgen05.fence::after_thread_sync"]()
                                        o_accumulate = txl.local_scalar(
                                            "uint32",
                                            init=txl.if_then_else(
                                                prev_k == 0, txl.uint32(0), txl.uint32(1)
                                            ),
                                        )
                                        # The two PV MMA issues differ only in the N-half they accumulate
                                        # into and the matching 8KB descB offset.
                                        for n_half, b_half in ((0, 0), (128, 8192)):
                                            descB_local = txl.local_scalar("uint64")
                                            txl.cuda.tcgen05.encode_matrix_descriptor(
                                                txl.address_of(descB_local),
                                                txl.address_of(k_smem_gemm[0, 0, 0]),
                                                512,
                                                64,
                                                3,
                                            )
                                            descA_local = txl.local_scalar("uint64")
                                            txl.cuda.tcgen05.encode_matrix_descriptor(
                                                txl.address_of(descA_local),
                                                txl.address_of(s_smem_gemm[0, 0]),
                                                64,
                                                8,
                                                0,
                                            )
                                            with txl.unroll(1) as mi:
                                                with txl.unroll(1) as ni:
                                                    with txl.unroll(4) as ki:
                                                        # `if` guards keep the first half free of `+ 0` terms.
                                                        n_acc = ni * 128
                                                        if n_half:
                                                            n_acc = n_acc + n_half
                                                        b_off = (
                                                            (ki * 16 + ni) // 64 * 16384
                                                            + prev_buf * 16384
                                                            + (ki * 16 + ni) % 64 * 64
                                                        )
                                                        if b_half:
                                                            b_off = b_off + b_half
                                                        descA_off = txl.local_scalar("uint64")
                                                        _add_smem_desc_offset(
                                                            descA_off,
                                                            descA_local,
                                                            (ki % 4 * 1024 + mi * 512 + ki // 4 * 8)
                                                            // 8,
                                                        )
                                                        descB_off = txl.local_scalar("uint64")
                                                        _add_smem_desc_offset(
                                                            descB_off, descB_local, b_off // 8
                                                        )
                                                        txl.ptx["tcgen05.mma.cta_group::2.kind::f16"](
                                                            txl.cast(n_acc, "uint32"),
                                                            descA_off,
                                                            descB_off,
                                                            txl.uint32(138478736),
                                                            txl.uint32(0),
                                                            txl.uint32(0),
                                                            txl.uint32(0),
                                                            txl.uint32(0),
                                                            txl.uint32(0),
                                                            txl.uint32(0),
                                                            txl.uint32(0),
                                                            txl.uint32(0),
                                                            txl.Or(
                                                                ki != 0, txl.cast(o_accumulate, "bool")
                                                            ),
                                                        )
                                        txl.assign(o_accumulate, txl.uint32(1))
                                        mk.give(softmax_ready_l, 0, at=(0,),
                                                owns=(s_all(),) + tm(0, 256, group=True, active=k < umma_num_k_blocks),
                                                completion="tcgen05")
                                        mk.give(k_empty_l, prev_buf, at=(prev_buf,), owns=kv_slot(prev_buf, group=True),
                                                completion="tcgen05")
                                    with txl.if_(k != umma_num_k_blocks), txl.then_():
                                        k_pipe.advance()
                                txl.ptx["tcgen05.fence::before_thread_sync"]()
                                mk.give(q_released_l, 0, at=(0,), owns=tm(0, 256, group=True), completion="tcgen05")
                            jobs.advance()
                    txl.cuda.iket.range_end(mma_token[0])
                with txl.else_():
                    with txl.if_(role == 1):
                        with txl.then_():
                            valid_mask_token = iket_range("h128-small-valid-mask")
                            with txl.if_(lane_idx < 8), txl.then_():
                                lane_indices = txl.alloc_local((8,), "int32")
                                jobs = CLCJobScheduler()
                                index_pipe = txl.PipelineState(4, phase=0)
                                with txl.while_(jobs.valid != 0):
                                    with mk.task("mask", 0):
                                        valid_s_q_idx = jobs.block_idx // 2
                                        valid_topk_len = txl.local_scalar("int32", init=topk)
                                        with txl.if_(have_topk_length), txl.then_():
                                            load_topk_length(valid_topk_len, valid_s_q_idx)
                                        valid_num_k_blocks = txl.max((valid_topk_len + 64 - 1) // 64, 1)
                                        valid_g_indices_base = valid_s_q_idx * stride_indices_s_q
                                        with txl.serial(valid_num_k_blocks, unroll=False) as k:
                                            row_base = valid_g_indices_base + k * 64 + lane_idx * 8
                                            index_read = R(indices[row_base:row_base + 8])
                                            mk.take(launcher, reader_id, owns=index_read)
                                            buffer_13 = txl.decl_tensor(
                                                (8,), "int32", data=lane_indices.data, scope="local"
                                            )
                                            buffer_14 = buffer_13.view("uint32")
                                            txl.ptx[
                                                "ld.global.nc.L1::no_allocate.L2::evict_normal.L2::256B.v8.u32"
                                            ](
                                                *[buffer_14[i] for i in range(8)],
                                                txl.address_of(indices[row_base]),
                                            )
                                            abs_pos_start = k * 64

                                            def valid_bit(j, bit):
                                                # j == 0 keeps the bare base so the emitted expression matches the
                                                # other seven lanes' `base + j` form without a folded `+ 0`.
                                                pos = abs_pos_start + lane_idx * 8
                                                if j:
                                                    pos = pos + j
                                                return txl.Select(
                                                    txl.bitwise_and(
                                                        txl.bitwise_and(
                                                            lane_indices[j] >= 0, lane_indices[j] < s_kv
                                                        ),
                                                        pos < valid_topk_len,
                                                    ),
                                                    bit,
                                                    0,
                                                )

                                            # Balanced pairwise reduction: reproduces the hand-written or-tree shape.
                                            terms = [valid_bit(j, 1 << j) for j in range(8)]
                                            while len(terms) > 1:
                                                terms = [
                                                    txl.bitwise_or(terms[j], terms[j + 1])
                                                    for j in range(0, len(terms), 2)
                                                ]
                                            mask = txl.cast(terms[0], "int8")
                                            mask_byte = W(is_k_valid[index_pipe.stage, lane_idx:lane_idx + 1])
                                            mk.take(valid_empty_l, index_pipe.stage,
                                                    at=(index_pipe.stage, txl.bitwise_xor(index_pipe.phase, 1)),
                                                    owns=mask_byte)
                                            txl.ptx.st.shared.b8(
                                                is_k_valid.ptr_to([index_pipe.stage, lane_idx]),
                                                txl.reinterpret(mask, ty="uint8"),
                                            )
                                            mk.give(valid_full_l, index_pipe.stage, at=(index_pipe.stage,), owns=mask_byte)
                                            mk.give(launcher, reader_id, owns=index_read)
                                            index_pipe.advance()
                                    jobs.advance()
                            txl.cuda.iket.range_end(valid_mask_token[0])
                        with txl.else_():
                            with txl.if_(role >= 2), txl.then_():
                                clc_token = txl.alloc_local((1,), "uint32")
                                txl.assign(
                                    clc_token[0], txl.cuda.iket.sentinel_token("h128-small-clc")
                                )
                                with txl.if_(role == 2), txl.then_():
                                    txl.assign(
                                        clc_token[0], txl.cuda.iket.range_start("h128-small-clc")
                                    )
                                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                    with txl.if_(role == 2), txl.then_():
                                        jobs = CLCJobScheduler()
                                        with txl.while_(jobs.valid != 0):
                                            jobs.issue_cancel()
                                            jobs.advance()
                                txl.cuda.iket.range_end(clc_token[0])

        def softmax():
            softmax_token = iket_range("h128-small-softmax")
            local_warp_idx = warp_idx - 12
            jobs = CLCJobScheduler()
            index_pipe = txl.PipelineState(4, phase=0)
            # Each thread's exchange slots and maximum cell, and for threads >= 64 their own row-sum cell, from the
            # launch; they rotate through the pair and row-sum barriers (records/flashmla_sparse_prefill_head128_small_topk_phase1/plan.md).
            peer_max = W(rowwise_max_buf[txl.bitwise_xor(idx_in_warpgroup, 64):txl.bitwise_xor(idx_in_warpgroup, 64) + 1])
            own_max = W(rowwise_max_buf[idx_in_warpgroup:idx_in_warpgroup + 1])
            upper = idx_in_warpgroup >= 64
            own_li_kept = W(rowwise_li_buf[idx_in_warpgroup:idx_in_warpgroup + txl.if_then_else(upper, 1, 0)])
            with mk.task("softmax", 0):
                mk.take(launcher, reader_id, owns=exchange_slots(txl.bitwise_xor(local_warp_idx, 2)) + (peer_max, own_li_kept))
            with txl.while_(jobs.valid != 0):
                with mk.task("softmax", 0):
                    wg3_s_q_idx = jobs.block_idx // 2
                    wg3_topk_len = txl.local_scalar("int32", init=topk)
                    with txl.if_(have_topk_length), txl.then_():
                        load_topk_length(wg3_topk_len, wg3_s_q_idx)
                    wg3_num_k_blocks = txl.max((wg3_topk_len + 64 - 1) // 64, 1)
                    mi = txl.local_scalar(
                        "float32", init=txl.float32(-1000000000000000019884624838656.0)
                    )
                    li = txl.local_scalar("float32", init=txl.float32(0.0))
                    real_mi = txl.local_scalar("float32", init=txl.float32("-inf"))
                    scale_pair = txl.local_scalar(
                        "uint64",
                        init=txl.cuda.make_float2(
                            txl.float32(sm_scale_div_log2), txl.float32(sm_scale_div_log2)
                        ),
                    )
                    with txl.serial(wg3_num_k_blocks, unroll=False) as k:
                        mk.take(valid_full_l, index_pipe.stage, at=(index_pipe.stage, index_pipe.phase),
                                owns=valid_word(index_pipe.stage, local_warp_idx))
                        p = txl.alloc_local((32,), "uint32")
                        p_peer = txl.alloc_local((32,), "uint32")
                        mk.take(umma_ready_l, 0, at=(0, txl.bitwise_and(index_pipe.stage, 1)),
                                owns=tm(384, 64, warp=local_warp_idx))
                        txl.ptx["tcgen05.fence::after_thread_sync"]()
                        with txl.if_(local_warp_idx < 2):
                            with txl.then_():
                                local_storage = p
                                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                                    *[local_storage[i] for i in range(32)], txl.uint32(384)
                                )
                                local_storage_1 = p_peer
                                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                                    *[local_storage_1[i] for i in range(32)],
                                    txl.cuda.get_tmem_addr(txl.uint32(384), 0, 32),
                                )
                            with txl.else_():
                                local_storage = p_peer
                                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                                    *[local_storage[i] for i in range(32)], txl.uint32(384)
                                )
                                local_storage_1 = p
                                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                                    *[local_storage_1[i] for i in range(32)],
                                    txl.cuda.get_tmem_addr(txl.uint32(384), 0, 32),
                                )
                        txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                        txl.ptx["tcgen05.fence::before_thread_sync"]()
                        mk.give(p_empty_l, 0, at=(0,), owns=tm(384, 64, warp=local_warp_idx))
                        valid_word_offset = txl.if_then_else(local_warp_idx >= 2, 1, 0)
                        buffer_18 = txl.decl_tensor(
                            (4, 2), "uint32", data=is_k_valid.data, scope="shared.dyn", align=16
                        )
                        is_k_valid_u32 = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.u32(
                            is_k_valid_u32, buffer_18.ptr_to([index_pipe.stage, valid_word_offset])
                        )
                        with txl.unroll(32) as p_i:
                            invalid_p_predicate = txl.bitwise_and(
                                txl.shift_right(is_k_valid_u32, txl.cast(p_i, "uint32")), txl.uint32(1)
                            ) == txl.uint32(0)
                            txl.ptx.mov.b32(
                                p[p_i],
                                txl.if_then_else(invalid_p_predicate, txl.uint32(4286578688), p[p_i]),
                            )
                        sum_pair0 = txl.local_scalar("uint64")
                        sum_pair1 = txl.local_scalar("uint64")
                        with txl.unroll(8) as exchange_i:
                            exchange_offset: txl.int32 = exchange_i * 32 * 4 + lane_idx * 4
                            p_peer_offset = exchange_i * 4
                            txl.ptx["st.shared.v4.u32"](
                                txl.cuda.cvta_generic_to_shared(
                                    txl.address_of(
                                        p_exchange[txl.bitwise_xor(local_warp_idx, 2), exchange_offset]
                                    )
                                ),
                                p_peer[p_peer_offset],
                                p_peer[p_peer_offset + 1],
                                p_peer[p_peer_offset + 2],
                                p_peer[p_peer_offset + 3],
                            )
                        pair_bar = 2 + txl.bitwise_and(local_warp_idx, 1)
                        pair_round = wg3_s_q_idx * (topk // 64 * 2) + k * 2
                        first_block = k == 0
                        li_peer_lo = (idx_in_warpgroup + 64) % 128
                        txl.ptx.bar.sync(txl.cast(pair_bar, "uint32"), txl.uint32(64))
                        with txl.unroll(8) as exchange_i:
                            exchange_offset: txl.int32 = exchange_i * 32 * 4 + lane_idx * 4
                            p_exchange_tmp = txl.alloc_local((4,), "uint32")
                            txl.ptx["ld.shared.v4.u32"](
                                p_exchange_tmp[0],
                                p_exchange_tmp[1],
                                p_exchange_tmp[2],
                                p_exchange_tmp[3],
                                txl.cuda.cvta_generic_to_shared(
                                    txl.address_of(p_exchange[local_warp_idx, exchange_offset])
                                ),
                            )
                            p_pair0 = txl.cuda.make_float2(
                                txl.cuda.uint_as_float(p[exchange_i * 4]),
                                txl.cuda.uint_as_float(p[exchange_i * 4 + 1]),
                            )
                            peer_pair0 = txl.cuda.make_float2(
                                txl.cuda.uint_as_float(p_exchange_tmp[0]),
                                txl.cuda.uint_as_float(p_exchange_tmp[1]),
                            )
                            txl.ptx["add.rn.f32x2"](sum_pair0, p_pair0, peer_pair0)
                            txl.ptx.mov.b32(
                                p[exchange_i * 4], txl.cuda.float_as_uint(txl.cuda.float2_x(sum_pair0))
                            )
                            txl.ptx.mov.b32(
                                p[exchange_i * 4 + 1],
                                txl.cuda.float_as_uint(txl.cuda.float2_y(sum_pair0)),
                            )
                            p_pair1 = txl.cuda.make_float2(
                                txl.cuda.uint_as_float(p[exchange_i * 4 + 2]),
                                txl.cuda.uint_as_float(p[exchange_i * 4 + 3]),
                            )
                            peer_pair1 = txl.cuda.make_float2(
                                txl.cuda.uint_as_float(p_exchange_tmp[2]),
                                txl.cuda.uint_as_float(p_exchange_tmp[3]),
                            )
                            txl.ptx["add.rn.f32x2"](sum_pair1, p_pair1, peer_pair1)
                            txl.ptx.mov.b32(
                                p[exchange_i * 4 + 2],
                                txl.cuda.float_as_uint(txl.cuda.float2_x(sum_pair1)),
                            )
                            txl.ptx.mov.b32(
                                p[exchange_i * 4 + 3],
                                txl.cuda.float_as_uint(txl.cuda.float2_y(sum_pair1)),
                            )
                        cur_pi_max = txl.local_scalar("float32", init=txl.float32("-inf"))
                        with txl.unroll(32) as p_i:
                            txl.assign(cur_pi_max, txl.max(cur_pi_max, txl.cuda.uint_as_float(p[p_i])))
                        txl.assign(cur_pi_max, cur_pi_max * txl.float32(sm_scale_div_log2))
                        txl.ptx.st.shared.f32(rowwise_max_buf.ptr_to([idx_in_warpgroup]), cur_pi_max)
                        txl.ptx.bar.sync(txl.cast(pair_bar, "uint32"), txl.uint32(64))
                        peer_pi_max = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(
                            peer_pi_max, rowwise_max_buf.ptr_to([txl.bitwise_xor(idx_in_warpgroup, 64)])
                        )
                        txl.assign(cur_pi_max, txl.max(cur_pi_max, peer_pi_max))
                        txl.assign(real_mi, txl.max(real_mi, cur_pi_max))
                        should_scale_o = txl.local_scalar("uint32")
                        txl.ptx.vote_sync.any.pred(
                            should_scale_o, cur_pi_max - mi > txl.float32(6.0), txl.uint32(4294967295)
                        )
                        new_max = txl.local_scalar("float32")
                        scale_for_old = txl.local_scalar("float32")
                        with txl.if_(should_scale_o == txl.uint32(0)):
                            with txl.then_():
                                txl.assign(scale_for_old, txl.float32(1.0))
                                txl.assign(new_max, mi)
                            with txl.else_():
                                txl.assign(new_max, txl.max(cur_pi_max, mi))
                                txl.ptx["ex2.approx.ftz.f32"](scale_for_old, mi - new_max)
                        txl.assign(mi, new_max)
                        s_frag = txl.alloc_local((32,), "bfloat16")
                        s_pack = s_frag.view("uint32")
                        cur_sum_pair = txl.local_scalar(
                            "uint64", init=txl.cuda.make_float2(txl.float32(0.0), txl.float32(0.0))
                        )
                        neg_new_max_pair = txl.local_scalar(
                            "uint64",
                            init=txl.cuda.make_float2(
                                new_max * txl.float32(-1.0), new_max * txl.float32(-1.0)
                            ),
                        )
                        fma_pair = txl.local_scalar("uint64")
                        with txl.unroll(16) as s_i:
                            p_pair = txl.cuda.make_float2(
                                txl.cuda.uint_as_float(p[s_i * 2]),
                                txl.cuda.uint_as_float(p[s_i * 2 + 1]),
                            )
                            txl.ptx["fma.rn.f32x2"](fma_pair, p_pair, scale_pair, neg_new_max_pair)
                            s_x = txl.local_scalar("float32")
                            s_y = txl.local_scalar("float32")
                            txl.ptx["ex2.approx.ftz.f32"](s_x, txl.cuda.float2_x(fma_pair))
                            txl.ptx["ex2.approx.ftz.f32"](s_y, txl.cuda.float2_y(fma_pair))
                            s_pair = txl.cuda.make_float2(s_x, s_y)
                            txl.ptx["add.rn.f32x2"](cur_sum_pair, cur_sum_pair, s_pair)
                            txl.ptx.mov.b32(s_pack[s_i], txl.cuda.float22bfloat162_rn(s_x, s_y))
                        cur_sum = txl.cuda.float2_x(cur_sum_pair) + txl.cuda.float2_y(cur_sum_pair)
                        li_tmp = txl.local_scalar("float32")
                        txl.ptx["fma.rn.f32"](li_tmp, li, scale_for_old, cur_sum)
                        txl.assign(li, li_tmp)
                        mk.take(softmax_ready_l, 0, at=(0, txl.bitwise_xor(txl.bitwise_and(index_pipe.stage, 1), 1)),
                                owns=s_piece() + tm(0, 256, warp=local_warp_idx, active=k > 0))
                        txl.ptx["fence.proxy.async.shared::cta"]()
                        s_base: txl.int32 = idx_in_warpgroup // 64 * 2048 + idx_in_warpgroup % 64 * 8
                        r_words = s_frag.view("uint32")
                        for f in range(4):
                            ds: txl.int32 = f % 4 * 512
                            dr: txl.int32 = f % 4 * 8
                            s_ptr = txl.ptr_byte_offset(
                                txl.address_of(s_smem_gemm[0, 0]),
                                (s_base + ds) * BF16_BYTES,
                                ty=txl.Ptr("bfloat16", (txl.address_of(s_smem_gemm[0, 0])).ty.scope),
                            )
                            r_w: txl.int32 = dr // 2
                            txl.ptx["st.shared.v4.u32"](
                                txl.cuda.cvta_generic_to_shared(s_ptr),
                                r_words[r_w],
                                r_words[r_w + 1],
                                r_words[r_w + 2],
                                r_words[r_w + 3],
                            )
                        with (
                            txl.if_(txl.bitwise_and(k > 0, should_scale_o != txl.uint32(0))),
                            txl.then_(),
                        ):
                            txl.ptx["tcgen05.fence::after_thread_sync"]()
                            o_rescale = txl.alloc_local((32,), "float32")
                            with txl.unroll(8) as chunk_idx:
                                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                                    *[o_rescale[i] for i in range(32)],
                                    txl.cuda.get_tmem_addr(txl.uint32(0), 0, chunk_idx * 32),
                                )
                                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                                for f in range(16):
                                    buffer_23 = txl.local_scalar("uint64")
                                    buffer_24 = txl.local_scalar("uint64")
                                    txl.ptx.mov.b64(buffer_23, o_rescale[f * 2], o_rescale[f * 2 + 1])
                                    txl.ptx.mov.b64(buffer_24, scale_for_old, scale_for_old)
                                    txl.ptx["mul.rz.ftz.f32x2"](buffer_23, buffer_23, buffer_24)
                                    txl.ptx.mov.b64(o_rescale[f * 2], o_rescale[f * 2 + 1], buffer_23)
                                txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                                    txl.cuda.get_tmem_addr(txl.uint32(0), 0, chunk_idx * 32),
                                    *[o_rescale[i] for i in range(32)],
                                )
                                txl.ptx["tcgen05.wait::st.sync.aligned"]()
                            txl.ptx["tcgen05.fence::before_thread_sync"]()
                        txl.ptx["fence.proxy.async.shared::cta"]()
                        mk.give(so_full_l, 0, at=(0,), owns=s_piece() + tm(0, 256, warp=local_warp_idx, active=k > 0))
                        mk.give(valid_empty_l, index_pipe.stage, at=(index_pipe.stage,),
                                owns=valid_word(index_pipe.stage, local_warp_idx))
                        index_pipe.advance()
                    with txl.if_(real_mi == txl.float32("-inf")), txl.then_():
                        txl.assign(li, txl.float32(0.0))
                        txl.assign(mi, txl.float32("-inf"))
                    written_li = W(rowwise_li_buf[txl.bitwise_xor(idx_in_warpgroup, 64):
                                                  txl.bitwise_xor(idx_in_warpgroup, 64) + 1])
                    # Threads >= 64 write a cell the output warps read: it comes back on li_empty.
                    mk.take(li_empty_l, 0, at=(0, txl.bitwise_xor(jobs.epoch.phase, 1)),
                            owns=W(rowwise_li_buf[txl.bitwise_xor(idx_in_warpgroup, 64):
                                                  txl.bitwise_xor(idx_in_warpgroup, 64) + txl.if_then_else(upper, 1, 0)]))
                    txl.ptx.st.shared.f32(
                        rowwise_li_buf.ptr_to([txl.bitwise_xor(idx_in_warpgroup, 64)]), li
                    )
                    own_li = W(rowwise_li_buf[idx_in_warpgroup:idx_in_warpgroup + 1])
                    txl.ptx.bar.sync(txl.cast(1, "uint32"), txl.uint32(128))
                    peer_li = txl.local_scalar("float32")
                    txl.ptx.ld.shared.f32(peer_li, rowwise_li_buf.ptr_to([idx_in_warpgroup]))
                    txl.assign(li, li + peer_li)
                    with txl.if_(idx_in_warpgroup < 64), txl.then_():
                        head_idx = cta_idx * 64 + idx_in_warpgroup
                        attn_sink_value = txl.local_scalar("float32", init=txl.float32(-float("inf")))
                        with txl.if_(have_attn_sink), txl.then_():
                            sink = R(attn_sink[head_idx:head_idx + 1])
                            mk.take(launcher, reader_id, owns=sink)
                            txl.ptx.ld.global_.f32(attn_sink_value, attn_sink.ptr_to([head_idx]))
                        attn_sink_log2 = attn_sink_value * txl.float32(1.4426950408889634)
                        sink_exp = txl.local_scalar("float32")
                        txl.ptx["ex2.approx.ftz.f32"](sink_exp, attn_sink_log2 - mi)
                        output_scale = txl.local_scalar(
                            "float32", init=txl.cuda.fdividef(txl.float32(1.0), li + sink_exp)
                        )
                        txl.ptx.st.shared.f32(
                            rowwise_li_buf.ptr_to([idx_in_warpgroup]),
                            txl.if_then_else(li == txl.float32(0.0), txl.float32(0.0), output_scale),
                        )
                        mk.give(li_full_l, 0, at=(0,), owns=own_li)
                        scalars = (W(max_logits[wg3_s_q_idx, head_idx:head_idx + 1]),
                                   W(lse[wg3_s_q_idx, head_idx:head_idx + 1]))
                        mk.take(launcher, reader_id, owns=scalars)
                        cur_lse = txl.local_scalar("float32")
                        txl.ptx["fma.rn.f32"](
                            cur_lse, mi, txl.float32(0.69314718055994529), txl.log(li)
                        )
                        txl.assign(
                            cur_lse,
                            txl.if_then_else(
                                cur_lse == txl.float32("-inf"), txl.float32("inf"), cur_lse
                            ),
                        )
                        txl.ptx.st.global_.f32(
                            max_logits.ptr_to([wg3_s_q_idx, head_idx]),
                            real_mi * txl.float32(0.69314718055994529),
                        )
                        txl.ptx.st.global_.f32(lse.ptr_to([wg3_s_q_idx, head_idx]), cur_lse)
                        mk.give(launcher, reader_id, owns=scalars)
                jobs.advance()
            with mk.task("softmax", 0):
                mk.give(launcher, reader_id, owns=exchange_slots(txl.bitwise_xor(local_warp_idx, 2)) + (peer_max, own_li_kept))
            txl.cuda.iket.range_end(softmax_token[0])

        roles = txl.specialize(chain_dispatch=True)
        q_output = roles.role("q_load_output", warps=range(0, 4), regs=160)
        kv_load = roles.role("kv_gather", warps=range(4, 8), regs=80)
        producer = roles.warpgroup("qk_control", warps=range(8, 12), regs=80)
        mma = roles.role("qk_pv_issue", warps=[8], when=cta_idx == 0, group=producer)
        valid = roles.role("valid_mask", warps=[9], group=producer)
        clc = roles.role("clc", warps=[10], group=producer)
        idle = roles.role("idle", warps=[11], group=producer)
        scale = roles.role("softmax", warps=range(12, 16), regs=160)
        with q_output:
            q_load_output()
        with kv_load:
            kv_gather()
        with producer:
            with mma:
                producer_role(0)
            with valid:
                producer_role(1)
            with clc:
                producer_role(2)
            with idle:
                producer_role(3)
        with scale:
            softmax()

        txl.cuda.cluster_sync()
        # Port: warp 0 deallocates after the cluster barrier, which orders both CTAs' Tensor Memory accesses
        # before it (records/flashmla_sparse_prefill_head128_small_topk_phase1/plan.md); the source deallocates at the end of q_load_output.
        with txl.if_(warp_idx == 0), txl.then_():
            txl.ptx["tcgen05.dealloc.cta_group::2.sync.aligned.b32"](
                txl.uint32(0), txl.uint32(512)
            )

    return sparse_flashmla_prefill_head128_small_topk_phase1_kernel.func.with_attr(
        "global_symbol", KERNEL_META["name"]
    )


def get_kernel(*, backend_config=None, enable_pdl=True, **kwargs: Any):
    cfg = _cfg(**kwargs)
    stride_kv_s_kv = int(kwargs.get("stride_kv_s_kv", cfg.d_qk * cfg.h_kv))
    stride_indices_s_q = int(kwargs.get("stride_indices_s_q", cfg.topk * cfg.h_kv))
    return make_kernel(
        cfg.s_q,
        cfg.s_kv,
        cfg.topk,
        stride_kv_s_kv,
        stride_indices_s_q,
        cfg.have_attn_sink,
        cfg.have_topk_length,
        (1.0 / math.sqrt(cfg.d_qk)) * LOG_2_E,
        enable_pdl=enable_pdl,
        backend_config=backend_config,
    )
