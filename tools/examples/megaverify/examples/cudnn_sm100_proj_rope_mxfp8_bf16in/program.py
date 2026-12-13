# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 projection GEMM with RoPE and MXFP8 outputs decomposed into Tasks; see records/cudnn_sm100_proj_rope_mxfp8_bf16in/plan.md."""

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.cudnn.proj_rope_mxfp8.gemm_proj_rope_mxfp8_bf16in import (
    _AB_STAGES,
    _ACC_STAGES,
    _A_DESC_BASE,
    _A_OFFSET,
    _A_STAGE_BYTES,
    _BLOCK,
    _B_OFFSET,
    _B_STAGE_BYTES,
    _HEAD_DIM,
    _K_DIM,
    _MAX_ACTIVE_CLUSTERS,
    _MMA_F16,
    _QK_ROPE,
    _SACC_OFFSET,
    _SACC_STRIDE,
    _SHARED_BYTES,
    _TILE_M,
    _TMA_G2S_2D,
    _TMEM_COLUMNS,
    _TMEM_DEALLOC_OFFSET,
    _TMEM_PTR_OFFSET,
    _TRY_WAIT_TICKS,
    _absmax,
    _advance,
    _descriptor_with_address,
    _e8m0_inverse,
    _elected,
    _fadd2,
    _ffma2,
    _fmul2,
    _shuffle_xor_f32,
    _validate_config,
    _wait_plain,
)

R, W = mk.permission.R, mk.permission.W


def _make_kernel(tokens, k_dim, num_heads, w_out_in, *, backend_config=None):
    _validate_config(tokens, k_dim, num_heads, w_out_in)
    num_clusters = min((tokens // _TILE_M) * num_heads, _MAX_ACTIVE_CLUSTERS)
    total_work = (tokens // _TILE_M) * num_heads
    m_tiles = tokens // _TILE_M
    b_desc_base = 0x4000404000010000 if w_out_in else 0x4000404002000000

    def prepare_host(params):
        x = params["x"]
        w = params["w"]
        a_map = txl.stack_alloca("tensormap", 1)
        b_map = txl.stack_alloca("tensormap", 1)

        txl.call_packed(
            "runtime.cuTensorMapEncodeTiled",
            a_map,
            "bfloat16",
            2,
            x.data,
            k_dim,
            tokens,
            k_dim * 2,
            64,
            128,
            1,
            1,
            0,
            3,
            2,
            0,
        )
        if w_out_in:
            txl.call_packed(
                "runtime.cuTensorMapEncodeTiled",
                b_map,
                "bfloat16",
                2,
                w.data,
                k_dim,
                num_heads * _HEAD_DIM,
                k_dim * 2,
                64,
                _HEAD_DIM,
                1,
                1,
                0,
                3,
                2,
                0,
            )
        else:
            txl.call_packed(
                "runtime.cuTensorMapEncodeTiled",
                b_map,
                "bfloat16",
                2,
                w.data,
                num_heads * _HEAD_DIM,
                k_dim,
                num_heads * _HEAD_DIM * 2,
                64,
                64,
                1,
                1,
                0,
                3,
                2,
                0,
            )
        return a_map, b_map

    def kernel(x, w, cos, sin, out_fp8_row, out_scales_row, out_fp8_col, out_scales_col):
        # TIRX_PORT_START: gemm_proj_rope_mxfp8_kernel
        host = prepare_host(
            {
                "x": x,
                "w": w,
                "cos": cos,
                "sin": sin,
                "out_fp8_row": out_fp8_row,
                "out_scales_row": out_scales_row,
                "out_fp8_col": out_fp8_col,
                "out_scales_col": out_scales_col,
            }
        )
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(block=14 * 32, grid=(1, 1, num_clusters)),
            backend_config=backend_config,
        )

        del x, w
        a_map, b_map = host
        _block_x, _block_y, cluster_work_id = txl.cta_id()
        del _block_x, _block_y
        warp = txl.warp_id()
        lane = txl.lane_id()

        roles = txl.specialize(chain_dispatch=True)
        epilogue_role = roles.role("epilogue", warps=list(range(12)))
        mma_role = roles.role("mma", warps=[12])
        tma_role = roles.role("tma", warps=[13])

        smem = txl.alloc_tensor((_SHARED_BYTES,), "uint8", scope="shared.dyn", align=1024)
        protocol_pool = txl.smem_pool(base=smem)
        ab_pipe = txl.Pipeline(
            protocol_pool,
            _AB_STAGES,
            full="tma",
            empty="tcgen05",
            init_empty=1,
            leader=txl.bool(False),
        )
        acc_pipe = txl.Pipeline(
            protocol_pool,
            _ACC_STAGES,
            full="tcgen05",
            empty="mbar",
            init_empty=4,
            leader=txl.bool(False),
        )
        if protocol_pool.bytes != _TMEM_DEALLOC_OFFSET:
            raise AssertionError("pipeline protocol layout changed")
        protocol_pool.alloc((1,), "uint64", align=8)
        tmem_slot = protocol_pool.alloc((1,), "uint32", align=4)
        if protocol_pool.bytes != _TMEM_PTR_OFFSET + 4:
            raise AssertionError("TMEM protocol layout changed")

        with tma_role:
            txl.ptx.prefetch.tensormap(txl.address_of(a_map))
            txl.ptx.prefetch.tensormap(txl.address_of(b_map))

        # AB and ACC publication retain the source's two fence/barrier edges.
        with txl.if_(warp == 0):
            with txl.then_():
                with txl.if_(_elected()):
                    with txl.then_():
                        with txl.unroll(0, _AB_STAGES) as stage:
                            txl.ptx.mbarrier.init.shared.b64(
                                ab_pipe.full.ptr_to([stage]), txl.uint32(1)
                            )
                with txl.if_(_elected()):
                    with txl.then_():
                        with txl.unroll(0, _AB_STAGES) as stage:
                            txl.ptx.mbarrier.init.shared.b64(
                                ab_pipe.empty.ptr_to([stage]), txl.uint32(1)
                            )
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx.bar.sync(txl.uint32(0), txl.uint32(448))
        with txl.if_(warp == 0):
            with txl.then_():
                with txl.if_(_elected()):
                    with txl.then_():
                        with txl.unroll(0, _ACC_STAGES) as stage:
                            txl.ptx.mbarrier.init.shared.b64(
                                acc_pipe.full.ptr_to([stage]), txl.uint32(1)
                            )
                with txl.if_(_elected()):
                    with txl.then_():
                        with txl.unroll(0, _ACC_STAGES) as stage:
                            txl.ptx.mbarrier.init.shared.b64(
                                acc_pipe.empty.ptr_to([stage]), txl.uint32(4)
                            )
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx.bar.sync(txl.uint32(0), txl.uint32(448))

        smem_base = txl.local_scalar("uint32")
        txl.assign(smem_base, txl.cuda.cvta_generic_to_shared(smem.ptr_to([0])))
        cluster_smem_u64 = txl.local_scalar("uint64")
        txl.ptx.cvta.to.shared__cluster.u64(cluster_smem_u64, smem.ptr_to([0]))
        cluster_smem = txl.local_scalar("uint32", init=txl.cast(cluster_smem_u64, "uint32"))
        a_descriptor = txl.local_scalar(
            "uint64", init=_descriptor_with_address(_A_DESC_BASE, smem_base + _A_OFFSET)
        )
        b_descriptor = txl.local_scalar(
            "uint64", init=_descriptor_with_address(b_desc_base, smem_base + _B_OFFSET)
        )

        launcher = mk.link()
        # The source's waits are _wait_plain: an unqualified try_wait.parity with a 10M-tick hint.
        ab_full = mk.link(mk.contracts.Mbarrier, ab_pipe.full, wait_hint=_TRY_WAIT_TICKS)
        ab_empty = mk.link(mk.contracts.Mbarrier, ab_pipe.empty, wait_hint=_TRY_WAIT_TICKS)
        acc_full = mk.link(mk.contracts.Mbarrier, acc_pipe.full, wait_hint=_TRY_WAIT_TICKS)
        acc_empty = mk.link(mk.contracts.Mbarrier, acc_pipe.empty, wait_hint=_TRY_WAIT_TICKS)
        k_tiles = _K_DIM // 64

        def ordinal(work):
            return (work - cluster_work_id) // num_clusters

        def ab_slot(stage):
            return (W(smem[_A_OFFSET + stage * _A_STAGE_BYTES : _A_OFFSET + (stage + 1) * _A_STAGE_BYTES]),
                    W(smem[_B_OFFSET + stage * _B_STAGE_BYTES : _B_OFFSET + (stage + 1) * _B_STAGE_BYTES]))

        def acc_slot(stage, row_lo=0, row_hi=_TILE_M):
            return W((tmem_slot, row_lo, row_hi, stage * _HEAD_DIM, (stage + 1) * _HEAD_DIM))

        def input_boxes(m_idx, head, k_tile):
            """The x box and the w box (or three) a stage loads."""
            a = R((a_map, (k_tile * 64, k_tile * 64 + 64), (m_idx * _TILE_M, (m_idx + 1) * _TILE_M)))
            if w_out_in:
                return (a, R((b_map, (k_tile * 64, k_tile * 64 + 64), (head * _HEAD_DIM, (head + 1) * _HEAD_DIM))))
            return (a, R((b_map, (head * _HEAD_DIM, (head + 1) * _HEAD_DIM), (k_tile * 64, k_tile * 64 + 64))))

        def tile_outputs(m_idx, head):
            """The work item's 128 tokens x 192 columns of both MXFP8 outputs, their row scales, its four column-scale
            blocks, and the RoPE tables' rows."""
            t = (m_idx * _TILE_M, (m_idx + 1) * _TILE_M)
            row_view = (tokens, num_heads, _HEAD_DIM)
            return (
                W(out_fp8_row.view(*row_view)[t[0] : t[1], head : head + 1, 0:_HEAD_DIM]),
                W(out_fp8_col.view(*row_view)[t[0] : t[1], head : head + 1, 0:_HEAD_DIM]),
                W(out_scales_row.view(tokens, num_heads, _HEAD_DIM // _BLOCK)[t[0] : t[1], head : head + 1,
                                                                               0 : _HEAD_DIM // _BLOCK]),
                W(out_scales_col.view(tokens // _BLOCK, num_heads, _HEAD_DIM)[m_idx * 4 : m_idx * 4 + 4,
                                                                               head : head + 1, 0:_HEAD_DIM]),
                R(cos[t[0] * _QK_ROPE : t[1] * _QK_ROPE]),
                R(sin[t[0] * _QK_ROPE : t[1] * _QK_ROPE]),
            )

        # The rings' first cycle: the initialized barriers' completed phase.
        for stage in range(_AB_STAGES):
            mk.give(ab_empty, stage - _AB_STAGES, at=(stage, 1), completion="init", owns=ab_slot(stage))
        for stage in range(_ACC_STAGES):
            mk.give(acc_empty, stage - _ACC_STAGES, at=(stage, 1), completion="init", owns=acc_slot(stage))

        def scheduler_coords(work):
            head_minor = work & 7
            quotient = work // 8
            m_idx = quotient % m_tiles
            head_major = quotient // m_tiles
            return m_idx, head_major * 8 + head_minor

        def advance_work(work):
            txl.assign(work, work + num_clusters)

        # CuTe emits this logical named-barrier rendezvous at two branch-local
        # PCs.  Synccheck rejects that source spelling as divergent (the pinned
        # source reports 21472 errors), so the same 13-warp arrival set is
        # represented at one physical PC while retaining the exact barrier id,
        # count, allocation owner, and publication edge.
        with txl.if_(warp < txl.uint32(13)):
            with txl.then_():
                with txl.if_(warp == 0):
                    with txl.then_():
                        txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                            tmem_slot.ptr_to([0]), txl.uint32(_TMEM_COLUMNS)
                        )
                txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))

        with tma_role:
            tma_state = txl.PipelineState(_AB_STAGES, phase=1)
            work = txl.local_scalar("int32", init=cluster_work_id)
            with txl.while_(work < total_work):
                m_idx, head = scheduler_coords(work)
                with txl.serial(_K_DIM // 64) as k_tile:
                  with mk.task("load", ordinal(work) * k_tiles + k_tile):
                    item = ordinal(work) * k_tiles + k_tile
                    mk.take(ab_empty, item - _AB_STAGES, at=(tma_state.stage, tma_state.phase),
                            owns=ab_slot(tma_state.stage))
                    mk.take(launcher, item, owns=input_boxes(m_idx, head, k_tile))
                    with txl.if_(_elected()):
                        with txl.then_():
                            txl.ptx[_TMA_G2S_2D](
                                cluster_smem + _A_OFFSET + tma_state.stage * _A_STAGE_BYTES,
                                txl.address_of(a_map),
                                txl.int32(k_tile * 64),
                                txl.cast(m_idx * _TILE_M, "int32"),
                                ab_pipe.full.ptr_to([tma_state.stage]),
                                txl.uint16(1),
                                txl.uint64(0),
                            )
                    if w_out_in:
                        with txl.if_(_elected()):
                            with txl.then_():
                                txl.ptx[_TMA_G2S_2D](
                                    cluster_smem + _B_OFFSET + tma_state.stage * _B_STAGE_BYTES,
                                    txl.address_of(b_map),
                                    txl.int32(k_tile * 64),
                                    txl.cast(head * _HEAD_DIM, "int32"),
                                    ab_pipe.full.ptr_to([tma_state.stage]),
                                    txl.uint16(1),
                                    txl.uint64(0),
                                )
                    else:
                        for copy in range(3):
                            with txl.if_(_elected()):
                                with txl.then_():
                                    txl.ptx[_TMA_G2S_2D](
                                        cluster_smem
                                        + _B_OFFSET
                                        + tma_state.stage * _B_STAGE_BYTES
                                        + copy * 8192,
                                        txl.address_of(b_map),
                                        txl.cast(head * _HEAD_DIM + copy * 64, "int32"),
                                        txl.int32(k_tile * 64),
                                        ab_pipe.full.ptr_to([tma_state.stage]),
                                        txl.uint16(1),
                                        txl.uint64(0),
                                    )
                    # Port: the source arms ab_full before its copies (records/cudnn_sm100_proj_rope_mxfp8_bf16in/plan.md).
                    with txl.if_(_elected()):
                        with txl.then_():
                            mk.give(ab_full, item, at=(tma_state.stage,), completion="target", tx=40_960,
                                    owns=ab_slot(tma_state.stage))
                    _advance(tma_state)
                advance_work(work)
            for _ in range(_AB_STAGES):
                _wait_plain(ab_pipe.empty.ptr_to([tma_state.stage]), tma_state.phase)
                _advance(tma_state)

        with mma_role:
            tmem_base = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tmem_base, tmem_slot.ptr_to([0]))
            instruction_descriptor = txl.alloc_local((1,), "uint32")
            txl.cuda.tcgen05.encode_instr_descriptor(
                txl.address_of(instruction_descriptor[0]),
                d_dtype="float32",
                a_dtype="bfloat16",
                b_dtype="bfloat16",
                M=128,
                N=192,
                K=16,
                trans_a=False,
                trans_b=not w_out_in,
                n_cta_groups=1,
            )
            mma_state = txl.PipelineState(_AB_STAGES, phase=0)
            acc_state = txl.PipelineState(_ACC_STAGES, phase=1)
            work = txl.local_scalar("int32", init=cluster_work_id)
            accumulate = txl.local_scalar("uint32")
            with txl.while_(work < total_work):
              with mk.task("mma", ordinal(work)):
                mk.take(acc_empty, ordinal(work) - _ACC_STAGES, at=(acc_state.stage, acc_state.phase),
                        owns=acc_slot(acc_state.stage))
                txl.ptx.tcgen05.fence__after_thread_sync()
                txl.assign(accumulate, txl.uint32(0))
                with txl.serial(_K_DIM // 64) as _k_tile:
                    mk.take(ab_full, ordinal(work) * k_tiles + _k_tile, at=(mma_state.stage, mma_state.phase),
                            owns=ab_slot(mma_state.stage))
                    for kphase in range(4):
                        with txl.if_(_elected()):
                            with txl.then_():
                                txl.ptx[_MMA_F16](
                                    txl.cast(tmem_base + acc_state.stage * _HEAD_DIM, "uint32"),
                                    a_descriptor
                                    + txl.cast(
                                        mma_state.stage * (_A_STAGE_BYTES // 16) + kphase * 2,
                                        "uint64",
                                    ),
                                    b_descriptor
                                    + txl.cast(
                                        mma_state.stage * (_B_STAGE_BYTES // 16)
                                        + kphase * (2 if w_out_in else 128),
                                        "uint64",
                                    ),
                                    instruction_descriptor[0],
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.ptx.pred(txl.cast(accumulate, "bool")),
                                )
                        txl.assign(accumulate, txl.uint32(1))
                    with txl.if_(_elected()):
                        with txl.then_():
                            mk.give(ab_empty, ordinal(work) * k_tiles + _k_tile, at=(mma_state.stage,),
                                    completion="tcgen05", owns=ab_slot(mma_state.stage))
                    _advance(mma_state)
                with txl.if_(_elected()):
                    with txl.then_():
                        mk.give(acc_full, ordinal(work), at=(acc_state.stage,), completion="tcgen05",
                                owns=acc_slot(acc_state.stage))
                _advance(acc_state)
                advance_work(work)
            _advance(acc_state)
            _wait_plain(acc_pipe.empty.ptr_to([acc_state.stage]), acc_state.phase)

        with epilogue_role:
            tmem_base = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tmem_base, tmem_slot.ptr_to([0]))
            acc_state = txl.PipelineState(_ACC_STAGES, phase=0)
            work = txl.local_scalar("int32", init=cluster_work_id)
            values0 = txl.alloc_local((_BLOCK,), "float32")
            values1 = txl.alloc_local((_BLOCK,), "float32")
            drain = txl.alloc_local((32,), "float32")
            staged_words = txl.alloc_local((16,), "uint32")

            # One Task for the CTA's whole epilogue loop: sACC passes between its warps at bar.sync 1, 384.
            epilogue = mk.task("epilogue", 0)
            epilogue.__enter__()
            mk.take(launcher, 0, owns=W(smem[_SACC_OFFSET : _SACC_OFFSET + _TILE_M * _SACC_STRIDE * 2]))
            with txl.while_(work < total_work):
                m_idx, head = scheduler_coords(work)
                token_base = m_idx * _TILE_M
                mk.take(launcher, ordinal(work) + 1, owns=tile_outputs(m_idx, head))

                with txl.if_(warp < 4):
                    with txl.then_():
                        mk.take(acc_full, ordinal(work), at=(acc_state.stage, acc_state.phase),
                                owns=acc_slot(acc_state.stage, warp * 32, warp * 32 + 32))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        for group in range(6):
                            tmem_address = txl.cast(
                                tmem_base + (warp << 21) + acc_state.stage * _HEAD_DIM + group * 32,
                                "uint32",
                            )
                            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                                *[drain[index] for index in range(32)], tmem_address
                            )
                            for pair in range(16):
                                txl.ptx.cvt.rn.bf16x2.f32(
                                    staged_words[pair], drain[pair * 2 + 1], drain[pair * 2]
                                )
                            row = warp * 32 + lane
                            row_byte = _SACC_OFFSET + 2 * (row * _SACC_STRIDE + group * 32)
                            for vector in range(8):
                                txl.ptx.st.shared.v2.b32(
                                    smem.ptr_to([row_byte + vector * 8]),
                                    staged_words[vector * 2],
                                    staged_words[vector * 2 + 1],
                                )
                        # Port: the accumulator returns to the MMA warp after its loads complete and are
                        # fenced (records/cudnn_sm100_proj_rope_mxfp8_bf16in/plan.md).
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        txl.cuda.warp_sync()
                        with txl.if_(_elected()):
                            with txl.then_():
                                mk.give(acc_empty, ordinal(work), at=(acc_state.stage,),
                                        owns=acc_slot(acc_state.stage, warp * 32, warp * 32 + 32))

                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(384))
                cb = warp // 3
                fc = warp % 3
                tok0 = cb * _BLOCK
                f0 = fc * 64 + lane * 2
                f1 = f0 + 1
                col_amax0 = txl.local_scalar("float32", init=txl.float32(0.0))
                col_amax1 = txl.local_scalar("float32", init=txl.float32(0.0))

                with txl.if_(fc == 2):
                    with txl.then_():
                        lib = lane % 16
                        pcol0 = 128 + 4 * lib
                        pcol1 = pcol0 + 2
                        roff = 32 * (lane // 16)
                        rf = txl.cast(lane // 16, "float32")
                        lf = txl.float32(1.0) - rf
                        cidx0 = 2 * lib + roff
                        for row in range(_BLOCK):
                            shared_byte = _SACC_OFFSET + 2 * ((tok0 + row) * _SACC_STRIDE + pcol0)
                            p0_b16 = txl.local_scalar("uint16")
                            q0_b16 = txl.local_scalar("uint16")
                            p1_b16 = txl.local_scalar("uint16")
                            q1_b16 = txl.local_scalar("uint16")
                            txl.ptx.ld.shared.v4.b16(
                                p0_b16, q0_b16, p1_b16, q1_b16, smem.ptr_to([shared_byte])
                            )
                            p0 = txl.local_scalar("float32")
                            q0 = txl.local_scalar("float32")
                            p1 = txl.local_scalar("float32")
                            q1 = txl.local_scalar("float32")
                            txl.ptx.cvt.f32.bf16(p0, p0_b16)
                            txl.ptx.cvt.f32.bf16(q0, q0_b16)
                            txl.ptx.cvt.f32.bf16(p1, p1_b16)
                            txl.ptx.cvt.f32.bf16(q1, q1_b16)
                            cos0_b16 = txl.local_scalar("uint16")
                            cos1_b16 = txl.local_scalar("uint16")
                            sin0_b16 = txl.local_scalar("uint16")
                            sin1_b16 = txl.local_scalar("uint16")
                            trig_offset = (token_base + tok0 + row) * _QK_ROPE + cidx0
                            txl.ptx.ld.global_.v2.b16(cos0_b16, cos1_b16, cos.ptr_to([trig_offset]))
                            txl.ptx.ld.global_.v2.b16(sin0_b16, sin1_b16, sin.ptr_to([trig_offset]))
                            c0 = txl.local_scalar("float32")
                            c1 = txl.local_scalar("float32")
                            s0 = txl.local_scalar("float32")
                            s1 = txl.local_scalar("float32")
                            txl.ptx.cvt.f32.bf16(c0, cos0_b16)
                            txl.ptx.cvt.f32.bf16(c1, cos1_b16)
                            txl.ptx.cvt.f32.bf16(s0, sin0_b16)
                            txl.ptx.cvt.f32.bf16(s1, sin1_b16)
                            pc0, pc1 = _fmul2(p0, p1, c0, c1)
                            qs0, qs1 = _fmul2(q0, q1, s0, s1)
                            lft0, lft1 = _ffma2(
                                qs0, qs1, txl.float32(-1.0), txl.float32(-1.0), pc0, pc1
                            )
                            ps0, ps1 = _fmul2(p0, p1, s0, s1)
                            qc0, qc1 = _fmul2(q0, q1, c0, c1)
                            rgt0, rgt1 = _fadd2(ps0, ps1, qc0, qc1)
                            ll0, ll1 = _fmul2(lft0, lft1, lf, lf)
                            v0, v1 = _ffma2(rgt0, rgt1, rf, rf, ll0, ll1)
                            txl.assign(values0[row], v0)
                            txl.assign(values1[row], v1)
                            txl.assign(col_amax0, _absmax(col_amax0, v0))
                            txl.assign(col_amax1, _absmax(col_amax1, v1))
                    with txl.else_():
                        for row in range(_BLOCK):
                            shared_byte = _SACC_OFFSET + 2 * ((tok0 + row) * _SACC_STRIDE + f0)
                            v0_b16 = txl.local_scalar("uint16")
                            v1_b16 = txl.local_scalar("uint16")
                            txl.ptx.ld.shared.v2.b16(v0_b16, v1_b16, smem.ptr_to([shared_byte]))
                            v0 = txl.local_scalar("float32")
                            v1 = txl.local_scalar("float32")
                            txl.ptx.cvt.f32.bf16(v0, v0_b16)
                            txl.ptx.cvt.f32.bf16(v1, v1_b16)
                            txl.assign(values0[row], v0)
                            txl.assign(values1[row], v1)
                            txl.assign(col_amax0, _absmax(col_amax0, v0))
                            txl.assign(col_amax1, _absmax(col_amax1, v1))

                col_scale_pair = txl.local_scalar("uint16")
                txl.ptx.cvt.rp.satfinite.ue8m0x2.f32(
                    col_scale_pair,
                    col_amax0 * txl.float32(1.0 / 448.0),
                    col_amax1 * txl.float32(1.0 / 448.0),
                )
                col_scale0 = txl.cast(
                    txl.shift_right(txl.cast(col_scale_pair, "uint32"), txl.uint32(8)), "uint8"
                )
                col_scale1 = txl.cast(
                    txl.bitwise_and(txl.cast(col_scale_pair, "uint32"), txl.uint32(0xFF)), "uint8"
                )
                inv_col0 = _e8m0_inverse(col_scale0)
                inv_col1 = _e8m0_inverse(col_scale1)
                col_scale_base = ((m_idx * 4 + cb) * num_heads + head) * _HEAD_DIM + f0
                txl.ptx.st.global_.b8(out_scales_col.ptr_to([col_scale_base]), col_scale0)
                txl.ptx.st.global_.b8(out_scales_col.ptr_to([col_scale_base + 1]), col_scale1)

                row_block = fc * 2 + lane // 16
                for row in range(_BLOCK):
                    v0 = values0[row]
                    v1 = values1[row]
                    absolute0 = txl.local_scalar("float32")
                    absolute1 = txl.local_scalar("float32")
                    row_amax = txl.local_scalar("float32")
                    txl.ptx.abs.f32(absolute0, v0)
                    txl.ptx.abs.f32(absolute1, v1)
                    txl.ptx.max.f32(row_amax, absolute0, absolute1)
                    for delta in (8, 4, 2, 1):
                        other = _shuffle_xor_f32(row_amax, delta)
                        txl.ptx.max.f32(row_amax, row_amax, other)
                    row_scale_pair = txl.local_scalar("uint16")
                    txl.ptx.cvt.rp.satfinite.ue8m0x2.f32(
                        row_scale_pair, txl.float32(0.0), row_amax * txl.float32(1.0 / 448.0)
                    )
                    row_scale = txl.cast(
                        txl.bitwise_and(txl.cast(row_scale_pair, "uint32"), txl.uint32(0xFF)),
                        "uint8",
                    )
                    inv_row = _e8m0_inverse(row_scale)
                    token = token_base + tok0 + row
                    with txl.if_((lane % 16) == 0):
                        with txl.then_():
                            row_scale_offset = (token * num_heads + head) * (
                                _HEAD_DIM // _BLOCK
                            ) + row_block
                            txl.ptx.st.global_.b8(
                                out_scales_row.ptr_to([row_scale_offset]), row_scale
                            )
                    vr0, vr1 = _fmul2(v0, v1, inv_row, inv_row)
                    vc0, vc1 = _fmul2(v0, v1, inv_col0, inv_col1)
                    row_pair = txl.local_scalar("uint16")
                    col_pair = txl.local_scalar("uint16")
                    txl.ptx.cvt.rn.satfinite.e4m3x2.f32(row_pair, vr1, vr0)
                    txl.ptx.cvt.rn.satfinite.e4m3x2.f32(col_pair, vc1, vc0)
                    output_offset = (token * num_heads + head) * _HEAD_DIM + f0
                    txl.ptx.st.global_.b16(out_fp8_row.ptr_to([output_offset]), row_pair)
                    txl.ptx.st.global_.b16(out_fp8_col.ptr_to([output_offset]), col_pair)

                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(384))
                with txl.if_(warp < 4):
                    with txl.then_():
                        _advance(acc_state)
                advance_work(work)
            epilogue.__exit__(None, None, None)

            with txl.if_(warp == 0):
                with txl.then_():
                    txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
                    txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                        tmem_base, txl.uint32(_TMEM_COLUMNS)
                    )

    kernel.__annotations__ = {
        "x": txl.Tensor((tokens * k_dim,), "bfloat16"),
        "w": txl.Tensor((num_heads * _HEAD_DIM * k_dim,), "bfloat16"),
        "cos": txl.Tensor((tokens * _QK_ROPE,), "bfloat16"),
        "sin": txl.Tensor((tokens * _QK_ROPE,), "bfloat16"),
        "out_fp8_row": txl.Tensor((tokens * num_heads * _HEAD_DIM,), "uint8"),
        "out_scales_row": txl.Tensor((tokens * num_heads * (_HEAD_DIM // _BLOCK),), "uint8"),
        "out_fp8_col": txl.Tensor((tokens * num_heads * _HEAD_DIM,), "uint8"),
        "out_scales_col": txl.Tensor(((tokens // _BLOCK) * num_heads * _HEAD_DIM,), "uint8"),
    }
    return txl.kernel()(kernel)


def get_kernel(tokens, k_dim, num_heads, w_out_in, *, backend_config=None):
    return _make_kernel(tokens, k_dim, num_heads, w_out_in, backend_config=backend_config).func
