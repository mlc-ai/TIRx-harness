# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 projection GEMM with RoPE and MXFP8 outputs (MXFP8 input) decomposed into Tasks; see records/cudnn_sm100_proj_rope_mxfp8_mxfp8in/plan.md."""

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.cudnn.proj_rope_mxfp8.gemm_proj_rope_mxfp8_mxfp8in import (
    _AB_DESC_BASE,
    _AB_STAGES,
    _ACC_STAGES,
    _A_OFFSET,
    _A_STAGE_BYTES,
    _BLOCK,
    _B_OFFSET,
    _B_STAGE_BYTES,
    _HEAD_DIM,
    _K_TILE,
    _MAX_ACTIVE_CLUSTERS,
    _MMA_INSTR_BASE,
    _MMA_MXFP8,
    _QK_ROPE,
    _SACC_OFFSET,
    _SACC_STRIDE,
    _SFA_OFFSET,
    _SFA_STAGE_BYTES,
    _SFA_TMEM_COLUMN,
    _SFB_OFFSET,
    _SFB_STAGE_BYTES,
    _SFB_TMEM_COLUMN,
    _SF_DESC_BASE,
    _SHARED_BYTES,
    _TILE_M,
    _TMA_G2S_2D,
    _TMEM_COLUMNS,
    _TMEM_DEALLOC_OFFSET,
    _TMEM_PTR_OFFSET,
    _TRY_WAIT_TICKS,
    __annotations__,
    _absmax,
    _advance,
    _dequantize_input,
    _descriptor_with_address,
    _e8m0_inverse,
    _elected,
    _fadd2,
    _ffma2,
    _fmul2,
    _quantize_mxfp8,
    _shuffle_xor_f32,
    _validate_config,
    _wait_plain,
)

R, W = mk.permission.R, mk.permission.W


def _make_kernel(tokens, k_dim, num_heads, *, backend_config=None):
    _validate_config(tokens, k_dim, num_heads)
    total_work = (tokens // _TILE_M) * num_heads
    num_clusters = min(total_work, _MAX_ACTIVE_CLUSTERS)
    m_tiles = tokens // _TILE_M
    swizzle = {128: 4, 256: 4, 2048: 16, 4096: 32}[tokens]
    t2r_x8 = tokens >= 2048

    def prepare_host(params):
        x_code = params["x_code"]
        w_code = params["w_code"]
        a_map = txl.stack_alloca("tensormap", 1)
        b_map = txl.stack_alloca("tensormap", 1)
        txl.call_packed(
            "runtime.cuTensorMapEncodeTiled",
            a_map,
            "float8_e4m3fn",
            2,
            x_code.data,
            k_dim,
            tokens,
            k_dim,
            _K_TILE,
            _TILE_M,
            1,
            1,
            0,
            3,
            2,
            0,
        )
        txl.call_packed(
            "runtime.cuTensorMapEncodeTiled",
            b_map,
            "float8_e4m3fn",
            2,
            w_code.data,
            k_dim,
            num_heads * _HEAD_DIM,
            k_dim,
            _K_TILE,
            _HEAD_DIM,
            1,
            1,
            0,
            3,
            2,
            0,
        )
        return a_map, b_map

    def kernel(
        x_code,
        x_scale,
        w_code,
        w_scale,
        cos,
        sin,
        out_fp8_row,
        out_scales_row,
        out_fp8_col,
        out_scales_col,
    ):
        # TIRX_PORT_START: gemm_proj_rope_mxfp8_mxfp8in_kernel
        host = prepare_host(
            {
                "x_code": x_code,
                "x_scale": x_scale,
                "w_code": w_code,
                "w_scale": w_scale,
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

        del x_code, w_code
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

        # Initialize AB then ACC exactly at the two source publication edges.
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
        a_descriptor = txl.local_scalar(
            "uint64", init=_descriptor_with_address(_AB_DESC_BASE, smem_base + _A_OFFSET)
        )
        b_descriptor = txl.local_scalar(
            "uint64", init=_descriptor_with_address(_AB_DESC_BASE, smem_base + _B_OFFSET)
        )
        sfa_descriptor = txl.local_scalar(
            "uint64", init=_descriptor_with_address(_SF_DESC_BASE, smem_base + _SFA_OFFSET)
        )
        sfb_descriptor = txl.local_scalar(
            "uint64", init=_descriptor_with_address(_SF_DESC_BASE, smem_base + _SFB_OFFSET)
        )

        launcher = mk.link()
        # The source's waits are _wait_plain: an unqualified try_wait.parity with a 10M-tick hint.
        ab_full = mk.link(mk.contracts.Mbarrier, ab_pipe.full, wait_hint=_TRY_WAIT_TICKS)
        ab_empty = mk.link(mk.contracts.Mbarrier, ab_pipe.empty, wait_hint=_TRY_WAIT_TICKS)
        acc_full = mk.link(mk.contracts.Mbarrier, acc_pipe.full, wait_hint=_TRY_WAIT_TICKS)
        acc_empty = mk.link(mk.contracts.Mbarrier, acc_pipe.empty, wait_hint=_TRY_WAIT_TICKS)
        k_tiles = k_dim // _K_TILE

        def ordinal(work):
            return (work - cluster_work_id) // num_clusters

        def ab_slot(stage):
            """A stage: the A and B tiles (TMA) and the A and B scale-factor tiles (the TMA warp's stores)."""
            return (W(smem[_A_OFFSET + stage * _A_STAGE_BYTES : _A_OFFSET + (stage + 1) * _A_STAGE_BYTES]),
                    W(smem[_B_OFFSET + stage * _B_STAGE_BYTES : _B_OFFSET + (stage + 1) * _B_STAGE_BYTES]),
                    W(smem[_SFA_OFFSET + stage * _SFA_STAGE_BYTES : _SFA_OFFSET + (stage + 1) * _SFA_STAGE_BYTES]),
                    W(smem[_SFB_OFFSET + stage * _SFB_STAGE_BYTES : _SFB_OFFSET + (stage + 1) * _SFB_STAGE_BYTES]))

        def acc_slot(stage, row_lo=0, row_hi=_TILE_M):
            return W((tmem_slot, row_lo, row_hi, stage * _HEAD_DIM, (stage + 1) * _HEAD_DIM))

        def input_boxes(m_idx, head, k_tile):
            """The stage's x and w TMA boxes, and the scale factors the TMA warp reads."""
            return (R((a_map, (k_tile * _K_TILE, (k_tile + 1) * _K_TILE), (m_idx * _TILE_M, (m_idx + 1) * _TILE_M))),
                    R((b_map, (k_tile * _K_TILE, (k_tile + 1) * _K_TILE), (head * _HEAD_DIM, (head + 1) * _HEAD_DIM))),
                    R(x_scale[:]), R(w_scale[:]))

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
            head_minor = work % swizzle
            quotient = work // swizzle
            m_idx = quotient % m_tiles
            head_major = quotient // m_tiles
            return m_idx, head_major * swizzle + head_minor

        def advance_work(work):
            txl.assign(work, work + num_clusters)

        # CuTe expresses the same 13-warp TMEM allocation rendezvous at two
        # branch-local PCs. One physical PC preserves its participants/count and
        # avoids divergent named-barrier diagnostics under synccheck.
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
            sfa_words = txl.alloc_local((4,), "uint32")
            sfb_words = txl.alloc_local((8,), "uint32")
            with txl.while_(work < total_work):
                m_idx, head = scheduler_coords(work)
                with txl.serial(k_dim // _K_TILE) as k_tile:
                  with mk.task("load", ordinal(work) * k_tiles + k_tile):
                    item = ordinal(work) * k_tiles + k_tile
                    handle_stage = txl.local_scalar("int32", init=tma_state.stage)
                    handle_phase = txl.local_scalar("int32", init=tma_state.phase)
                    mk.take(ab_empty, item - _AB_STAGES, at=(handle_stage, handle_phase), owns=ab_slot(handle_stage))
                    mk.take(launcher, item, owns=input_boxes(m_idx, head, k_tile))
                    txl.ptx["fence.proxy.async.shared::cta"]()
                    _advance(tma_state)

                    scale_word = k_tile * 4
                    sfa_row = m_idx * _TILE_M + lane
                    for row_block in range(4):
                        scale_offset = (sfa_row + row_block * 32) * (k_dim // _BLOCK)
                        txl.ptx.ld.global_.b32(
                            sfa_words[row_block], x_scale.ptr_to([scale_offset + scale_word])
                        )
                    txl.ptx.st.shared.v4.b32(
                        smem.ptr_to([_SFA_OFFSET + handle_stage * _SFA_STAGE_BYTES + lane * 16]),
                        sfa_words[0],
                        sfa_words[1],
                        sfa_words[2],
                        sfa_words[3],
                    )

                    sfb_row = head * _HEAD_DIM - (head % 2) * _QK_ROPE + lane
                    for row_block in range(8):
                        scale_offset = (sfb_row + row_block * 32) * (k_dim // _BLOCK)
                        txl.ptx.ld.global_.b32(
                            sfb_words[row_block], w_scale.ptr_to([scale_offset + scale_word])
                        )
                    txl.ptx.st.shared.v4.b32(
                        smem.ptr_to([_SFB_OFFSET + handle_stage * _SFB_STAGE_BYTES + lane * 16]),
                        sfb_words[0],
                        sfb_words[1],
                        sfb_words[2],
                        sfb_words[3],
                    )
                    txl.ptx.st.shared.v4.b32(
                        smem.ptr_to(
                            [_SFB_OFFSET + handle_stage * _SFB_STAGE_BYTES + 512 + lane * 16]
                        ),
                        sfb_words[4],
                        sfb_words[5],
                        sfb_words[6],
                        sfb_words[7],
                    )
                    txl.ptx.bar.warp.sync(txl.uint32(0xFFFFFFFF))
                    txl.ptx["fence.proxy.async.shared::cta"]()
                    with txl.if_(_elected()):
                        with txl.then_():
                            txl.ptx[_TMA_G2S_2D](
                                smem_base + _A_OFFSET + handle_stage * _A_STAGE_BYTES,
                                txl.address_of(a_map),
                                txl.cast(k_tile * _K_TILE, "int32"),
                                txl.cast(m_idx * _TILE_M, "int32"),
                                ab_pipe.full.ptr_to([handle_stage]),
                                txl.uint64(0),
                            )
                    with txl.if_(_elected()):
                        with txl.then_():
                            txl.ptx[_TMA_G2S_2D](
                                smem_base + _B_OFFSET + handle_stage * _B_STAGE_BYTES,
                                txl.address_of(b_map),
                                txl.cast(k_tile * _K_TILE, "int32"),
                                txl.cast(head * _HEAD_DIM, "int32"),
                                ab_pipe.full.ptr_to([handle_stage]),
                                txl.uint64(0),
                            )
                    # Port: the source arms ab_full before the stage's copies (records/cudnn_sm100_proj_rope_mxfp8_mxfp8in/plan.md).
                    with txl.if_(_elected()):
                        with txl.then_():
                            mk.give(ab_full, item, at=(handle_stage,), completion="target", tx=40_960,
                                    owns=ab_slot(handle_stage))
                advance_work(work)
            for _ in range(_AB_STAGES):
                _wait_plain(ab_pipe.empty.ptr_to([tma_state.stage]), tma_state.phase)
                _advance(tma_state)

        with mma_role:
            tmem_base = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tmem_base, tmem_slot.ptr_to([0]))
            mma_state = txl.PipelineState(_AB_STAGES, phase=0)
            acc_state = txl.PipelineState(_ACC_STAGES, phase=1)
            work = txl.local_scalar("int32", init=cluster_work_id)
            accumulate = txl.local_scalar("uint32")
            # One Task for the MMA warp's whole loop: every K tile's tcgen05.cp rewrites the scale-factor columns
            # the earlier MMAs read, ordered by the tcgen05 pipeline of this thread.
            mma = mk.task("mma", 0)
            mma.__enter__()
            mk.take(launcher, 0, owns=W((tmem_slot, 0, _TILE_M, _SFA_TMEM_COLUMN, _SFB_TMEM_COLUMN + 16)))
            with txl.while_(work < total_work):
                acc_stage = txl.local_scalar("int32", init=acc_state.stage)
                acc_phase = txl.local_scalar("int32", init=acc_state.phase)
                mk.take(acc_empty, ordinal(work) - _ACC_STAGES, at=(acc_stage, acc_phase), owns=acc_slot(acc_stage))
                txl.ptx.tcgen05.fence__after_thread_sync()
                _advance(acc_state)
                _m_idx, head = scheduler_coords(work)
                del _m_idx
                sfb_mma_base = txl.local_scalar(
                    "uint32", init=tmem_base + _SFB_TMEM_COLUMN + (head % 2) * 2
                )
                txl.assign(accumulate, txl.uint32(0))
                with txl.serial(k_dim // _K_TILE) as _k_tile:
                    handle_stage = txl.local_scalar("int32", init=mma_state.stage)
                    handle_phase = txl.local_scalar("int32", init=mma_state.phase)
                    mk.take(ab_full, ordinal(work) * k_tiles + _k_tile, at=(handle_stage, handle_phase),
                            owns=ab_slot(handle_stage))
                    _advance(mma_state)
                    with txl.if_(_elected()):
                        with txl.then_():
                            txl.ptx["tcgen05.cp.cta_group::1.32x128b.warpx4"](
                                txl.cast(tmem_base + _SFA_TMEM_COLUMN, "uint32"),
                                sfa_descriptor
                                + txl.cast(handle_stage * (_SFA_STAGE_BYTES // 16), "uint64"),
                            )
                    for half in range(2):
                        with txl.if_(_elected()):
                            with txl.then_():
                                txl.ptx["tcgen05.cp.cta_group::1.32x128b.warpx4"](
                                    txl.cast(tmem_base + _SFB_TMEM_COLUMN + half * 4, "uint32"),
                                    sfb_descriptor
                                    + txl.cast(
                                        handle_stage * (_SFB_STAGE_BYTES // 16) + half * 32,
                                        "uint64",
                                    ),
                                )
                    for kphase in range(4):
                        selector = txl.uint32(kphase * 0x40000000)
                        sfa_tmem_addr = txl.cast(tmem_base + _SFA_TMEM_COLUMN + selector, "uint32")
                        sfb_tmem_addr = txl.cast(sfb_mma_base + selector, "uint32")
                        runtime_instr_desc = txl.bitwise_and(
                            txl.uint32(_MMA_INSTR_BASE), txl.uint32(0x9FFFFFCF)
                        )
                        runtime_instr_desc = txl.bitwise_or(
                            runtime_instr_desc,
                            txl.bitwise_and(
                                txl.shift_right(sfa_tmem_addr, txl.uint32(1)),
                                txl.uint32(0x60000000),
                            ),
                        )
                        runtime_instr_desc = txl.bitwise_or(
                            runtime_instr_desc,
                            txl.bitwise_and(
                                txl.shift_right(sfb_tmem_addr, txl.uint32(26)), txl.uint32(0x30)
                            ),
                        )
                        with txl.if_(_elected()):
                            with txl.then_():
                                txl.ptx[_MMA_MXFP8](
                                    txl.cast(tmem_base + acc_stage * _HEAD_DIM, "uint32"),
                                    a_descriptor
                                    + txl.cast(
                                        handle_stage * (_A_STAGE_BYTES // 16) + kphase * 2, "uint64"
                                    ),
                                    b_descriptor
                                    + txl.cast(
                                        handle_stage * (_B_STAGE_BYTES // 16) + kphase * 2, "uint64"
                                    ),
                                    runtime_instr_desc,
                                    sfa_tmem_addr,
                                    sfb_tmem_addr,
                                    txl.ptx.pred(txl.cast(accumulate, "bool")),
                                )
                        txl.assign(accumulate, txl.uint32(1))
                    with txl.if_(_elected()):
                        with txl.then_():
                            mk.give(ab_empty, ordinal(work) * k_tiles + _k_tile, at=(handle_stage,),
                                    completion="tcgen05", owns=ab_slot(handle_stage))
                with txl.if_(_elected()):
                    with txl.then_():
                        mk.give(acc_full, ordinal(work), at=(acc_stage,), completion="tcgen05",
                                owns=acc_slot(acc_stage))
                advance_work(work)
            mma.__exit__(None, None, None)
            _advance(acc_state)
            _wait_plain(acc_pipe.empty.ptr_to([acc_state.stage]), acc_state.phase)

        with epilogue_role:
            tmem_base = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tmem_base, tmem_slot.ptr_to([0]))
            acc_state = txl.PipelineState(_ACC_STAGES, phase=0)
            work = txl.local_scalar("int32", init=cluster_work_id)
            values0 = txl.alloc_local((_BLOCK,), "float32")
            values1 = txl.alloc_local((_BLOCK,), "float32")
            drain_count = 8 if t2r_x8 else 32
            drain = txl.alloc_local((drain_count,), "float32")
            staged_words = txl.alloc_local((drain_count // 2,), "uint32")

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
                        acc_stage = txl.local_scalar("int32", init=acc_state.stage)
                        acc_phase = txl.local_scalar("int32", init=acc_state.phase)
                        mk.take(acc_full, ordinal(work), at=(acc_stage, acc_phase),
                                owns=acc_slot(acc_stage, warp * 32, warp * 32 + 32))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        _advance(acc_state)
                        row = warp * 32 + lane
                        if t2r_x8:
                            for group in range(6):
                                for chunk in range(4):
                                    tmem_address = txl.cast(
                                        tmem_base
                                        + (warp << 21)
                                        + acc_stage * _HEAD_DIM
                                        + group * 32
                                        + chunk * 8,
                                        "uint32",
                                    )
                                    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x8.b32"](
                                        *[drain[index] for index in range(8)], tmem_address
                                    )
                                    for pair in range(4):
                                        txl.ptx.cvt.rn.bf16x2.f32(
                                            staged_words[pair], drain[pair * 2 + 1], drain[pair * 2]
                                        )
                                    row_byte = _SACC_OFFSET + 2 * (
                                        row * _SACC_STRIDE + group * 32 + chunk * 8
                                    )
                                    for vector in range(2):
                                        txl.ptx.st.shared.v2.b32(
                                            smem.ptr_to([row_byte + vector * 8]),
                                            staged_words[vector * 2],
                                            staged_words[vector * 2 + 1],
                                        )
                        else:
                            for group in range(6):
                                tmem_address = txl.cast(
                                    tmem_base + (warp << 21) + acc_stage * _HEAD_DIM + group * 32,
                                    "uint32",
                                )
                                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                                    *[drain[index] for index in range(32)], tmem_address
                                )
                                for pair in range(16):
                                    txl.ptx.cvt.rn.bf16x2.f32(
                                        staged_words[pair], drain[pair * 2 + 1], drain[pair * 2]
                                    )
                                row_byte = _SACC_OFFSET + 2 * (row * _SACC_STRIDE + group * 32)
                                for vector in range(8):
                                    txl.ptx.st.shared.v2.b32(
                                        smem.ptr_to([row_byte + vector * 8]),
                                        staged_words[vector * 2],
                                        staged_words[vector * 2 + 1],
                                    )
                        # Port: the accumulator returns to the MMA warp after its loads complete and are
                        # fenced (records/cudnn_sm100_proj_rope_mxfp8_mxfp8in/plan.md).
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        txl.cuda.warp_sync()
                        with txl.if_(_elected()):
                            with txl.then_():
                                mk.give(acc_empty, ordinal(work), at=(acc_stage,),
                                        owns=acc_slot(acc_stage, warp * 32, warp * 32 + 32))

                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(384))
                cb = warp // 3
                fc = warp % 3
                tok0 = cb * _BLOCK
                f0 = fc * 64 + lane * 2
                col_amax0 = txl.local_scalar("float32", init=txl.float32(0.0))
                col_amax1 = txl.local_scalar("float32", init=txl.float32(0.0))

                with txl.if_(fc == 2):
                    with txl.then_():
                        lib = lane % 16
                        pcol0 = 128 + 4 * lib
                        roff = 32 * (lane // 16)
                        rf = txl.cast(lane // 16, "float32")
                        lf = txl.float32(1.0) - rf
                        cidx0 = 2 * lib + roff
                        for row_index in range(_BLOCK):
                            shared_byte = _SACC_OFFSET + 2 * (
                                (tok0 + row_index) * _SACC_STRIDE + pcol0
                            )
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
                            trig_offset = (token_base + tok0 + row_index) * _QK_ROPE + cidx0
                            txl.ptx.ld.global_.b16(cos0_b16, cos.ptr_to([trig_offset]))
                            txl.ptx.ld.global_.b16(cos1_b16, cos.ptr_to([trig_offset + 1]))
                            txl.ptx.ld.global_.b16(sin0_b16, sin.ptr_to([trig_offset]))
                            txl.ptx.ld.global_.b16(sin1_b16, sin.ptr_to([trig_offset + 1]))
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
                            txl.assign(values0[row_index], v0)
                            txl.assign(values1[row_index], v1)
                            txl.assign(col_amax0, _absmax(col_amax0, v0))
                            txl.assign(col_amax1, _absmax(col_amax1, v1))
                    with txl.else_():
                        for row_index in range(_BLOCK):
                            shared_byte = _SACC_OFFSET + 2 * (
                                (tok0 + row_index) * _SACC_STRIDE + f0
                            )
                            v0_b16 = txl.local_scalar("uint16")
                            v1_b16 = txl.local_scalar("uint16")
                            txl.ptx.ld.shared.v2.b16(v0_b16, v1_b16, smem.ptr_to([shared_byte]))
                            v0 = txl.local_scalar("float32")
                            v1 = txl.local_scalar("float32")
                            txl.ptx.cvt.f32.bf16(v0, v0_b16)
                            txl.ptx.cvt.f32.bf16(v1, v1_b16)
                            txl.assign(values0[row_index], v0)
                            txl.assign(values1[row_index], v1)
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
                for row_index in range(_BLOCK):
                    v0 = values0[row_index]
                    v1 = values1[row_index]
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
                        "uint32",
                    )
                    token = token_base + tok0 + row_index
                    with txl.if_((lane % 16) == 0):
                        with txl.then_():
                            row_scale_offset = (token * num_heads + head) * (
                                _HEAD_DIM // _BLOCK
                            ) + row_block
                            txl.ptx.st.global_.b8(
                                out_scales_row.ptr_to([row_scale_offset]),
                                txl.cast(row_scale, "uint8"),
                            )
                    inv_row = _e8m0_inverse(row_scale)
                    vr0, vr1 = _fmul2(v0, v1, inv_row, inv_row)
                    row_pair = txl.local_scalar("uint16")
                    txl.ptx.cvt.rn.satfinite.e4m3x2.f32(row_pair, vr1, vr0)
                    output_offset = (token * num_heads + head) * _HEAD_DIM + f0
                    txl.ptx.st.global_.b16(out_fp8_row.ptr_to([output_offset]), row_pair)

                for row_index in range(_BLOCK):
                    token = token_base + tok0 + row_index
                    v0 = values0[row_index]
                    v1 = values1[row_index]
                    vc0, vc1 = _fmul2(v0, v1, inv_col0, inv_col1)
                    col_pair = txl.local_scalar("uint16")
                    txl.ptx.cvt.rn.satfinite.e4m3x2.f32(col_pair, vc1, vc0)
                    output_offset = (token * num_heads + head) * _HEAD_DIM + f0
                    txl.ptx.st.global_.b16(out_fp8_col.ptr_to([output_offset]), col_pair)

                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(384))
                advance_work(work)

            epilogue.__exit__(None, None, None)
            with txl.if_(warp == 0):
                with txl.then_():
                    txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
                    txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                        tmem_base, txl.uint32(_TMEM_COLUMNS)
                    )

    kernel.__annotations__ = {
        "x_code": txl.Tensor((tokens * k_dim,), "uint8"),
        "x_scale": txl.Tensor((tokens * (k_dim // _BLOCK),), "uint8"),
        "w_code": txl.Tensor((num_heads * _HEAD_DIM * k_dim,), "uint8"),
        "w_scale": txl.Tensor((num_heads * _HEAD_DIM * (k_dim // _BLOCK),), "uint8"),
        "cos": txl.Tensor((tokens * _QK_ROPE,), "bfloat16"),
        "sin": txl.Tensor((tokens * _QK_ROPE,), "bfloat16"),
        "out_fp8_row": txl.Tensor((tokens * num_heads * _HEAD_DIM,), "uint8"),
        "out_scales_row": txl.Tensor((tokens * num_heads * (_HEAD_DIM // _BLOCK),), "uint8"),
        "out_fp8_col": txl.Tensor((tokens * num_heads * _HEAD_DIM,), "uint8"),
        "out_scales_col": txl.Tensor(((tokens // _BLOCK) * num_heads * _HEAD_DIM,), "uint8"),
    }
    return txl.kernel()(kernel)


def get_kernel(tokens, k_dim, num_heads, *, backend_config=None):
    return _make_kernel(tokens, k_dim, num_heads, backend_config=backend_config).func


def _quantize_mxfp8(torch, values):
    rows, k_dim = values.shape
    blocks = values.float().reshape(rows, k_dim // _BLOCK, _BLOCK)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    exponent = torch.ceil(torch.log2(amax / 448.0)).clamp(-127.0, 127.0)
    code = (
        (blocks * torch.pow(2.0, -exponent))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(rows, k_dim)
    )
    scale = (exponent.squeeze(-1) + 127.0).to(torch.uint8)
    return code, scale


def _dequantize_input(torch, code, scale):
    rows, k_dim = code.shape
    decoded = torch.pow(2.0, scale.float() - 127.0).unsqueeze(-1)
    return (code.float().reshape(rows, k_dim // _BLOCK, _BLOCK) * decoded).reshape(rows, k_dim)
