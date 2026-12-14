# This file is a TIRx port of code from DeepGEMM
# (https://github.com/deepseek-ai/DeepGEMM @ 559d79fb), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""DeepGEMM SM100 FP4 MQA logits decomposed into Tasks; see records/deepgemm_sm100_fp4_mqa_logits/plan.md."""

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.deepgemm.mqa_logits_fp4 import (
    Any,
    _align_up,
    _make_config,
    _weighted_relu_reduce,
    tvm_tirx,
)

R, W = mk.permission.R, mk.permission.W


def get_kernel(*, backend_config=None, **kwargs: Any):
    config = _make_config(**kwargs)
    num_heads = config.num_heads
    head_dim = config.head_dim
    block_q = config.block_q
    block_kv = config.block_kv
    num_q_stages = 3
    # DeepGEMM pipeline depth for FP4 (e2m1 KV is half-width).
    num_kv_stages = 10
    num_tmem_stages = 3
    num_specialized_threads = 128
    num_math_threads = 256
    num_math_warpgroups = num_math_threads // 128
    num_threads = num_specialized_threads + num_math_threads
    num_warps = num_threads // 32
    spec_warp_start = num_math_warpgroups * 4
    num_utccp_aligned_elems = 128
    umma_m = 128
    umma_n = block_q * num_heads
    umma_k = 64
    num_sfq = _align_up(block_q * num_heads, num_utccp_aligned_elems)
    num_sfkv = _align_up(block_kv, num_utccp_aligned_elems)
    real_num_sfq = block_q * num_heads
    swizzle_alignment = 8 * (head_dim // 2)
    smem_q_size_per_stage = block_q * num_heads * (head_dim // 2)
    smem_kv_size_per_stage = block_kv * (head_dim // 2)
    smem_sf_kv_size_per_stage = num_sfkv * 4
    smem_weight_size_per_stage = block_q * num_heads * 4
    num_accum_tmem_cols = block_q * num_heads * num_tmem_stages
    num_sfa_tmem_cols = num_sfq // 32
    num_sfb_tmem_cols = num_sfkv // 32
    num_tmem_cols = 32
    if num_accum_tmem_cols + num_sfa_tmem_cols + num_sfb_tmem_cols > 32:
        num_tmem_cols = 64
    if num_accum_tmem_cols + num_sfa_tmem_cols + num_sfb_tmem_cols > 64:
        num_tmem_cols = 128
    if num_accum_tmem_cols + num_sfa_tmem_cols + num_sfb_tmem_cols > 128:
        num_tmem_cols = 256
    if num_accum_tmem_cols + num_sfa_tmem_cols + num_sfb_tmem_cols > 256:
        num_tmem_cols = 512
    tmem_start_col_of_sfq = num_accum_tmem_cols
    tmem_start_col_of_sfkv = num_accum_tmem_cols + num_sfa_tmem_cols
    logits_tir_dtype = "float32" if config.logits_dtype == "float32" else "bfloat16"

    TMA_G2S_1D = (
        "cp.async.bulk.tensor.1d.shared::cluster.global"
        ".mbarrier::complete_tx::bytes.cta_group::1.L2::cache_hint"
    )
    TMA_G2S_2D = (
        "cp.async.bulk.tensor.2d.shared::cluster.global"
        ".mbarrier::complete_tx::bytes.cta_group::1.L2::cache_hint"
    )
    TCGEN05_CP = "tcgen05.cp.cta_group::1.32x128b.warpx4"
    TCGEN05_MMA = "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X"
    TCGEN05_LD_X32 = "tcgen05.ld.sync.aligned.32x32b.x32.b32"
    # setmaxnreg requires the entry allocation fixed by .minnctapersm.
    min_blocks = 1

    @txl.kernel()
    def sm100_fp4_mqa_logits(
        seq_len: "uint32",
        seq_len_kv: "uint32",
        max_seqlen_k: "uint32",
        logits_stride: "uint32",
        cu_seq_len_k_start: txl.Tensor((txl.int64(),), "int32"),
        cu_seq_len_k_end: txl.Tensor((txl.int64(),), "int32"),
        logits_flat: txl.Tensor((txl.int64(),), logits_tir_dtype),
        sf_kv_map: txl.Ptr(txl.TensorMap),
        kv_map: txl.Ptr(txl.TensorMap),
        weights_map: txl.Ptr(txl.TensorMap),
        sf_q_map: txl.Ptr(txl.TensorMap),
        q_map: txl.Ptr(txl.TensorMap),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=config.num_sms, block=num_warps * 32, programmatic_stream_serialization=True
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=min_blocks),
            backend_config=backend_config,
        )

        cache_policy_evict_normal = txl.uint64(0x1000000000000000)

        def replace_smem_desc_addr(desc, smem_ptr):
            shared_addr = txl.cuda.cvta_generic_to_shared(smem_ptr)
            start_addr = txl.cast(
                txl.bitwise_and(txl.shift_right(shared_addr, txl.uint32(4)), txl.uint32(0x3FFF)),
                "uint64",
            )
            return txl.bitwise_or(
                txl.bitwise_and(desc, txl.bitwise_not(txl.uint64(0x3FFF))), start_addr
            )

        def recompute_fp4_smem_desc(smem_ptr):
            # ldo=0, sdo=32, 64B swizzle.  This is the exact uniform descriptor
            # form produced by the former ``smem_desc="recompute"`` dispatch.
            shared_addr = txl.cuda.cvta_generic_to_shared(smem_ptr)
            start_addr = txl.cast(
                txl.bitwise_and(txl.shift_right(shared_addr, txl.uint32(4)), txl.uint32(0x3FFF)),
                "uint64",
            )
            return txl.bitwise_or(
                txl.shift_left(txl.uint64(0x80004020), txl.uint64(32)), start_addr
            )

        def emit_sf_transpose(buf, dst, lane, stage_idx, elem_base):
            # Out-of-place st.shared.v4 transpose; callers synchronize the
            # writing warp before publishing staging to an async reader.
            # ptx destinations are declared registers the instruction writes into.
            v = txl.alloc_local([4], "uint32")
            for i in range(4):
                txl.ptx.ld.shared.u32(v[i], buf.ptr_to([stage_idx, elem_base + i * 32 + lane]))
            txl.ptx.st.shared.v4.u32(
                dst.ptr_to([stage_idx, elem_base + lane * 4]), v[0], v[1], v[2], v[3]
            )

        sm_idx = txl.cta_id()
        thread_idx = txl.thread_id()
        warp_idx = txl.warp_id()
        warpgroup_idx = txl.cuda.warpgroup_id()
        lane_idx = txl.lane_id()
        # Keep the former dispatcher placement: one warp-elected prefetch for
        # each map, issued before any pipeline work.
        for tensor_map in (q_map, sf_q_map, weights_map, kv_map, sf_kv_map):
            with txl.if_(warp_idx == 0), txl.then_():
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    txl.ptx.prefetch.tensormap(txl.address_of(tensor_map))

        # SMEMPool owns the smem offsets; q/kv carry a 64B-atom swizzle (head_dim//2
        # B/row).  Allocation ORDER is the smem layout, so it is transcribed exactly.
        pool = txl.smem_pool()
        smem_q = pool.alloc(
            (num_q_stages, block_q * num_heads, head_dim // 2),
            "uint8",
            swizzle=txl.SwizzleMode.SWIZZLE_64B_ATOM,
            align=swizzle_alignment,
        )
        smem_kv = pool.alloc(
            (num_kv_stages, block_kv, head_dim // 2),
            "uint8",
            swizzle=txl.SwizzleMode.SWIZZLE_64B_ATOM,
            align=swizzle_alignment,
        )
        smem_sf_q = pool.alloc((num_q_stages, num_sfq), "uint32", align=16)
        smem_sf_q_t = pool.alloc((num_q_stages, num_sfq), "uint32", align=16)
        # 2D view for the copy_async(tma) dst: a fresh decl_tensor, NOT .view(shape)
        # (the shape-view keeps the rank-2 layout and mis-maps the 3D TMA write).
        smem_sf_q_2d = txl.decl_tensor(
            (num_q_stages, block_q, num_heads),
            "uint32",
            data=smem_sf_q.data,
            scope="shared.dyn",
            align=16,
        )
        smem_sf_kv = pool.alloc((num_kv_stages, num_sfkv), "uint32", align=16)
        smem_sf_kv_t = pool.alloc((num_kv_stages, num_sfkv), "uint32", align=16)
        smem_weights = pool.alloc((num_q_stages, block_q, num_heads), "float32", align=16)
        # Producer/consumer barrier pairs as Pipeline objects (full = data ready, empty
        # = slot free); each Pipeline runs mbarrier.init itself, no separate init loop.
        q_pipe = txl.Pipeline(
            pool,
            num_q_stages,
            full="tma",
            empty="mbar",
            init_full=1,
            init_empty=num_math_threads + 32,
        )
        kv_pipe = txl.Pipeline(
            pool, num_kv_stages, full="tma", empty="tcgen05", init_full=1, init_empty=1
        )
        tmem_pipe = txl.Pipeline(
            pool, num_tmem_stages, full="tcgen05", empty="mbar", init_full=1, init_empty=128
        )
        # Per-stage handoff from the transpose worker; staging reuse is
        # protected by the kv pipe.
        sf_ready = txl.MBarrier(pool, num_kv_stages)
        sf_ready.init(1)
        tmem_ptr_in_smem = pool.alloc((1,), "uint32", align=4)
        pool.commit()
        # TMEM operands are raw column addresses.  The fixed map is accumulator
        # columns first, then SFQ and SFKV; no TIR TMEM buffer view.
        tmem_col = 0
        sfq_tmem_col = tmem_start_col_of_sfq
        sfkv_tmem_col = tmem_start_col_of_sfkv
        launcher = mk.link()
        q_full = mk.link(mk.contracts.Mbarrier,q_pipe.full)
        q_empty = mk.link(mk.contracts.Mbarrier,q_pipe.empty)
        kv_full = mk.link(mk.contracts.Mbarrier,kv_pipe.full)
        kv_empty = mk.link(mk.contracts.Mbarrier,kv_pipe.empty)
        tm_full = mk.link(mk.contracts.Mbarrier, tmem_pipe.full)
        tm_empty = mk.link(mk.contracts.Mbarrier, tmem_pipe.empty)
        sf_transposed = mk.link(mk.contracts.Mbarrier,sf_ready)

        def q_stage(stage):
            return (W(smem_q[stage]),W(smem_sf_q[stage:stage+1,:]),
                    W(smem_sf_q_t[stage:stage+1,:]),W(smem_weights[stage:stage+1,:,:]))

        def q_operand(stage, present):
            """Q and its transposed scales as the stage's asynchronous operands, or none."""
            count = int(present) if isinstance(present, bool) else txl.if_then_else(present, 1, 0)
            return (R(smem_q.buf[stage:stage + count, :, :]), W(smem_sf_q_t[stage:stage + count, :]))

        def sf_stage(stage):
            return (W(smem_sf_kv[stage:stage+1,:]),W(smem_sf_kv_t[stage:stage+1,:]))

        def kv_stage(stage):
            return (W(smem_kv[stage]),*sf_stage(stage))

        def accum_stage(stage):
            return W((tmem_ptr_in_smem,stage*umma_n,(stage+1)*umma_n))

        scale_tmem = W((tmem_ptr_in_smem,sfq_tmem_col,sfkv_tmem_col+num_sfb_tmem_cols))
        for stage in range(num_q_stages):
            mk.give(q_empty, stage + num_q_stages * (1), at=(stage, 1), completion="init",owns=q_stage(stage))
        for stage in range(num_kv_stages):
            mk.give(kv_empty, stage + num_kv_stages * (1), at=(stage, 1), completion="init",owns=kv_stage(stage))
        for stage in range(num_tmem_stages):
            mk.give(tm_empty, stage + num_tmem_stages * (1), at=(stage, 1), completion="init",owns=accum_stage(stage))

        seq_k_start = txl.alloc_local([block_q], "uint32")
        seq_k_end = txl.alloc_local([block_q], "uint32")
        schedule_result = txl.alloc_local([2], "uint32")

        def store_logits(flat_offset, value):
            if config.logits_dtype == "float32":
                txl.ptx.st.global_.f32(logits_flat.ptr_to([flat_offset]), value)
            else:
                txl.ptx.st.global_.b16(logits_flat.ptr_to([flat_offset]), value)

        def load_schedule(q_idx):
            schedule_start = txl.local_scalar("uint32", init=txl.uint32(0xFFFFFFFF))
            schedule_end = txl.local_scalar("uint32", init=txl.uint32(0))
            for schedule_i in range(block_q):
                row_idx = txl.local_scalar(
                    "uint32",
                    init=txl.min(
                        q_idx * txl.uint32(block_q) + txl.uint32(schedule_i),
                        seq_len - txl.uint32(1),
                    ),
                )
                row_start = txl.local_scalar("int32")
                row_end = txl.local_scalar("int32")
                txl.ptx.ld.global_.s32(
                    row_start, cu_seq_len_k_start.ptr_to([txl.cast(row_idx, "int32")])
                )
                txl.ptx.ld.global_.s32(
                    row_end, cu_seq_len_k_end.ptr_to([txl.cast(row_idx, "int32")])
                )
                txl.ptx.mov.b32(
                    seq_k_start[schedule_i], txl.min(txl.cast(row_start, "uint32"), seq_len_kv)
                )
                txl.ptx.mov.b32(
                    seq_k_end[schedule_i], txl.min(txl.cast(row_end, "uint32"), seq_len_kv)
                )
                txl.assign(schedule_start, txl.min(schedule_start, seq_k_start[schedule_i]))
                txl.assign(schedule_end, txl.max(schedule_end, seq_k_end[schedule_i]))
            txl.assign(schedule_start, schedule_start // txl.uint32(4) * txl.uint32(4))
            num_kv_blocks = txl.local_scalar(
                "uint32",
                init=(schedule_end - schedule_start + txl.uint32(block_kv - 1))
                // txl.uint32(block_kv),
            )
            txl.ptx.mov.b32(schedule_result[0], schedule_start)
            txl.ptx.mov.b32(schedule_result[1], num_kv_blocks)

        # Pipeline constructors already ran mbarrier.init; fence + cta_sync publish them.
        txl.ptx.fence.mbarrier_init.release.cluster()

        # The tmem allocation is warp 10's, but it is NOT the mma role block:
        # it sits before the CTA-wide sync, with CTA-scope code after it, so it
        # is spelled as the original spells it -- a plain guard, no setmaxnreg.
        with txl.if_(warp_idx == spec_warp_start + 2), txl.then_():
            txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                txl.address_of(tmem_ptr_in_smem[0]), txl.uint32(num_tmem_cols)
            )
        txl.cuda.cta_sync()

        num_q_blocks = txl.local_scalar(
            "uint32", init=(seq_len + txl.uint32(block_q - 1)) // txl.uint32(block_q)
        )
        txl.ptx.griddepcontrol.wait()

        # ---------------- roles ----------------------------------------
        #
        sp = txl.specialize()
        q_tma = sp.role("q_tma", warps=[spec_warp_start], regs=56)
        kv_tma = sp.role("kv_tma", warps=[spec_warp_start + 1], regs=56)
        mma = sp.role("mma", warps=[spec_warp_start + 2], regs=56)
        sf_transpose = sp.role("sf_transpose", warps=[spec_warp_start + 3], regs=56)
        math = sp.role("math", warps=list(range(spec_warp_start)), regs=224)

        # ---------------- warp 8: Q + SFQ + weights ---------------------
        with q_tma:
            # elect_sync wraps the WHOLE loop, as the original does: the ring
            # cursors stay elect-lane locals on the uniform datapath. G3's
            # loop-level rule means this placement is preserved exactly.
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                q_state = txl.RingState(num_q_stages)
                q_idx = txl.local_scalar("uint32", init=sm_idx)
                with txl.while_(q_idx < num_q_blocks):
                    with mk.task('load_query', q_idx):
                        mk.take(q_empty, q_state.stage + num_q_stages * (q_state.phase ^ txl.uint32(1)), at=(q_state.stage, q_state.phase ^ txl.uint32(1)), owns=q_stage(q_state.stage))
                        q_inputs=(R((q_map,(0,head_dim//2),(q_idx*block_q*num_heads,(q_idx+1)*block_q*num_heads))),R((sf_q_map,(0,num_heads),(q_idx*block_q,(q_idx+1)*block_q))),R((weights_map,(0,num_heads),(q_idx*block_q,(q_idx+1)*block_q))))
                        mk.take(launcher,q_idx,owns=q_inputs)
                        # u32 row base -- the copy_async(tma) gmem-layout grouping now
                        # handles unsigned shape extents (no int32 cast needed).
                        q_row0 = txl.local_scalar("uint32", init=q_idx * txl.uint32(block_q * num_heads))
                        txl.ptx[TMA_G2S_2D](
                            smem_q[q_state.stage].ptr_to(0, 0),
                            txl.address_of(q_map),
                            txl.int32(0),
                            txl.cast(q_row0, "int32"),
                            q_pipe.full.ptr_to([q_state.stage]),
                            cache_policy_evict_normal,
                        )
                        q_blk0 = txl.local_scalar("uint32", init=q_idx * txl.uint32(block_q))
                        txl.ptx[TMA_G2S_2D](
                            smem_sf_q_2d.ptr_to([q_state.stage, 0, 0]),
                            txl.address_of(sf_q_map),
                            txl.int32(0),
                            txl.cast(q_blk0, "int32"),
                            q_pipe.full.ptr_to([q_state.stage]),
                            cache_policy_evict_normal,
                        )
                        txl.ptx[TMA_G2S_2D](
                            smem_weights.ptr_to([q_state.stage, 0, 0]),
                            txl.address_of(weights_map),
                            txl.int32(0),
                            txl.cast(q_blk0, "int32"),
                            q_pipe.full.ptr_to([q_state.stage]),
                            cache_policy_evict_normal,
                        )
                        mk.give(q_full, q_state.stage + num_q_stages * (q_state.phase), at=(q_state.stage, q_state.phase), owns=q_stage(q_state.stage), completion="target",tx=smem_q_size_per_stage+real_num_sfq*4+smem_weight_size_per_stage)
                    txl.assign(q_idx, q_idx + txl.uint32(config.num_sms))
                    q_state.advance()
            txl.cuda.warp_sync()

        # ---------------- warp 9: KV + SFKV -----------------------------
        with kv_tma:
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                kv_state = txl.RingState(num_kv_stages)
                q_idx = txl.local_scalar("uint32", init=sm_idx)
                with txl.while_(q_idx < num_q_blocks):
                    load_schedule(q_idx)
                    kv_start = txl.local_scalar("uint32", init=schedule_result[0])
                    num_kv_blocks = txl.local_scalar("uint32", init=schedule_result[1])
                    kv_idx = txl.local_scalar("uint32", init=txl.uint32(0))
                    with txl.while_(kv_idx < num_kv_blocks):
                        with mk.task('load_key_value', (q_idx, kv_idx)):
                            mk.take(kv_empty, kv_state.stage + num_kv_stages * (kv_state.phase ^ txl.uint32(1)), at=(kv_state.stage, kv_state.phase ^ txl.uint32(1)), owns=kv_stage(kv_state.stage))
                            kv_inputs=(R((kv_map,(0,head_dim//2),(kv_start+kv_idx*block_kv,kv_start+(kv_idx+1)*block_kv))),R((sf_kv_map,(kv_start+kv_idx*block_kv,kv_start+(kv_idx+1)*block_kv))))
                            mk.take(launcher, kv_idx, owns=kv_inputs)
                            kv_row0 = txl.local_scalar(
                                "uint32", init=kv_start + kv_idx * txl.uint32(block_kv)
                            )
                            txl.ptx[TMA_G2S_2D](
                                smem_kv[kv_state.stage].ptr_to(0, 0),
                                txl.address_of(kv_map),
                                txl.int32(0),
                                txl.cast(kv_row0, "int32"),
                                kv_pipe.full.ptr_to([kv_state.stage]),
                                cache_policy_evict_normal,
                            )
                            txl.ptx[TMA_G2S_1D](
                                smem_sf_kv.ptr_to([kv_state.stage, 0]),
                                txl.address_of(sf_kv_map),
                                txl.cast(kv_row0, "int32"),
                                kv_pipe.full.ptr_to([kv_state.stage]),
                                cache_policy_evict_normal,
                            )
                            mk.give(kv_full, kv_state.stage + num_kv_stages * (kv_state.phase), at=(kv_state.stage, kv_state.phase), owns=kv_stage(kv_state.stage), completion="target",tx=smem_kv_size_per_stage+smem_sf_kv_size_per_stage)
                        txl.assign(kv_idx, kv_idx + txl.uint32(1))
                        kv_state.advance()
                    txl.assign(q_idx, q_idx + txl.uint32(config.num_sms))

        # ---------------- warp 10: UTCCP + block-scaled MMA issuer -------
        with mma:
            tmem_allocated = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tmem_allocated, tmem_ptr_in_smem.ptr_to([0]))
            txl.cuda.trap_when_assert_failed(tmem_allocated == txl.uint32(0))
            desc_i = txl.local_scalar("uint32")
            # Encode the block-scaled instruction descriptor once; each K phase
            # rotates its SF id from this same base descriptor below.
            txl.cuda.tcgen05.encode_instr_descriptor_block_scaled(
                txl.address_of(desc_i),
                d_dtype="float32",
                a_dtype="float4_e2m1fn",
                b_dtype="float4_e2m1fn",
                sfa_dtype="float8_e8m0fnu",
                sfb_dtype="float8_e8m0fnu",
                M=umma_m,
                N=umma_n,
                K=umma_k,
                trans_a=False,
                trans_b=False,
                n_cta_groups=1,
            )
            # REGION D operand views: fp4 over the packed-uint8 smem bytes; .view also
            # carries elem_offset, giving the true buffer start under the pool.
            smem_kv_fp4 = smem_kv.buf.view("float4_e2m1fn")
            smem_q_fp4 = smem_q.buf.view("float4_e2m1fn")
            desc_sf = txl.local_scalar("uint64")
            txl.cuda.tcgen05.encode_matrix_descriptor(
                txl.address_of(desc_sf),
                txl.reinterpret(txl.uint64(0), ty="handle"),
                ldo=0,
                sdo=8,
                swizzle=0,
            )
            q_state = txl.RingState(num_q_stages)
            kv_state = txl.RingState(num_kv_stages)
            tmem_state = txl.RingState(num_tmem_stages)
            # The SFQ overwrite waits only when a previous MMA commit exists;
            # its stage/phase come from the K-owned current cursor.
            has_tmem_issue = txl.local_scalar("uint32", init=txl.uint32(0))
            q_idx = txl.local_scalar("uint32", init=sm_idx)
            with mk.task('mma_query', sm_idx):
                # The scale TMEM columns, and the schedule it reads per query block.
                mk.take(launcher, 0, owns=(scale_tmem, R(cu_seq_len_k_start[:]), R(cu_seq_len_k_end[:])))
            with txl.while_(q_idx < num_q_blocks):
                with mk.task('mma_query', sm_idx):
                    load_schedule(q_idx)
                    kv_start = txl.local_scalar("uint32", init=schedule_result[0])
                    num_kv_blocks = txl.local_scalar("uint32", init=schedule_result[1])
                    mk.take(q_full, q_state.stage + num_q_stages * (q_state.phase), at=(q_state.stage, q_state.phase), owns=(R(smem_sf_q[q_state.stage:q_state.stage + 1, :]), *q_operand(q_state.stage, True)))
                    emit_sf_transpose(smem_sf_q, smem_sf_q_t, lane_idx, q_state.stage, 0)
                    txl.cuda.warp_sync()
                    txl.ptx.fence.proxy.async_.shared__cta()
                    # Each tmem_pipe.full arrive commits all prior asynchronous
                    # TCGEN work from this issuer. Wait for the final commit from
                    # the preceding q block before overwriting its SFQ TMEM input.
                with txl.if_(has_tmem_issue != txl.uint32(0)), txl.then_():
                    previous_stage = txl.Select(
                        tmem_state.stage == txl.uint32(0),
                        txl.uint32(num_tmem_stages - 1),
                        tmem_state.stage - txl.uint32(1),
                    )
                    previous_phase = txl.Select(
                        tmem_state.stage == txl.uint32(0),
                        tmem_state.phase ^ txl.uint32(1),
                        tmem_state.phase,
                    )
                    # The wait on the MMA warp's own commit, in a Task of its own (a give and its take belong to
                    # different Tiles).
                    with mk.task("sfq_wait", sm_idx):
                        mk.take(tm_full, previous_stage + num_tmem_stages * (previous_phase), at=(previous_stage, previous_phase),
                                owns=())
                        txl.ptx.tcgen05.fence__after_thread_sync()
                with mk.task('mma_query', sm_idx):
                    # No MMA commit exists for an empty query range; do not
                    # issue an unused asynchronous scale copy that would outlive
                    # its Q stage and the final TMEM deallocation.
                    with txl.if_(txl.And(txl.cuda.elect_sync() != 0, num_kv_blocks > 0)), txl.then_():
                        txl.ptx[TCGEN05_CP](
                            txl.uint32(sfq_tmem_col),
                            replace_smem_desc_addr(desc_sf, smem_sf_q_t.ptr_to([q_state.stage, 0])),
                        )
                    txl.cuda.warp_sync()
                    kv_idx = txl.local_scalar("uint32", init=txl.uint32(0))
                    with txl.while_(kv_idx < num_kv_blocks):
                        # UMMA reads smem_kv (kv full); staged SF comes from the
                        # transpose worker (sf_ready).
                        mk.take(kv_full, kv_state.stage + num_kv_stages * (kv_state.phase), at=(kv_state.stage, kv_state.phase), owns=W(smem_kv[kv_state.stage]))
                        mk.take(sf_transposed, kv_state.stage + num_kv_stages * (kv_state.phase), at=(kv_state.stage, kv_state.phase), owns=sf_stage(kv_state.stage))
                        # cp + MMA share ONE elect scope: drops a redundant elect.sync per
                        # kv-iter and lets the cp overlap the MMA setup.
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            for sfkv_i in range(num_sfkv // num_utccp_aligned_elems):
                                txl.ptx[TCGEN05_CP](
                                    txl.uint32(sfkv_tmem_col + sfkv_i * 4),
                                    replace_smem_desc_addr(
                                        desc_sf,
                                        smem_sf_kv_t.ptr_to(
                                            [kv_state.stage, sfkv_i * num_utccp_aligned_elems]
                                        ),
                                    ),
                                )
                            for math_wg_i in range(num_math_warpgroups):
                                tmem_addr = txl.local_scalar(
                                    "uint32",
                                    init=txl.uint32(tmem_col) + tmem_state.stage * txl.uint32(umma_n),
                                )
                                mk.take(tm_empty, tmem_state.stage + num_tmem_stages * (tmem_state.phase ^ txl.uint32(1)), at=(tmem_state.stage, tmem_state.phase ^ txl.uint32(1)), owns=accum_stage(tmem_state.stage))
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                # REGION D: block-scaled FP4 UMMA, D = KV @ Q^K.  The
                                # first K=64 phase overwrites and the second accumulates;
                                # scale ids 0/2 select the two block-32 factors.
                                desc_i_local = txl.local_scalar("uint32", init=desc_i)
                                for ki in range(head_dim // umma_k):
                                    sf_linear = txl.local_scalar(
                                        "int32", init=txl.int32(ki * (umma_k // 32))
                                    )
                                    txl.cuda.runtime_instr_desc(
                                        txl.address_of(desc_i_local), sf_linear % (umma_k // 16)
                                    )
                                    txl.ptx[TCGEN05_MMA](
                                        tmem_addr,
                                        recompute_fp4_smem_desc(
                                            smem_kv_fp4.ptr_to(
                                                [kv_state.stage, math_wg_i * umma_m, ki * umma_k]
                                            )
                                        ),
                                        recompute_fp4_smem_desc(
                                            smem_q_fp4.ptr_to([q_state.stage, 0, ki * umma_k])
                                        ),
                                        desc_i_local,
                                        txl.cuda.get_tmem_addr(
                                            sfkv_tmem_col + math_wg_i * 4,
                                            sf_linear % 128 // 4,
                                            sf_linear // 128,
                                        ),
                                        txl.cuda.get_tmem_addr(
                                            sfq_tmem_col, sf_linear % 128 // 4, sf_linear // 128
                                        ),
                                        txl.ptx.pred(tvm_tirx.tirx.const(ki != 0, "bool")),
                                    )
                                mk.give(tm_full, tmem_state.stage + num_tmem_stages * (tmem_state.phase), at=(tmem_state.stage, tmem_state.phase),
                                        owns=(accum_stage(tmem_state.stage),
                                              *q_operand(q_state.stage, math_wg_i == num_math_warpgroups - 1
                                                        and kv_idx + txl.uint32(1) == num_kv_blocks)),
                                        completion="tcgen05")
                                txl.assign(has_tmem_issue, txl.uint32(1))
                                tmem_state.advance()
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(kv_empty, kv_state.stage + num_kv_stages * (kv_state.phase), at=(kv_state.stage, kv_state.phase), owns=kv_stage(kv_state.stage), completion="tcgen05")
                        txl.assign(kv_idx, kv_idx + txl.uint32(1))
                        kv_state.advance()
                    mk.give(q_empty, q_state.stage + num_q_stages * (q_state.phase), at=(q_state.stage, q_state.phase),
                            owns=(R(smem_sf_q[q_state.stage:q_state.stage + 1, :]), *q_operand(q_state.stage, num_kv_blocks == txl.uint32(0))))
                    txl.assign(q_idx, q_idx + txl.uint32(config.num_sms))
                    q_state.advance()

        # ---------------- warp 11: SF-KV transpose worker ---------------
        with sf_transpose:
            # Overlaps transpose(k+1) with the tcgen05 warp's UTCCP+MMA of block k.
            kv_state = txl.RingState(num_kv_stages)
            t_q_idx = txl.local_scalar("uint32", init=sm_idx)
            with txl.while_(t_q_idx < num_q_blocks):
                load_schedule(t_q_idx)
                t_num_kv = txl.local_scalar("uint32", init=schedule_result[1])
                t_kv_i = txl.local_scalar("uint32", init=txl.uint32(0))
                with txl.while_(t_kv_i < t_num_kv):
                    with mk.task('transpose_key_scales', (t_q_idx,t_kv_i)):
                        mk.take(kv_full, kv_state.stage + num_kv_stages * (kv_state.phase), at=(kv_state.stage, kv_state.phase), owns=sf_stage(kv_state.stage))
                        # The preceding tcgen05.cp read of this transposed stage
                        # completes through kv_pipe.empty before the TMA producer
                        # can refill the stage.  Reconnect that async-proxy read
                        # to the generic-proxy stores which now reuse the same
                        # physical shared-memory backing.
                        txl.ptx.fence.proxy.async_.shared__cta()
                        emit_sf_transpose(smem_sf_kv, smem_sf_kv_t, lane_idx, kv_state.stage, 0)
                        emit_sf_transpose(
                            smem_sf_kv, smem_sf_kv_t, lane_idx, kv_state.stage, num_utccp_aligned_elems
                        )
                        txl.cuda.warp_sync()
                        txl.ptx.fence.proxy.async_.shared__cta()
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(sf_transposed, kv_state.stage + num_kv_stages * (kv_state.phase), at=(kv_state.stage, kv_state.phase), owns=sf_stage(kv_state.stage))
                    txl.assign(t_kv_i, t_kv_i + txl.uint32(1))
                    kv_state.advance()
                txl.assign(t_q_idx, t_q_idx + txl.uint32(config.num_sms))

        # ---------------- warps 0-7: math + epilogue --------------------
        with math:
            accum = txl.alloc_local([num_heads], "float32")
            cached_weights = txl.alloc_local([block_q, num_heads], "float32")
            # f32-dense store offsets, hoisted and chained (+block_kv per split) to keep
            # nvrtc's u64 IMAD.WIDE out of the hot loop; bf16-dense keeps per-iter form.
            token_store_off = txl.alloc_local([block_q], "uint64")
            q_state = txl.RingState(num_q_stages)
            tmem_state = txl.RingState(
                num_tmem_stages, stage=warpgroup_idx, stride=num_math_warpgroups
            )
            math_thread_idx = txl.cast(txl.tid_in_role(), "uint32")
            q_idx = txl.local_scalar("uint32", init=sm_idx)
            with txl.while_(q_idx < num_q_blocks):
                load_schedule(q_idx)
                kv_start = txl.local_scalar("uint32", init=schedule_result[0])
                num_kv_blocks = txl.local_scalar("uint32", init=schedule_result[1])
                with mk.task('reduce_query', q_idx):
                    # The query block's logits rows (both warpgroups store into them).
                    mk.take(launcher, q_idx, owns=W(logits_flat[
                        q_idx * block_q * logits_stride : (q_idx + 1) * block_q * logits_stride]))
                    mk.take(q_full, q_state.stage + num_q_stages * (q_state.phase), at=(q_state.stage, q_state.phase), owns=R(smem_weights[q_state.stage:q_state.stage + 1, :, :]))
                    with txl.if_(num_kv_blocks > txl.uint32(0)), txl.then_():
                        for weight_i in range(block_q):
                            for weight_j in range(num_heads // 4):
                                weight_col = txl.local_scalar("int32", init=txl.int32(weight_j * 4))
                                txl.ptx.ld.shared.v4.f32(
                                    cached_weights[weight_i, weight_col],
                                    cached_weights[weight_i, weight_col + 1],
                                    cached_weights[weight_i, weight_col + 2],
                                    cached_weights[weight_i, weight_col + 3],
                                    smem_weights.ptr_to([q_state.stage, weight_i, weight_col]),
                                )
                        # Publish the generic-proxy weight reads before this
                        # consumer releases the Q stage for a later TMA overwrite.
                        txl.ptx.fence.proxy.async_.shared__cta()
                        if not config.compressed_logits and config.logits_dtype == "float32":
                            for tb_i in range(block_q):
                                txl.ptx.mov.b64(
                                    token_store_off[tb_i],
                                    txl.cast(q_idx * txl.uint32(block_q) + txl.uint32(tb_i), "uint64")
                                    * txl.cast(logits_stride, "uint64")
                                    + txl.cast(kv_start + math_thread_idx, "uint64"),
                                )
                        kv_idx = txl.local_scalar("uint32", init=txl.uint32(0))
                        with txl.while_(kv_idx < num_kv_blocks):
                            kv_offset = txl.local_scalar(
                                "uint32", init=kv_start + kv_idx * txl.uint32(block_kv) + math_thread_idx
                            )
                            mk.take(tm_full, tmem_state.stage + num_tmem_stages * (tmem_state.phase), at=(tmem_state.stage, tmem_state.phase),
                                    owns=(accum_stage(tmem_state.stage),
                                          *q_operand(q_state.stage, (kv_idx + txl.uint32(1) == num_kv_blocks)
                                                    & (warpgroup_idx == num_math_warpgroups - 1))))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            def store_row(q_inner_i, result):
                                if config.compressed_logits:
                                    q_offset = txl.local_scalar(
                                        "uint64",
                                        init=txl.cast(q_idx * txl.uint32(block_q) + txl.uint32(q_inner_i), "uint64")
                                        * txl.cast(logits_stride, "uint64"),
                                    )
                                    row_k_start = txl.local_scalar("uint32", init=seq_k_start[q_inner_i])
                                    row_k_end = txl.local_scalar("uint32", init=seq_k_end[q_inner_i])
                                    # Range-guarded store: if-converts to a predicated @P STG
                                    # for this kernel (unlike fp8's clamp-to-padding variant).
                                    with (
                                        txl.if_(
                                            tvm_tirx.tirx.all(
                                                row_k_start <= kv_offset, kv_offset < row_k_end
                                            )
                                        ),
                                        txl.then_(),
                                    ):
                                        store_logits(
                                            q_offset
                                            + txl.cast(kv_offset, "uint64")
                                            - txl.cast(row_k_start, "uint64"),
                                            result,
                                        )
                                elif config.logits_dtype == "float32":
                                    store_logits(token_store_off[q_inner_i], result)
                                else:
                                    # bf16-dense: per-iter offset; see token_store_off note.
                                    q_offset_bf16 = txl.local_scalar(
                                        "uint64",
                                        init=txl.cast(q_idx * txl.uint32(block_q) + txl.uint32(q_inner_i), "uint64")
                                        * txl.cast(logits_stride, "uint64"),
                                    )
                                    store_logits(q_offset_bf16 + txl.cast(kv_offset, "uint64"), result)
                            pending = None
                            for q_inner_i in range(block_q):
                                tmem_addr = txl.local_scalar(
                                    "uint32",
                                    init=txl.uint32(tmem_col)
                                    + tmem_state.stage * txl.uint32(umma_n)
                                    + txl.uint32(q_inner_i * num_heads),
                                )
                                # REGION E: TMEM->register read as 2x tcgen05.ld.32x32b.x32
                                # (DeepGEMM's 64-head shape); accum stays flat for the reduce.
                                txl.ptx[TCGEN05_LD_X32](
                                    *[accum[head_i] for head_i in range(num_heads // 2)],
                                    txl.cuda.get_tmem_addr(txl.uint32(tmem_col), 0, tmem_addr),
                                )
                                txl.ptx.tcgen05.wait__ld.sync.aligned()
                                tmem_addr_hi = txl.local_scalar(
                                    "uint32", init=tmem_addr + txl.uint32(num_heads // 2)
                                )
                                txl.ptx[TCGEN05_LD_X32](
                                    *[
                                        accum[num_heads // 2 + head_i]
                                        for head_i in range(num_heads // 2)
                                    ],
                                    txl.cuda.get_tmem_addr(txl.uint32(tmem_col), 0, tmem_addr_hi),
                                )
                                txl.ptx.tcgen05.wait__ld.sync.aligned()
                                if pending is not None:
                                    store_row(*pending)
                                if q_inner_i == block_q - 1:
                                    # Port: the accumulator's loads are ordered before the arrive (records/deepgemm_sm100_fp4_mqa_logits/plan.md).
                                    txl.ptx.tcgen05.fence__before_thread_sync()
                                    mk.give(tm_empty, tmem_state.stage + num_tmem_stages * (tmem_state.phase), at=(tmem_state.stage, tmem_state.phase), owns=accum_stage(tmem_state.stage))
                                result_f32 = _weighted_relu_reduce(
                                    accum, cached_weights, q_inner_i, num_heads
                                )
                                result = txl.local_scalar(
                                    logits_tir_dtype, init=txl.cast(result_f32, logits_tir_dtype)
                                )
                                if config.compressed_logits:
                                    # Port: a compressed row is stored after the next row's loads. The store's
                                    # range guard keeps it, and the release after it, ahead of that row's
                                    # reduction (records/deepgemm_sm100_fp4_mqa_logits/plan.md).
                                    pending = (q_inner_i, result)
                                else:
                                    store_row(q_inner_i, result)
                            if pending is not None:
                                store_row(*pending)
                            if not config.compressed_logits and config.logits_dtype == "float32":
                                for tb_i in range(block_q):
                                    txl.ptx.mov.b64(
                                        token_store_off[tb_i],
                                        token_store_off[tb_i] + txl.uint64(block_kv),
                                    )
                            txl.assign(kv_idx, kv_idx + txl.uint32(1))
                            tmem_state.advance()
                    mk.give(q_empty, q_state.stage + num_q_stages * (q_state.phase), at=(q_state.stage, q_state.phase),
                            owns=(R(smem_weights[q_state.stage:q_state.stage + 1, :, :]),
                                  *q_operand(q_state.stage, (num_kv_blocks > txl.uint32(0))
                                            & (warpgroup_idx == num_math_warpgroups - 1))))
                txl.assign(q_idx, q_idx + txl.uint32(config.num_sms))
                q_state.advance()
            txl.ptx.bar.sync(8, txl.uint32(num_math_threads))
            with txl.if_(warp_idx == 0), txl.then_():
                txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                    txl.uint32(tmem_col), txl.uint32(num_tmem_cols)
                )

    # `@txl.kernel` has no `attrs=`, so the launch metadata the original sets on
    # its PrimFunc is applied to the traced one here. `Kernel.func` is a plain
    # attribute (entry.py), and `Kernel.mod` reads it, so this reaches compile.
    main = sm100_fp4_mqa_logits.func
    return tvm_tirx.IRModule({"main": main})
