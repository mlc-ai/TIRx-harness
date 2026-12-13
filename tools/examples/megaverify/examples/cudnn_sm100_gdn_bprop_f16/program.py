# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 GDN FP16/BF16 backward: the original's prologue and persistent main kernel, their synchronization
declared as tasks and links (records/cudnn_sm100_gdn_bprop_f16/plan.md). Helpers, constants and the host code are the original's."""

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import R, W, tensor_map

from tirx_kernels.ported.cudnn.linear_attention.gdn_bprop_f16 import (
    _ARENA_BYTES,
    _A_DA_BASE,
    _BAR_A_ACC_READY,
    _BAR_A_DONE,
    _BAR_A_READY,
    _BAR_BETA_DONE,
    _BAR_BETA_READY,
    _BAR_DA_ACC_READY,
    _BAR_DA_READY,
    _BAR_DBETA_CG1_READY,
    _BAR_DGATE_CG1_READY,
    _BAR_DK_ATTN_DONE,
    _BAR_DK_ATTN_READY,
    _BAR_DK_SCALE_DONE,
    _BAR_DK_SCALE_READY,
    _BAR_DK_STATE_READY,
    _BAR_DK_STG_DONE,
    _BAR_DK_STG_READY,
    _BAR_DK_TOTAL_DONE,
    _BAR_DK_TOTAL_READY,
    _BAR_DM_ACC_DONE,
    _BAR_DM_ACC_READY,
    _BAR_DO_MMA_DONE,
    _BAR_DO_PRIME_READY,
    _BAR_DO_READY,
    _BAR_DQ_SCALE_DONE,
    _BAR_DQ_SCALE_READY,
    _BAR_DQ_STG_DONE,
    _BAR_DQ_STG_READY,
    _BAR_DQ_TOTAL_DONE,
    _BAR_DQ_TOTAL_READY,
    _BAR_DSTATE_ACC_READY,
    _BAR_DSTATE_INP_DONE,
    _BAR_DSTATE_INP_READY,
    _BAR_DSTATE_SCALE_DONE,
    _BAR_DSTATE_SMEM_READY,
    _BAR_DU_INP_READY,
    _BAR_DU_SCALE_DONE,
    _BAR_DU_SCALE_READY,
    _BAR_DU_TOTAL_READY,
    _BAR_DV_STG_DONE,
    _BAR_DV_STG_READY,
    _BAR_DYP_INP_READY,
    _BAR_DY_ACC_READY,
    _BAR_GATE_DONE,
    _BAR_GATE_READY,
    _BAR_KK_DONE,
    _BAR_KK_READY,
    _BAR_K_CG0_DONE,
    _BAR_K_MMA_DONE,
    _BAR_K_READY,
    _BAR_K_STATE_READY,
    _BAR_Q_CG1_DONE,
    _BAR_Q_MMA_DONE,
    _BAR_Q_READY,
    _BAR_SCHED_DONE,
    _BAR_SCHED_READY,
    _BAR_SDV_DONE,
    _BAR_STATE_DOT_DONE,
    _BAR_STATE_MMA_DONE,
    _BAR_STATE_READY,
    _BAR_TINV_READY,
    _BAR_TMEM_DONE,
    _BAR_U_ACC_READY,
    _BAR_U_READY,
    _BAR_V_MMA_DONE,
    _BAR_V_READY,
    _BAR_Y_READY,
    _BETA_BASE,
    _BT,
    _CUMPROD_BASE,
    _CUMSUMLOG_BASE,
    _DK,
    _DK_BASE,
    _DM_BASE,
    _DO_BASE,
    _DQ_BASE,
    _DSTATE_BASE,
    _DV,
    _DV_DY_BASE,
    _IDESC_M128_N128_B_BF16,
    _IDESC_M128_N64_AB_BF16,
    _IDESC_M128_N64_A_BF16,
    _IDESC_M128_N64_BF16,
    _IDESC_M128_N64_B_BF16,
    _IDESC_M64_N64_BF16,
    _KK_BASE,
    _K_BASE,
    _LN2,
    _MMA_F16,
    _Q_BASE,
    _RCP_LN2,
    _SCHED_BASE,
    _STATE_BASE,
    _TENSOR_MAP_ARRAYS,
    _TENSOR_MAP_BYTES,
    _TENSOR_MAP_WORDS,
    _TINV_BASE,
    _TMA_G2S_3D,
    _TMA_G2S_4D,
    _TMA_S2G_3D,
    _TMEM_MAILBOX,
    _TM_ACC0,
    _TM_ACC1,
    _TM_DSTATE,
    _TM_DSTATE_INP,
    _TM_DVDK,
    _TM_GK,
    _TM_INP0,
    _TM_INP1,
    _TM_Y,
    _TRY_WAIT_TICKS,
    _V_U_BASE,
    _acc_operand,
    _arrive_barrier,
    _barrier_ptr,
    _blockwise_16_to_32,
    _blockwise_32_to_64,
    _blockwise_8_to_16,
    _descriptor_slot,
    _elected,
    _exp2,
    _expect_tx,
    _fadd2,
    _ffma2,
    _fmul2,
    _fsub2,
    _invert_diagonal_8x8,
    _io_byte,
    _io_tile_byte,
    _ldmatrix_x1,
    _ldmatrix_x4,
    _lg2,
    _load_cu,
    _load_state_value,
    _load_tensormap,
    _load_work_item,
    _mma_m16n8k16,
    _mma_m16n8k8,
    _normalized_config,
    _opaque_zero,
    _pack_io_pair,
    _raw_descriptor,
    _rcp,
    _replace_tensormap_address,
    _replace_tensormap_dim,
    _shfl_bfly_f32,
    _shfl_down_f32,
    _shfl_idx_f32,
    _shfl_up_f32,
    _softplus,
    _state_byte,
    _stmatrix_x4,
    _store_state_value,
    _store_tensormap,
    _sub_io_pair,
    _swizzle_lin_128b,
    _swizzle_xor_128b,
    _tanh,
    _tcgen_commit,
    _tcgen_load_16x128x8,
    _tcgen_load_16x256x8,
    _tcgen_load_32x32x32,
    _tcgen_mma_ss,
    _tcgen_mma_ts,
    _tcgen_store_16x128x8,
    _tcgen_store_16x256x8,
    _tcgen_store_32x32x16,
    _tcgen_store_32x32x32,
    _tcgen_wait_load,
    _tcgen_wait_store,
    _tinv_row_ptr,
    _udiv_nonnegative,
    _unpack_io_pair,
    _wait_barrier,
    _work_rows,
)


# The source's barrier words that carry a handoff, by byte offset, with their stages. TMEM_DONE and the scheduler
# ring stay raw (records/cudnn_sm100_gdn_bprop_f16/plan.md).
_LINKED = {
    "q_ready": (_BAR_Q_READY, 1), "q_mma_done": (_BAR_Q_MMA_DONE, 1), "q_cg1_done": (_BAR_Q_CG1_DONE, 1),
    "k_ready": (_BAR_K_READY, 2), "k_mma_done": (_BAR_K_MMA_DONE, 2), "k_cg0_done": (_BAR_K_CG0_DONE, 2),
    "v_ready": (_BAR_V_READY, 1), "v_mma_done": (_BAR_V_MMA_DONE, 1), "do_ready": (_BAR_DO_READY, 1),
    "do_mma_done": (_BAR_DO_MMA_DONE, 1), "state_ready": (_BAR_STATE_READY, 1),
    "state_mma_done": (_BAR_STATE_MMA_DONE, 1), "gate_ready": (_BAR_GATE_READY, 2),
    "gate_done": (_BAR_GATE_DONE, 2), "beta_ready": (_BAR_BETA_READY, 2), "beta_done": (_BAR_BETA_DONE, 2),
    "dstate_acc_ready": (_BAR_DSTATE_ACC_READY, 1), "dstate_scale_done": (_BAR_DSTATE_SCALE_DONE, 1),
    "du_scale_ready": (_BAR_DU_SCALE_READY, 1), "du_scale_done": (_BAR_DU_SCALE_DONE, 1),
    "du_total_ready": (_BAR_DU_TOTAL_READY, 1), "dk_scale_ready": (_BAR_DK_SCALE_READY, 1),
    "dk_scale_done": (_BAR_DK_SCALE_DONE, 1), "dk_attn_ready": (_BAR_DK_ATTN_READY, 1),
    "dk_attn_done": (_BAR_DK_ATTN_DONE, 1), "dk_total_ready": (_BAR_DK_TOTAL_READY, 1),
    "dk_total_done": (_BAR_DK_TOTAL_DONE, 1), "dq_scale_ready": (_BAR_DQ_SCALE_READY, 1),
    "dq_scale_done": (_BAR_DQ_SCALE_DONE, 1), "dq_total_ready": (_BAR_DQ_TOTAL_READY, 1),
    "dq_total_done": (_BAR_DQ_TOTAL_DONE, 1), "kk_ready": (_BAR_KK_READY, 1), "kk_done": (_BAR_KK_DONE, 1),
    "a_acc_ready": (_BAR_A_ACC_READY, 1), "k_state_ready": (_BAR_K_STATE_READY, 1),
    "u_acc_ready": (_BAR_U_ACC_READY, 1), "dy_acc_ready": (_BAR_DY_ACC_READY, 1),
    "da_acc_ready": (_BAR_DA_ACC_READY, 1), "dm_acc_ready": (_BAR_DM_ACC_READY, 1),
    "dm_acc_done": (_BAR_DM_ACC_DONE, 1), "dk_state_ready": (_BAR_DK_STATE_READY, 1),
    "dstate_inp_ready": (_BAR_DSTATE_INP_READY, 1), "dstate_inp_done": (_BAR_DSTATE_INP_DONE, 1),
    "do_prime_ready": (_BAR_DO_PRIME_READY, 1), "du_inp_ready": (_BAR_DU_INP_READY, 1),
    "dyp_inp_ready": (_BAR_DYP_INP_READY, 1), "y_ready": (_BAR_Y_READY, 1), "tinv_ready": (_BAR_TINV_READY, 1),
    "a_ready": (_BAR_A_READY, 1), "a_done": (_BAR_A_DONE, 1), "u_ready": (_BAR_U_READY, 1),
    "dstate_smem_ready": (_BAR_DSTATE_SMEM_READY, 1), "state_dot_done": (_BAR_STATE_DOT_DONE, 1),
    "da_ready": (_BAR_DA_READY, 1), "dbeta_cg1_ready": (_BAR_DBETA_CG1_READY, 1),
    "dgate_cg1_ready": (_BAR_DGATE_CG1_READY, 1), "dq_stg_ready": (_BAR_DQ_STG_READY, 1),
    "dq_stg_done": (_BAR_DQ_STG_DONE, 1), "dk_stg_ready": (_BAR_DK_STG_READY, 1),
    "dk_stg_done": (_BAR_DK_STG_DONE, 1), "dv_stg_ready": (_BAR_DV_STG_READY, 1),
    "dv_stg_done": (_BAR_DV_STG_DONE, 1), "sdv_done": (_BAR_SDV_DONE, 1),
}
# Links whose handoffs carry Tensor Memory: their takes fence with tcgen05.fence::after_thread_sync.
_TMEM_LINKS = {
    "dstate_acc_ready", "dstate_scale_done", "du_scale_ready", "du_scale_done", "du_total_ready", "dk_scale_ready",
    "dk_scale_done", "dk_attn_ready", "dk_attn_done", "dk_total_ready", "dk_total_done", "dq_scale_ready",
    "dq_scale_done", "dq_total_ready", "dq_total_done", "kk_ready", "kk_done", "a_acc_ready", "k_state_ready",
    "u_acc_ready", "dy_acc_ready", "da_acc_ready", "dm_acc_ready", "dk_state_ready", "dstate_inp_ready",
    "do_prime_ready", "du_inp_ready", "dyp_inp_ready", "y_ready", "tinv_ready", "a_ready", "u_ready", "da_ready",
    "dv_stg_ready",
}


class _Bar(txl.TCGen05Bar):
    """The source's barrier word(s) at a fixed byte offset of the arena, as the Mbarrier contract names them: a
    shared view, no instruction. Its arrive is the source's (``mbarrier.arrive.shared.b64`` without a count)."""

    def __init__(self, buf, depth):
        self.buf, self.depth = buf, depth
        self._remote_cta_id, self.phase_offset, self.leader = None, 0, None

    def _arrive(self, bar, pred=None, count=None):
        if pred is None and count is None:
            txl.ptx.mbarrier.arrive.shared.b64(bar)
        else:
            super()._arrive(bar, pred=pred, count=count)


def _shared_views(pool):
    """Views of the barrier words that carry handoffs and of the TMEM mailbox, at the source's offsets (the pool is
    the arena's: no instruction, the addresses the source computes)."""
    views = {}

    def at(offset, shape, dtype):
        pad = offset - pool.offset
        if pad < 0:
            raise AssertionError(f"shared views out of order at {offset}")
        if pad:
            pool.alloc((pad,), "uint8")
        return pool.alloc(shape, dtype)

    for offset, name in sorted((offset, name) for name, (offset, _) in _LINKED.items()):
        depth = _LINKED[name][1]
        views[name] = _Bar(at(offset, (depth,), "uint64"), depth)
    mailbox = at(_TMEM_MAILBOX, (1,), "int32")
    return views, mailbox


def _make_prologue(
    *, run_order, order_generate, dynamic_scheduler, n_heads_out, cu_dtype, backend_config=None
):
    cu_t = "int64" if cu_dtype == "int64" else "int32"

    @txl.kernel()
    def prologue(
        base_q: txl.Tensor((txl.int64(),), "int64"),
        base_k: txl.Tensor((txl.int64(),), "int64"),
        base_v: txl.Tensor((txl.int64(),), "int64"),
        base_do: txl.Tensor((txl.int64(),), "int64"),
        base_checkpoint: txl.Tensor((txl.int64(),), "int64"),
        base_dq: txl.Tensor((txl.int64(),), "int64"),
        base_dk: txl.Tensor((txl.int64(),), "int64"),
        base_dv: txl.Tensor((txl.int64(),), "int64"),
        descriptor_workspace: txl.Tensor((txl.int64(),), "int64"),
        cu_seqlens: txl.Tensor((txl.int64(),), cu_t),
        q: txl.Tensor((txl.int64(),), "uint8"),
        k: txl.Tensor((txl.int64(),), "uint8"),
        v: txl.Tensor((txl.int64(),), "uint8"),
        do: txl.Tensor((txl.int64(),), "uint8"),
        checkpoint: txl.Tensor((txl.int64(),), "uint8"),
        dq: txl.Tensor((txl.int64(),), "uint8"),
        dk: txl.Tensor((txl.int64(),), "uint8"),
        dv: txl.Tensor((txl.int64(),), "uint8"),
        work_item_staging: txl.Tensor((txl.int64(),), "int32"),
        work_count: txl.Tensor((txl.int64(),), "int32"),
        work_items: txl.Tensor((txl.int64(),), "int32"),
        scheduler_all: txl.Tensor((txl.int64(),), "int32"),
        n_batch: "int32",
        q_row_stride_bytes: "int32",
        k_row_stride_bytes: "int32",
        v_row_stride_bytes: "int32",
        do_row_stride_bytes: "int32",
        checkpoint_row_stride_bytes: "int32",
        dq_row_stride_bytes: "int32",
        dk_row_stride_bytes: "int32",
        dv_row_stride_bytes: "int32",
        checkpoint_every_n: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=1, block=32 * 32), backend_config=backend_config
        )

        launcher = mk.link()
        thread = txl.thread_id()
        warp = txl.warp_id()
        map_payload = txl.alloc_local((16,), "uint64")
        preload_maps = (base_q, base_k, base_v, base_do, base_checkpoint, base_dq, base_dk, base_dv)
        for array_index, base_map in enumerate(preload_maps):
            with txl.if_(warp == array_index), txl.then_():
                with txl.if_(_elected()), txl.then_():
                    with mk.task("publish_descriptors", array_index):
                        # The template image stays in this lane's registers until the publication below.
                        mk.take(launcher, array_index, owns=R(base_map[0:16]))
                        _load_tensormap(map_payload, base_map)

        if run_order:
            order_arena = txl.alloc_tensor((32_776,), "uint8", scope="shared.dyn", align=16)
            order_work = mk.task("order_work", 0)
            order_work.__enter__()
            # Every row the CTA orders and writes, the arena of the network, the count and the four scheduler cells:
            # one collective task, its passes joined by the source's __syncthreads.
            mk.take(launcher, 0, owns=(
                W(order_arena[0:32_776]),
                W(work_items[0 : work_items.shape[0]]),
                (W if order_generate else R)(work_count[0:1]),
                R(cu_seqlens[0 : n_batch + 1]) if order_generate
                else R(work_item_staging[0 : work_item_staging.shape[0]]),
                W(scheduler_all[0:4]),
            ))
            with txl.if_(thread == 0), txl.then_():
                for scheduler_word in range(4):
                    txl.ptx.st.global_.s32(scheduler_all.ptr_to([scheduler_word]), txl.int32(0))

            item_count = txl.local_scalar("int32")
            if order_generate:
                txl.assign(item_count, n_batch * n_heads_out)
                with txl.if_(thread == 0), txl.then_():
                    txl.ptx.st.global_.s32(work_count.ptr_to([0]), item_count)
            else:
                txl.ptx.ld.global_.s32(item_count, work_count.ptr_to([0]))

            def write_work_item(destination, source):
                if order_generate:
                    batch = source // n_heads_out
                    head = source - batch * n_heads_out
                    begin = _load_cu(cu_seqlens, batch, cu_dtype)
                    end = _load_cu(cu_seqlens, batch + 1, cu_dtype)
                    chunks = (end - begin + _BT - 1) // _BT
                    txl.ptx.st.global_.v4.b32(
                        work_items.ptr_to([destination * 8]), batch, head, txl.int32(0), chunks
                    )
                    txl.ptx.st.global_.v4.b32(
                        work_items.ptr_to([destination * 8 + 4]), txl.int32(0), chunks, begin, end
                    )
                else:
                    for field in range(8):
                        value = txl.local_scalar("int32")
                        txl.ptx.ld.global_.s32(
                            value, work_item_staging.ptr_to([source * 8 + field])
                        )
                        txl.ptx.st.global_.s32(work_items.ptr_to([destination * 8 + field]), value)

            with txl.if_(item_count > 4096), txl.then_():
                item = txl.local_scalar("int32", init=thread)
                with txl.while_(item < item_count):
                    write_work_item(item, item)
                    txl.assign(item, item + 1024)
            with txl.if_(item_count <= 4096), txl.then_():
                with txl.if_(thread == 0), txl.then_():
                    txl.ptx.st.shared.v2.u32(
                        order_arena.ptr_to([32_768]),
                        txl.uint32(2_147_483_647),
                        txl.uint32(0x80000000),
                    )
                padded_count = txl.local_scalar("int32", init=txl.int32(1))
                with txl.while_(padded_count < item_count):
                    txl.assign(padded_count, padded_count * 2)
                txl.cuda.cta_sync()
                local_min = txl.local_scalar("int32", init=txl.int32(2_147_483_647))
                local_max = txl.local_scalar("int32", init=txl.int32(-2_147_483_648))
                for element in range(4):
                    item = thread + element * 1024
                    with txl.if_(item < padded_count), txl.then_():
                        key = txl.local_scalar("int32", init=txl.int32(-2_147_483_648))
                        with txl.if_(item < item_count), txl.then_():
                            if order_generate:
                                batch = item // n_heads_out
                                begin = _load_cu(cu_seqlens, batch, cu_dtype)
                                end = _load_cu(cu_seqlens, batch + 1, cu_dtype)
                                txl.assign(key, (end - begin + _BT - 1) // _BT)
                            else:
                                cstart = txl.local_scalar("int32")
                                cend = txl.local_scalar("int32")
                                txl.ptx.ld.global_.s32(
                                    cstart, work_item_staging.ptr_to([item * 8 + 4])
                                )
                                txl.ptx.ld.global_.s32(
                                    cend, work_item_staging.ptr_to([item * 8 + 5])
                                )
                                txl.assign(key, cend - cstart)
                        txl.ptx.st.shared.s32(order_arena.ptr_to([item * 4]), key)
                        txl.ptx.st.shared.s32(order_arena.ptr_to([16_384 + item * 4]), item)
                        with txl.if_(item < item_count), txl.then_():
                            txl.assign(local_min, txl.if_then_else(local_min < key, local_min, key))
                            txl.assign(local_max, txl.if_then_else(local_max > key, local_max, key))
                old = txl.local_scalar("int32")
                txl.ptx["atom.shared::cta.min.s32"](old, order_arena.ptr_to([32_768]), local_min)
                txl.ptx["atom.shared::cta.max.s32"](old, order_arena.ptr_to([32_772]), local_max)
                txl.cuda.cta_sync()
                spread_min = txl.local_scalar("int32")
                spread_max = txl.local_scalar("int32")
                txl.ptx.ld.shared.s32(spread_min, order_arena.ptr_to([32_768]))
                txl.ptx.ld.shared.s32(spread_max, order_arena.ptr_to([32_772]))
                with txl.if_(spread_min == spread_max), txl.then_():
                    destination = txl.local_scalar("int32", init=thread)
                    with txl.while_(destination < item_count):
                        write_work_item(destination, destination)
                        txl.assign(destination, destination + 1024)
                with txl.if_(spread_min != spread_max), txl.then_():
                    network = txl.local_scalar("int32", init=txl.int32(2))
                    with txl.while_(network <= padded_count):
                        distance = txl.local_scalar("int32", init=network // 2)
                        with txl.while_(distance > 0):
                            for element in range(4):
                                item = thread + element * 1024
                                partner = txl.bitwise_xor(item, distance)
                                with (
                                    txl.if_(txl.And(item < padded_count, partner > item)),
                                    txl.then_(),
                                ):
                                    key_i = txl.local_scalar("int32")
                                    key_j = txl.local_scalar("int32")
                                    txl.ptx.ld.shared.s32(key_i, order_arena.ptr_to([item * 4]))
                                    txl.ptx.ld.shared.s32(key_j, order_arena.ptr_to([partner * 4]))
                                    ascending = ((item // network) % 2) == 0
                                    swap = txl.Or(
                                        txl.And(ascending, key_i < key_j),
                                        txl.And(txl.Not(ascending), key_i > key_j),
                                    )
                                    with txl.if_(swap), txl.then_():
                                        index_i = txl.local_scalar("int32")
                                        index_j = txl.local_scalar("int32")
                                        txl.ptx.ld.shared.s32(
                                            index_i, order_arena.ptr_to([16_384 + item * 4])
                                        )
                                        txl.ptx.ld.shared.s32(
                                            index_j, order_arena.ptr_to([16_384 + partner * 4])
                                        )
                                        txl.ptx.st.shared.s32(order_arena.ptr_to([item * 4]), key_j)
                                        txl.ptx.st.shared.s32(
                                            order_arena.ptr_to([partner * 4]), key_i
                                        )
                                        txl.ptx.st.shared.s32(
                                            order_arena.ptr_to([16_384 + item * 4]), index_j
                                        )
                                        txl.ptx.st.shared.s32(
                                            order_arena.ptr_to([16_384 + partner * 4]), index_i
                                        )
                            txl.cuda.cta_sync()
                            txl.assign(distance, distance // 2)
                        txl.assign(network, network * 2)
                    for element in range(4):
                        destination = thread + element * 1024
                        with txl.if_(destination < item_count), txl.then_():
                            source = txl.local_scalar("int32")
                            txl.ptx.ld.shared.s32(
                                source, order_arena.ptr_to([16_384 + destination * 4])
                            )
                            write_work_item(destination, source)
            order_work.__exit__(None, None, None)

        bases = (q, k, v, do, checkpoint, dq, dk, dv)
        strides = (
            q_row_stride_bytes,
            k_row_stride_bytes,
            v_row_stride_bytes,
            do_row_stride_bytes,
            checkpoint_row_stride_bytes,
            dq_row_stride_bytes,
            dk_row_stride_bytes,
            dv_row_stride_bytes,
        )
        for array_index in range(8):
            with txl.if_(warp == array_index), txl.then_():
                with txl.if_(_elected()), txl.then_():
                  with mk.task("publish_descriptors", array_index):
                    # This array's descriptor of every sequence; the next launch reads them.
                    slots = (array_index * n_batch * 16, (array_index + 1) * n_batch * 16)
                    mk.take(launcher, array_index, owns=(
                        R(cu_seqlens[0 : n_batch + 1]), W(descriptor_workspace[slots[0] : slots[1]]),
                    ))
                    checkpoint_prefix = txl.local_scalar("int32", init=txl.int32(0))
                    with txl.serial(n_batch) as batch:
                        begin = _load_cu(cu_seqlens, batch, cu_dtype)
                        end = _load_cu(cu_seqlens, batch + 1, cu_dtype)
                        length = end - begin
                        slot = _descriptor_slot(descriptor_workspace, n_batch, array_index, batch)
                        _store_tensormap(slot, map_payload)
                        if array_index == 4:
                            count = txl.local_scalar("int32", init=txl.int32(0))
                            with txl.if_(length > 0), txl.then_():
                                txl.assign(count, (length - 1) // checkpoint_every_n + 1)
                            _replace_tensormap_address(
                                slot,
                                checkpoint.ptr_to(
                                    [
                                        txl.cast(checkpoint_prefix, "int64")
                                        * checkpoint_row_stride_bytes
                                    ]
                                ),
                            )
                            _replace_tensormap_dim(slot, 2, count)
                            txl.assign(checkpoint_prefix, checkpoint_prefix + count)
                        else:
                            _replace_tensormap_address(
                                slot,
                                bases[array_index].ptr_to(
                                    [txl.cast(begin, "int64") * strides[array_index]]
                                ),
                            )
                            _replace_tensormap_dim(slot, 2, length)
                    txl.ptx.fence.proxy.tensormap__generic.release.gpu()

    return prologue


def _make_main(
    *,
    num_sms,
    io_dtype,
    cu_dtype,
    use_initial_state,
    use_dstate_in,
    use_dstate0,
    log_gate,
    safe_gate,
    beta_sigmoid,
    dynamic_scheduler,
    q_ratio,
    k_ratio,
    v_ratio,
    n_heads_out,
    backend_config=None,
):
    io_t = "float16" if io_dtype == "float16" else "bfloat16"
    cu_t = "int64" if cu_dtype == "int64" else "int32"
    beta_t = io_t if beta_sigmoid else "float32"
    first_state_chunk = 0 if use_initial_state else 1
    idesc_delta = 1152 if io_dtype == "float16" else 0
    idesc_m64_n64 = _IDESC_M64_N64_BF16 - idesc_delta
    idesc_m128_n64 = _IDESC_M128_N64_BF16 - idesc_delta
    idesc_m128_n64_a = _IDESC_M128_N64_A_BF16 - idesc_delta
    idesc_m128_n64_b = _IDESC_M128_N64_B_BF16 - idesc_delta
    idesc_m128_n64_ab = _IDESC_M128_N64_AB_BF16 - idesc_delta
    idesc_m128_n128_b = _IDESC_M128_N128_B_BF16 - idesc_delta

    @txl.kernel()
    def main(
        descriptor_workspace: txl.Tensor((txl.int64(),), "int64"),
        n_desc: "int32",
        gate: txl.Tensor((txl.int64(),), "float32"),
        a_log: txl.Tensor((txl.int64(),), "float32"),
        dt_bias: txl.Tensor((txl.int64(),), "float32"),
        beta: txl.Tensor((txl.int64(),), beta_t),
        dgate: txl.Tensor((txl.int64(),), "float32"),
        dbeta: txl.Tensor((txl.int64(),), beta_t),
        cu_seqlens: txl.Tensor((txl.int64(),), cu_t),
        dstate0: txl.Tensor((txl.int64(),), "float32"),
        dstate_in: txl.Tensor((txl.int64(),), "float32"),
        work_items: txl.Tensor((txl.int64(),), "int32"),
        work_count: txl.Tensor((txl.int64(),), "int32"),
        scheduler: txl.Tensor((txl.int64(),), "int32"),
        scale: "float32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=num_sms, block=12 * 32, cluster=(1, 1, 1)),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1, required_block_size=True),
            backend_config=backend_config,
        )

        arena = txl.alloc_tensor((_ARENA_BYTES,), "uint8", scope="shared.dyn", align=1024)
        pool = txl.smem_pool(base=arena)
        thread = txl.thread_id()
        warp = txl.warp_id()
        lane = txl.lane_id()
        _cluster_x, _cluster_y, _cluster_z = (
            txl.cuda.cluster_cta_id("x"),
            txl.cuda.cluster_cta_id("y"),
            txl.cuda.cluster_cta_id("z"),
        )

        protocol = (
            (_BAR_Q_READY, 1, 1),
            (_BAR_Q_MMA_DONE, 1, 1),
            (_BAR_Q_CG1_DONE, 1, 128),
            (_BAR_K_READY, 2, 1),
            (_BAR_K_MMA_DONE, 2, 1),
            (_BAR_K_CG0_DONE, 2, 128),
            (_BAR_V_READY, 1, 1),
            (_BAR_V_MMA_DONE, 1, 1),
            (_BAR_DO_READY, 1, 1),
            (_BAR_DO_MMA_DONE, 1, 1),
            (_BAR_STATE_READY, 1, 1),
            (_BAR_STATE_MMA_DONE, 1, 1),
            (_BAR_GATE_READY, 2, 32),
            (_BAR_GATE_DONE, 2, 256),
            (_BAR_BETA_READY, 2, 32),
            (_BAR_BETA_DONE, 2, 256),
            (_BAR_DSTATE_ACC_READY, 1, 1),
            (_BAR_DSTATE_SCALE_DONE, 1, 128),
            (_BAR_DU_SCALE_READY, 1, 1),
            (_BAR_DU_SCALE_DONE, 1, 128),
            (_BAR_DU_TOTAL_READY, 1, 1),
            (_BAR_DK_SCALE_READY, 1, 1),
            (_BAR_DK_SCALE_DONE, 1, 128),
            (_BAR_DK_ATTN_READY, 1, 1),
            (_BAR_DK_ATTN_DONE, 1, 128),
            (_BAR_DK_TOTAL_READY, 1, 1),
            (_BAR_DK_TOTAL_DONE, 1, 128),
            (_BAR_DQ_SCALE_READY, 1, 1),
            (_BAR_DQ_SCALE_DONE, 1, 128),
            (_BAR_DQ_TOTAL_READY, 1, 1),
            (_BAR_DQ_TOTAL_DONE, 1, 128),
            (_BAR_KK_READY, 1, 1),
            (_BAR_KK_DONE, 1, 128),
            (_BAR_A_ACC_READY, 1, 1),
            (_BAR_K_STATE_READY, 1, 1),
            (_BAR_U_ACC_READY, 1, 1),
            (_BAR_DY_ACC_READY, 1, 1),
            (_BAR_DA_ACC_READY, 1, 1),
            (_BAR_DM_ACC_READY, 1, 1),
            (_BAR_DM_ACC_DONE, 1, 128),
            (_BAR_DK_STATE_READY, 1, 1),
            (_BAR_DSTATE_INP_READY, 1, 128),
            (_BAR_DSTATE_INP_DONE, 1, 1),
            (_BAR_DO_PRIME_READY, 1, 128),
            (_BAR_DU_INP_READY, 1, 128),
            (_BAR_DYP_INP_READY, 1, 128),
            (_BAR_Y_READY, 1, 128),
            (_BAR_TINV_READY, 1, 128),
            (_BAR_A_READY, 1, 128),
            (_BAR_A_DONE, 1, 1),
            (_BAR_U_READY, 1, 128),
            (_BAR_DSTATE_SMEM_READY, 1, 128),
            (_BAR_STATE_DOT_DONE, 1, 128),
            (_BAR_DA_READY, 1, 128),
            (_BAR_DBETA_CG1_READY, 1, 128),
            (_BAR_DGATE_CG1_READY, 1, 128),
            (_BAR_DQ_STG_READY, 1, 128),
            (_BAR_DQ_STG_DONE, 1, 32),
            (_BAR_DK_STG_READY, 1, 128),
            (_BAR_DK_STG_DONE, 1, 32),
            (_BAR_DV_STG_READY, 1, 128),
            (_BAR_DV_STG_DONE, 1, 32),
            (_BAR_SDV_DONE, 1, 1),
            (_BAR_TMEM_DONE, 1, 256),
            (_BAR_SCHED_READY, 2, 1),
            (_BAR_SCHED_DONE, 2, 11),
        )
        with txl.if_(warp == 9), txl.then_():
            with txl.if_(_elected()), txl.then_():
                for offset, stages, count in protocol:
                    for stage in range(stages):
                        txl.ptx.mbarrier.init.shared.b64(
                            _barrier_ptr(arena, offset, stage), txl.uint32(count)
                        )

        # ---- links (records/cudnn_sm100_gdn_bprop_f16/plan.md): each on the source's barrier word, as the source waits ------------------------
        bars, tmem_mailbox = _shared_views(pool.pool)
        links = {name: mk.link(mk.contracts.Mbarrier, bars[name], wait_hint=_TRY_WAIT_TICKS) for name in _LINKED}
        launcher = mk.link()
        # CG0's bar.sync 2 at the start of a chunk: the previous chunk's dgate partials before the KK tile is
        # rewritten (records/cudnn_sm100_gdn_bprop_f16/plan.md, a rendezvous between the two chunk tasks).
        kk_join = mk.link(mk.contracts.NamedBarrier, count=128, rendezvous=True)

        def sm(base, size, kind=W, when=True):
            """Shared bytes [base, base + size) of the arena; empty where ``when`` is false."""
            if when is False:
                return ()
            if when is not True:
                size = txl.if_then_else(when, size, 0)
            return (kind(arena[base : base + size]),)

        Q_S, DO_S, ST_S, VU_S = (_Q_BASE, 16384), (_DO_BASE, 16384), (_STATE_BASE, 32768), (_V_U_BASE, 16384)
        TI_S, KK_S, ADA_S, DM_S = (_TINV_BASE, 8192), (_KK_BASE, 8192), (_A_DA_BASE, 8192), (_DM_BASE, 8192)
        DS_S, DQS_S, DKS_S, DVS_S = (_DSTATE_BASE, 32768), (_DQ_BASE, 16384), (_DK_BASE, 16384), (_DV_DY_BASE, 16384)

        def k_s(stage):
            return (_K_BASE + stage * 16384, 16384)

        def cs_s(stage):
            return (_CUMSUMLOG_BASE + stage * 256, 256)

        def cp_s(stage):
            return (_CUMPROD_BASE + stage * 256, 256)

        def bt_s(stage):
            return (_BETA_BASE + stage * 256, 256)

        def tm(region, kind=W, when=True, lanes=(0, 128)):
            """TMEM columns of ``region`` (column, width), lanes ``lanes`` (all 128 by default); empty where ``when``
            is false."""
            column, width = region
            if when is False:
                return ()
            if when is not True:
                width = txl.if_then_else(when, width, 0)
            return (kind((tmem_mailbox, lanes[0], lanes[1], column, column + width)),)

        DST, DVDK, DSI = (_TM_DSTATE, 128), (_TM_DVDK, 64), (_TM_DSTATE_INP, 64)
        ACC0, ACC1, INP0, INP1 = (_TM_ACC0, 64), (_TM_ACC1, 64), (_TM_INP0, 32), (_TM_INP1, 32)
        TY, GK = (_TM_Y, 32), (_TM_GK, 32)

        # The launch's give of each empty ring's first cycle (a done barrier starts complete). Two done barriers one
        # producer waits back to back each start with one read share (records/cudnn_sm100_gdn_bprop_f16/plan.md).
        mk.give(links["q_mma_done"], 0, at=(0, 1), completion="init", owns=sm(*Q_S, R))
        mk.give(links["q_cg1_done"], 0, at=(0, 1), completion="init", owns=sm(*Q_S, R))
        for stage in range(2):
            mk.give(links["k_mma_done"], stage, at=(stage, 1), completion="init", owns=sm(*k_s(stage), R))
            mk.give(links["k_cg0_done"], stage, at=(stage, 1), completion="init", owns=sm(*k_s(stage), R))
        mk.give(links["v_mma_done"], 0, at=(0, 1), completion="init", owns=sm(*VU_S))
        mk.give(links["do_mma_done"], 0, at=(0, 1), completion="init", owns=sm(*DO_S))
        mk.give(links["state_mma_done"], 0, at=(0, 1), completion="init", owns=sm(*ST_S))
        mk.give(links["a_done"], 0, at=(0, 1), completion="init", owns=sm(*ADA_S))
        mk.give(links["dk_total_done"], 0, at=(0, 1), completion="init", owns=tm(DVDK) + sm(*DM_S))
        mk.give(links["dq_total_done"], 0, at=(0, 1), completion="init",
                owns=() if use_dstate_in else tm(DSI))
        if not use_dstate_in:
            mk.give(links["dstate_scale_done"], 0, at=(0, 1), completion="init", owns=tm(DST))
        mk.give(links["dstate_inp_done"], 0, at=(0, 1), completion="init", owns=())
        mk.give(links["dv_stg_done"], 0, at=(0, 1), completion="init", owns=sm(*DVS_S, R))
        mk.give(links["sdv_done"], 0, at=(0, 1), completion="init", owns=sm(*DVS_S, R))
        mk.give(links["dq_stg_done"], 0, at=(0, 1), completion="init", owns=sm(*DQS_S))
        mk.give(links["dk_stg_done"], 0, at=(0, 1), completion="init", owns=sm(*DKS_S))

        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()

        total_tiles = txl.local_scalar("int32")
        txl.ptx.ld.global_.s32(total_tiles, work_count.ptr_to([0]))
        roles = txl.specialize()
        cg0 = roles.role("cg0", warps=range(0, 4), regs=192)
        cg1 = roles.role("cg1", warps=range(4, 8), regs=248)
        mma = roles.role("mma", warps=[8], regs=64)
        tma = roles.role("tma", warps=[9], regs=64)
        gate_beta = roles.role("gate_beta", warps=[10], regs=64)
        epilogue = roles.role("epilogue", warps=[11], regs=64)

        def sched_consume(state, tile):
            if dynamic_scheduler:
                _wait_barrier(arena, _BAR_SCHED_READY, state.stage, state.phase)
                txl.ptx.ld.shared.s32(
                    tile, arena.ptr_to([_SCHED_BASE + txl.cast(state.stage, "int32") * 4])
                )
                # Every lane read the ticket: joined before the elected lane releases the slot (records/cudnn_sm100_gdn_bprop_f16/plan.md).
                txl.cuda.warp_sync()
                with txl.if_(_elected()), txl.then_():
                    _arrive_barrier(arena, _BAR_SCHED_DONE, state.stage)
                state.advance()
            else:
                txl.assign(tile, tile + num_sms)

        def sched_produce(state, tile):
            if dynamic_scheduler:
                _wait_barrier(arena, _BAR_SCHED_DONE, state.stage, state.phase)
                with txl.if_(_elected()), txl.then_():
                    ticket = txl.local_scalar("uint32")
                    txl.ptx.atom.global_.add.u32(ticket, scheduler.ptr_to([0]), txl.uint32(1))
                    txl.ptx.st.shared.u32(
                        arena.ptr_to([_SCHED_BASE + txl.cast(state.stage, "int32") * 4]),
                        txl.uint32(num_sms) + ticket,
                    )
                txl.cuda.warp_sync()
                txl.ptx.ld.shared.s32(
                    tile, arena.ptr_to([_SCHED_BASE + txl.cast(state.stage, "int32") * 4])
                )
                with txl.if_(_elected()), txl.then_():
                    _arrive_barrier(arena, _BAR_SCHED_READY, state.stage)
                state.advance()
            else:
                txl.assign(tile, tile + num_sms)

        # Compute-group bodies are inserted below after their exact arithmetic
        # fragments are translated. Keeping their role scopes here makes the
        # service pipeline independently lowerable while that work proceeds.
        with cg0:
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(288))
            tmem_base = txl.local_scalar("int32")
            txl.ptx.ld.volatile.shared.s32(tmem_base, arena.ptr_to([_TMEM_MAILBOX]))
            warp_in_group = txl.warp_id_in_role()
            cg0_thread = warp_in_group * 32 + lane
            tmem_row = txl.shift_left(warp_in_group * 32, txl.int32(16))
            store_row = warp_in_group * 16 + lane % 16
            store_col = (lane // 16) * 8
            frag_row = cg0_thread % 8 + ((cg0_thread // 16) % 2) * 8
            frag_col = ((cg0_thread // 8) % 2) * 8 + ((cg0_thread // 32) % 2) * 32
            frag_segment = cg0_thread // 64

            gate_cursor = txl.PipelineState(2, phase=0)
            beta_cursor = txl.PipelineState(2, phase=0)
            a_cursor = txl.PipelineState(1, phase=1)
            tinv_cursor = txl.PipelineState(1, phase=1)
            da_cursor = txl.PipelineState(1, phase=0)
            dm_cursor = txl.PipelineState(1, phase=0)
            dbeta_cursor = txl.PipelineState(1, phase=0)
            k_cursor = txl.PipelineState(2, phase=0)
            dgate_cursor = txl.PipelineState(1, phase=0)
            kk_cursor = txl.PipelineState(1, phase=0)
            a_ready_cursor = txl.PipelineState(1, phase=0)
            dk_scale_cursor = txl.PipelineState(1, phase=0)
            dq_scale_cursor = txl.PipelineState(1, phase=0)
            dstate_smem_cursor = txl.PipelineState(1, phase=0)
            dk_attn_cursor = txl.PipelineState(1, phase=0)
            sched_state = txl.PipelineState(2, phase=0)

            def tq(region, kind=W, when=True):
                """The warp's own 32 TMEM lanes of ``region`` (a warp accesses only its quadrant, PTX 9.7.18.2.1)."""
                return tm(region, kind, when, lanes=(warp_in_group * 32, warp_in_group * 32 + 32))

            def reduce_scatter_16(values):
                stage8 = txl.alloc_local((8,), "float32")
                for output, source in enumerate((0, 1, 4, 5, 8, 9, 12, 13)):
                    high = ((lane // 4) % 2) == 1
                    sent = txl.if_then_else(high, values[source], values[source + 2])
                    kept = txl.if_then_else(high, values[source + 2], values[source])
                    txl.assign(stage8[output], kept + _shfl_bfly_f32(sent, 4))
                stage4 = txl.alloc_local((4,), "float32")
                for output, source in enumerate((0, 1, 4, 5)):
                    high = ((lane // 8) % 2) == 1
                    sent = txl.if_then_else(high, stage8[source], stage8[source + 2])
                    kept = txl.if_then_else(high, stage8[source + 2], stage8[source])
                    txl.assign(stage4[output], kept + _shfl_bfly_f32(sent, 8))
                stage2 = txl.alloc_local((2,), "float32")
                for output in range(2):
                    high = ((lane // 16) % 2) == 1
                    sent = txl.if_then_else(high, stage4[output], stage4[output + 2])
                    kept = txl.if_then_else(high, stage4[output + 2], stage4[output])
                    txl.assign(stage2[output], kept + _shfl_bfly_f32(sent, 16))
                return stage2[0], stage2[1]

            # The 16 words of T_inv a CG0 thread zeroes: the thread's part of the tile kept between chunks.
            stripe = tuple(W(arena[_TINV_BASE + (cg0_thread + word * 128) * 4 :
                                   _TINV_BASE + (cg0_thread + word * 128) * 4 + 4]) for word in range(16))
            with mk.task("zero_inverse", 0):
                mk.take(launcher, 0, owns=stripe)
                for word in range(16):
                    txl.ptx.st.shared.b32(
                        arena.ptr_to([_TINV_BASE + (cg0_thread + word * 128) * 4]), txl.uint32(0)
                    )
                mk.give(launcher, 0, owns=stripe)

            tile = txl.local_scalar("int32", init=txl.cta_id())
            dstate_in0 = 1 if use_dstate_in else 0
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                wstart = item[2]
                cend = item[5]
                num_item_chunks = cend - wstart
                with txl.serial(num_item_chunks, unroll=False) as reverse_index:
                    chunk = cend - 1 - reverse_index
                    have_dstate = txl.bool(True) if use_dstate_in else reverse_index > 0
                    task = mk.task("cg0_chunk", (tile, chunk))
                    task.__enter__()
                    state_chunk = chunk >= first_state_chunk
                    row_last = reverse_index + 1 == num_item_chunks

                    gate_stage = txl.local_scalar("int32", init=gate_cursor.stage)
                    # A row's first chunk also receives the KK tile, through the gate/beta warp (records/cudnn_sm100_gdn_bprop_f16/plan.md).
                    mk.take(links["gate_ready"], gate_stage, at=(gate_stage, gate_cursor.phase),
                            owns=sm(*cs_s(gate_stage), R) + sm(*cp_s(gate_stage), R)
                            + sm(*KK_S, when=reverse_index == 0))
                    gate_cursor.advance()

                    row_cs = txl.alloc_local((2,), "float32")
                    for row_part in range(2):
                        row = warp_in_group * 16 + lane // 4 + row_part * 8
                        txl.ptx.ld.shared.f32(
                            row_cs[row_part],
                            arena.ptr_to([_CUMSUMLOG_BASE + gate_stage * 256 + row * 4]),
                        )
                    col_cs = txl.alloc_local((16,), "float32")
                    for group in range(8):
                        for pair in range(2):
                            column = (lane % 4) * 2 + group * 8 + pair
                            txl.ptx.ld.shared.f32(
                                col_cs[group * 2 + pair],
                                arena.ptr_to([_CUMSUMLOG_BASE + gate_stage * 256 + column * 4]),
                            )

                    decay = txl.alloc_local((32,), "float32")
                    strict_decay = txl.alloc_local((32,), "float32")
                    for value in range(32):
                        row = warp_in_group * 16 + lane // 4 + ((value // 2) % 2) * 8
                        column = (lane % 4) * 2 + (value // 4) * 8 + value % 2
                        candidate = _exp2(
                            row_cs[(value // 2) % 2] - col_cs[(value // 4) * 2 + value % 2]
                        )
                        txl.assign(
                            decay[value], txl.if_then_else(row >= column, candidate, _opaque_zero())
                        )
                        txl.assign(
                            strict_decay[value],
                            txl.if_then_else(row == column, _opaque_zero(), decay[value]),
                        )

                    last_cs = txl.local_scalar("float32")
                    txl.ptx.ld.shared.f32(
                        last_cs, arena.ptr_to([_CUMSUMLOG_BASE + gate_stage * 256 + 63 * 4])
                    )
                    decay_scale = txl.alloc_local((32,), "float32")
                    for value in range(32):
                        column_part = (value // 4) * 2 + value % 2
                        txl.assign(decay_scale[value], _exp2(last_cs - col_cs[column_part]))
                    cumprod_total = txl.local_scalar("float32")
                    txl.ptx.ld.shared.f32(
                        cumprod_total, arena.ptr_to([_CUMPROD_BASE + gate_stage * 256 + 63 * 4])
                    )

                    beta_stage = txl.local_scalar("int32", init=beta_cursor.stage)
                    mk.take(links["beta_ready"], beta_stage, at=(beta_stage, beta_cursor.phase),
                            owns=sm(*bt_s(beta_stage), R))
                    beta_cursor.advance()
                    beta_rows = txl.alloc_local((32,), "float32")
                    for value in range(32):
                        row = warp_in_group * 16 + lane // 4 + ((value // 2) % 2) * 8
                        txl.ptx.ld.shared.f32(
                            beta_rows[value],
                            arena.ptr_to([_BETA_BASE + beta_stage * 256 + row * 4]),
                        )

                    tinv_stage = txl.local_scalar("int32", init=tinv_cursor.stage)
                    tinv_cursor.advance()
                    # The KK accumulator, and the K stage's CG0 read share (the MMA warp acquired it, records/cudnn_sm100_gdn_bprop_f16/plan.md).
                    mk.take(links["kk_ready"], 0, at=(0, kk_cursor.phase),
                            owns=tq(ACC0) + sm(*k_s(k_cursor.stage), R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    kk_cursor.advance()
                    kk_values = _tcgen_load_16x256x8(tmem_base + _TM_ACC0 + tmem_row)
                    kk_pack = txl.alloc_local((16,), "uint32")
                    for pair in range(16):
                        product0, product1 = _fmul2(
                            kk_values[pair * 2],
                            kk_values[pair * 2 + 1],
                            strict_decay[pair * 2],
                            strict_decay[pair * 2 + 1],
                        )
                        value0, value1 = _fmul2(
                            product0, product1, beta_rows[pair * 2], beta_rows[pair * 2 + 1]
                        )
                        txl.assign(kk_pack[pair], _pack_io_pair(value0, value1, io_dtype))
                    # A prior reverse iteration used this scratch for the
                    # dgate reduction.  Delay only the next overwrite until
                    # every CG0 warp has completed that reduction.
                    with txl.if_(reverse_index > 0), txl.then_():
                        mk.take(kk_join, 0, at=(2,), owns=sm(*KK_S))
                    for fragment in range(4):
                        _stmatrix_x4(
                            arena.ptr_to(
                                [
                                    _KK_BASE
                                    + (
                                        store_row * 64
                                        + _swizzle_xor_128b(store_row, store_col + fragment * 16)
                                    )
                                    * 2
                                ]
                            ),
                            [
                                kk_pack[fragment * 4],
                                kk_pack[fragment * 4 + 1],
                                kk_pack[fragment * 4 + 2],
                                kk_pack[fragment * 4 + 3],
                            ],
                        )
                    # The KK loads complete and fenced before the accumulator is released (records/cudnn_sm100_gdn_bprop_f16/plan.md, change 2).
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    with txl.if_(reverse_index < cend - first_state_chunk), txl.then_():
                        mk.give(links["kk_done"], 0, at=(0,), owns=tq(ACC0))

                    a_stage = txl.local_scalar("int32", init=a_cursor.stage)
                    a_phase = txl.local_scalar("int32", init=a_cursor.phase)
                    a_cursor.advance()
                    mk.take(links["a_acc_ready"], 0, at=(0, a_ready_cursor.phase), owns=tq(ACC1))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    a_ready_cursor.advance()
                    a_values = _tcgen_load_16x256x8(tmem_base + _TM_ACC1 + tmem_row)
                    a_pack = txl.alloc_local((16,), "uint32")
                    for pair in range(16):
                        product0, product1 = _fmul2(
                            a_values[pair * 2],
                            a_values[pair * 2 + 1],
                            decay[pair * 2],
                            decay[pair * 2 + 1],
                        )
                        value0, value1 = _fmul2(product0, product1, scale, scale)
                        txl.assign(a_pack[pair], _pack_io_pair(value0, value1, io_dtype))
                    mk.take(links["a_done"], a_stage, at=(a_stage, a_phase), owns=sm(*ADA_S))
                    for fragment in range(4):
                        _stmatrix_x4(
                            arena.ptr_to(
                                [
                                    _A_DA_BASE
                                    + (
                                        store_row * 64
                                        + _swizzle_xor_128b(store_row, store_col + fragment * 16)
                                    )
                                    * 2
                                ]
                            ),
                            [
                                a_pack[fragment * 4],
                                a_pack[fragment * 4 + 1],
                                a_pack[fragment * 4 + 2],
                                a_pack[fragment * 4 + 3],
                            ],
                        )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    # The A loads complete and fenced before ACC1 is released (records/cudnn_sm100_gdn_bprop_f16/plan.md, change 2).
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["a_ready"], a_stage, at=(a_stage,), owns=sm(*ADA_S) + tq(ACC1))

                    # T_inv, kept by CG0 between chunks: each thread takes back its part before the barrier after
                    # which every thread writes the tile.
                    mk.take(launcher, tile, owns=stripe)
                    txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))
                    with txl.if_(warp_in_group < 2), txl.then_():
                        _invert_diagonal_8x8(
                            arena, _KK_BASE, _TINV_BASE, cg0_thread // 8, cg0_thread % 8, io_dtype
                        )
                    txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))
                    _blockwise_8_to_16(
                        arena, _TINV_BASE, _KK_BASE, warp_in_group * 16, lane, io_dtype
                    )
                    txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))
                    with txl.if_(warp_in_group < 2), txl.then_():
                        _blockwise_16_to_32(
                            arena, _TINV_BASE, _KK_BASE, warp_in_group * 32, lane, io_dtype
                        )
                    txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))
                    with txl.if_(warp_in_group < 2), txl.then_():
                        _blockwise_32_to_64(
                            arena, _TINV_BASE, _KK_BASE, warp_in_group, lane, io_dtype, True
                        )
                    txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))

                    beta_columns = txl.alloc_local((32,), "float32")
                    for value in range(32):
                        column = (lane % 4) * 2 + (value // 4) * 8 + value % 2
                        txl.ptx.ld.shared.f32(
                            beta_columns[value],
                            arena.ptr_to([_BETA_BASE + beta_stage * 256 + column * 4]),
                        )
                    tinv_words = txl.alloc_local((16,), "uint32")
                    for fragment in range(4):
                        words = txl.alloc_local((4,), "uint32")
                        _ldmatrix_x4(
                            words,
                            arena.ptr_to(
                                [
                                    _TINV_BASE
                                    + (
                                        store_row * 64
                                        + _swizzle_xor_128b(store_row, store_col + fragment * 16)
                                    )
                                    * 2
                                ]
                            ),
                            trans=False,
                        )
                        for word in range(4):
                            txl.assign(tinv_words[fragment * 4 + word], words[word])
                    tinv_pack = txl.alloc_local((16,), "uint32")
                    for pair in range(16):
                        value0 = txl.local_scalar("float32")
                        value1 = txl.local_scalar("float32")
                        _unpack_io_pair(tinv_words[pair], value0, value1, io_dtype)
                        scaled0, scaled1 = _fmul2(
                            value0, value1, beta_columns[pair * 2], beta_columns[pair * 2 + 1]
                        )
                        txl.assign(tinv_pack[pair], _pack_io_pair(scaled0, scaled1, io_dtype))
                    for fragment in range(4):
                        _stmatrix_x4(
                            arena.ptr_to(
                                [
                                    _TINV_BASE
                                    + (
                                        store_row * 64
                                        + _swizzle_xor_128b(store_row, store_col + fragment * 16)
                                    )
                                    * 2
                                ]
                            ),
                            [
                                tinv_pack[fragment * 4],
                                tinv_pack[fragment * 4 + 1],
                                tinv_pack[fragment * 4 + 2],
                                tinv_pack[fragment * 4 + 3],
                            ],
                        )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    # T_inv; ACC0 in a chunk without KK_DONE; CG0's cumsumlog and beta read shares, relayed by the MMA
                    # warp to CG1 (records/cudnn_sm100_gdn_bprop_f16/plan.md).
                    mk.give(links["tinv_ready"], tinv_stage, at=(tinv_stage,),
                            owns=sm(*TI_S) + tq(ACC0, when=txl.Not(state_chunk))
                            + sm(*cs_s(gate_stage), R) + sm(*bt_s(beta_stage), R))

                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        cumprod_values = txl.alloc_local((32,), "float32")
                        for value in range(32):
                            column = (lane % 4) * 2 + (value // 4) * 8 + value % 2
                            txl.ptx.ld.shared.f32(
                                cumprod_values[value],
                                arena.ptr_to([_CUMPROD_BASE + gate_stage * 256 + column * 4]),
                            )
                        mk.take(links["dq_scale_ready"], 0, at=(0, dq_scale_cursor.phase),
                                owns=tq(DSI) + sm(*ST_S, R))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        dq_scale_cursor.advance()
                        for sub in range(2):
                            address = (
                                tmem_base
                                + _TM_DSTATE_INP
                                + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16))
                            )
                            values = _tcgen_load_16x256x8(address)
                            scaled = txl.alloc_local((32,), "float32")
                            for pair in range(16):
                                product0, product1 = _fmul2(
                                    values[pair * 2],
                                    values[pair * 2 + 1],
                                    cumprod_values[pair * 2],
                                    cumprod_values[pair * 2 + 1],
                                )
                                value0, value1 = _fmul2(product0, product1, scale, scale)
                                txl.assign(scaled[pair * 2], value0)
                                txl.assign(scaled[pair * 2 + 1], value1)
                            _tcgen_store_16x256x8(address, scaled)
                        _tcgen_wait_store()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["dq_scale_done"], 0, at=(0,), owns=tq(DSI))

                    with txl.if_(have_dstate), txl.then_():
                        mk.take(links["dstate_smem_ready"], 0, at=(0, dstate_smem_cursor.phase),
                                owns=sm(*DS_S, R))
                        dstate_smem_cursor.advance()
                    state_dot_lo = txl.alloc_local((4,), "float32")
                    state_dot_hi = txl.alloc_local((4,), "float32")
                    for word in range(4):
                        txl.assign(state_dot_lo[word], _opaque_zero())
                        txl.assign(state_dot_hi[word], _opaque_zero())
                    # Only where the dot product is used (records/cudnn_sm100_gdn_bprop_f16/plan.md, change 11): elsewhere DSTATE or STATE is not this
                    # chunk's (no wait acquired it).
                    dot_used = state_chunk if use_dstate_in else txl.And(have_dstate, state_chunk)
                    with txl.if_(dot_used), txl.then_():
                      for octet in range(16):
                        dstate_words = txl.alloc_local((4,), "uint32")
                        state_words = txl.alloc_local((4,), "uint32")
                        txl.ptx.ld.shared.v4.b32(
                            dstate_words[0],
                            dstate_words[1],
                            dstate_words[2],
                            dstate_words[3],
                            arena.ptr_to([_state_byte(_DSTATE_BASE, cg0_thread, octet * 8)]),
                        )
                        txl.ptx.ld.shared.v4.b32(
                            state_words[0],
                            state_words[1],
                            state_words[2],
                            state_words[3],
                            arena.ptr_to([_state_byte(_STATE_BASE, cg0_thread, octet * 8)]),
                        )
                        for word in range(4):
                            dstate_value0 = txl.local_scalar("float32")
                            dstate_value1 = txl.local_scalar("float32")
                            state0 = txl.local_scalar("float32")
                            state1 = txl.local_scalar("float32")
                            _unpack_io_pair(
                                dstate_words[word], dstate_value0, dstate_value1, io_dtype
                            )
                            _unpack_io_pair(state_words[word], state0, state1, io_dtype)
                            next0, next1 = _ffma2(
                                dstate_value0,
                                dstate_value1,
                                state0,
                                state1,
                                state_dot_lo[word],
                                state_dot_hi[word],
                            )
                            txl.assign(state_dot_lo[word], next0)
                            txl.assign(state_dot_hi[word], next1)
                    state_dot = txl.local_scalar(
                        "float32",
                        init=(
                            (state_dot_lo[0] + state_dot_lo[1])
                            + (state_dot_lo[2] + state_dot_lo[3])
                            + (state_dot_hi[0] + state_dot_hi[1])
                            + (state_dot_hi[2] + state_dot_hi[3])
                        ),
                    )
                    for distance in (1, 2, 4, 8, 16):
                        txl.assign(state_dot, state_dot + _shfl_bfly_f32(state_dot, distance))
                    # Only where CG1 waits it (records/cudnn_sm100_gdn_bprop_f16/plan.md, change 13).
                    with txl.if_(chunk >= wstart + 1), txl.then_():
                        mk.give(links["state_dot_done"], 0, at=(0,), owns=())

                    k_stage = txl.local_scalar("int32", init=k_cursor.stage)
                    k_cursor.advance()
                    k_dot = txl.local_scalar("float32", init=txl.float32(0.0))
                    with txl.if_(have_dstate), txl.then_():
                        mk.take(links["dk_scale_ready"], 0, at=(0, dk_scale_cursor.phase), owns=tq(DVDK))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        dk_scale_cursor.advance()
                        k_dot_lo = txl.alloc_local((4,), "float32")
                        k_dot_hi = txl.alloc_local((4,), "float32")
                        for word in range(4):
                            txl.assign(k_dot_lo[word], _opaque_zero())
                            txl.assign(k_dot_hi[word], _opaque_zero())
                        for sub in range(2):
                            address = (
                                tmem_base
                                + _TM_DVDK
                                + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16))
                            )
                            values = _tcgen_load_16x256x8(address)
                            scaled = txl.alloc_local((32,), "float32")
                            for pair in range(16):
                                value0, value1 = _fmul2(
                                    values[pair * 2],
                                    values[pair * 2 + 1],
                                    decay_scale[pair * 2],
                                    decay_scale[pair * 2 + 1],
                                )
                                txl.assign(scaled[pair * 2], value0)
                                txl.assign(scaled[pair * 2 + 1], value1)
                            _tcgen_store_16x256x8(address, scaled)
                            for matrix_row in range(4):
                                k_words = txl.alloc_local((4,), "uint32")
                                row = frag_row + matrix_row * 16
                                channel = frag_segment * 64 + frag_col + sub * 16
                                _ldmatrix_x4(
                                    k_words,
                                    arena.ptr_to([_io_byte(_K_BASE, k_stage, row, channel)]),
                                    trans=True,
                                )
                                for word in range(4):
                                    k0 = txl.local_scalar("float32")
                                    k1 = txl.local_scalar("float32")
                                    _unpack_io_pair(k_words[word], k0, k1, io_dtype)
                                    index = matrix_row * 8 + word * 2
                                    next0, next1 = _ffma2(
                                        scaled[index],
                                        scaled[index + 1],
                                        k0,
                                        k1,
                                        k_dot_lo[word],
                                        k_dot_hi[word],
                                    )
                                    txl.assign(k_dot_lo[word], next0)
                                    txl.assign(k_dot_hi[word], next1)
                        _tcgen_wait_store()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["dk_scale_done"], 0, at=(0,), owns=tq(DVDK))
                        txl.assign(
                            k_dot,
                            (k_dot_lo[0] + k_dot_lo[1])
                            + (k_dot_lo[2] + k_dot_lo[3])
                            + (k_dot_hi[0] + k_dot_hi[1])
                            + (k_dot_hi[2] + k_dot_hi[3]),
                        )
                        for distance in (1, 2, 4, 8, 16):
                            txl.assign(k_dot, k_dot + _shfl_bfly_f32(k_dot, distance))

                    # dA; the A/dA, T_inv and dM tiles back from GEMMs 6, 8-9 and the previous chunk's 17.
                    mk.take(links["da_acc_ready"], 0, at=(0, da_cursor.phase),
                            owns=tq(ACC1) + sm(*ADA_S) + sm(*TI_S) + sm(*DM_S))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    da_cursor.advance()
                    da_values = _tcgen_load_16x256x8(tmem_base + _TM_ACC1 + tmem_row)
                    da_pack = txl.alloc_local((16,), "uint32")
                    for pair in range(16):
                        product0, product1 = _fmul2(
                            da_values[pair * 2],
                            da_values[pair * 2 + 1],
                            decay[pair * 2],
                            decay[pair * 2 + 1],
                        )
                        value0, value1 = _fmul2(product0, product1, scale, scale)
                        txl.assign(da_pack[pair], _pack_io_pair(value0, value1, io_dtype))
                    for fragment in range(4):
                        _stmatrix_x4(
                            arena.ptr_to(
                                [
                                    _A_DA_BASE
                                    + (
                                        store_row * 64
                                        + _swizzle_xor_128b(store_row, store_col + fragment * 16)
                                    )
                                    * 2
                                ]
                            ),
                            [
                                da_pack[fragment * 4],
                                da_pack[fragment * 4 + 1],
                                da_pack[fragment * 4 + 2],
                                da_pack[fragment * 4 + 3],
                            ],
                        )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    # The dA loads complete and fenced before ACC1 is released (records/cudnn_sm100_gdn_bprop_f16/plan.md, change 2); the STATE and
                    # DSTATE read shares go back through the MMA warp.
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["da_ready"], 0, at=(0,),
                            owns=sm(*ADA_S) + tq(ACC1) + sm(*ST_S, R, when=state_chunk)
                            + sm(*DS_S, R, when=have_dstate))

                    mk.take(links["dm_acc_ready"], 0, at=(0, dm_cursor.phase), owns=tq(ACC0))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dm_cursor.advance()
                    dm_values = _tcgen_load_16x256x8(tmem_base + _TM_ACC0 + tmem_row)
                    dm_pack = txl.alloc_local((16,), "uint32")
                    for pair in range(16):
                        product0, product1 = _fmul2(
                            dm_values[pair * 2],
                            dm_values[pair * 2 + 1],
                            strict_decay[pair * 2],
                            strict_decay[pair * 2 + 1],
                        )
                        txl.assign(dm_pack[pair], _pack_io_pair(-product0, -product1, io_dtype))
                    for fragment in range(4):
                        _stmatrix_x4(
                            arena.ptr_to(
                                [
                                    _DM_BASE
                                    + (
                                        store_row * 64
                                        + _swizzle_xor_128b(store_row, store_col + fragment * 16)
                                    )
                                    * 2
                                ]
                            ),
                            [
                                dm_pack[fragment * 4],
                                dm_pack[fragment * 4 + 1],
                                dm_pack[fragment * 4 + 2],
                                dm_pack[fragment * 4 + 3],
                            ],
                        )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["dm_acc_done"], 0, at=(0,), owns=sm(*DM_S))

                    mk.take(links["dk_attn_ready"], 0, at=(0, dk_attn_cursor.phase), owns=tq(DVDK))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dk_attn_cursor.advance()
                    dks = []
                    for sub in range(2):
                        dks.append(
                            _tcgen_load_16x256x8(
                                tmem_base
                                + _TM_DVDK
                                + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16))
                            )
                        )
                    _tcgen_wait_load()
                    # Also the dM loads of ACC0, waited by the same tcgen05.wait::ld (records/cudnn_sm100_gdn_bprop_f16/plan.md, change 2).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["dk_attn_done"], 0, at=(0,), owns=tq(DVDK) + tq(ACC0))

                    kk_words = txl.alloc_local((16,), "uint32")
                    for fragment in range(4):
                        words = txl.alloc_local((4,), "uint32")
                        _ldmatrix_x4(
                            words,
                            arena.ptr_to(
                                [
                                    _KK_BASE
                                    + (
                                        store_row * 64
                                        + _swizzle_xor_128b(store_row, store_col + fragment * 16)
                                    )
                                    * 2
                                ]
                            ),
                            trans=False,
                        )
                        for word in range(4):
                            txl.assign(kk_words[fragment * 4 + word], words[word])
                    beta_inverse = txl.alloc_local((2,), "float32")
                    txl.assign(beta_inverse[0], _rcp(beta_rows[0] + txl.float32(1.0e-10)))
                    txl.assign(beta_inverse[1], _rcp(beta_rows[2] + txl.float32(1.0e-10)))
                    row_acc = txl.alloc_local((8,), "float32")
                    col_part = txl.alloc_local((16,), "float32")
                    for value in range(8):
                        txl.assign(row_acc[value], txl.float32(0.0))
                    for value in range(16):
                        txl.assign(col_part[value], _opaque_zero())
                    for pair in range(16):
                        kk0 = txl.local_scalar("float32")
                        kk1 = txl.local_scalar("float32")
                        _unpack_io_pair(kk_words[pair], kk0, kk1, io_dtype)
                        product0, product1 = _fmul2(
                            dm_values[pair * 2], dm_values[pair * 2 + 1], kk0, kk1
                        )
                        e0, e1 = _fmul2(
                            product0, product1, beta_inverse[pair % 2], beta_inverse[pair % 2]
                        )
                        bucket = (pair % 2) * 4 + (pair // 2) % 4
                        txl.assign(row_acc[bucket], row_acc[bucket] + e0 + e1)
                        column = (pair // 2) * 2
                        next0, next1 = _fadd2(col_part[column], col_part[column + 1], e0, e1)
                        txl.assign(col_part[column], next0)
                        txl.assign(col_part[column + 1], next1)
                    row_part = txl.alloc_local((2,), "float32")
                    txl.assign(row_part[0], (row_acc[0] + row_acc[1]) + (row_acc[2] + row_acc[3]))
                    txl.assign(row_part[1], (row_acc[4] + row_acc[5]) + (row_acc[6] + row_acc[7]))
                    for distance in (1, 2):
                        for part in range(2):
                            txl.assign(
                                row_part[part],
                                row_part[part] + _shfl_bfly_f32(row_part[part], distance),
                            )

                    mk.take(links["dbeta_cg1_ready"], 0, at=(0, dbeta_cursor.phase), owns=sm(*bt_s(beta_stage)))
                    dbeta_cursor.advance()
                    with txl.if_(lane % 4 == 0), txl.then_():
                        for part in range(2):
                            row = warp_in_group * 16 + lane // 4 + part * 8
                            beta_partial = txl.local_scalar("float32")
                            txl.ptx.ld.shared.f32(
                                beta_partial,
                                arena.ptr_to([_BETA_BASE + beta_stage * 256 + row * 4]),
                            )
                            result = beta_partial - row_part[part] * beta_inverse[part]
                            if beta_sigmoid:
                                beta_value = beta_rows[part * 2]
                                result = result * (beta_value - beta_value * beta_value)
                            txl.ptx.st.shared.f32(
                                arena.ptr_to([_BETA_BASE + beta_stage * 256 + row * 4]), result
                            )

                    part_k = txl.alloc_local((16,), "float32")
                    for value in range(16):
                        txl.assign(part_k[value], txl.float32(0.0))
                    for sub in range(2):
                        for matrix_row in range(4):
                            k_words = txl.alloc_local((4,), "uint32")
                            row = frag_row + matrix_row * 16
                            channel = frag_segment * 64 + frag_col + sub * 16
                            _ldmatrix_x4(
                                k_words,
                                arena.ptr_to([_io_byte(_K_BASE, k_stage, row, channel)]),
                                trans=True,
                            )
                            for word in range(4):
                                k0 = txl.local_scalar("float32")
                                k1 = txl.local_scalar("float32")
                                _unpack_io_pair(k_words[word], k0, k1, io_dtype)
                                fragment_value = matrix_row * 8 + word * 2
                                part_value = (fragment_value // 4) * 2 + fragment_value % 2
                                if sub == 0 and word % 2 == 0:
                                    next0, next1 = _fmul2(
                                        dks[sub][fragment_value],
                                        dks[sub][fragment_value + 1],
                                        k0,
                                        k1,
                                    )
                                else:
                                    next0, next1 = _ffma2(
                                        dks[sub][fragment_value],
                                        dks[sub][fragment_value + 1],
                                        k0,
                                        k1,
                                        part_k[part_value],
                                        part_k[part_value + 1],
                                    )
                                txl.assign(part_k[part_value], next0)
                                txl.assign(part_k[part_value + 1], next1)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["k_cg0_done"], k_stage, at=(k_stage,), owns=sm(*k_s(k_stage), R))

                    dgate_parts = txl.alloc_local((16,), "float32")
                    for value in range(16):
                        txl.assign(dgate_parts[value], col_part[value] - part_k[value])
                    dgate0, dgate1 = reduce_scatter_16(dgate_parts)
                    dgate_last = txl.local_scalar("float32", init=k_dot)
                    with (
                        txl.if_(
                            txl.And(
                                have_dstate,
                                txl.And(
                                    reverse_index + dstate_in0 >= 1,
                                    reverse_index < cend - first_state_chunk,
                                ),
                            )
                        ),
                        txl.then_(),
                    ):
                        txl.assign(dgate_last, dgate_last + cumprod_total * state_dot)
                    # All four CG0 warps read the shared KK tile through
                    # ldmatrix above.  Do not let a faster warp reuse that
                    # storage for the dgate reduction until every peer has
                    # finished its read.
                    txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))
                    token0 = (lane // 4) * 8 + (lane % 4) * 2
                    txl.ptx.st.shared.f32(
                        arena.ptr_to([_KK_BASE + (warp_in_group * 64 + token0) * 4]), dgate0
                    )
                    txl.ptx.st.shared.f32(
                        arena.ptr_to([_KK_BASE + (warp_in_group * 64 + token0 + 1) * 4]),
                        txl.if_then_else(lane == 31, dgate1 + dgate_last, dgate1),
                    )

                    mk.take(links["dgate_cg1_ready"], 0, at=(0, dgate_cursor.phase), owns=sm(*cs_s(gate_stage)))
                    dgate_cursor.advance()
                    with txl.if_(lane % 4 == 0), txl.then_():
                        for part in range(2):
                            row = warp_in_group * 16 + lane // 4 + part * 8
                            gate_partial = txl.local_scalar("float32")
                            txl.ptx.ld.shared.f32(
                                gate_partial,
                                arena.ptr_to([_CUMSUMLOG_BASE + gate_stage * 256 + row * 4]),
                            )
                            txl.ptx.st.shared.f32(
                                arena.ptr_to([_CUMSUMLOG_BASE + gate_stage * 256 + row * 4]),
                                gate_partial - row_part[part],
                            )
                    txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))
                    with txl.if_(cg0_thread < 64), txl.then_():
                        dgate_sum = txl.local_scalar("float32", init=txl.float32(0.0))
                        for group in range(4):
                            partial = txl.local_scalar("float32")
                            txl.ptx.ld.shared.f32(
                                partial, arena.ptr_to([_KK_BASE + (group * 64 + cg0_thread) * 4])
                            )
                            txl.assign(dgate_sum, dgate_sum + partial)
                        gate_partial = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(
                            gate_partial,
                            arena.ptr_to([_CUMSUMLOG_BASE + gate_stage * 256 + cg0_thread * 4]),
                        )
                        txl.ptx.st.shared.f32(
                            arena.ptr_to([_CUMSUMLOG_BASE + gate_stage * 256 + cg0_thread * 4]),
                            gate_partial + dgate_sum,
                        )

                    # A row's last chunk hands the KK tile to the gate/beta warp (records/cudnn_sm100_gdn_bprop_f16/plan.md).
                    mk.give(links["gate_done"], gate_stage, at=(gate_stage,),
                            owns=sm(*cs_s(gate_stage)) + sm(*cp_s(gate_stage), R) + sm(*KK_S, when=row_last))
                    mk.give(links["beta_done"], beta_stage, at=(beta_stage,), owns=sm(*bt_s(beta_stage)))
                    with txl.if_(txl.Not(row_last)), txl.then_():
                        mk.give(kk_join, 0, at=(2,), owns=sm(*KK_S))
                    mk.give(launcher, tile, owns=sm(*TI_S))
                    task.__exit__(None, None, None)
                sched_consume(sched_state, tile)

            _wait_barrier(arena, _BAR_A_DONE, a_cursor.stage, a_cursor.phase)
            a_cursor.advance()
            _arrive_barrier(arena, _BAR_TMEM_DONE)

        with cg1:
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(288))
            tmem_base = txl.local_scalar("int32")
            txl.ptx.ld.volatile.shared.s32(tmem_base, arena.ptr_to([_TMEM_MAILBOX]))
            warp_in_group = txl.warp_id_in_role()
            cg1_thread = warp_in_group * 32 + lane
            tmem_row = txl.shift_left(warp_in_group * 32, txl.int32(16))
            frag_row = cg1_thread % 8 + ((cg1_thread // 16) % 2) * 8
            frag_col = ((cg1_thread // 8) % 2) * 8 + ((cg1_thread // 32) % 2) * 32
            frag_segment = cg1_thread // 64

            v_cursor = txl.PipelineState(1, phase=0)
            do_cursor = txl.PipelineState(1, phase=0)
            gate_cursor = txl.PipelineState(2, phase=0)
            k_state_cursor = txl.PipelineState(1, phase=0)
            u_cursor = txl.PipelineState(1, phase=0)
            dy_cursor = txl.PipelineState(1, phase=0)
            du_scale_cursor = txl.PipelineState(1, phase=0)
            du_total_cursor = txl.PipelineState(1, phase=0)
            dk_total_cursor = txl.PipelineState(1, phase=0)
            dstate_acc_cursor = txl.PipelineState(1, phase=0)
            state_dot_cursor = txl.PipelineState(1, phase=0)
            dq_cursor = txl.PipelineState(1, phase=1)
            beta_cursor = txl.PipelineState(2, phase=0)
            sdv_cursor = txl.PipelineState(1, phase=1)
            dk_state_cursor = txl.PipelineState(1, phase=0)
            dq_total_cursor = txl.PipelineState(1, phase=0)
            dstate_inp_cursor = txl.PipelineState(1, phase=1)
            dk_cursor = txl.PipelineState(1, phase=1)
            dv_cursor = txl.PipelineState(1, phase=1)
            sched_state = txl.PipelineState(2, phase=0)

            def tq(region, kind=W, when=True):
                """The warp's own 32 TMEM lanes of ``region`` (a warp accesses only its quadrant, PTX 9.7.18.2.1)."""
                return tm(region, kind, when, lanes=(warp_in_group * 32, warp_in_group * 32 + 32))

            def reduce_scatter_16(values):
                stage8 = txl.alloc_local((8,), "float32")
                for output, source in enumerate((0, 1, 4, 5, 8, 9, 12, 13)):
                    high = ((lane // 4) % 2) == 1
                    sent = txl.if_then_else(high, values[source], values[source + 2])
                    kept = txl.if_then_else(high, values[source + 2], values[source])
                    txl.assign(stage8[output], kept + _shfl_bfly_f32(sent, 4))
                stage4 = txl.alloc_local((4,), "float32")
                for output, source in enumerate((0, 1, 4, 5)):
                    high = ((lane // 8) % 2) == 1
                    sent = txl.if_then_else(high, stage8[source], stage8[source + 2])
                    kept = txl.if_then_else(high, stage8[source + 2], stage8[source])
                    txl.assign(stage4[output], kept + _shfl_bfly_f32(sent, 8))
                stage2 = txl.alloc_local((2,), "float32")
                for output in range(2):
                    high = ((lane // 16) % 2) == 1
                    sent = txl.if_then_else(high, stage4[output], stage4[output + 2])
                    kept = txl.if_then_else(high, stage4[output + 2], stage4[output])
                    txl.assign(stage2[output], kept + _shfl_bfly_f32(sent, 16))
                return stage2[0], stage2[1]

            def load_col_fragment(base, stage, sub, matrix_row):
                words = txl.alloc_local((4,), "uint32")
                row = frag_row + matrix_row * 16
                channel = frag_segment * 64 + frag_col + sub * 16
                _ldmatrix_x4(words, arena.ptr_to([_io_byte(base, stage, row, channel)]), trans=True)
                return words

            def store_col_fragment(base, stage, sub, matrix_row, words):
                row = frag_row + matrix_row * 16
                channel = frag_segment * 64 + frag_col + sub * 16
                txl.ptx.stmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                    arena.ptr_to([_io_byte(base, stage, row, channel)]),
                    words[0],
                    words[1],
                    words[2],
                    words[3],
                )

            def stage_dstate_smem():
                for sub in range(4):
                    values = _tcgen_load_32x32x32(tmem_base + _TM_DSTATE + sub * 32 + tmem_row)
                    for group in range(4):
                        packed = txl.alloc_local((4,), "uint32")
                        for pair in range(4):
                            txl.assign(
                                packed[pair],
                                _pack_io_pair(
                                    values[group * 8 + pair * 2],
                                    values[group * 8 + pair * 2 + 1],
                                    io_dtype,
                                ),
                            )
                        txl.ptx.st.shared.v4.b32(
                            arena.ptr_to(
                                [_state_byte(_DSTATE_BASE, cg1_thread, sub * 32 + group * 8)]
                            ),
                            packed[0],
                            packed[1],
                            packed[2],
                            packed[3],
                        )

            tile = txl.local_scalar("int32", init=txl.cta_id())
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                batch = item[0]
                head = item[1]
                wstart = item[2]
                cend = item[5]
                bos = item[6]
                eos = item[7]
                num_chunks = (eos - bos + _BT - 1) // _BT
                num_item_chunks = cend - wstart
                state_base = (txl.cast(batch, "int64") * n_heads_out + head) * (_DV * _DK)

                if use_dstate_in:
                    with txl.if_(num_item_chunks > 0), txl.then_():
                      with mk.task("seed_dstate", tile):
                        # DSTATE and DSTATE_INP (TMEM) and DSTATE smem kept since the previous row; the row's
                        # dstate_in block.
                        # (A Launcher marker names either per-warp TMEM quadrants or bytes all threads name.)
                        mk.take(launcher, tile, owns=tq(DST) + tq(DSI))
                        mk.take(launcher, tile, owns=sm(*DS_S) + (R(dstate_in[state_base : state_base + _DV * _DK]),))
                        inp_stage = txl.local_scalar("int32", init=dstate_inp_cursor.stage)
                        mk.take(links["dstate_inp_done"], inp_stage, at=(inp_stage, dstate_inp_cursor.phase),
                                owns=())
                        dstate_inp_cursor.advance()
                        for sub in range(4):
                            seed_values = txl.alloc_local((32,), "float32")
                            seed_pack = txl.alloc_local((16,), "uint32")
                            for value in range(32):
                                loaded = txl.local_scalar("float32")
                                txl.ptx.ld.global_.f32(
                                    loaded,
                                    dstate_in.ptr_to(
                                        [
                                            state_base
                                            + txl.cast(cg1_thread, "int64") * _DK
                                            + sub * 32
                                            + value
                                        ]
                                    ),
                                )
                                txl.assign(
                                    seed_values[value],
                                    txl.if_then_else(cend == num_chunks, loaded, txl.float32(0.0)),
                                )
                            _tcgen_store_32x32x32(
                                tmem_base + _TM_DSTATE + sub * 32 + tmem_row, seed_values
                            )
                            for pair in range(16):
                                txl.assign(
                                    seed_pack[pair],
                                    _pack_io_pair(
                                        seed_values[pair * 2], seed_values[pair * 2 + 1], io_dtype
                                    ),
                                )
                            _tcgen_store_32x32x16(
                                tmem_base + _TM_DSTATE_INP + sub * 16 + tmem_row, seed_pack
                            )
                        _tcgen_wait_store()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["dstate_inp_ready"], inp_stage, at=(inp_stage,), owns=tq(DSI))
                        stage_dstate_smem()
                        txl.ptx.fence.proxy.async_.shared__cta()
                        mk.give(links["dstate_smem_ready"], 0, at=(0,), owns=sm(*DS_S))
                        mk.give(launcher, tile, owns=tq(DST))

                with txl.serial(num_item_chunks, unroll=False) as reverse_index:
                    chunk = cend - 1 - reverse_index
                    have_dstate = txl.bool(True) if use_dstate_in else reverse_index > 0
                    task = mk.task("cg1_chunk", (tile, chunk))
                    task.__enter__()
                    state_chunk = chunk >= first_state_chunk
                    row_last = chunk == wstart
                    # have_dstate as a marker condition (static with use_dstate_in), and its negation.
                    hd = True if use_dstate_in else reverse_index > 0
                    no_hd = False if use_dstate_in else reverse_index == 0
                    # What CG1 keeps between its chunks (records/cudnn_sm100_gdn_bprop_f16/plan.md): Y, GK, INP0, INP1; DSTATE after a restage or
                    # the seed; DSTATE smem after a row's last chunk.
                    mk.take(launcher, tile, owns=tq(TY) + tq(GK) + tq(INP0) + tq(INP1) + tq(DST, when=hd))
                    mk.take(launcher, tile, owns=sm(*DS_S, when=no_hd))
                    gate_stage = txl.local_scalar("int32", init=gate_cursor.stage)
                    mk.take(links["gate_ready"], gate_stage, at=(gate_stage, gate_cursor.phase),
                            owns=sm(*cs_s(gate_stage), R) + sm(*cp_s(gate_stage), R))
                    gate_cursor.advance()
                    beta_stage = txl.local_scalar("int32", init=beta_cursor.stage)
                    mk.take(links["beta_ready"], beta_stage, at=(beta_stage, beta_cursor.phase),
                            owns=sm(*bt_s(beta_stage), R))
                    beta_cursor.advance()

                    with txl.if_(have_dstate), txl.then_():
                        cumprod_top = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(
                            cumprod_top, arena.ptr_to([_CUMPROD_BASE + gate_stage * 256 + 63 * 4])
                        )
                        for sub in range(4):
                            address = tmem_base + _TM_DSTATE + sub * 32 + tmem_row
                            values = _tcgen_load_32x32x32(address)
                            scaled = txl.alloc_local((32,), "float32")
                            for pair in range(16):
                                value0, value1 = _fmul2(
                                    values[pair * 2], values[pair * 2 + 1], cumprod_top, cumprod_top
                                )
                                txl.assign(scaled[pair * 2], value0)
                                txl.assign(scaled[pair * 2 + 1], value1)
                            _tcgen_store_32x32x32(address, scaled)
                        _tcgen_wait_store()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["dstate_scale_done"], 0, at=(0,), owns=tq(DST))

                    cumprod_values = txl.alloc_local((32,), "float32")
                    for value in range(32):
                        column = (lane % 4) * 2 + (value // 4) * 8 + value % 2
                        txl.ptx.ld.shared.f32(
                            cumprod_values[value],
                            arena.ptr_to([_CUMPROD_BASE + gate_stage * 256 + column * 4]),
                        )
                    negative_cumprod = txl.alloc_local((32,), "float32")
                    for value in range(32):
                        txl.assign(negative_cumprod[value], -cumprod_values[value])

                    do_stage = txl.local_scalar("int32", init=do_cursor.stage)
                    mk.take(links["do_ready"], do_stage, at=(do_stage, do_cursor.phase), owns=sm(*DO_S, R))
                    do_cursor.advance()
                    do_values = [
                        txl.alloc_local((32,), "float32"),
                        txl.alloc_local((32,), "float32"),
                    ]
                    for sub in range(2):
                        for matrix_row in range(4):
                            words = load_col_fragment(_DO_BASE, do_stage, sub, matrix_row)
                            for word in range(4):
                                do0 = txl.local_scalar("float32")
                                do1 = txl.local_scalar("float32")
                                _unpack_io_pair(words[word], do0, do1, io_dtype)
                                index = matrix_row * 8 + word * 2
                                product0, product1 = _fmul2(
                                    do0, do1, cumprod_values[index], cumprod_values[index + 1]
                                )
                                value0, value1 = _fmul2(product0, product1, scale, scale)
                                txl.assign(do_values[sub][index], value0)
                                txl.assign(do_values[sub][index + 1], value1)
                    for sub in range(2):
                        packed = txl.alloc_local((16,), "uint32")
                        for pair in range(16):
                            txl.assign(
                                packed[pair],
                                _pack_io_pair(
                                    do_values[sub][pair * 2], do_values[sub][pair * 2 + 1], io_dtype
                                ),
                            )
                        _tcgen_store_16x128x8(
                            tmem_base
                            + _TM_INP0
                            + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16)),
                            packed,
                        )
                    _tcgen_wait_store()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["do_prime_ready"], 0, at=(0,), owns=tq(INP0))

                    with txl.if_(have_dstate), txl.then_():
                        last_cs = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(
                            last_cs, arena.ptr_to([_CUMSUMLOG_BASE + gate_stage * 256 + 63 * 4])
                        )
                        decay_scale = txl.alloc_local((32,), "float32")
                        for value in range(32):
                            column = (lane % 4) * 2 + (value // 4) * 8 + value % 2
                            column_cs = txl.local_scalar("float32")
                            txl.ptx.ld.shared.f32(
                                column_cs,
                                arena.ptr_to([_CUMSUMLOG_BASE + gate_stage * 256 + column * 4]),
                            )
                            txl.assign(decay_scale[value], _exp2(last_cs - column_cs))
                        mk.take(links["du_scale_ready"], 0, at=(0, du_scale_cursor.phase), owns=tq(DVDK))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        du_scale_cursor.advance()
                        for sub in range(2):
                            address = (
                                tmem_base
                                + _TM_DVDK
                                + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16))
                            )
                            values = _tcgen_load_16x256x8(address)
                            scaled = txl.alloc_local((32,), "float32")
                            for pair in range(16):
                                value0, value1 = _fmul2(
                                    values[pair * 2],
                                    values[pair * 2 + 1],
                                    decay_scale[pair * 2],
                                    decay_scale[pair * 2 + 1],
                                )
                                txl.assign(scaled[pair * 2], value0)
                                txl.assign(scaled[pair * 2 + 1], value1)
                            _tcgen_store_16x256x8(address, scaled)
                        _tcgen_wait_store()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["du_scale_done"], 0, at=(0,), owns=tq(DVDK))

                    v_stage = txl.local_scalar("int32", init=v_cursor.stage)
                    mk.take(links["v_ready"], v_stage, at=(v_stage, v_cursor.phase), owns=sm(*VU_S))
                    v_cursor.advance()
                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        v_words = [
                            txl.alloc_local((16,), "uint32"),
                            txl.alloc_local((16,), "uint32"),
                        ]
                        for sub in range(2):
                            for matrix_row in range(4):
                                words = load_col_fragment(_V_U_BASE, v_stage, sub, matrix_row)
                                for word in range(4):
                                    txl.assign(v_words[sub][matrix_row * 4 + word], words[word])
                        mk.take(links["k_state_ready"], 0, at=(0, k_state_cursor.phase), owns=tq(ACC0))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        k_state_cursor.advance()
                        for sub in range(2):
                            values = _tcgen_load_16x256x8(
                                tmem_base
                                + _TM_ACC0
                                + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16))
                            )
                            g_pack = txl.alloc_local((16,), "uint32")
                            y_pack = txl.alloc_local((16,), "uint32")
                            for pair in range(16):
                                g0, g1 = _fmul2(
                                    values[pair * 2],
                                    values[pair * 2 + 1],
                                    cumprod_values[pair * 2],
                                    cumprod_values[pair * 2 + 1],
                                )
                                txl.assign(g_pack[pair], _pack_io_pair(g0, g1, io_dtype))
                                y_word = txl.local_scalar("uint32")
                                _sub_io_pair(y_word, v_words[sub][pair], g_pack[pair], io_dtype)
                                txl.assign(y_pack[pair], y_word)
                            _tcgen_store_16x128x8(
                                tmem_base
                                + _TM_Y
                                + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16)),
                                y_pack,
                            )
                            _tcgen_store_16x128x8(
                                tmem_base
                                + _TM_GK
                                + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16)),
                                g_pack,
                            )
                    with txl.if_(chunk < first_state_chunk), txl.then_():
                        for sub in range(2):
                            v_pack = txl.alloc_local((16,), "uint32")
                            for matrix_row in range(4):
                                words = load_col_fragment(_V_U_BASE, v_stage, sub, matrix_row)
                                for word in range(4):
                                    txl.assign(v_pack[matrix_row * 4 + word], words[word])
                            _tcgen_store_16x128x8(
                                tmem_base
                                + _TM_Y
                                + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16)),
                                v_pack,
                            )
                    _tcgen_wait_store()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["y_ready"], 0, at=(0,), owns=tq(TY))

                    # dU; the Q stage's CG1 read share (the MMA warp acquired it, records/cudnn_sm100_gdn_bprop_f16/plan.md).
                    mk.take(links["du_total_ready"], 0, at=(0, du_total_cursor.phase),
                            owns=tq(DVDK) + sm(*Q_S, R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    du_total_cursor.advance()
                    for sub in range(2):
                        values = _tcgen_load_16x256x8(
                            tmem_base
                            + _TM_DVDK
                            + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16))
                        )
                        packed = txl.alloc_local((16,), "uint32")
                        for pair in range(16):
                            txl.assign(
                                packed[pair],
                                _pack_io_pair(values[pair * 2], values[pair * 2 + 1], io_dtype),
                            )
                        _tcgen_store_16x128x8(
                            tmem_base
                            + _TM_INP1
                            + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16)),
                            packed,
                        )
                    _tcgen_wait_store()
                    # The K*S and dU loads complete and fenced before ACC0 and DVDK are released (records/cudnn_sm100_gdn_bprop_f16/plan.md,
                    # change 3); CG1's gate and beta read shares go to the MMA warp.
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["du_inp_ready"], 0, at=(0,),
                            owns=tq(INP1) + tq(DVDK) + tq(ACC0, when=state_chunk) + sm(*cs_s(gate_stage), R)
                            + sm(*cp_s(gate_stage), R) + sm(*bt_s(beta_stage), R))

                    mk.take(links["u_acc_ready"], 0, at=(0, u_cursor.phase), owns=tq(ACC1) + tq(TY))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    u_cursor.advance()
                    u_values = []
                    for sub in range(2):
                        u_values.append(
                            _tcgen_load_16x256x8(
                                tmem_base
                                + _TM_ACC1
                                + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16))
                            )
                        )
                    for sub in range(2):
                        for matrix_row in range(4):
                            packed = txl.alloc_local((4,), "uint32")
                            for pair in range(4):
                                txl.assign(
                                    packed[pair],
                                    _pack_io_pair(
                                        u_values[sub][matrix_row * 8 + pair * 2],
                                        u_values[sub][matrix_row * 8 + pair * 2 + 1],
                                        io_dtype,
                                    ),
                                )
                            store_col_fragment(_V_U_BASE, v_stage, sub, matrix_row, packed)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    # The U loads complete and fenced before ACC1 is released (records/cudnn_sm100_gdn_bprop_f16/plan.md, change 3); CG1's dO read
                    # share goes back with U (the V stage fence above covers the dO reads, records/cudnn_sm100_gdn_bprop_f16/plan.md).
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["u_ready"], 0, at=(0,), owns=sm(*VU_S) + tq(ACC1) + sm(*DO_S, R))

                    # dY; INP1 back; the cumsumlog and beta stages (both read shares, relayed by the MMA warp) and
                    # CG1's cumprod share.
                    mk.take(links["dy_acc_ready"], 0, at=(0, dy_cursor.phase),
                            owns=tq(ACC0) + tq(INP1) + sm(*cs_s(gate_stage)) + sm(*bt_s(beta_stage))
                            + sm(*cp_s(gate_stage), R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dy_cursor.advance()
                    dy_values = []
                    for sub in range(2):
                        dy_values.append(
                            _tcgen_load_16x256x8(
                                tmem_base
                                + _TM_ACC0
                                + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16))
                            )
                        )
                    for sub in range(2):
                        dyp_pack = txl.alloc_local((16,), "uint32")
                        for pair in range(16):
                            value0, value1 = _fmul2(
                                dy_values[sub][pair * 2],
                                dy_values[sub][pair * 2 + 1],
                                negative_cumprod[pair * 2],
                                negative_cumprod[pair * 2 + 1],
                            )
                            txl.assign(dyp_pack[pair], _pack_io_pair(value0, value1, io_dtype))
                        _tcgen_store_16x128x8(
                            tmem_base
                            + _TM_INP1
                            + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16)),
                            dyp_pack,
                        )
                    _tcgen_wait_store()
                    # The dY loads complete and fenced before ACC0 is released at DV_STG_READY (records/cudnn_sm100_gdn_bprop_f16/plan.md, change 3).
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["dyp_inp_ready"], 0, at=(0,), owns=tq(INP1))

                    dv_stage = txl.local_scalar("int32", init=dv_cursor.stage)
                    # Both readers' shares of the dV staging, the epilogue's then the MMA warp's, joined through
                    # CG1's Launcher into the write (records/cudnn_sm100_gdn_bprop_f16/plan.md).
                    mk.take(links["dv_stg_done"], dv_stage, at=(dv_stage, dv_cursor.phase), owns=sm(*DVS_S, R))
                    mk.give(launcher, tile, owns=sm(*DVS_S, R))
                    dv_cursor.advance()
                    mk.take(links["sdv_done"], 0, at=(0, sdv_cursor.phase), owns=sm(*DVS_S, R))
                    mk.give(launcher, tile, owns=sm(*DVS_S, R))
                    mk.take(launcher, tile, owns=sm(*DVS_S))
                    sdv_cursor.advance()
                    for sub in range(2):
                        for matrix_row in range(4):
                            packed = txl.alloc_local((4,), "uint32")
                            for pair in range(4):
                                txl.assign(
                                    packed[pair],
                                    _pack_io_pair(
                                        dy_values[sub][matrix_row * 8 + pair * 2],
                                        dy_values[sub][matrix_row * 8 + pair * 2 + 1],
                                        io_dtype,
                                    ),
                                )
                            store_col_fragment(_DV_DY_BASE, dv_stage, sub, matrix_row, packed)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["dv_stg_ready"], dv_stage, at=(dv_stage,), owns=sm(*DVS_S) + tq(ACC0))

                    dq_stage = txl.local_scalar("int32", init=dq_cursor.stage)
                    mk.take(links["dq_stg_done"], dq_stage, at=(dq_stage, dq_cursor.phase), owns=sm(*DQS_S))
                    dq_cursor.advance()

                    part_y = txl.alloc_local((16,), "float32")
                    for value in range(16):
                        txl.assign(part_y[value], txl.float32(0.0))
                    for sub in range(2):
                        y_words = _tcgen_load_16x128x8(
                            tmem_base
                            + _TM_Y
                            + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16))
                        )
                        for pair in range(16):
                            y0 = txl.local_scalar("float32")
                            y1 = txl.local_scalar("float32")
                            _unpack_io_pair(y_words[pair], y0, y1, io_dtype)
                            fragment_value = pair * 2
                            part_value = (fragment_value // 4) * 2 + fragment_value % 2
                            if sub == 0 and pair % 2 == 0:
                                next0, next1 = _fmul2(
                                    dy_values[sub][fragment_value],
                                    dy_values[sub][fragment_value + 1],
                                    y0,
                                    y1,
                                )
                            else:
                                next0, next1 = _ffma2(
                                    dy_values[sub][fragment_value],
                                    dy_values[sub][fragment_value + 1],
                                    y0,
                                    y1,
                                    part_y[part_value],
                                    part_y[part_value + 1],
                                )
                            txl.assign(part_y[part_value], next0)
                            txl.assign(part_y[part_value + 1], next1)
                    part_y0, part_y1 = reduce_scatter_16(part_y)
                    token0 = (lane // 4) * 8 + (lane % 4) * 2
                    txl.ptx.st.shared.f32(
                        arena.ptr_to([_DQ_BASE + (warp_in_group * 64 + token0) * 4]), part_y0
                    )
                    txl.ptx.st.shared.f32(
                        arena.ptr_to([_DQ_BASE + (warp_in_group * 64 + token0 + 1) * 4]), part_y1
                    )

                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        part_g = txl.alloc_local((16,), "float32")
                        for value in range(16):
                            txl.assign(part_g[value], txl.float32(0.0))
                        for sub in range(2):
                            g_words = _tcgen_load_16x128x8(
                                tmem_base
                                + _TM_GK
                                + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16))
                            )
                            for pair in range(16):
                                g0 = txl.local_scalar("float32")
                                g1 = txl.local_scalar("float32")
                                _unpack_io_pair(g_words[pair], g0, g1, io_dtype)
                                fragment_value = pair * 2
                                part_value = (fragment_value // 4) * 2 + fragment_value % 2
                                if sub == 0 and pair % 2 == 0:
                                    next0, next1 = _fmul2(
                                        dy_values[sub][fragment_value],
                                        dy_values[sub][fragment_value + 1],
                                        g0,
                                        g1,
                                    )
                                else:
                                    next0, next1 = _ffma2(
                                        dy_values[sub][fragment_value],
                                        dy_values[sub][fragment_value + 1],
                                        g0,
                                        g1,
                                        part_g[part_value],
                                        part_g[part_value + 1],
                                    )
                                txl.assign(part_g[part_value], next0)
                                txl.assign(part_g[part_value + 1], next1)
                        part_g0, part_g1 = reduce_scatter_16(part_g)
                        txl.ptx.st.shared.f32(
                            arena.ptr_to([_DQ_BASE + (256 + warp_in_group * 64 + token0) * 4]),
                            part_g0,
                        )
                        txl.ptx.st.shared.f32(
                            arena.ptr_to([_DQ_BASE + (256 + warp_in_group * 64 + token0 + 1) * 4]),
                            part_g1,
                        )
                    txl.ptx.bar.sync(txl.uint32(5), txl.uint32(128))
                    with txl.if_(cg1_thread < 64), txl.then_():
                        ysum = txl.local_scalar("float32", init=txl.float32(0.0))
                        for group in range(4):
                            partial = txl.local_scalar("float32")
                            txl.ptx.ld.shared.f32(
                                partial, arena.ptr_to([_DQ_BASE + (group * 64 + cg1_thread) * 4])
                            )
                            txl.assign(ysum, ysum + partial)
                        beta_value = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(
                            beta_value,
                            arena.ptr_to([_BETA_BASE + beta_stage * 256 + cg1_thread * 4]),
                        )
                        txl.ptx.st.shared.f32(
                            arena.ptr_to([_BETA_BASE + beta_stage * 256 + cg1_thread * 4]),
                            ysum * _rcp(beta_value + txl.float32(1.0e-10)),
                        )
                        with txl.if_(chunk >= first_state_chunk), txl.then_():
                            gsum = txl.local_scalar("float32", init=txl.float32(0.0))
                            for group in range(4):
                                partial = txl.local_scalar("float32")
                                txl.ptx.ld.shared.f32(
                                    partial,
                                    arena.ptr_to([_DQ_BASE + (256 + group * 64 + cg1_thread) * 4]),
                                )
                                txl.assign(gsum, gsum + partial)
                            txl.ptx.st.shared.f32(
                                arena.ptr_to([_CUMSUMLOG_BASE + gate_stage * 256 + cg1_thread * 4]),
                                -gsum,
                            )
                        with txl.if_(chunk < first_state_chunk), txl.then_():
                            txl.ptx.st.shared.f32(
                                arena.ptr_to([_CUMSUMLOG_BASE + gate_stage * 256 + cg1_thread * 4]),
                                txl.float32(0.0),
                            )
                    mk.give(links["beta_done"], beta_stage, at=(beta_stage,), owns=())
                    mk.give(links["dbeta_cg1_ready"], 0, at=(0,), owns=sm(*bt_s(beta_stage)))
                    txl.ptx.bar.sync(txl.uint32(5), txl.uint32(128))

                    q_words = [txl.alloc_local((16,), "uint32"), txl.alloc_local((16,), "uint32")]
                    for sub in range(2):
                        for matrix_row in range(4):
                            words = load_col_fragment(_Q_BASE, 0, sub, matrix_row)
                            for word in range(4):
                                txl.assign(q_words[sub][matrix_row * 4 + word], words[word])
                        _tcgen_store_16x128x8(
                            tmem_base
                            + _TM_Y
                            + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16)),
                            q_words[sub],
                        )
                    _tcgen_wait_store()
                    # The Q stage's ldmatrix reads before the next TMA load rewrites it (records/cudnn_sm100_gdn_bprop_f16/plan.md, change 4).
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["q_cg1_done"], 0, at=(0,), owns=sm(*Q_S, R))

                    # dQ; DSTATE smem back (both read shares, relayed by the MMA warp) for the dQ*Q partials.
                    mk.take(links["dq_total_ready"], 0, at=(0, dq_total_cursor.phase),
                            owns=tq(DSI) + sm(*DS_S, when=hd))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dq_total_cursor.advance()
                    dq_values = []
                    for sub in range(2):
                        values = _tcgen_load_16x256x8(
                            tmem_base
                            + _TM_DSTATE_INP
                            + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16))
                        )
                        dq_values.append(values)
                        for matrix_row in range(4):
                            packed = txl.alloc_local((4,), "uint32")
                            for pair in range(4):
                                txl.assign(
                                    packed[pair],
                                    _pack_io_pair(
                                        values[matrix_row * 8 + pair * 2],
                                        values[matrix_row * 8 + pair * 2 + 1],
                                        io_dtype,
                                    ),
                                )
                            store_col_fragment(_DQ_BASE, dq_stage, sub, matrix_row, packed)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    # The dQ loads complete and fenced before DSTATE_INP is rewritten (records/cudnn_sm100_gdn_bprop_f16/plan.md, change 3); at a row's
                    # last chunk without a seed next, DSTATE_INP goes back to the MMA warp here.
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["dq_total_done"], 0, at=(0,),
                            owns=() if use_dstate_in else tq(DSI, when=row_last))
                    mk.give(links["dq_stg_ready"], dq_stage, at=(dq_stage,), owns=sm(*DQS_S))

                    part_q = txl.alloc_local((16,), "float32")
                    for value in range(16):
                        txl.assign(part_q[value], txl.float32(0.0))
                    for sub in range(2):
                        for matrix_row in range(4):
                            for word in range(4):
                                q0 = txl.local_scalar("float32")
                                q1 = txl.local_scalar("float32")
                                _unpack_io_pair(
                                    q_words[sub][matrix_row * 4 + word], q0, q1, io_dtype
                                )
                                fragment_value = matrix_row * 8 + word * 2
                                part_value = (fragment_value // 4) * 2 + fragment_value % 2
                                if sub == 0 and word % 2 == 0:
                                    next0, next1 = _fmul2(
                                        dq_values[sub][fragment_value],
                                        dq_values[sub][fragment_value + 1],
                                        q0,
                                        q1,
                                    )
                                else:
                                    next0, next1 = _ffma2(
                                        dq_values[sub][fragment_value],
                                        dq_values[sub][fragment_value + 1],
                                        q0,
                                        q1,
                                        part_q[part_value],
                                        part_q[part_value + 1],
                                    )
                                txl.assign(part_q[part_value], next0)
                                txl.assign(part_q[part_value + 1], next1)
                    part_q0, part_q1 = reduce_scatter_16(part_q)
                    token0 = (lane // 4) * 8 + (lane % 4) * 2
                    txl.ptx.st.shared.f32(
                        arena.ptr_to([_DSTATE_BASE + (warp_in_group * 64 + token0) * 4]), part_q0
                    )
                    txl.ptx.st.shared.f32(
                        arena.ptr_to([_DSTATE_BASE + (warp_in_group * 64 + token0 + 1) * 4]),
                        part_q1,
                    )
                    txl.ptx.bar.sync(txl.uint32(5), txl.uint32(128))
                    with txl.if_(cg1_thread < 64), txl.then_():
                        qsum = txl.local_scalar("float32", init=txl.float32(0.0))
                        for group in range(4):
                            partial = txl.local_scalar("float32")
                            txl.ptx.ld.shared.f32(
                                partial,
                                arena.ptr_to([_DSTATE_BASE + (group * 64 + cg1_thread) * 4]),
                            )
                            txl.assign(qsum, qsum + partial)
                        gate_partial = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(
                            gate_partial,
                            arena.ptr_to([_CUMSUMLOG_BASE + gate_stage * 256 + cg1_thread * 4]),
                        )
                        txl.ptx.st.shared.f32(
                            arena.ptr_to([_CUMSUMLOG_BASE + gate_stage * 256 + cg1_thread * 4]),
                            gate_partial + qsum,
                        )
                    mk.give(links["gate_done"], gate_stage, at=(gate_stage,), owns=sm(*cp_s(gate_stage), R))
                    mk.give(links["dgate_cg1_ready"], 0, at=(0,), owns=sm(*cs_s(gate_stage)))

                    with txl.if_(chunk >= wstart + 1), txl.then_():
                        dstate_stage = txl.local_scalar("int32", init=dstate_acc_cursor.stage)
                        mk.take(links["dstate_acc_ready"], dstate_stage, at=(dstate_stage, dstate_acc_cursor.phase),
                                owns=tq(DST))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        dstate_acc_cursor.advance()
                        inp_stage = txl.local_scalar("int32", init=dstate_inp_cursor.stage)
                        mk.take(links["dstate_inp_done"], inp_stage, at=(inp_stage, dstate_inp_cursor.phase),
                                owns=())
                        dstate_inp_cursor.advance()
                        for sub in range(4):
                            values = _tcgen_load_32x32x32(
                                tmem_base + _TM_DSTATE + sub * 32 + tmem_row
                            )
                            packed = txl.alloc_local((16,), "uint32")
                            for pair in range(16):
                                txl.assign(
                                    packed[pair],
                                    _pack_io_pair(values[pair * 2], values[pair * 2 + 1], io_dtype),
                                )
                            _tcgen_store_32x32x16(
                                tmem_base + _TM_DSTATE_INP + sub * 16 + tmem_row, packed
                            )
                        _tcgen_wait_store()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["dstate_inp_ready"], inp_stage, at=(inp_stage,), owns=tq(DSI))

                    dk_stage = txl.local_scalar("int32", init=dk_cursor.stage)
                    mk.take(links["dk_stg_done"], dk_stage, at=(dk_stage, dk_cursor.phase), owns=sm(*DKS_S))
                    dk_cursor.advance()
                    state_part = [
                        txl.alloc_local((32,), "float32"),
                        txl.alloc_local((32,), "float32"),
                    ]
                    for sub in range(2):
                        for value in range(32):
                            txl.assign(state_part[sub][value], txl.float32(0.0))
                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        mk.take(links["dk_state_ready"], 0, at=(0, dk_state_cursor.phase),
                                owns=tq(INP0) + tq(INP1))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        dk_state_cursor.advance()
                        state_raw = []
                        for sub in range(2):
                            state_raw.append(
                                _tcgen_load_16x256x8(
                                    tmem_base
                                    + _TM_INP0
                                    + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16))
                                )
                            )
                        _tcgen_wait_load()
                        for sub in range(2):
                            for pair in range(16):
                                value0, value1 = _fmul2(
                                    state_raw[sub][pair * 2],
                                    state_raw[sub][pair * 2 + 1],
                                    negative_cumprod[pair * 2],
                                    negative_cumprod[pair * 2 + 1],
                                )
                                txl.assign(state_part[sub][pair * 2], value0)
                                txl.assign(state_part[sub][pair * 2 + 1], value1)

                    # dK; the dM tile, relayed from GEMM 17's completion to the next chunk's MMA warp (records/cudnn_sm100_gdn_bprop_f16/plan.md).
                    mk.take(links["dk_total_ready"], 0, at=(0, dk_total_cursor.phase), owns=tq(DVDK) + sm(*DM_S))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dk_total_cursor.advance()
                    total_dk = []
                    for sub in range(2):
                        total_dk.append(
                            _tcgen_load_16x256x8(
                                tmem_base
                                + _TM_DVDK
                                + txl.shift_left(warp_in_group * 32 + sub * 16, txl.int32(16))
                            )
                        )
                    _tcgen_wait_load()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["dk_total_done"], 0, at=(0,), owns=tq(DVDK) + sm(*DM_S))
                    for sub in range(2):
                        for matrix_row in range(4):
                            packed = txl.alloc_local((4,), "uint32")
                            for pair in range(4):
                                index = matrix_row * 8 + pair * 2
                                txl.assign(
                                    packed[pair],
                                    _pack_io_pair(
                                        total_dk[sub][index] + state_part[sub][index],
                                        total_dk[sub][index + 1] + state_part[sub][index + 1],
                                        io_dtype,
                                    ),
                                )
                            store_col_fragment(_DK_BASE, dk_stage, sub, matrix_row, packed)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["dk_stg_ready"], dk_stage, at=(dk_stage,), owns=sm(*DKS_S))

                    # Every CG1 thread's dQ*Q partial reads before the packed dstate overwrites them, here or in the
                    # next row's seed (records/cudnn_sm100_gdn_bprop_f16/plan.md, change 12).
                    txl.ptx.bar.sync(txl.uint32(5), txl.uint32(128))
                    with txl.if_(chunk >= wstart + 1), txl.then_():
                        mk.take(links["state_dot_done"], 0, at=(0, state_dot_cursor.phase), owns=())
                        # Advanced with the wait: CG0 arrives only where it is waited (records/cudnn_sm100_gdn_bprop_f16/plan.md, change 13).
                        state_dot_cursor.advance()
                    with txl.if_(chunk >= wstart + 1), txl.then_():
                        stage_dstate_smem()
                        txl.ptx.fence.proxy.async_.shared__cta()
                        mk.give(links["dstate_smem_ready"], 0, at=(0,), owns=sm(*DS_S))
                    mk.give(launcher, tile, owns=tq(TY) + tq(GK) + tq(INP0, when=state_chunk)
                            + tq(INP1, when=state_chunk) + tq(DST, when=txl.Not(row_last))
                            + (tq(DSI, when=row_last) if use_dstate_in else ()))
                    mk.give(launcher, tile, owns=sm(*DS_S, when=row_last))
                    task.__exit__(None, None, None)

                with txl.if_(num_item_chunks > 0), txl.then_():
                  with mk.task("finish_row", tile):
                    # The last chunk's DSTATE; INP0 and INP1 when it was not a state chunk (no GEMM 16).
                    last_state = wstart >= first_state_chunk
                    dstate_stage = txl.local_scalar("int32", init=dstate_acc_cursor.stage)
                    mk.take(links["dstate_acc_ready"], dstate_stage, at=(dstate_stage, dstate_acc_cursor.phase),
                            owns=tq(DST) + tq(INP0, when=txl.Not(last_state)) + tq(INP1, when=txl.Not(last_state)))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dstate_acc_cursor.advance()
                    if use_dstate0:
                        with txl.if_(wstart == 0), txl.then_():
                            mk.take(launcher, tile, owns=W(dstate0[state_base : state_base + _DV * _DK]))
                            for sub in range(4):
                                values = _tcgen_load_32x32x32(
                                    tmem_base + _TM_DSTATE + sub * 32 + tmem_row
                                )
                                for value in range(32):
                                    txl.ptx.st.global_.f32(
                                        dstate0.ptr_to(
                                            [
                                                state_base
                                                + txl.cast(cg1_thread, "int64") * _DK
                                                + sub * 32
                                                + value
                                            ]
                                        ),
                                        values[value],
                                    )
                            # The next row's GEMM 7 or seed rewrites DSTATE (records/cudnn_sm100_gdn_bprop_f16/plan.md, change 3).
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            txl.ptx.tcgen05.fence__before_thread_sync()
                    if not use_dstate_in:
                        mk.give(links["dstate_scale_done"], dstate_stage, at=(dstate_stage,), owns=tq(DST))
                    mk.give(launcher, tile, owns=(tq(DST) if use_dstate_in else ())
                            + tq(INP0, when=txl.Not(last_state)) + tq(INP1, when=txl.Not(last_state)))
                if use_dstate0:
                    with txl.if_(txl.And(num_item_chunks <= 0, wstart == 0)), txl.then_():
                      with mk.task("copy_dstate0", tile):
                        mk.take(launcher, tile, owns=(W(dstate0[state_base : state_base + _DV * _DK]),) + (
                            (R(dstate_in[state_base : state_base + _DV * _DK]),) if use_dstate_in else ()))
                        for sub in range(4):
                            for value in range(32):
                                output_index = (
                                    state_base
                                    + txl.cast(cg1_thread, "int64") * _DK
                                    + sub * 32
                                    + value
                                )
                                if use_dstate_in:
                                    passthrough = txl.local_scalar("float32")
                                    txl.ptx.ld.global_.f32(
                                        passthrough, dstate_in.ptr_to([output_index])
                                    )
                                    txl.ptx.st.global_.f32(
                                        dstate0.ptr_to([output_index]), passthrough
                                    )
                                else:
                                    txl.ptx.st.global_.f32(
                                        dstate0.ptr_to([output_index]), txl.float32(0.0)
                                    )
                sched_consume(sched_state, tile)

            _arrive_barrier(arena, _BAR_TMEM_DONE)
            _wait_barrier(
                arena, _BAR_DSTATE_INP_DONE, dstate_inp_cursor.stage, dstate_inp_cursor.phase
            )
            dstate_inp_cursor.advance()
            _wait_barrier(arena, _BAR_DK_STG_DONE, dk_cursor.stage, dk_cursor.phase)
            dk_cursor.advance()
            _wait_barrier(arena, _BAR_DV_STG_DONE, dv_cursor.stage, dv_cursor.phase)
            dv_cursor.advance()

        with mma:
            elected_lane = txl.local_scalar("uint32")
            leader = txl.local_scalar("uint32")
            txl.ptx.elect_sync(elected_lane, leader, txl.uint32(0xFFFFFFFF))
            txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                arena.ptr_to([_TMEM_MAILBOX]), txl.uint32(512)
            )
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(288))
            tmem_base = txl.local_scalar("int32")
            txl.ptx.ld.volatile.shared.s32(tmem_base, arena.ptr_to([_TMEM_MAILBOX]))

            kk_done = txl.PipelineState(1, phase=0)
            dk_total_done = txl.PipelineState(1, phase=1)
            du_scale_done = txl.PipelineState(1, phase=0)
            dk_scale_done = txl.PipelineState(1, phase=0)
            dk_attn_done = txl.PipelineState(1, phase=0)
            dstate_acc = txl.PipelineState(1, phase=0 if use_dstate_in else 1)
            k_ready = txl.PipelineState(2, phase=0)
            q_ready = txl.PipelineState(1, phase=0)
            state_ready = txl.PipelineState(1, phase=0)
            v_release = txl.PipelineState(1, phase=0)
            tinv_ready = txl.PipelineState(1, phase=0)
            do_ready = txl.PipelineState(1, phase=0)
            y_ready = txl.PipelineState(1, phase=0)
            u_ready = txl.PipelineState(1, phase=0)
            da_ready = txl.PipelineState(1, phase=0)
            dv_ready = txl.PipelineState(1, phase=0)
            dm_done = txl.PipelineState(1, phase=0)
            dstate_smem = txl.PipelineState(1, phase=0)
            dq_scale_done = txl.PipelineState(1, phase=0)
            dq_total_done = txl.PipelineState(1, phase=1)
            a_ready = txl.PipelineState(1, phase=0)
            do_prime_ready = txl.PipelineState(1, phase=0)
            du_inp_ready = txl.PipelineState(1, phase=0)
            dyp_inp_ready = txl.PipelineState(1, phase=0)
            dstate_inp_ready = txl.PipelineState(1, phase=0)
            sched_state = txl.PipelineState(2, phase=0)

            def mma_ss(
                destination,
                desc_a,
                desc_b,
                instruction,
                accumulate,
                *,
                m,
                n,
                k_extent,
                a_transpose=False,
                b_transpose=False,
            ):
                _tcgen_mma_ss(
                    tmem_base + destination,
                    desc_a,
                    desc_b,
                    instruction,
                    leader=leader,
                    m=m,
                    n=n,
                    k_extent=k_extent,
                    a_transpose=a_transpose,
                    b_transpose=b_transpose,
                    accumulate=accumulate,
                )

            def mma_ts(
                destination,
                source,
                desc_b,
                instruction,
                accumulate,
                *,
                n,
                k_extent,
                b_transpose=False,
            ):
                _tcgen_mma_ts(
                    tmem_base + destination,
                    tmem_base + source,
                    desc_b,
                    instruction,
                    leader=leader,
                    n=n,
                    k_extent=k_extent,
                    b_transpose=b_transpose,
                    accumulate=accumulate,
                )

            desc_q = _raw_descriptor(arena, _Q_BASE, 16, 1024, 2)
            desc_q_trans = _raw_descriptor(arena, _Q_BASE, 8192, 1024, 2)
            desc_do = _raw_descriptor(arena, _DO_BASE, 8192, 1024, 2)
            desc_do_kmaj = _raw_descriptor(arena, _DO_BASE, 16, 1024, 2)
            desc_state = _raw_descriptor(arena, _STATE_BASE, 16_384, 1024, 2)
            desc_state_kmaj = _raw_descriptor(arena, _STATE_BASE, 16, 1024, 2)
            desc_tinv = _raw_descriptor(arena, _TINV_BASE, 16, 1024, 2)
            desc_tinv_trans = _raw_descriptor(arena, _TINV_BASE, 8192, 1024, 2)
            desc_a_trans = _raw_descriptor(arena, _A_DA_BASE, 8192, 1024, 2)
            desc_da = _raw_descriptor(arena, _A_DA_BASE, 16, 1024, 2)
            desc_da_trans = _raw_descriptor(arena, _A_DA_BASE, 8192, 1024, 2)
            desc_v_kmaj = _raw_descriptor(arena, _V_U_BASE, 16, 1024, 2)
            desc_dv_kmaj = _raw_descriptor(arena, _DV_DY_BASE, 16, 1024, 2)
            desc_dstate = _raw_descriptor(arena, _DSTATE_BASE, 16_384, 1024, 2)
            desc_dm = _raw_descriptor(arena, _DM_BASE, 16, 1024, 2)
            desc_dm_trans = _raw_descriptor(arena, _DM_BASE, 8192, 1024, 2)

            tile = txl.local_scalar("int32", init=txl.cta_id())
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                wstart = item[2]
                cend = item[5]
                with txl.serial(cend - wstart, unroll=False) as reverse_index:
                    chunk = cend - 1 - reverse_index
                    have_dstate = txl.bool(True) if use_dstate_in else reverse_index > 0
                    task = mk.task("mma", (tile, chunk))
                    task.__enter__()
                    state_chunk = chunk >= first_state_chunk
                    not_state = txl.Not(state_chunk)
                    hd = True if use_dstate_in else reverse_index > 0
                    no_hd = False if use_dstate_in else reverse_index == 0
                    # ACC0 and ACC1, kept from the previous chunk (records/cudnn_sm100_gdn_bprop_f16/plan.md).
                    mk.take(launcher, tile, owns=tm(ACC0) + tm(ACC1))

                    k_stage = txl.local_scalar("int32", init=k_ready.stage)
                    mk.take(links["k_ready"], k_stage, at=(k_stage, k_ready.phase), owns=sm(*k_s(k_stage), R) + sm(*k_s(k_stage), R))
                    k_ready.advance()
                    # The gate and beta rings advance once per chunk, as the K ring does: their stage is the K stage.
                    g_stage = k_stage
                    desc_k = _raw_descriptor(arena, _K_BASE + k_stage * 16_384, 16, 1024, 2)
                    desc_k_trans = _raw_descriptor(arena, _K_BASE + k_stage * 16_384, 8192, 1024, 2)
                    mma_ss(_TM_ACC0, desc_k, desc_k, idesc_m64_n64, False, m=64, n=64, k_extent=128)
                    mk.give(links["kk_ready"], 0, at=(0,), owns=tm(ACC0) + sm(*k_s(k_stage), R), completion="tcgen05", pred=leader)

                    q_stage = txl.local_scalar("int32", init=q_ready.stage)
                    mk.take(links["q_ready"], q_stage, at=(q_stage, q_ready.phase), owns=sm(*Q_S, R) + sm(*Q_S, R))
                    q_ready.advance()
                    mma_ss(_TM_ACC1, desc_q, desc_k, idesc_m64_n64, False, m=64, n=64, k_extent=128)
                    mk.give(links["a_acc_ready"], 0, at=(0,), owns=tm(ACC1), completion="tcgen05", pred=leader)

                    state_stage = txl.local_scalar("int32", init=state_ready.stage)
                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        mk.take(links["state_ready"], state_stage, at=(state_stage, state_ready.phase), owns=sm(*ST_S, R) + sm(*ST_S, R))
                        state_ready.advance()
                        mk.take(links["kk_done"], 0, at=(0, kk_done.phase), owns=tm(ACC0))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        kk_done.advance()
                        mma_ss(
                            _TM_ACC0,
                            desc_state_kmaj,
                            desc_k,
                            idesc_m128_n64,
                            False,
                            m=128,
                            n=64,
                            k_extent=128,
                        )
                        mk.give(links["k_state_ready"], 0, at=(0,), owns=tm(ACC0), completion="tcgen05", pred=leader)

                    dstate_inp_stage = txl.local_scalar("int32", init=dstate_inp_ready.stage)
                    with txl.if_(have_dstate), txl.then_():
                        mk.take(links["dstate_inp_ready"], dstate_inp_stage,
                                at=(dstate_inp_stage, dstate_inp_ready.phase), owns=tm(DSI))
                        dstate_inp_ready.advance()
                    mk.take(links["dk_total_done"], 0, at=(0, dk_total_done.phase), owns=tm(DVDK) + sm(*DM_S))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dk_total_done.advance()
                    with txl.if_(have_dstate), txl.then_():
                        mma_ts(
                            _TM_DVDK,
                            _TM_DSTATE_INP,
                            desc_k,
                            idesc_m128_n64,
                            False,
                            n=64,
                            k_extent=128,
                        )
                        mk.give(links["du_scale_ready"], 0, at=(0,), owns=tm(DVDK), completion="tcgen05", pred=leader)
                        mk.give(links["dstate_inp_done"], dstate_inp_stage, at=(dstate_inp_stage,), owns=(), completion="tcgen05", pred=leader)

                    do_stage = txl.local_scalar("int32", init=do_ready.stage)
                    mk.take(links["do_ready"], do_stage, at=(do_stage, do_ready.phase), owns=sm(*DO_S, R))
                    do_ready.advance()
                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        # DSTATE_INP from CG1 here when no restage gave it (a row's first chunk, records/cudnn_sm100_gdn_bprop_f16/plan.md).
                        mk.take(links["dq_total_done"], 0, at=(0, dq_total_done.phase), owns=tm(DSI, when=no_hd))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        dq_total_done.advance()
                        mma_ss(
                            _TM_DSTATE_INP,
                            desc_state,
                            desc_do_kmaj,
                            idesc_m128_n64_a,
                            False,
                            m=128,
                            n=64,
                            k_extent=128,
                            a_transpose=True,
                        )
                        mk.give(links["dq_scale_ready"], 0, at=(0,), owns=tm(DSI) + sm(*ST_S, R), completion="tcgen05", pred=leader)

                    a_stage = txl.local_scalar("int32", init=a_ready.stage)
                    mk.take(links["a_ready"], a_stage, at=(a_stage, a_ready.phase), owns=sm(*ADA_S) + tm(ACC1))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    a_ready.advance()
                    with txl.if_(have_dstate), txl.then_():
                        mk.take(links["du_scale_done"], 0, at=(0, du_scale_done.phase), owns=tm(DVDK))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        du_scale_done.advance()
                    mma_ss(
                        _TM_DVDK,
                        desc_do,
                        desc_a_trans,
                        idesc_m128_n64_ab,
                        have_dstate,
                        m=128,
                        n=64,
                        k_extent=64,
                        a_transpose=True,
                        b_transpose=True,
                    )
                    mk.give(links["du_total_ready"], 0, at=(0,), owns=tm(DVDK) + sm(*Q_S, R), completion="tcgen05", pred=leader)

                    mk.take(links["do_prime_ready"], 0, at=(0, do_prime_ready.phase), owns=tm(INP0))
                    do_prime_ready.advance()
                    dstate_stage = txl.local_scalar("int32", init=dstate_acc.stage)
                    mk.take(links["dstate_scale_done"], dstate_stage, at=(dstate_stage, dstate_acc.phase), owns=tm(DST))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dstate_acc.advance()
                    mma_ts(
                        _TM_DSTATE,
                        _TM_INP0,
                        desc_q_trans,
                        idesc_m128_n128_b,
                        have_dstate,
                        n=128,
                        k_extent=64,
                        b_transpose=True,
                    )

                    mk.take(links["tinv_ready"], 0, at=(0, tinv_ready.phase), owns=sm(*TI_S) + tm(ACC0, when=not_state) + sm(*cs_s(g_stage), R) + sm(*bt_s(g_stage), R))
                    tinv_ready.advance()
                    mk.take(links["y_ready"], 0, at=(0, y_ready.phase), owns=tm(TY))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    y_ready.advance()
                    v_stage = txl.local_scalar("int32", init=v_release.stage)
                    v_release.advance()
                    mma_ts(_TM_ACC1, _TM_Y, desc_tinv, idesc_m128_n64, False, n=64, k_extent=64)
                    mk.give(links["u_acc_ready"], 0, at=(0,), owns=tm(ACC1) + tm(TY), completion="tcgen05", pred=leader)

                    mk.take(links["du_inp_ready"], 0, at=(0, du_inp_ready.phase), owns=tm(INP1) + tm(DVDK) + tm(ACC0, when=state_chunk) + sm(*cs_s(g_stage), R) + sm(*cp_s(g_stage), R) + sm(*bt_s(g_stage), R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    du_inp_ready.advance()
                    mma_ts(
                        _TM_ACC0,
                        _TM_INP1,
                        desc_tinv_trans,
                        idesc_m128_n64_b,
                        False,
                        n=64,
                        k_extent=64,
                        b_transpose=True,
                    )
                    mk.give(links["dy_acc_ready"], 0, at=(0,), owns=tm(ACC0) + tm(INP1) + sm(*cs_s(g_stage), R) * 2 + sm(*bt_s(g_stage), R) * 2 + sm(*cp_s(g_stage), R), completion="tcgen05", pred=leader)

                    mk.take(links["u_ready"], 0, at=(0, u_ready.phase), owns=sm(*VU_S) + tm(ACC1) + sm(*DO_S, R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    u_ready.advance()
                    with txl.if_(have_dstate), txl.then_():
                        mk.take(links["dstate_smem_ready"], 0, at=(0, dstate_smem.phase), owns=sm(*DS_S, R))
                        dstate_smem.advance()
                        mma_ss(
                            _TM_DVDK,
                            desc_dstate,
                            desc_v_kmaj,
                            idesc_m128_n64_a,
                            False,
                            m=128,
                            n=64,
                            k_extent=128,
                            a_transpose=True,
                        )
                        mk.give(links["dk_scale_ready"], 0, at=(0,), owns=tm(DVDK), completion="tcgen05", pred=leader)

                    mma_ss(
                        _TM_ACC1,
                        desc_do_kmaj,
                        desc_v_kmaj,
                        idesc_m64_n64,
                        False,
                        m=64,
                        n=64,
                        k_extent=128,
                    )
                    mk.give(links["da_acc_ready"], 0, at=(0,), owns=tm(ACC1) + sm(*ADA_S) + sm(*TI_S) + sm(*DM_S), completion="tcgen05", pred=leader)
                    mk.give(links["do_mma_done"], do_stage, at=(do_stage,), owns=sm(*DO_S, R) * 2, completion="tcgen05", pred=leader)

                    mk.take(links["dv_stg_ready"], 0, at=(0, dv_ready.phase), owns=sm(*DVS_S, R) + tm(ACC0))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dv_ready.advance()
                    mma_ss(
                        _TM_ACC0,
                        desc_dv_kmaj,
                        desc_v_kmaj,
                        idesc_m64_n64,
                        False,
                        m=64,
                        n=64,
                        k_extent=128,
                    )
                    mk.give(links["dm_acc_ready"], 0, at=(0,), owns=tm(ACC0), completion="tcgen05", pred=leader)
                    mk.give(links["v_mma_done"], v_stage, at=(v_stage,), owns=sm(*VU_S), completion="tcgen05", pred=leader)

                    mk.take(links["dyp_inp_ready"], 0, at=(0, dyp_inp_ready.phase), owns=tm(INP1))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dyp_inp_ready.advance()
                    mma_ts(
                        _TM_DSTATE,
                        _TM_INP1,
                        desc_k_trans,
                        idesc_m128_n128_b,
                        True,
                        n=128,
                        k_extent=64,
                        b_transpose=True,
                    )
                    mk.give(links["dstate_acc_ready"], dstate_stage, at=(dstate_stage,), owns=tm(DST) + tm(INP0, when=not_state) + tm(INP1, when=not_state), completion="tcgen05", pred=leader)

                    with txl.if_(have_dstate), txl.then_():
                        mk.take(links["dk_scale_done"], 0, at=(0, dk_scale_done.phase), owns=tm(DVDK))
                        dk_scale_done.advance()
                    mk.take(links["da_ready"], 0, at=(0, da_ready.phase), owns=sm(*ADA_S) + tm(ACC1) + sm(*ST_S, R, when=state_chunk) + sm(*DS_S, R, when=hd))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    da_ready.advance()
                    mma_ss(
                        _TM_DVDK,
                        desc_q_trans,
                        desc_da_trans,
                        idesc_m128_n64_ab,
                        have_dstate,
                        m=128,
                        n=64,
                        k_extent=64,
                        a_transpose=True,
                        b_transpose=True,
                    )
                    mk.give(links["dk_attn_ready"], 0, at=(0,), owns=tm(DVDK), completion="tcgen05", pred=leader)
                    mk.give(links["q_mma_done"], q_stage, at=(q_stage,), owns=sm(*Q_S, R), completion="tcgen05", pred=leader)

                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        mk.take(links["dq_scale_done"], 0, at=(0, dq_scale_done.phase), owns=tm(DSI))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        dq_scale_done.advance()
                    with txl.if_(chunk < first_state_chunk), txl.then_():
                        mk.take(links["dq_total_done"], 0, at=(0, dq_total_done.phase), owns=tm(DSI, when=no_hd))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        dq_total_done.advance()
                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        mma_ss(
                            _TM_DSTATE_INP,
                            desc_k_trans,
                            desc_da,
                            idesc_m128_n64_a,
                            True,
                            m=128,
                            n=64,
                            k_extent=64,
                            a_transpose=True,
                        )
                    with txl.if_(chunk < first_state_chunk), txl.then_():
                        mma_ss(
                            _TM_DSTATE_INP,
                            desc_k_trans,
                            desc_da,
                            idesc_m128_n64_a,
                            False,
                            m=128,
                            n=64,
                            k_extent=64,
                            a_transpose=True,
                        )
                    mk.give(links["dq_total_ready"], 0, at=(0,), owns=tm(DSI) + sm(*DS_S, R, when=hd) * 2, completion="tcgen05", pred=leader)
                    mk.give(links["a_done"], a_stage, at=(a_stage,), owns=sm(*ADA_S), completion="tcgen05", pred=leader)

                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        mma_ss(
                            _TM_INP0,
                            desc_state,
                            desc_dv_kmaj,
                            idesc_m128_n64_a,
                            False,
                            m=128,
                            n=64,
                            k_extent=128,
                            a_transpose=True,
                        )
                        mk.give(links["dk_state_ready"], 0, at=(0,), owns=tm(INP0) + tm(INP1), completion="tcgen05", pred=leader)
                        mk.give(links["state_mma_done"], state_stage, at=(state_stage,), owns=sm(*ST_S, R) * 2, completion="tcgen05", pred=leader)
                    mk.give(links["sdv_done"], 0, at=(0,), owns=sm(*DVS_S, R), completion="tcgen05", pred=leader)

                    mk.take(links["dm_acc_done"], 0, at=(0, dm_done.phase), owns=sm(*DM_S))
                    dm_done.advance()
                    mk.take(links["dk_attn_done"], 0, at=(0, dk_attn_done.phase), owns=tm(DVDK) + tm(ACC0))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dk_attn_done.advance()
                    mma_ss(
                        _TM_DVDK,
                        desc_k_trans,
                        desc_dm_trans,
                        idesc_m128_n64_ab,
                        True,
                        m=128,
                        n=64,
                        k_extent=64,
                        a_transpose=True,
                        b_transpose=True,
                    )
                    mma_ss(
                        _TM_DVDK,
                        desc_k_trans,
                        desc_dm,
                        idesc_m128_n64_a,
                        True,
                        m=128,
                        n=64,
                        k_extent=64,
                        a_transpose=True,
                    )
                    mk.give(links["dk_total_ready"], 0, at=(0,), owns=tm(DVDK) + sm(*DM_S), completion="tcgen05", pred=leader)
                    mk.give(links["k_mma_done"], k_stage, at=(k_stage,), owns=sm(*k_s(k_stage), R), completion="tcgen05",
                            pred=leader)
                    mk.give(launcher, tile, owns=tm(ACC0) + tm(ACC1))
                    task.__exit__(None, None, None)
                sched_consume(sched_state, tile)

            _wait_barrier(arena, _BAR_DK_TOTAL_DONE, 0, dk_total_done.phase)
            _wait_barrier(arena, _BAR_TMEM_DONE, 0, 0)
            txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                txl.cast(tmem_base, "uint32"), txl.uint32(512)
            )

        # Warp 9: K -> Q -> V -> dO -> checkpoint TensorMap loads.
        with tma:
            q_state = txl.PipelineState(1, phase=1)
            k_state = txl.PipelineState(2, phase=1)
            v_state = txl.PipelineState(1, phase=1)
            do_state = txl.PipelineState(1, phase=1)
            checkpoint_state = txl.PipelineState(1, phase=1)
            sched_state = txl.PipelineState(2, phase=1)
            tile = txl.local_scalar("int32", init=txl.cta_id())
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                batch = item[0]
                head = item[1]
                wstart = item[2]
                cend = item[5]
                head_q = head if q_ratio == 1 else _udiv_nonnegative(head, q_ratio)
                head_k = head if k_ratio == 1 else _udiv_nonnegative(head, k_ratio)
                head_v = head if v_ratio == 1 else _udiv_nonnegative(head, v_ratio)
                desc_q = _descriptor_slot(descriptor_workspace, n_desc, 0, batch)
                desc_k = _descriptor_slot(descriptor_workspace, n_desc, 1, batch)
                desc_v = _descriptor_slot(descriptor_workspace, n_desc, 2, batch)
                desc_do = _descriptor_slot(descriptor_workspace, n_desc, 3, batch)
                desc_checkpoint = _descriptor_slot(descriptor_workspace, n_desc, 4, batch)
                with txl.if_(_elected()), txl.then_():
                    for descriptor in (desc_q, desc_k, desc_v, desc_do, desc_checkpoint):
                        txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(descriptor)
                def image(array):
                    """The 128-byte descriptor of ``array`` for this row's sequence (the prologue's image)."""
                    word = (txl.cast(array, "int64") * n_desc + batch) * 16
                    return R(descriptor_workspace[word : word + 16])

                with txl.serial(cend - wstart, unroll=False) as reverse_index:
                    chunk = cend - 1 - reverse_index
                    token = chunk * _BT
                    leader = txl.cuda.elect_sync()
                    task = mk.task("load_chunk", (tile, chunk))
                    task.__enter__()
                    # The chunk's boxes (64 tokens of the sequence, clipped by its descriptors) and the descriptors;
                    # the copies read them after the issue, so the task keeps them.
                    mk.take(launcher, tile, owns=(
                        R(tensor_map(desc_k, (0, 128), (head_k, head_k + 1), (token, token + _BT))), image(1),
                        R(tensor_map(desc_q, (0, 128), (head_q, head_q + 1), (token, token + _BT))), image(0),
                        R(tensor_map(desc_v, (0, 128), (head_v, head_v + 1), (token, token + _BT))), image(2),
                        R(tensor_map(desc_do, (0, 128), (head, head + 1), (token, token + _BT))), image(3),
                    ))

                    k_stage = txl.local_scalar("int32", init=k_state.stage)
                    # Both readers' shares of the stage, the MMA warp's then CG0's, joined through this warp's
                    # Launcher into the write (records/cudnn_sm100_gdn_bprop_f16/plan.md).
                    mk.take(links["k_mma_done"], k_stage, at=(k_stage, k_state.phase), owns=sm(*k_s(k_stage), R))
                    mk.give(launcher, tile, owns=sm(*k_s(k_stage), R))
                    mk.take(links["k_cg0_done"], k_stage, at=(k_stage, k_state.phase), owns=sm(*k_s(k_stage), R))
                    mk.give(launcher, tile, owns=sm(*k_s(k_stage), R))
                    mk.take(launcher, tile, owns=sm(*k_s(k_stage)))
                    k_state.advance()
                    mk.give(links["k_ready"], k_stage, at=(k_stage,), owns=(), completion="target", tx=16_384,
                            pred=leader)
                    for channel, byte_offset in ((0, 0), (64, 8192)):
                        txl.ptx[_TMA_G2S_3D](
                            arena.ptr_to([_K_BASE + k_stage * 16_384 + byte_offset]),
                            desc_k,
                            txl.int32(channel),
                            txl.cast(head_k, "int32"),
                            txl.cast(token, "int32"),
                            _barrier_ptr(arena, _BAR_K_READY, k_stage),
                            pred=leader,
                        )
                    mk.give(links["k_ready"], k_stage, at=(k_stage,), owns=sm(*k_s(k_stage)), completion="target")

                    q_stage = txl.local_scalar("int32", init=q_state.stage)
                    mk.take(links["q_mma_done"], q_stage, at=(q_stage, q_state.phase), owns=sm(*Q_S, R))
                    mk.give(launcher, tile, owns=sm(*Q_S, R))
                    mk.take(links["q_cg1_done"], q_stage, at=(q_stage, q_state.phase), owns=sm(*Q_S, R))
                    mk.give(launcher, tile, owns=sm(*Q_S, R))
                    mk.take(launcher, tile, owns=sm(*Q_S))
                    q_state.advance()
                    mk.give(links["q_ready"], q_stage, at=(q_stage,), owns=(), completion="target", tx=16_384,
                            pred=leader)
                    for channel, byte_offset in ((0, 0), (64, 8192)):
                        txl.ptx[_TMA_G2S_3D](
                            arena.ptr_to([_Q_BASE + byte_offset]),
                            desc_q,
                            txl.int32(channel),
                            txl.cast(head_q, "int32"),
                            txl.cast(token, "int32"),
                            _barrier_ptr(arena, _BAR_Q_READY, q_stage),
                            pred=leader,
                        )
                    mk.give(links["q_ready"], q_stage, at=(q_stage,), owns=sm(*Q_S), completion="target")

                    v_stage = txl.local_scalar("int32", init=v_state.stage)
                    mk.take(links["v_mma_done"], v_stage, at=(v_stage, v_state.phase), owns=sm(*VU_S))
                    v_state.advance()
                    mk.give(links["v_ready"], v_stage, at=(v_stage,), owns=(), completion="target", tx=16_384,
                            pred=leader)
                    for channel, byte_offset in ((0, 0), (64, 8192)):
                        txl.ptx[_TMA_G2S_3D](
                            arena.ptr_to([_V_U_BASE + byte_offset]),
                            desc_v,
                            txl.int32(channel),
                            txl.cast(head_v, "int32"),
                            txl.cast(token, "int32"),
                            _barrier_ptr(arena, _BAR_V_READY, v_stage),
                            pred=leader,
                        )
                    mk.give(links["v_ready"], v_stage, at=(v_stage,), owns=sm(*VU_S), completion="target")

                    do_stage = txl.local_scalar("int32", init=do_state.stage)
                    mk.take(links["do_mma_done"], do_stage, at=(do_stage, do_state.phase), owns=sm(*DO_S))
                    do_state.advance()
                    mk.give(links["do_ready"], do_stage, at=(do_stage,), owns=(), completion="target", tx=16_384,
                            pred=leader)
                    for channel, byte_offset in ((0, 0), (64, 8192)):
                        txl.ptx[_TMA_G2S_3D](
                            arena.ptr_to([_DO_BASE + byte_offset]),
                            desc_do,
                            txl.int32(channel),
                            txl.cast(head, "int32"),
                            txl.cast(token, "int32"),
                            _barrier_ptr(arena, _BAR_DO_READY, do_stage),
                            pred=leader,
                        )
                    mk.give(links["do_ready"], do_stage, at=(do_stage,), owns=sm(*DO_S), completion="target")

                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        checkpoint_stage = txl.local_scalar("int32", init=checkpoint_state.stage)
                        mk.take(links["state_mma_done"], checkpoint_stage, at=(checkpoint_stage, checkpoint_state.phase),
                                owns=sm(*ST_S))
                        mk.take(launcher, tile, owns=(
                            R(tensor_map(desc_checkpoint, (0, 128), (0, 128), (chunk, chunk + 1), (head, head + 1))),
                            image(4),
                        ))
                        checkpoint_state.advance()
                        mk.give(links["state_ready"], checkpoint_stage, at=(checkpoint_stage,), owns=(),
                                completion="target", tx=32_768, pred=leader)
                        for key_coord, byte_offset in ((0, 0), (64, 16_384)):
                            txl.ptx[_TMA_G2S_4D](
                                arena.ptr_to([_STATE_BASE + byte_offset]),
                                desc_checkpoint,
                                txl.int32(key_coord),
                                txl.int32(0),
                                txl.cast(chunk, "int32"),
                                txl.cast(head, "int32"),
                                _barrier_ptr(arena, _BAR_STATE_READY, checkpoint_stage),
                                pred=leader,
                            )
                        mk.give(links["state_ready"], checkpoint_stage, at=(checkpoint_stage,), owns=sm(*ST_S),
                                completion="target")
                    task.__exit__(None, None, None)
                sched_produce(sched_state, tile)

            for _ in range(1):
                _wait_barrier(arena, _BAR_Q_MMA_DONE, q_state.stage, q_state.phase)
                _wait_barrier(arena, _BAR_Q_CG1_DONE, q_state.stage, q_state.phase)
                q_state.advance()
            for _ in range(2):
                _wait_barrier(arena, _BAR_K_MMA_DONE, k_state.stage, k_state.phase)
                _wait_barrier(arena, _BAR_K_CG0_DONE, k_state.stage, k_state.phase)
                k_state.advance()
            for _ in range(1):
                _wait_barrier(arena, _BAR_V_MMA_DONE, v_state.stage, v_state.phase)
                v_state.advance()
            for _ in range(1):
                _wait_barrier(arena, _BAR_DO_MMA_DONE, do_state.stage, do_state.phase)
                do_state.advance()

        # Warp 10: first/next scalar prefetch, suffix fold, and in-place stores.
        with gate_beta:
            gate_load = txl.PipelineState(2, phase=1)
            beta_load = txl.PipelineState(2, phase=1)
            gate_store = txl.PipelineState(2, phase=0)
            beta_store = txl.PipelineState(2, phase=0)
            sched_state = txl.PipelineState(2, phase=0)
            # (token, head) views of the gate, beta, dgate and dbeta rows: the rows a chunk reads or writes.
            gate_rows = txl.decl_tensor((gate.shape[0] // n_heads_out, n_heads_out), "float32", data=gate.data)
            beta_rows = txl.decl_tensor((beta.shape[0] // n_heads_out, n_heads_out), beta_t, data=beta.data)
            dgate_rows = txl.decl_tensor((dgate.shape[0] // n_heads_out, n_heads_out), "float32", data=dgate.data)
            dbeta_rows = txl.decl_tensor((dbeta.shape[0] // n_heads_out, n_heads_out), beta_t, data=dbeta.data)

            def cells(base, stage):
                """The lane's two cells of a 64-entry stage (each lane reads and writes only these)."""
                first = base + stage * 256 + lane * 4
                return (W(arena[first : first + 4]), W(arena[first + 128 : first + 132]))

            tile = txl.local_scalar("int32", init=txl.cta_id())
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                head = item[1]
                wstart = item[2]
                wend = item[3]
                cend = item[5]
                batch_begin = item[6]
                batch_end = item[7]
                count = cend - wstart
                write_end = txl.if_then_else(
                    batch_begin + wend * _BT < batch_end, batch_begin + wend * _BT, batch_end
                )
                a_l2 = txl.local_scalar("float32", init=txl.float32(0.0))
                bias = txl.local_scalar("float32", init=txl.float32(0.0))
                if safe_gate:
                    with txl.if_(count > 0), txl.then_():
                        amplitude = txl.local_scalar("float32")
                        txl.ptx.ld.global_.f32(amplitude, a_log.ptr_to([head]))
                        txl.assign(
                            a_l2, -_exp2(amplitude * txl.float32(_RCP_LN2)) * txl.float32(_RCP_LN2)
                        )
                        txl.ptx.ld.global_.f32(bias, dt_bias.ptr_to([head]))

                def prefetch(chunk, first):
                    task = mk.task("prefetch", (tile, chunk))
                    task.__enter__()
                    chunk_offset = batch_begin + chunk * _BT
                    gate_stage = txl.local_scalar("int32", init=gate_load.stage)
                    # The stages this warp returned after its stores; a row's first chunk also carries the KK tile
                    # from the previous row's last chunk (records/cudnn_sm100_gdn_bprop_f16/plan.md).
                    tokens = (chunk_offset, txl.min(chunk_offset + _BT, batch_end))
                    mk.take(launcher, tile, owns=cells(_CUMSUMLOG_BASE, gate_stage) + cells(_CUMPROD_BASE, gate_stage)
                            + sm(*KK_S, when=first) + (R(gate_rows[tokens[0] : tokens[1], head]),))
                    gate_load.advance()
                    gate_values = txl.alloc_local((2,), "float32")
                    for column in range(2):
                        position = lane + column * 32
                        token = chunk_offset + position
                        neutral = 0.0 if log_gate else 1.0
                        txl.assign(gate_values[column], txl.float32(neutral))
                        with txl.if_(token < batch_end), txl.then_():
                            txl.ptx.ld.global_.f32(
                                gate_values[column],
                                gate.ptr_to([txl.cast(token, "int64") * n_heads_out + head]),
                            )
                    if safe_gate:
                        for column in range(2):
                            position = lane + column * 32
                            token = chunk_offset + position
                            transformed = a_l2 * _softplus(gate_values[column] + bias)
                            txl.assign(
                                gate_values[column],
                                txl.if_then_else(token < batch_end, transformed, txl.float32(0.0)),
                            )
                    elif log_gate:
                        for column in range(2):
                            txl.assign(
                                gate_values[column], gate_values[column] * txl.float32(_RCP_LN2)
                            )
                    else:
                        for column in range(2):
                            txl.assign(
                                gate_values[column], _lg2(gate_values[column] + txl.float32(1e-10))
                            )
                    for distance in (1, 2, 4, 8, 16):
                        for column in range(2):
                            prior = _shfl_up_f32(gate_values[column], distance)
                            txl.assign(
                                gate_values[column],
                                txl.if_then_else(
                                    lane >= distance,
                                    gate_values[column] + prior,
                                    gate_values[column],
                                ),
                            )
                    txl.assign(
                        gate_values[1], gate_values[1] + _shfl_idx_f32(gate_values[0], 31, 31)
                    )
                    for column in range(2):
                        position = lane + column * 32
                        txl.ptx.st.shared.f32(
                            arena.ptr_to([_CUMSUMLOG_BASE + gate_stage * 256 + position * 4]),
                            gate_values[column],
                        )
                        txl.ptx.st.shared.f32(
                            arena.ptr_to([_CUMPROD_BASE + gate_stage * 256 + position * 4]),
                            _exp2(gate_values[column]),
                        )
                    mk.give(links["gate_ready"], gate_stage, at=(gate_stage,),
                            owns=cells(_CUMSUMLOG_BASE, gate_stage) + cells(_CUMPROD_BASE, gate_stage)
                            + sm(*KK_S, when=first))

                    beta_stage = txl.local_scalar("int32", init=beta_load.stage)
                    mk.take(launcher, tile, owns=cells(_BETA_BASE, beta_stage)
                            + (R(beta_rows[tokens[0] : tokens[1], head]),))
                    beta_load.advance()
                    if beta_sigmoid:
                        for column in range(2):
                            position = lane + column * 32
                            token = chunk_offset + position
                            beta_value = txl.local_scalar("float32", init=txl.float32(0.0))
                            with txl.if_(token < batch_end), txl.then_():
                                bits = txl.local_scalar("uint16")
                                txl.ptx.ld.global_.b16(
                                    bits,
                                    beta.ptr_to([txl.cast(token, "int64") * n_heads_out + head]),
                                )
                                raw = txl.local_scalar("float32")
                                if io_dtype == "float16":
                                    txl.assign(
                                        raw,
                                        txl.cast(txl.reinterpret(bits, ty="float16"), "float32"),
                                    )
                                else:
                                    txl.ptx.cvt.f32.bf16(raw, bits)
                                rounded = _pack_io_pair(
                                    _tanh(raw * txl.float32(0.5)) * txl.float32(0.5)
                                    + txl.float32(0.5),
                                    txl.float32(0.0),
                                    io_dtype,
                                )
                                ignored = txl.local_scalar("float32")
                                _unpack_io_pair(rounded, beta_value, ignored, io_dtype)
                            txl.ptx.st.shared.f32(
                                arena.ptr_to([_BETA_BASE + beta_stage * 256 + position * 4]),
                                beta_value,
                            )
                        mk.give(links["beta_ready"], beta_stage, at=(beta_stage,), owns=cells(_BETA_BASE, beta_stage))
                    else:
                        for column in range(2):
                            position = lane + column * 32
                            token = chunk_offset + position
                            copy_bytes = txl.if_then_else(
                                token < batch_end, txl.uint32(4), txl.uint32(0)
                            )
                            txl.ptx["cp.async.ca.shared.global"](
                                arena.ptr_to([_BETA_BASE + beta_stage * 256 + position * 4]),
                                beta.ptr_to([txl.cast(token, "int64") * n_heads_out + head]),
                                txl.uint32(4),
                                copy_bytes,
                            )
                        mk.give(links["beta_ready"], beta_stage, at=(beta_stage,), owns=cells(_BETA_BASE, beta_stage),
                                completion="cp_async")
                    task.__exit__(None, None, None)

                with txl.if_(count > 0), txl.then_():
                    prefetch(cend - 1, True)
                with txl.serial(count, unroll=False) as reverse_index:
                    with txl.if_(reverse_index + 1 < count), txl.then_():
                        prefetch(cend - 2 - reverse_index, False)
                    chunk = cend - 1 - reverse_index
                    chunk_offset = batch_begin + chunk * _BT
                    task = mk.task("store_gradients", (tile, chunk))
                    task.__enter__()
                    row_last = reverse_index + 1 == count
                    outputs = (chunk_offset, txl.max(chunk_offset, txl.min(chunk_offset + _BT, write_end)))

                    gate_stage = txl.local_scalar("int32", init=gate_store.stage)
                    mk.take(links["gate_done"], gate_stage, at=(gate_stage, gate_store.phase),
                            owns=sm(*cs_s(gate_stage)) + sm(*cp_s(gate_stage)) + sm(*KK_S, when=row_last))
                    mk.take(launcher, tile, owns=W(dgate_rows[outputs[0] : outputs[1], head]))
                    gate_store.advance()
                    gradient = txl.alloc_local((2,), "float32")
                    for column in range(2):
                        position = lane + column * 32
                        txl.ptx.ld.shared.f32(
                            gradient[column],
                            arena.ptr_to([_CUMSUMLOG_BASE + gate_stage * 256 + position * 4]),
                        )
                    for distance in (1, 2, 4, 8, 16):
                        for column in range(2):
                            later = _shfl_down_f32(gradient[column], distance)
                            txl.assign(
                                gradient[column],
                                txl.if_then_else(
                                    lane < 32 - distance, gradient[column] + later, gradient[column]
                                ),
                            )
                    txl.assign(gradient[0], gradient[0] + _shfl_idx_f32(gradient[1], 0, 0))
                    for column in range(2):
                        position = lane + column * 32
                        token = chunk_offset + position
                        with txl.if_(token < write_end), txl.then_():
                            txl.ptx.st.global_.f32(
                                dgate.ptr_to([txl.cast(token, "int64") * n_heads_out + head]),
                                gradient[column],
                            )

                    beta_stage = txl.local_scalar("int32", init=beta_store.stage)
                    mk.take(links["beta_done"], beta_stage, at=(beta_stage, beta_store.phase), owns=sm(*bt_s(beta_stage)))
                    mk.take(launcher, tile, owns=W(dbeta_rows[outputs[0] : outputs[1], head]))
                    beta_store.advance()
                    for column in range(2):
                        position = lane + column * 32
                        token = chunk_offset + position
                        with txl.if_(token < write_end), txl.then_():
                            value = txl.local_scalar("float32")
                            txl.ptx.ld.shared.f32(
                                value, arena.ptr_to([_BETA_BASE + beta_stage * 256 + position * 4])
                            )
                            if beta_sigmoid:
                                txl.ptx.st.global_.b16(
                                    dbeta.ptr_to([txl.cast(token, "int64") * n_heads_out + head]),
                                    txl.reinterpret(txl.cast(value, io_dtype), ty="uint16"),
                                )
                            else:
                                txl.ptx.st.global_.f32(
                                    dbeta.ptr_to([txl.cast(token, "int64") * n_heads_out + head]),
                                    value,
                                )
                    # Each lane's cells back for this warp's next prefetch into the stages; the KK tile of a row's
                    # last chunk for the next row's first (records/cudnn_sm100_gdn_bprop_f16/plan.md).
                    mk.give(launcher, tile, owns=cells(_CUMSUMLOG_BASE, gate_stage) + cells(_CUMPROD_BASE, gate_stage)
                            + cells(_BETA_BASE, beta_stage) + sm(*KK_S, when=row_last))
                    task.__exit__(None, None, None)
                sched_consume(sched_state, tile)

        # Warp 11: direct current dV -> dQ -> dK TMA store ladder.
        with epilogue:
            dq_state = txl.PipelineState(1, phase=0)
            dk_state = txl.PipelineState(1, phase=0)
            dv_state = txl.PipelineState(1, phase=0)
            sched_state = txl.PipelineState(2, phase=0)
            tile = txl.local_scalar("int32", init=txl.cta_id())
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                batch = item[0]
                head = item[1]
                wstart = item[2]
                wend = item[3]
                cend = item[5]
                desc_dq = _descriptor_slot(descriptor_workspace, n_desc, 5, batch)
                desc_dk = _descriptor_slot(descriptor_workspace, n_desc, 6, batch)
                desc_dv = _descriptor_slot(descriptor_workspace, n_desc, 7, batch)
                with txl.if_(_elected()), txl.then_():
                    for descriptor in (desc_dv, desc_dq, desc_dk):
                        txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(descriptor)
                def outputs(descriptor, array):
                    """The chunk's output box (clipped by the sequence's descriptor) and the descriptor; the bulk
                    stores write it until the launch ends, so the task keeps them."""
                    word = (txl.cast(array, "int64") * n_desc + batch) * 16
                    rows = (token, txl.min(token + _BT, item[7] - item[6]))
                    return (W(tensor_map(descriptor, (0, 128), (head, head + 1), rows)),
                            R(descriptor_workspace[word : word + 16]))

                with txl.serial(cend - wstart, unroll=False) as reverse_index:
                    chunk = cend - 1 - reverse_index
                    token = chunk * _BT
                    writes = chunk < wend
                    task = mk.task("store_chunk", (tile, chunk))
                    task.__enter__()

                    dv_stage = txl.local_scalar("int32", init=dv_state.stage)
                    mk.take(links["dv_stg_ready"], dv_stage, at=(dv_stage, dv_state.phase), owns=sm(*DVS_S, R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dv_state.advance()
                    with txl.if_(writes), txl.then_():
                        mk.take(launcher, tile, owns=outputs(desc_dv, 7))
                        for channel, byte_offset in ((0, 0), (64, 8192)):
                            txl.ptx[_TMA_S2G_3D](
                                desc_dv,
                                txl.int32(channel),
                                txl.cast(head, "int32"),
                                txl.cast(token, "int32"),
                                arena.ptr_to([_DV_DY_BASE + byte_offset]),
                                pred=txl.cast(_elected(), "bool"),
                            )
                        txl.ptx.cp.async_.bulk.commit_group()

                    dq_stage = txl.local_scalar("int32", init=dq_state.stage)
                    mk.take(links["dq_stg_ready"], dq_stage, at=(dq_stage, dq_state.phase), owns=sm(*DQS_S, R))
                    dq_state.advance()
                    with txl.if_(writes), txl.then_():
                        mk.take(launcher, tile, owns=outputs(desc_dq, 5))
                        for channel, byte_offset in ((0, 0), (64, 8192)):
                            txl.ptx[_TMA_S2G_3D](
                                desc_dq,
                                txl.int32(channel),
                                txl.cast(head, "int32"),
                                txl.cast(token, "int32"),
                                arena.ptr_to([_DQ_BASE + byte_offset]),
                                pred=txl.cast(_elected(), "bool"),
                            )
                        txl.ptx.cp.async_.bulk.commit_group()

                    dk_stage = txl.local_scalar("int32", init=dk_state.stage)
                    mk.take(links["dk_stg_ready"], dk_stage, at=(dk_stage, dk_state.phase), owns=sm(*DKS_S, R))
                    dk_state.advance()
                    with txl.if_(writes), txl.then_():
                        mk.take(launcher, tile, owns=outputs(desc_dk, 6))
                        for channel, byte_offset in ((0, 0), (64, 8192)):
                            txl.ptx[_TMA_S2G_3D](
                                desc_dk,
                                txl.int32(channel),
                                txl.cast(head, "int32"),
                                txl.cast(token, "int32"),
                                arena.ptr_to([_DK_BASE + byte_offset]),
                                pred=txl.cast(_elected(), "bool"),
                            )
                        txl.ptx.cp.async_.bulk.commit_group()

                    txl.ptx.cp.async_.bulk.wait_group.read(2)
                    mk.give(links["dv_stg_done"], dv_stage, at=(dv_stage,), owns=sm(*DVS_S, R))
                    txl.ptx.cp.async_.bulk.wait_group.read(1)
                    mk.give(links["dq_stg_done"], dq_stage, at=(dq_stage,), owns=sm(*DQS_S, R))
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                    mk.give(links["dk_stg_done"], dk_stage, at=(dk_stage,), owns=sm(*DKS_S, R))
                    task.__exit__(None, None, None)
                sched_consume(sched_state, tile)

    return main


def get_kernel(*, backend_config=None, **config):
    """Return the source-ordered TensorMap prologue and persistent main."""
    config = _normalized_config(config)
    prologue = _make_prologue(
        run_order=bool(config["run_order"]),
        order_generate=bool(config["order_generate"]),
        dynamic_scheduler=bool(config["dynamic_scheduler"]),
        n_heads_out=int(config["heads"]),
        cu_dtype=config["cu_dtype"],
        backend_config=backend_config,
    )
    main = _make_main(
        num_sms=int(config["num_sms"]),
        io_dtype=config["io_dtype"],
        cu_dtype=config["cu_dtype"],
        use_initial_state=bool(config["use_initial_state"]),
        use_dstate_in=bool(config["use_dstate_in"]),
        use_dstate0=bool(config["use_dstate0"]),
        log_gate=bool(config["log_gate"]),
        safe_gate=bool(config["safe_gate"]),
        beta_sigmoid=bool(config["beta_sigmoid"]),
        dynamic_scheduler=bool(config["dynamic_scheduler"]),
        q_ratio=int(config["heads"]) // int(config["q_heads"]),
        k_ratio=int(config["heads"]) // int(config["k_heads"]),
        v_ratio=int(config["heads"]) // int(config["v_heads"]),
        n_heads_out=int(config["heads"]),
        backend_config=backend_config,
    )
    return [prologue.func, main.func]
