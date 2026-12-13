# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 GDN2 BF16 backward: the original's prologue and persistent main kernel, their synchronization
declared as tasks and links (records/cudnn_sm100_gdn2_bprop_f16/plan.md). Helpers, constants and the host code are the original's."""

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import R, W, tensor_map

from tirx_kernels.ported.cudnn.linear_attention.gdn2_bprop_f16 import (
    _BAR_A_DONE,
    _BAR_A_READY,
    _BAR_BETA_DONE,
    _BAR_BETA_READY,
    _BAR_DA_DONE,
    _BAR_DA_READY,
    _BAR_DB_TMASTG_DONE,
    _BAR_DB_TMASTG_READY,
    _BAR_DECAY_DONE,
    _BAR_DGATE_TMASTG_DONE,
    _BAR_DGATE_TMASTG_READY,
    _BAR_DK_DECAY_PART_ACC_READY,
    _BAR_DK_INV_PART_ACC_READY,
    _BAR_DK_RESTORE_PART_ACC_READY,
    _BAR_DK_TMASTG_DONE,
    _BAR_DK_TMASTG_READY,
    _BAR_DM_DONE,
    _BAR_DM_READY,
    _BAR_DO_DONE,
    _BAR_DO_MMA_DONE,
    _BAR_DO_READY,
    _BAR_DQK_ACC_DONE,
    _BAR_DQ_ACC_READY,
    _BAR_DQ_TMASTG_DONE,
    _BAR_DQ_TMASTG_READY,
    _BAR_DSTATE0_ACC_STORED,
    _BAR_DSTATE_ACC_READY,
    _BAR_DSTATE_INP_READY,
    _BAR_DSTATE_SMEM_CG2_DONE,
    _BAR_DSTATE_SMEM_DONE,
    _BAR_DSTATE_SMEM_READY,
    _BAR_DU_ACC_READY,
    _BAR_DU_INP_READY,
    _BAR_DV_TMASTG_DONE,
    _BAR_DV_TMASTG_READY,
    _BAR_DWO_TMASTG_DONE,
    _BAR_DWO_TMASTG_READY,
    _BAR_DY_ACC_READY,
    _BAR_DY_SMEM_DONE,
    _BAR_DY_SMEM_READY,
    _BAR_GATE_DONE,
    _BAR_GATE_READY,
    _BAR_K_DECAY_INV_READY,
    _BAR_K_DONE,
    _BAR_K_READY,
    _BAR_NEG_DY_INP_READY,
    _BAR_QK_RAW_DONE,
    _BAR_QK_RAW_READY,
    _BAR_Q_DECAY_K_RESTORE_READY,
    _BAR_Q_DONE,
    _BAR_Q_READY,
    _BAR_SCHED_DONE,
    _BAR_SCHED_READY,
    _BAR_STATE_CG0_DONE,
    _BAR_STATE_DONE,
    _BAR_STATE_INP_CG2_DONE,
    _BAR_STATE_INP_DONE,
    _BAR_STATE_INP_READY,
    _BAR_STATE_K_ACC_READY,
    _BAR_STATE_READY,
    _BAR_TMEM_DONE,
    _BAR_T_INV_DONE,
    _BAR_T_INV_READY,
    _BAR_U_ACC_READY,
    _BAR_U_SMEM_READY,
    _BAR_V_DONE,
    _BAR_V_READY,
    _BAR_W_DONE,
    _BAR_W_READY,
    _BAR_Y_INP_READY,
    _BT,
    _DK,
    _MAIN_SMEM_BYTES,
    _PROTOCOL,
    _SMEM_BETA,
    _SMEM_DB,
    _SMEM_DGATE,
    _SMEM_DIAG,
    _SMEM_DK,
    _SMEM_DO,
    _SMEM_DQ,
    _SMEM_DSTATE,
    _SMEM_DV,
    _SMEM_DWO,
    _SMEM_DY,
    _SMEM_GATE,
    _SMEM_INTERMEDIATE,
    _SMEM_K,
    _SMEM_K_DECAY,
    _SMEM_K_INV,
    _SMEM_K_RESTORE,
    _SMEM_NORM,
    _SMEM_Q,
    _SMEM_Q_DECAY,
    _SMEM_RED1,
    _SMEM_SCHED,
    _SMEM_STATE,
    _SMEM_TMEM_MAILBOX,
    _SMEM_U,
    _SMEM_V,
    _SMEM_W,
    _TENSOR_MAP_WORDS,
    _TMA_G2S_3D,
    _TMA_G2S_4D,
    _TRY_WAIT_TICKS,
    _TMEM_DK_DECAY,
    _TMEM_DK_INV,
    _TMEM_DK_RESTORE,
    _TMEM_DQ,
    _TMEM_DSTATE,
    _TMEM_DSTATE_INPUT,
    _TMEM_DU,
    _TMEM_DU_INPUT,
    _TMEM_K_RAW,
    _TMEM_Q_RAW,
    _TMEM_STATE_INPUT,
    _TMEM_STATE_K_DY,
    _TMEM_U,
    _TMEM_Y_NEG_DY,
    _arrive_barrier,
    _barrier_ptr,
    _copy_tensormap,
    _descriptor_slot,
    _elected,
    _exp2_approx,
    _fadd2,
    _ffma2,
    _fmul2,
    _fsub2,
    _load_work_item,
    _mma_m16n16k16,
    _movmatrix_b16,
    _normalized_config,
    _opaque_f32_zero,
    _pack_bf16_pair,
    _pack_u32_pair,
    _raw_bf16_byte,
    _raw_f32_byte,
    _raw_smem_descriptor,
    _rcp_approx,
    _replace_tensormap_address,
    _replace_tensormap_dim,
    _rsqrt_approx,
    _shuffle_xor_f32,
    _swizzle_xor_128b,
    _tanh_approx,
    _tcgen_mma_ss,
    _tcgen_mma_ts,
    _unpack_bf16_pair,
    _wait_barrier,
)


# The source's barrier words that carry handoffs (records/cudnn_sm100_gdn2_bprop_f16/plan.md): name -> (byte offset, stages). TMEM_DONE and the
# scheduler ring stay raw.
_LINKED = {
    "q_ready": (_BAR_Q_READY, 2), "q_done": (_BAR_Q_DONE, 2), "k_ready": (_BAR_K_READY, 2),
    "k_done": (_BAR_K_DONE, 2), "gate_ready": (_BAR_GATE_READY, 2), "gate_done": (_BAR_GATE_DONE, 2),
    "beta_ready": (_BAR_BETA_READY, 2), "beta_done": (_BAR_BETA_DONE, 2), "do_ready": (_BAR_DO_READY, 2),
    "do_done": (_BAR_DO_DONE, 2), "do_mma_done": (_BAR_DO_MMA_DONE, 2), "v_ready": (_BAR_V_READY, 2),
    "v_done": (_BAR_V_DONE, 2), "w_ready": (_BAR_W_READY, 2), "w_done": (_BAR_W_DONE, 2),
    "state_ready": (_BAR_STATE_READY, 1), "state_done": (_BAR_STATE_DONE, 1),
    "state_cg0_done": (_BAR_STATE_CG0_DONE, 1), "state_inp_ready": (_BAR_STATE_INP_READY, 2),
    "state_inp_done": (_BAR_STATE_INP_DONE, 2), "state_inp_cg2_done": (_BAR_STATE_INP_CG2_DONE, 2),
    "k_decay_inv_ready": (_BAR_K_DECAY_INV_READY, 2), "q_decay_k_restore_ready": (_BAR_Q_DECAY_K_RESTORE_READY, 2),
    "decay_done": (_BAR_DECAY_DONE, 2), "t_inv_ready": (_BAR_T_INV_READY, 2), "a_ready": (_BAR_A_READY, 2),
    "da_ready": (_BAR_DA_READY, 2), "dm_ready": (_BAR_DM_READY, 2), "a_done": (_BAR_A_DONE, 2),
    "t_inv_done": (_BAR_T_INV_DONE, 2), "da_done": (_BAR_DA_DONE, 2), "dm_done": (_BAR_DM_DONE, 2),
    "state_k_acc_ready": (_BAR_STATE_K_ACC_READY, 1), "y_inp_ready": (_BAR_Y_INP_READY, 1),
    "u_acc_ready": (_BAR_U_ACC_READY, 1), "u_smem_ready": (_BAR_U_SMEM_READY, 1),
    "du_acc_ready": (_BAR_DU_ACC_READY, 1), "du_inp_ready": (_BAR_DU_INP_READY, 1),
    "dy_acc_ready": (_BAR_DY_ACC_READY, 1), "neg_dy_inp_ready": (_BAR_NEG_DY_INP_READY, 1),
    "dy_smem_ready": (_BAR_DY_SMEM_READY, 1), "dy_smem_done": (_BAR_DY_SMEM_DONE, 1),
    "dstate_acc_ready": (_BAR_DSTATE_ACC_READY, 1), "dstate_inp_ready": (_BAR_DSTATE_INP_READY, 1),
    "dstate_smem_ready": (_BAR_DSTATE_SMEM_READY, 1), "dstate_smem_done": (_BAR_DSTATE_SMEM_DONE, 1),
    "dstate_smem_cg2_done": (_BAR_DSTATE_SMEM_CG2_DONE, 1), "dq_acc_ready": (_BAR_DQ_ACC_READY, 1),
    "dk_decay_part_acc_ready": (_BAR_DK_DECAY_PART_ACC_READY, 1),
    "dk_inv_part_acc_ready": (_BAR_DK_INV_PART_ACC_READY, 1),
    "dk_restore_part_acc_ready": (_BAR_DK_RESTORE_PART_ACC_READY, 1), "dqk_acc_done": (_BAR_DQK_ACC_DONE, 1),
    "qk_raw_ready": (_BAR_QK_RAW_READY, 4), "qk_raw_done": (_BAR_QK_RAW_DONE, 4),
    "dq_tmastg_ready": (_BAR_DQ_TMASTG_READY, 1), "dq_tmastg_done": (_BAR_DQ_TMASTG_DONE, 1),
    "dk_tmastg_ready": (_BAR_DK_TMASTG_READY, 1), "dk_tmastg_done": (_BAR_DK_TMASTG_DONE, 1),
    "dv_tmastg_ready": (_BAR_DV_TMASTG_READY, 2), "dv_tmastg_done": (_BAR_DV_TMASTG_DONE, 2),
    "dgate_tmastg_ready": (_BAR_DGATE_TMASTG_READY, 1), "dgate_tmastg_done": (_BAR_DGATE_TMASTG_DONE, 1),
    "db_tmastg_ready": (_BAR_DB_TMASTG_READY, 1), "db_tmastg_done": (_BAR_DB_TMASTG_DONE, 1),
    "dwo_tmastg_ready": (_BAR_DWO_TMASTG_READY, 2), "dwo_tmastg_done": (_BAR_DWO_TMASTG_DONE, 2),
    "dstate0_acc_stored": (_BAR_DSTATE0_ACC_STORED, 1),
}
# Handoffs that carry Tensor Memory: their takes fence (tcgen05.fence::after_thread_sync, records/cudnn_sm100_gdn2_bprop_f16/plan.md change 1).
_TMEM_LINKS = {
    "state_inp_ready", "state_inp_done", "state_inp_cg2_done", "qk_raw_ready", "qk_raw_done", "state_k_acc_ready",
    "y_inp_ready", "du_acc_ready", "du_inp_ready", "u_acc_ready", "u_smem_ready", "dy_acc_ready",
    "neg_dy_inp_ready", "dstate_acc_ready", "dstate_inp_ready", "dq_acc_ready", "dk_decay_part_acc_ready",
    "dk_inv_part_acc_ready", "dk_restore_part_acc_ready", "dqk_acc_done", "dstate0_acc_stored",
}


class _Bar(txl.TCGen05Bar):
    """The source's barrier word(s) at a fixed byte offset of the arena, as the Mbarrier contract names them: a
    shared view, no instruction. Its arrive is the source's (``mbarrier.arrive.shared.b64`` with count 1)."""

    def __init__(self, buf, depth):
        self.buf, self.depth = buf, depth
        self._remote_cta_id, self.phase_offset, self.leader = None, 0, None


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
        views[name] = _Bar(at(offset, (_LINKED[name][1],), "uint64"), _LINKED[name][1])
    mailbox = at(_SMEM_TMEM_MAILBOX, (1,), "int32")
    return views, mailbox


def _make_prologue(
    *, run_order, order_generate, dynamic_scheduler, n_heads_out, backend_config=None
):
    @txl.kernel()
    def prologue(
        base_q: txl.Tensor((txl.int64(),), "int64"),
        base_k: txl.Tensor((txl.int64(),), "int64"),
        base_v: txl.Tensor((txl.int64(),), "int64"),
        base_gate: txl.Tensor((txl.int64(),), "int64"),
        base_do: txl.Tensor((txl.int64(),), "int64"),
        base_beta: txl.Tensor((txl.int64(),), "int64"),
        base_w: txl.Tensor((txl.int64(),), "int64"),
        base_dq: txl.Tensor((txl.int64(),), "int64"),
        base_dk: txl.Tensor((txl.int64(),), "int64"),
        base_dv: txl.Tensor((txl.int64(),), "int64"),
        base_dgate: txl.Tensor((txl.int64(),), "int64"),
        base_dwo: txl.Tensor((txl.int64(),), "int64"),
        base_db: txl.Tensor((txl.int64(),), "int64"),
        base_checkpoint: txl.Tensor((txl.int64(),), "int64"),
        descriptor_workspace: txl.Tensor((txl.int64(),), "int64"),
        cu_seqlens: txl.Tensor((txl.int64(),), "int32"),
        q: txl.Tensor((txl.int64(),), "uint8"),
        k: txl.Tensor((txl.int64(),), "uint8"),
        v: txl.Tensor((txl.int64(),), "uint8"),
        gate: txl.Tensor((txl.int64(),), "uint8"),
        do: txl.Tensor((txl.int64(),), "uint8"),
        beta: txl.Tensor((txl.int64(),), "uint8"),
        w: txl.Tensor((txl.int64(),), "uint8"),
        dq: txl.Tensor((txl.int64(),), "uint8"),
        dk: txl.Tensor((txl.int64(),), "uint8"),
        dv: txl.Tensor((txl.int64(),), "uint8"),
        dgate: txl.Tensor((txl.int64(),), "uint8"),
        dwo: txl.Tensor((txl.int64(),), "uint8"),
        db: txl.Tensor((txl.int64(),), "uint8"),
        checkpoints: txl.Tensor((txl.int64(),), "uint8"),
        work_item_staging: txl.Tensor((txl.int64(),), "int32"),
        work_count: txl.Tensor((txl.int64(),), "int32"),
        work_items: txl.Tensor((txl.int64(),), "int32"),
        scheduler: txl.Tensor((txl.int64(),), "int32"),
        n_batch: "int32",
        q_row_stride_bytes: "int32",
        k_row_stride_bytes: "int32",
        v_row_stride_bytes: "int32",
        gate_row_stride_bytes: "int32",
        do_row_stride_bytes: "int32",
        beta_row_stride_bytes: "int32",
        w_row_stride_bytes: "int32",
        dq_row_stride_bytes: "int32",
        dk_row_stride_bytes: "int32",
        dv_row_stride_bytes: "int32",
        dgate_row_stride_bytes: "int32",
        dwo_row_stride_bytes: "int32",
        db_row_stride_bytes: "int32",
        checkpoint_row_stride_bytes: "int32",
        checkpoint_every_n: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=1, block=32 * 32), backend_config=backend_config
        )

        launcher = mk.link()
        thread = txl.thread_id()
        warp = txl.warp_id()
        if run_order:
            order_arena = txl.alloc_tensor((32_776,), "uint8", scope="shared.dyn", align=16)
            order_work = mk.task("order_work", 0)
            order_work.__enter__()
            # Every row the CTA orders and writes, the arena of the network, the count and the scheduler words: one
            # collective task, its passes joined by the source's __syncthreads.
            mk.take(launcher, 0, owns=(
                W(order_arena[0:32_776]),
                W(work_items[0 : work_items.shape[0]]),
                W(scheduler[0:4]),
                (W if order_generate else R)(work_count[0:1]),
                R(cu_seqlens[0 : n_batch + 1]) if order_generate
                else R(work_item_staging[0 : work_item_staging.shape[0]]),
            ))

            # The ordering launch owns both consumers' four scheduler words.
            # Their extent is fixed by the frozen two-ring source ABI.
            with txl.if_(thread == 0), txl.then_():
                sched_index = txl.local_scalar("int32", init=txl.int32(0))
                with txl.while_(sched_index < 4):
                    txl.ptx.st.global_.s32(scheduler.ptr_to([sched_index]), txl.int32(0))
                    txl.assign(sched_index, sched_index + 1)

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
                    sequence_begin = txl.local_scalar("int32")
                    sequence_end = txl.local_scalar("int32")
                    txl.ptx.ld.global_.s32(sequence_begin, cu_seqlens.ptr_to([batch]))
                    txl.ptx.ld.global_.s32(sequence_end, cu_seqlens.ptr_to([batch + 1]))
                    num_chunks = (sequence_end - sequence_begin + _BT - 1) // _BT
                    values = (
                        batch,
                        head,
                        txl.int32(0),
                        num_chunks,
                        txl.int32(0),
                        num_chunks,
                        sequence_begin,
                        sequence_end,
                    )
                    txl.ptx.st.global_.v4.b32(
                        work_items.ptr_to([destination * 8]),
                        values[0],
                        values[1],
                        values[2],
                        values[3],
                    )
                    txl.ptx.st.global_.v4.b32(
                        work_items.ptr_to([destination * 8 + 4]),
                        values[4],
                        values[5],
                        values[6],
                        values[7],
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

                # Four entries per thread fill the fixed 4096-item capacity.
                # Padding carries INT_MIN so the descending bitonic network
                # leaves it behind every real work item.
                local_min = txl.local_scalar("int32", init=txl.int32(2_147_483_647))
                local_max = txl.local_scalar("int32", init=txl.int32(-2_147_483_648))
                for element in range(4):
                    item = thread + element * 1024
                    with txl.if_(item < padded_count), txl.then_():
                        key = txl.local_scalar("int32", init=txl.int32(-2_147_483_648))
                        with txl.if_(item < item_count), txl.then_():
                            if order_generate:
                                batch = item // n_heads_out
                                begin = txl.local_scalar("int32")
                                end = txl.local_scalar("int32")
                                txl.ptx.ld.global_.s32(begin, cu_seqlens.ptr_to([batch]))
                                txl.ptx.ld.global_.s32(end, cu_seqlens.ptr_to([batch + 1]))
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
                atomic_old = txl.local_scalar("int32")
                txl.ptx["atom.shared::cta.min.s32"](
                    atomic_old, order_arena.ptr_to([32_768]), local_min
                )
                txl.ptx["atom.shared::cta.max.s32"](
                    atomic_old, order_arena.ptr_to([32_772]), local_max
                )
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
                    network_size = txl.local_scalar("int32", init=txl.int32(2))
                    with txl.while_(network_size <= padded_count):
                        distance = txl.local_scalar("int32", init=network_size // txl.int32(2))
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
                                    ascending_half = ((item // network_size) % txl.int32(2)) == 0
                                    swap = txl.Or(
                                        txl.And(ascending_half, key_i < key_j),
                                        txl.And(txl.Not(ascending_half), key_i > key_j),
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
                        txl.assign(network_size, network_size * 2)

                    for element in range(4):
                        destination = thread + element * 1024
                        with txl.if_(destination < item_count), txl.then_():
                            source = txl.local_scalar("int32")
                            txl.ptx.ld.shared.s32(
                                source, order_arena.ptr_to([16_384 + destination * 4])
                            )
                            write_work_item(destination, source)
            order_work.__exit__(None, None, None)

        def publication(array_index, base_map):
            """This array's base image, the sequences' extents and its descriptor of every sequence; the next launch
            reads them."""
            slots = (array_index * n_batch * _TENSOR_MAP_WORDS, (array_index + 1) * n_batch * _TENSOR_MAP_WORDS)
            return (R(base_map[0:_TENSOR_MAP_WORDS]), R(cu_seqlens[0 : n_batch + 1]),
                    W(descriptor_workspace[slots[0] : slots[1]]))

        # Source index order: q0 k1 v2 gate3 do4 beta5 w6 dq7 dk8 dv9 dgate10
        # dwo11 db12, with the rank-4 checkpoint at 13 below.
        maps = (
            base_q,
            base_k,
            base_v,
            base_gate,
            base_do,
            base_beta,
            base_w,
            base_dq,
            base_dk,
            base_dv,
            base_dgate,
            base_dwo,
            base_db,
        )
        bases = (q, k, v, gate, do, beta, w, dq, dk, dv, dgate, dwo, db)
        strides = (
            q_row_stride_bytes,
            k_row_stride_bytes,
            v_row_stride_bytes,
            gate_row_stride_bytes,
            do_row_stride_bytes,
            beta_row_stride_bytes,
            w_row_stride_bytes,
            dq_row_stride_bytes,
            dk_row_stride_bytes,
            dv_row_stride_bytes,
            dgate_row_stride_bytes,
            dwo_row_stride_bytes,
            db_row_stride_bytes,
        )
        for array_index in range(13):
            with txl.if_(warp == array_index), txl.then_():
                with txl.if_(_elected()), txl.then_(), mk.task("publish_descriptors", array_index):
                    mk.take(launcher, array_index, owns=publication(array_index, maps[array_index]))
                    with txl.serial(n_batch) as batch:
                        sequence_begin = txl.local_scalar("int32")
                        sequence_end = txl.local_scalar("int32")
                        txl.ptx.ld.global_.s32(sequence_begin, cu_seqlens.ptr_to([batch]))
                        txl.ptx.ld.global_.s32(sequence_end, cu_seqlens.ptr_to([batch + 1]))
                        sequence_length = sequence_end - sequence_begin
                        slot = descriptor_workspace.ptr_to(
                            [(array_index * n_batch + batch) * _TENSOR_MAP_WORDS]
                        )
                        _copy_tensormap(maps[array_index], slot)
                        _replace_tensormap_address(
                            slot,
                            bases[array_index].ptr_to(
                                [txl.cast(sequence_begin, "int64") * strides[array_index]]
                            ),
                        )
                        _replace_tensormap_dim(slot, 2, sequence_length)
                    txl.ptx.fence.proxy.tensormap__generic.release.gpu()
        with txl.if_(warp == 13), txl.then_():
            with txl.if_(_elected()), txl.then_(), mk.task("publish_descriptors", 13):
                mk.take(launcher, 13, owns=publication(13, base_checkpoint))
                checkpoint_prefix = txl.local_scalar("int32", init=txl.int32(0))
                with txl.serial(n_batch) as batch:
                    sequence_begin = txl.local_scalar("int32")
                    sequence_end = txl.local_scalar("int32")
                    txl.ptx.ld.global_.s32(sequence_begin, cu_seqlens.ptr_to([batch]))
                    txl.ptx.ld.global_.s32(sequence_end, cu_seqlens.ptr_to([batch + 1]))
                    sequence_length = sequence_end - sequence_begin
                    checkpoint_count = txl.local_scalar("int32", init=txl.int32(0))
                    with txl.if_(sequence_length > 0), txl.then_():
                        txl.assign(
                            checkpoint_count, (sequence_length - 1) // checkpoint_every_n + 1
                        )
                    slot = descriptor_workspace.ptr_to([(13 * n_batch + batch) * _TENSOR_MAP_WORDS])
                    _copy_tensormap(base_checkpoint, slot)
                    _replace_tensormap_address(
                        slot,
                        checkpoints.ptr_to(
                            [txl.cast(checkpoint_prefix, "int64") * checkpoint_row_stride_bytes]
                        ),
                    )
                    _replace_tensormap_dim(slot, 2, checkpoint_count)
                    txl.assign(checkpoint_prefix, checkpoint_prefix + checkpoint_count)
                txl.ptx.fence.proxy.tensormap__generic.release.gpu()

    return prologue


def _make_main(
    *,
    num_sms,
    beta_sigmoid,
    use_dstate_in,
    use_dstate0,
    use_initial_state,
    safe_gate,
    full_tiles,
    dynamic_scheduler,
    l2norm,
    n_heads_out,
    q_ratio,
    k_ratio,
    v_ratio,
    backend_config=None,
):
    @txl.kernel()
    def main(
        descriptor_workspace: txl.Tensor((txl.int64(),), "int64"),
        n_desc: "int32",
        a_log: txl.Tensor((txl.int64(),), "float32"),
        dt_bias: txl.Tensor((txl.int64(),), "float32"),
        cu_seqlens: txl.Tensor((txl.int64(),), "int32"),
        dgate: txl.Tensor((txl.int64(),), "float32"),
        d_initial_state: txl.Tensor((txl.int64(),), "float32"),
        d_final_state: txl.Tensor((txl.int64(),), "float32"),
        work_items: txl.Tensor((txl.int64(),), "int32"),
        work_count: txl.Tensor((txl.int64(),), "int32"),
        scheduler: txl.Tensor((txl.int64(),), "int32"),
        scale: "float32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=num_sms, block=16 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        arena = txl.alloc_tensor((_MAIN_SMEM_BYTES,), "uint8", scope="shared.dyn", align=1024)
        # The pool owns only the fixed pipeline/barrier header over the arena;
        # all data storage below is addressed by integer byte offsets.
        pool = txl.smem_pool(base=arena)
        thread = txl.thread_id()
        warp = txl.warp_id()
        lane = txl.lane_id()

        # Every physical protocol word has one elected initialization owner.
        for ready_off, done_off, stages, ready_count, done_count, owner in _PROTOCOL:
            with txl.if_(warp == owner), txl.then_():
                with txl.if_(_elected()), txl.then_():
                    for stage in range(stages):
                        txl.ptx.mbarrier.init.shared.b64(
                            _barrier_ptr(arena, ready_off, stage), txl.uint32(ready_count)
                        )
                        if done_off is not None:
                            txl.ptx.mbarrier.init.shared.b64(
                                _barrier_ptr(arena, done_off, stage), txl.uint32(done_count)
                            )

        # ---- links (records/cudnn_sm100_gdn2_bprop_f16/plan.md): each on the source's barrier word, as the source waits ------------------------
        bars, tmem_mailbox = _shared_views(pool.pool)
        links = {name: mk.link(mk.contracts.Mbarrier, bars[name], wait_hint=_TRY_WAIT_TICKS) for name in _LINKED}
        launcher = mk.link()

        def sm(region, kind=W, when=True):
            """Shared bytes ``region`` = (base, size) of the arena; empty where ``when`` is false."""
            base, size = region
            if when is False:
                return ()
            if when is not True:
                size = txl.if_then_else(when, size, 0)
            return (kind(arena[base : base + size]),)

        def tm(region, kind=W, when=True, lanes=(0, 128)):
            """TMEM columns ``region`` = (column, width) of ``lanes`` (all 128 by default); empty where ``when`` is
            false."""
            column, width = region
            if when is False:
                return ()
            if when is not True:
                width = txl.if_then_else(when, width, 0)
            return (kind((tmem_mailbox, lanes[0], lanes[1], column, column + width)),)

        def ring(base, stage, size=4096):
            return (base + stage * size, size)

        def k_decay(stage):
            return ring(_SMEM_K_DECAY, stage)

        def k_inv(stage):
            return ring(_SMEM_K_INV, stage)

        def k_restore(stage):
            return ring(_SMEM_K_RESTORE, stage)

        def q_decay(stage):
            return ring(_SMEM_Q_DECAY, stage)

        def diag_stage(stage):
            return ring(_SMEM_DIAG, stage)

        def inter(stage, offset, size=512):
            """An intermediate tile: A 0, T_inv 512, dA 1024, dM and -dM 1536 (1024 bytes)."""
            return (_SMEM_INTERMEDIATE + stage * 2560 + offset, size)

        def norm(stage):
            return (_SMEM_NORM + stage * 128, 128)

        STATE_S, DSTATE_S, U_S, DY_S = (_SMEM_STATE, 32768), (_SMEM_DSTATE, 32768), (_SMEM_U, 4096), (_SMEM_DY, 4096)
        DQ_S, DK_S, DGATE_S, DB_S = (_SMEM_DQ, 4096), (_SMEM_DK, 4096), (_SMEM_DGATE, 8192), (_SMEM_DB, 4096)
        RED1_S = (_SMEM_RED1, 256)
        DSTATE, DSI, SKD, TU, TDU = (0, 128), (128, 64), (320, 16), (336, 16), (352, 16)
        TDQ, TDKD, TDKI, TDKR, YND, DUI = (368, 16), (384, 16), (400, 16), (416, 16), (432, 8), (440, 8)

        def state_input(stage):
            return (_TMEM_STATE_INPUT + stage * 64, 64)

        def q_raw(stage):
            return (_TMEM_Q_RAW + stage * 8, 8)

        def k_raw(stage):
            return (_TMEM_K_RAW + stage * 8, 8)

        def value_rows(region, quadrant, kind=W, when=True):
            """A CG1 warp's own bytes of a 16-token value tile (U, DY): its 32 value columns of every token, 64
            bytes of each 128-byte swizzled row (the half the token's swizzle puts them in); empty where ``when`` is
            false."""
            base, _size = region
            segment = quadrant // 2
            first = quadrant % 2
            width = 64 if when is True else txl.if_then_else(when, 64, 0)
            pieces = []
            for token in range(16):
                half = txl.bitwise_xor(first, 1) if token % 8 >= 4 else first
                start = base + segment * 2048 + token * 128 + half * 64
                pieces.append(kind(arena[start : start + width]))
            return tuple(pieces)

        def k_inv_pieces(stage, decay_row, lane_in_group, kind):
            """The two 16-byte K_INV pieces a CG0 lane writes (row ``decay_row``, key columns of both halves)."""
            pieces = []
            for half in range(2):
                start = _raw_bf16_byte(_SMEM_K_INV, stage, decay_row, half * 64 + lane_in_group * 8)
                pieces.append(kind(arena[start : start + 16]))
            return tuple(pieces)

        def diag_row(stage, channel, kind=W, when=True):
            """The 32-byte row of a diagonal stage that holds CG0 lane ``channel``'s diagonal cell."""
            start = _SMEM_DIAG + stage * 4096 + (channel // 16) * 512 + (channel % 16) * 32
            width = 32 if when is True else txl.if_then_else(when, 32, 0)
            return kind(arena[start : start + width])

        # The launch's give of each ring's pre-completed first phase (a done barrier starts complete). A buffer two
        # readers release on two barriers starts with one read share on each (records/cudnn_sm100_gdn2_bprop_f16/plan.md, rejoins).
        for stage in range(2):
            for name, base, size in (("q_done", _SMEM_Q, 4096), ("k_done", _SMEM_K, 4096),
                                     ("gate_done", _SMEM_GATE, 8192), ("beta_done", _SMEM_BETA, 4096),
                                     ("v_done", _SMEM_V, 4096), ("w_done", _SMEM_W, 4096)):
                mk.give(links[name], stage, at=(stage, 1), completion="init", owns=sm(ring(base, stage, size)))
            for name in ("do_done", "do_mma_done"):
                mk.give(links[name], stage, at=(stage, 1), completion="init", owns=sm(ring(_SMEM_DO, stage), R))
            for name in ("state_inp_done", "state_inp_cg2_done"):
                mk.give(links[name], stage, at=(stage, 1), completion="init", owns=tm(state_input(stage), R))
            mk.give(links["decay_done"], stage, at=(stage, 1), completion="init",
                    owns=sm(k_decay(stage)) + sm(k_inv(stage)) + sm(q_decay(stage)) + sm(k_restore(stage)))
            mk.give(links["a_done"], stage, at=(stage, 1), completion="init", owns=sm(inter(stage, 0)))
            mk.give(links["t_inv_done"], stage, at=(stage, 1), completion="init", owns=sm(inter(stage, 512)))
            mk.give(links["da_done"], stage, at=(stage, 1), completion="init", owns=sm(inter(stage, 1024)))
            mk.give(links["dm_done"], stage, at=(stage, 1), completion="init", owns=sm(inter(stage, 1536, 1024)))
            mk.give(links["dv_tmastg_done"], stage, at=(stage, 1), completion="init",
                    owns=sm(ring(_SMEM_DV, stage)))
            mk.give(links["dwo_tmastg_done"], stage, at=(stage, 1), completion="init",
                    owns=sm(ring(_SMEM_DWO, stage)))
        for name in ("state_done", "state_cg0_done"):
            mk.give(links[name], 0, at=(0, 1), completion="init", owns=sm(STATE_S, R))
        for name in ("dstate_smem_done", "dstate_smem_cg2_done"):
            mk.give(links[name], 0, at=(0, 1), completion="init", owns=sm(DSTATE_S, R))
        for stage in range(4):
            mk.give(links["qk_raw_done"], stage, at=(stage, 1), completion="init",
                    owns=tm(q_raw(stage)) + tm(k_raw(stage)) + (sm(norm(stage)) if l2norm else ()))
        mk.give(links["dqk_acc_done"], 0, at=(0, 1), completion="init",
                owns=tm(TDQ) + tm(TDKD) + tm(TDKI) + tm(TDKR))
        mk.give(links["dy_smem_done"], 0, at=(0, 1), completion="init", owns=())
        for name, region in (("dq_tmastg_done", DQ_S), ("dk_tmastg_done", DK_S), ("dgate_tmastg_done", DGATE_S),
                             ("db_tmastg_done", DB_S)):
            mk.give(links[name], 0, at=(0, 1), completion="init", owns=sm(region))

        # The two diagonal stages are born zero and later receive only their
        # diagonal entries from CG0.
        # Every thread zero-fills 8 cells; the CTA barrier after them hands each 32-byte row of both stages to the CG0
        # lane whose diagonal cell it holds (records/cudnn_sm100_gdn2_bprop_f16/plan.md).

        diagonal_init = mk.link(mk.contracts.NamedBarrier, count=512, rendezvous=True)
        zero_cells = sum((sm((_SMEM_DIAG + (thread + diagonal_pass * 512) * 2, 2)) for diagonal_pass in range(8)), ())
        cg0_rows = tuple(diag_row(stage, thread, W, warp < 4) for stage in range(2))
        with mk.task("zero_diagonal", thread):
            mk.take(launcher, thread, owns=zero_cells)
            with txl.unroll(8) as diagonal_pass:
                element = thread + diagonal_pass * 512
                txl.ptx.st.shared.b16(arena.ptr_to([_SMEM_DIAG + element * 2]), txl.uint16(0))
            mk.give(diagonal_init, 0, at=(0,), owns=zero_cells)
            txl.ptx.fence.mbarrier_init.release.cluster()
        # The rows come back in the next occurrence (a give and its take belong to different Tile occurrences).
        with mk.task("diagonal_rows", thread):
            mk.take(diagonal_init, 0, at=(0,), owns=cg0_rows)
            mk.give(launcher, thread, owns=cg0_rows)

        total_tiles = txl.local_scalar("int32")
        txl.ptx.ld.global_.s32(total_tiles, work_count.ptr_to([0]))
        roles = txl.specialize()
        cg0 = roles.role("cg0", warps=range(0, 4), regs=128)
        cg1 = roles.role("cg1", warps=range(4, 8), regs=184)
        cg2 = roles.role("cg2", warps=range(8, 12), regs=136)
        super_mma = roles.role("super_mma", warps=[12], regs=64)
        tcgen = roles.role("tcgen", warps=[13], regs=64)
        tma = roles.role("tma", warps=[14], regs=64)
        epilogue = roles.role("epilogue", warps=[15], regs=64)

        def sched_consume(sched_consumer, tile):
            if dynamic_scheduler:
                _wait_barrier(
                    arena, _BAR_SCHED_READY, sched_consumer.stage, sched_consumer.phase
                )
                txl.ptx.ld.shared.s32(
                    tile,
                    arena.ptr_to([_SMEM_SCHED + txl.cast(sched_consumer.stage, "int32") * 4]),
                )
                # Every lane read the ticket: joined before the elected lane releases the slot (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 4).
                txl.cuda.warp_sync()
                _arrive_barrier(
                    arena, _BAR_SCHED_DONE, sched_consumer.stage, pred=txl.cuda.elect_sync()
                )
                sched_consumer.advance()
            else:
                txl.assign(tile, tile + num_sms)

        with tma:
            tile = txl.local_scalar("int32", init=txl.cta_id())
            raw = txl.PipelineState(2, phase=1)
            state_cursor = txl.PipelineState(1, phase=1)
            sched_producer = txl.PipelineState(8, phase=1)
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                batch = item[0]
                head = item[1]
                wstart = item[2]
                cend = item[5]

                next_tile = txl.local_scalar("int32", init=tile + num_sms)
                if dynamic_scheduler:
                    _wait_barrier(
                        arena, _BAR_SCHED_DONE, sched_producer.stage, sched_producer.phase
                    )
                    with txl.if_(_elected()), txl.then_():
                        ticket = txl.local_scalar("uint32")
                        txl.ptx.atom.global_.add.u32(ticket, scheduler.ptr_to([0]), txl.uint32(1))
                        txl.ptx.st.shared.u32(
                            arena.ptr_to(
                                [_SMEM_SCHED + txl.cast(sched_producer.stage, "int32") * 4]
                            ),
                            txl.uint32(num_sms) + ticket,
                        )
                    txl.cuda.warp_sync()
                    txl.ptx.ld.shared.s32(
                        next_tile,
                        arena.ptr_to([_SMEM_SCHED + txl.cast(sched_producer.stage, "int32") * 4]),
                    )
                    _arrive_barrier(
                        arena, _BAR_SCHED_READY, sched_producer.stage, pred=txl.cuda.elect_sync()
                    )
                    sched_producer.advance()

                head_q = head if q_ratio == 1 else head // q_ratio
                head_k = head if k_ratio == 1 else head // k_ratio
                head_v = head if v_ratio == 1 else head // v_ratio
                desc_q = _descriptor_slot(descriptor_workspace, n_desc, 0, batch)
                desc_k = _descriptor_slot(descriptor_workspace, n_desc, 1, batch)
                desc_v = _descriptor_slot(descriptor_workspace, n_desc, 2, batch)
                desc_gate = _descriptor_slot(descriptor_workspace, n_desc, 3, batch)
                desc_do = _descriptor_slot(descriptor_workspace, n_desc, 4, batch)
                desc_beta = _descriptor_slot(descriptor_workspace, n_desc, 5, batch)
                desc_w = _descriptor_slot(descriptor_workspace, n_desc, 6, batch)
                desc_state = _descriptor_slot(descriptor_workspace, n_desc, 13, batch)
                with txl.if_(_elected()), txl.then_():
                    for desc in (
                        desc_q,
                        desc_k,
                        desc_v,
                        desc_gate,
                        desc_do,
                        desc_beta,
                        desc_w,
                        desc_state,
                    ):
                        txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(desc)

                def image(array):
                    """The 128-byte descriptor of ``array`` for this row's sequence (the prologue's image)."""
                    word = (txl.cast(array, "int64") * n_desc + batch) * _TENSOR_MAP_WORDS
                    return R(descriptor_workspace[word : word + _TENSOR_MAP_WORDS])

                def box(desc, head_coord, token):
                    return R(tensor_map(desc, (0, 128), (head_coord, head_coord + 1), (token, token + _BT)))

                num_chunks = cend - wstart
                with txl.serial(num_chunks, unroll=False) as reverse_index:
                    chunk = cend - 1 - reverse_index
                    token = chunk * _BT
                    raw_stage = raw.stage
                    raw_phase = raw.phase
                    task = mk.task("load_chunk", (tile, chunk))
                    task.__enter__()
                    # The chunk's boxes (clipped by the sequence's descriptors) and the descriptors: the copies read
                    # them after the issue, so the task keeps them.
                    mk.take(launcher, tile, owns=(
                        box(desc_q, head_q, token), image(0), box(desc_k, head_k, token), image(1),
                        box(desc_gate, head, token), image(3), box(desc_beta, head, token), image(5),
                        box(desc_do, head, token), image(4), box(desc_v, head_v, token), image(2),
                        box(desc_w, head, token), image(6),
                    ))
                    # One election owns this warp's whole per-chunk transfer group.  The
                    # waits need no lane guard -- every lane in the warp waits on the same
                    # phase -- while the expect_tx arrivals and the TMA issues must stay
                    # single-lane, so they carry the predicate on the instruction instead of
                    # sitting inside a divergent region and its reconvergence.
                    tma_leader = txl.cuda.elect_sync()

                    def load(name, base, desc, head_coord, nbytes, coords):
                        """One array's chunk: the stage's done wait, the arming arrive, the boxes, the payload give."""
                        step = 32 if nbytes == 4096 else 64
                        mk.give(links[name + "_ready"], raw_stage, at=(raw_stage,), owns=(), completion="target",
                                tx=nbytes, pred=tma_leader)
                        for d_coord in coords:
                            txl.ptx[_TMA_G2S_3D](
                                arena.ptr_to(
                                    [base + txl.cast(raw_stage, "int32") * nbytes + d_coord * step]
                                ),
                                desc,
                                txl.int32(d_coord),
                                txl.cast(head_coord, "int32"),
                                txl.cast(token, "int32"),
                                _barrier_ptr(arena, _LINKED[name + "_ready"][0], raw_stage),
                                txl.uint64(0),
                                pred=tma_leader,
                            )
                        mk.give(links[name + "_ready"], raw_stage, at=(raw_stage,),
                                owns=sm(ring(base, raw_stage, nbytes)), completion="target")

                    mk.take(links["q_done"], raw_stage, at=(raw_stage, raw_phase), owns=sm(ring(_SMEM_Q, raw_stage)))
                    load("q", _SMEM_Q, desc_q, head_q, 4096, (0, 64))
                    mk.take(links["k_done"], raw_stage, at=(raw_stage, raw_phase), owns=sm(ring(_SMEM_K, raw_stage)))
                    load("k", _SMEM_K, desc_k, head_k, 4096, (0, 64))
                    mk.take(links["gate_done"], raw_stage, at=(raw_stage, raw_phase),
                            owns=sm(ring(_SMEM_GATE, raw_stage, 8192)))
                    load("gate", _SMEM_GATE, desc_gate, head, 8192, (0, 32, 64, 96))
                    mk.take(links["beta_done"], raw_stage, at=(raw_stage, raw_phase),
                            owns=sm(ring(_SMEM_BETA, raw_stage)))
                    load("beta", _SMEM_BETA, desc_beta, head, 4096, (0, 64))
                    # Entering state, issued between the erase gate and dO,
                    # matching the source's load order.
                    with txl.if_(chunk >= (0 if use_initial_state else 1)), txl.then_():
                        # Both readers' shares of STATE, CG0's then the TCGEN warp's, joined through this warp's
                        # launcher into the write (records/cudnn_sm100_gdn2_bprop_f16/plan.md, rejoins).
                        mk.take(links["state_cg0_done"], state_cursor.stage,
                                at=(state_cursor.stage, state_cursor.phase), owns=sm(STATE_S, R))
                        mk.give(launcher, tile, owns=sm(STATE_S, R))
                        mk.take(links["state_done"], state_cursor.stage,
                                at=(state_cursor.stage, state_cursor.phase), owns=sm(STATE_S, R))
                        mk.give(launcher, tile, owns=sm(STATE_S, R))
                        mk.take(launcher, tile, owns=sm(STATE_S) + (
                            R(tensor_map(desc_state, (0, 128), (0, 128), (chunk, chunk + 1), (head, head + 1))),
                            image(13)))
                        # CG0 read STATE with ld.shared; the TMA rewrites it (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 3).
                        txl.ptx.fence.proxy.async_.shared__cta()
                        mk.give(links["state_ready"], state_cursor.stage, at=(state_cursor.stage,), owns=(),
                                completion="target", tx=32768, pred=tma_leader)
                        for value_coord in (0, 64):
                            txl.ptx[_TMA_G2S_4D](
                                arena.ptr_to([_SMEM_STATE + value_coord * 256]),
                                desc_state,
                                txl.int32(value_coord),
                                txl.int32(0),
                                txl.cast(chunk, "int32"),
                                txl.cast(head, "int32"),
                                _barrier_ptr(arena, _BAR_STATE_READY, state_cursor.stage),
                                txl.uint64(0),
                                pred=tma_leader,
                            )
                        mk.give(links["state_ready"], state_cursor.stage, at=(state_cursor.stage,),
                                owns=sm(STATE_S), completion="target")
                        state_cursor.advance()
                    # dO's two readers: the epilogue's share, then the TCGEN warp's (records/cudnn_sm100_gdn2_bprop_f16/plan.md, rejoins).
                    mk.take(links["do_done"], raw_stage, at=(raw_stage, raw_phase), owns=sm(ring(_SMEM_DO, raw_stage), R))
                    mk.give(launcher, tile, owns=sm(ring(_SMEM_DO, raw_stage), R))
                    mk.take(links["do_mma_done"], raw_stage, at=(raw_stage, raw_phase),
                            owns=sm(ring(_SMEM_DO, raw_stage), R))
                    mk.give(launcher, tile, owns=sm(ring(_SMEM_DO, raw_stage), R))
                    mk.take(launcher, tile, owns=sm(ring(_SMEM_DO, raw_stage)))
                    load("do", _SMEM_DO, desc_do, head, 4096, (0, 64))
                    mk.take(links["v_done"], raw_stage, at=(raw_stage, raw_phase), owns=sm(ring(_SMEM_V, raw_stage)))
                    load("v", _SMEM_V, desc_v, head_v, 4096, (0, 64))
                    mk.take(links["w_done"], raw_stage, at=(raw_stage, raw_phase), owns=sm(ring(_SMEM_W, raw_stage)))
                    load("w", _SMEM_W, desc_w, head, 4096, (0, 64))
                    task.__exit__(None, None, None)

                    raw.advance()
                txl.assign(tile, next_tile)
        with super_mma:
            tile = txl.local_scalar("int32", init=txl.cta_id())
            chunk_serial_base = txl.local_scalar("int32", init=txl.int32(0))
            sched_consumer = txl.PipelineState(8, phase=0)
            dy_smem_consumer = txl.PipelineState(1, phase=0)
            rhs_row = lane % 8 + txl.if_then_else(lane // 16 != 0, 8, 0)
            rhs_col = txl.if_then_else((lane // 8) % 2 != 0, 8, 0)
            lhs_row = lane % 8 + txl.if_then_else((lane // 8) % 2 != 0, 8, 0)
            lhs_col = txl.if_then_else(lane // 8 >= 2, 8, 0)
            store_row = (lane & 7) + txl.if_then_else((lane // 8) & 1 != 0, 8, 0)
            store_col = txl.if_then_else(lane // 8 >= 2, 8, 0)
            store_linear = store_row * 16 + store_col
            store_swizzled = txl.bitwise_xor(
                store_linear,
                txl.shift_left(
                    txl.bitwise_and(txl.shift_right(store_linear, txl.uint32(6)), txl.uint32(1)),
                    txl.uint32(3),
                ),
            )
            row_lo = lane // 4
            row_hi = row_lo + 8
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                num_chunks = item[5] - item[2]
                with txl.serial(num_chunks, unroll=False) as reverse_index:
                    serial = chunk_serial_base + reverse_index
                    decay_stage = serial % 2
                    inter_stage = serial % 2
                    task = mk.task("kk_inverse", (tile, item[5] - 1 - reverse_index))
                    task.__enter__()
                    mk.take(links["t_inv_done"], inter_stage, at=(inter_stage, (serial // 2 + 1) & 1),
                            owns=sm(inter(inter_stage, 512)))
                    mk.take(links["k_decay_inv_ready"], decay_stage, at=(decay_stage, (serial // 2) & 1),
                            owns=sm(k_decay(decay_stage), R) + sm(k_inv(decay_stage), R))

                    kk = txl.alloc_local((8,), "float32")
                    for accum_index in range(8):
                        txl.assign(kk[accum_index], txl.float32(0.0))
                    with txl.unroll(8) as key_block:
                        a = txl.alloc_local((4,), "uint32")
                        b = txl.alloc_local((4,), "uint32")
                        a_channel = key_block * 16 + lhs_col
                        b_channel = key_block * 16 + rhs_col
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                            a[0],
                            a[1],
                            a[2],
                            a[3],
                            arena.ptr_to(
                                [_raw_bf16_byte(_SMEM_K_DECAY, decay_stage, lhs_row, a_channel)]
                            ),
                        )
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                            b[0],
                            b[1],
                            b[2],
                            b[3],
                            arena.ptr_to(
                                [_raw_bf16_byte(_SMEM_K_INV, decay_stage, rhs_row, b_channel)]
                            ),
                        )
                        _mma_m16n16k16(kk, a, b)

                    strict = txl.alloc_local((8,), "float32")
                    l_word = txl.alloc_local((4,), "uint32")
                    rounded = txl.alloc_local((8,), "float32")
                    tinv = txl.alloc_local((8,), "float32")
                    for accum_index in range(8):
                        row_coord = row_hi if accum_index % 4 >= 2 else row_lo
                        col_coord = (accum_index // 4) * 8 + 2 * (lane % 4)
                        if accum_index % 2:
                            col_coord = col_coord + 1
                        # No Beta row scale here: GDN-2 folds the erase gate into
                        # the K_decay operand, so L is plain strict_tril(KK).
                        txl.assign(
                            strict[accum_index],
                            txl.if_then_else(row_coord > col_coord, kk[accum_index], 0.0),
                        )
                    for pair in range(4):
                        txl.assign(
                            l_word[pair], _pack_bf16_pair(strict[pair * 2], strict[pair * 2 + 1])
                        )
                        _unpack_bf16_pair(l_word[pair], rounded[pair * 2], rounded[pair * 2 + 1])
                    for accum_index in range(8):
                        row_coord = row_hi if accum_index % 4 >= 2 else row_lo
                        col_coord = (accum_index // 4) * 8 + 2 * (lane % 4)
                        if accum_index % 2:
                            col_coord = col_coord + 1
                        txl.assign(
                            tinv[accum_index],
                            txl.if_then_else(row_coord == col_coord, 1.0, 0.0)
                            - rounded[accum_index],
                        )

                    l_power = txl.alloc_local((4,), "uint32")
                    l_power_t = txl.alloc_local((4,), "uint32")
                    for pair in range(4):
                        txl.assign(l_power[pair], l_word[pair])
                        txl.assign(l_power_t[pair], _movmatrix_b16(l_power[pair]))
                    for _ in range(3):
                        square = txl.alloc_local((8,), "float32")
                        for accum_index in range(8):
                            txl.assign(square[accum_index], txl.float32(0.0))
                        _mma_m16n16k16(square, l_power, l_power_t)
                        for pair in range(4):
                            txl.assign(
                                l_power[pair],
                                _pack_bf16_pair(square[pair * 2], square[pair * 2 + 1]),
                            )
                            txl.assign(l_power_t[pair], _movmatrix_b16(l_power[pair]))
                        tinv_word = txl.alloc_local((4,), "uint32")
                        for pair in range(4):
                            txl.assign(
                                tinv_word[pair], _pack_bf16_pair(tinv[pair * 2], tinv[pair * 2 + 1])
                            )
                        update = txl.alloc_local((8,), "float32")
                        for accum_index in range(8):
                            txl.assign(update[accum_index], txl.float32(0.0))
                        _mma_m16n16k16(update, tinv_word, l_power_t)
                        for pair in range(4):
                            old_lo = txl.local_scalar("float32")
                            old_hi = txl.local_scalar("float32")
                            _unpack_bf16_pair(tinv_word[pair], old_lo, old_hi)
                            next_lo, next_hi = _fadd2(
                                old_lo, old_hi, update[pair * 2], update[pair * 2 + 1]
                            )
                            txl.assign(tinv[pair * 2], next_lo)
                            txl.assign(tinv[pair * 2 + 1], next_hi)

                    tinv_out = txl.alloc_local((4,), "uint32")
                    for pair in range(4):
                        txl.assign(
                            tinv_out[pair], _pack_bf16_pair(tinv[pair * 2], tinv[pair * 2 + 1])
                        )
                    txl.ptx.stmatrix.sync.aligned.m8n8.x4.shared.b16(
                        arena.ptr_to(
                            [_SMEM_INTERMEDIATE + inter_stage * 2560 + 512 + store_swizzled * 2]
                        ),
                        tinv_out[0],
                        tinv_out[1],
                        tinv_out[2],
                        tinv_out[3],
                    )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    # T_inv, and this warp's K_DECAY and K_INV shares, which go back with DECAY_DONE (records/cudnn_sm100_gdn2_bprop_f16/plan.md).
                    mk.give(links["t_inv_ready"], inter_stage, at=(inter_stage,),
                            owns=sm(inter(inter_stage, 512)) + sm(k_decay(decay_stage), R) + sm(k_inv(decay_stage), R))

                    mk.take(links["dm_done"], inter_stage, at=(inter_stage, (serial // 2 + 1) & 1),
                            owns=sm(inter(inter_stage, 1536, 1024)))
                    mk.take(links["dy_smem_ready"], 0, at=(dy_smem_consumer.stage, dy_smem_consumer.phase),
                            owns=sm(DY_S, R) + sm(U_S, R))
                    dy_smem_consumer.advance()
                    dm = txl.alloc_local((8,), "float32")
                    for accum_index in range(8):
                        txl.assign(dm[accum_index], txl.float32(0.0))
                    with txl.unroll(8) as value_block:
                        a = txl.alloc_local((4,), "uint32")
                        b = txl.alloc_local((4,), "uint32")
                        a_channel = value_block * 16 + lhs_col
                        b_channel = value_block * 16 + rhs_col
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                            a[0],
                            a[1],
                            a[2],
                            a[3],
                            arena.ptr_to([_raw_bf16_byte(_SMEM_DY, 0, lhs_row, a_channel)]),
                        )
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                            b[0],
                            b[1],
                            b[2],
                            b[3],
                            arena.ptr_to([_raw_bf16_byte(_SMEM_U, 0, rhs_row, b_channel)]),
                        )
                        _mma_m16n16k16(dm, a, b)

                    dm_word = txl.alloc_local((4,), "uint32")
                    ndm_word = txl.alloc_local((4,), "uint32")
                    for accum_index in range(8):
                        row_coord = row_hi if accum_index % 4 >= 2 else row_lo
                        col_coord = (accum_index // 4) * 8 + 2 * (lane % 4)
                        if accum_index % 2:
                            col_coord = col_coord + 1
                        # Unscaled: the erase gate lives in the K_decay operand, so
                        # the strict dM tile carries no per-row factor.
                        txl.assign(
                            strict[accum_index],
                            txl.if_then_else(row_coord > col_coord, dm[accum_index], 0.0),
                        )
                    for pair in range(4):
                        txl.assign(
                            dm_word[pair], _pack_bf16_pair(strict[pair * 2], strict[pair * 2 + 1])
                        )
                        txl.assign(
                            ndm_word[pair],
                            _pack_bf16_pair(-strict[pair * 2], -strict[pair * 2 + 1]),
                        )
                    txl.ptx.stmatrix.sync.aligned.m8n8.x4.shared.b16(
                        arena.ptr_to(
                            [_SMEM_INTERMEDIATE + inter_stage * 2560 + 1536 + store_swizzled * 2]
                        ),
                        dm_word[0],
                        dm_word[1],
                        dm_word[2],
                        dm_word[3],
                    )
                    txl.ptx.stmatrix.sync.aligned.m8n8.x4.shared.b16(
                        arena.ptr_to(
                            [_SMEM_INTERMEDIATE + inter_stage * 2560 + 2048 + store_swizzled * 2]
                        ),
                        ndm_word[0],
                        ndm_word[1],
                        ndm_word[2],
                        ndm_word[3],
                    )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    # dM and -dM, and this warp's DY and U shares, which the TCGEN warp relays (records/cudnn_sm100_gdn2_bprop_f16/plan.md).
                    mk.give(links["dm_ready"], inter_stage, at=(inter_stage,),
                            owns=sm(inter(inter_stage, 1536, 1024)) + sm(DY_S, R) + sm(U_S, R))
                    task.__exit__(None, None, None)

                txl.assign(chunk_serial_base, chunk_serial_base + num_chunks)
                sched_consume(sched_consumer, tile)
        with tcgen:
            txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                arena.ptr_to([_SMEM_TMEM_MAILBOX]), txl.uint32(512)
            )
            txl.ptx.bar.sync(txl.uint32(3), txl.uint32(416))
            tmem_base = txl.local_scalar("int32")
            txl.ptx.ld.volatile.shared.s32(tmem_base, arena.ptr_to([_SMEM_TMEM_MAILBOX]))
            tile = txl.local_scalar("int32", init=txl.cta_id())
            serial_base = txl.local_scalar("int32", init=txl.int32(0))
            sched_consumer = txl.PipelineState(8, phase=0)
            state_consumer = txl.PipelineState(1, phase=0)
            dqk_done_consumer = txl.PipelineState(1, phase=1)
            dstate_input_consumer = txl.PipelineState(1, phase=0)
            y_consumer = txl.PipelineState(1, phase=0)
            du_consumer = txl.PipelineState(1, phase=0)
            neg_dy_consumer = txl.PipelineState(1, phase=0)
            u_smem_consumer = txl.PipelineState(1, phase=0)
            dstate_smem_consumer = txl.PipelineState(1, phase=0)
            dstate0_consumer = txl.PipelineState(1, phase=0)
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                wstart = item[2]
                cend = item[5]
                num_chunks = cend - wstart
                with txl.serial(num_chunks, unroll=False) as reverse_index:
                    serial = serial_base + reverse_index
                    chunk = cend - 1 - reverse_index
                    raw_stage = serial % 2
                    decay_stage = serial % 2
                    inter_stage = serial % 2
                    decay_phase = (serial // 2) & 1
                    inter_phase = (serial // 2) & 1
                    has_dstate = reverse_index > 0
                    if use_dstate_in:
                        has_dstate = txl.bool(True)
                    hd = True if use_dstate_in else reverse_index > 0
                    sc = True if use_initial_state else chunk >= 1
                    task = mk.task("tcgen_chunk", (tile, chunk))
                    task.__enter__()
                    # Kept from the previous chunk (records/cudnn_sm100_gdn2_bprop_f16/plan.md): STATE_K_DY, U and DU; DSTATE across a row start without
                    # a seed.
                    mk.take(launcher, tile, owns=tm(SKD) + tm(TU) + tm(TDU)
                            + tm(DSTATE, when=False if use_dstate_in else reverse_index == 0))

                    state_direct = _raw_smem_descriptor(arena, _SMEM_STATE, 16, 1024, 2)
                    state_alt = _raw_smem_descriptor(arena, _SMEM_STATE, 16384, 1024, 2)
                    dstate_alt = _raw_smem_descriptor(arena, _SMEM_DSTATE, 16384, 1024, 2)
                    k_decay_lead = _raw_smem_descriptor(
                        arena, _SMEM_K_DECAY + decay_stage * 4096, 16, 1024, 2
                    )
                    k_decay_trans = _raw_smem_descriptor(
                        arena, _SMEM_K_DECAY + decay_stage * 4096, 2048, 1024, 2
                    )
                    k_inverse_lead = _raw_smem_descriptor(
                        arena, _SMEM_K_INV + decay_stage * 4096, 16, 1024, 2
                    )
                    k_inverse_amajor = _raw_smem_descriptor(
                        arena, _SMEM_K_INV + decay_stage * 4096, 2048, 1024, 2
                    )
                    k_restore_lead = _raw_smem_descriptor(
                        arena, _SMEM_K_RESTORE + decay_stage * 4096, 16, 1024, 2
                    )
                    q_decay_trans = _raw_smem_descriptor(
                        arena, _SMEM_Q_DECAY + decay_stage * 4096, 2048, 1024, 2
                    )
                    do_lead = _raw_smem_descriptor(arena, _SMEM_DO + raw_stage * 4096, 16, 1024, 2)
                    do_amajor = _raw_smem_descriptor(
                        arena, _SMEM_DO + raw_stage * 4096, 2048, 1024, 2
                    )
                    # GDN-2: this operand is PLAIN dY.  The sibling kernel reused
                    # its dV staging tile here because dV was the erase-gate-scaled
                    # dY; here dV is the write-gate product instead, so the dK_decay
                    # GEMM must read the dedicated dY tile.
                    dy_lead = _raw_smem_descriptor(arena, _SMEM_DY, 16, 1024, 2)
                    u_lead = _raw_smem_descriptor(arena, _SMEM_U, 16, 1024, 2)
                    inter_a = _raw_smem_descriptor(
                        arena, _SMEM_INTERMEDIATE + inter_stage * 2560, 16, 256, 6
                    )
                    inter_tinv = _raw_smem_descriptor(
                        arena, _SMEM_INTERMEDIATE + inter_stage * 2560 + 512, 16, 256, 6
                    )
                    inter_da = _raw_smem_descriptor(
                        arena, _SMEM_INTERMEDIATE + inter_stage * 2560 + 1024, 16, 256, 6
                    )
                    inter_dm = _raw_smem_descriptor(
                        arena, _SMEM_INTERMEDIATE + inter_stage * 2560 + 1536, 16, 256, 6
                    )
                    inter_ndm = _raw_smem_descriptor(
                        arena, _SMEM_INTERMEDIATE + inter_stage * 2560 + 2048, 16, 256, 6
                    )

                    mk.take(links["k_decay_inv_ready"], decay_stage, at=(decay_stage, decay_phase),
                            owns=sm(k_decay(decay_stage), R) + sm(k_inv(decay_stage), R))
                    first_state_chunk = 0 if use_initial_state else 1
                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        mk.take(links["state_ready"], state_consumer.stage,
                                at=(state_consumer.stage, state_consumer.phase), owns=sm(STATE_S, R))
                        _tcgen_mma_ss(
                            tmem_base + _TMEM_STATE_K_DY,
                            state_direct,
                            k_decay_lead,
                            134481040,
                            m=128,
                            n=16,
                            k_extent=128,
                        )
                        mk.give(links["state_k_acc_ready"], 0, at=(0,), owns=tm(SKD), completion="tcgen05",
                                pred=txl.cuda.elect_sync())
                        mk.give(links["state_done"], state_consumer.stage, at=(state_consumer.stage,),
                                owns=sm(STATE_S, R), completion="tcgen05", pred=txl.cuda.elect_sync())
                        state_consumer.advance()

                    # The accumulators, and the epilogue's and warp 12's U shares of the previous chunk, relayed through
                    # CG2 to U_ACC_READY (records/cudnn_sm100_gdn2_bprop_f16/plan.md, relays). STATE_INP_READY's fence below precedes G2 (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).
                    mk.take(links["dqk_acc_done"], 0, at=(dqk_done_consumer.stage, dqk_done_consumer.phase),
                            owns=tm(TDQ) + tm(TDKD) + tm(TDKI) + tm(TDKR) + sm(U_S, R, when=serial > 0) * 2)
                    dqk_done_consumer.advance()
                    mk.take(links["state_inp_ready"], serial % 2, at=(serial % 2, (serial // 2) & 1),
                            owns=tm(state_input(serial % 2), R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    # Two shares of dO: this warp's, and the epilogue's, relayed through CG1 (records/cudnn_sm100_gdn2_bprop_f16/plan.md, relays).
                    mk.take(links["do_ready"], raw_stage, at=(raw_stage, (serial // 2) & 1),
                            owns=sm(ring(_SMEM_DO, raw_stage), R) * 2)
                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        _tcgen_mma_ts(
                            tmem_base + _TMEM_DQ,
                            tmem_base + _TMEM_STATE_INPUT + (serial % 2) * 64,
                            do_lead,
                            134481040,
                            n=16,
                            k_extent=128,
                        )

                    mk.take(links["q_decay_k_restore_ready"], decay_stage, at=(decay_stage, decay_phase),
                            owns=sm(q_decay(decay_stage), R) + sm(k_restore(decay_stage), R)
                            + sm(diag_stage(decay_stage), R))
                    with txl.if_(has_dstate), txl.then_():
                        mk.take(links["dstate_inp_ready"], 0,
                                at=(dstate_input_consumer.stage, dstate_input_consumer.phase),
                                owns=tm(DSTATE) + tm(DSI, R))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        _tcgen_mma_ts(
                            tmem_base + _TMEM_DU,
                            tmem_base + _TMEM_DSTATE_INPUT,
                            k_restore_lead,
                            134481040,
                            n=16,
                            k_extent=128,
                        )
                        for key_block in range(8):
                            diagonal = _raw_smem_descriptor(
                                arena, _SMEM_DIAG + decay_stage * 4096 + key_block * 512, 16, 256, 6
                            )
                            _tcgen_mma_ts(
                                tmem_base + _TMEM_DSTATE + key_block * 16,
                                tmem_base + _TMEM_DSTATE_INPUT + key_block * 8,
                                diagonal,
                                134481040,
                                n=16,
                                k_extent=16,
                            )
                        dstate_input_consumer.advance()

                    # A, and the epilogue's Q_DECAY and K_INV shares (records/cudnn_sm100_gdn2_bprop_f16/plan.md, relays).
                    mk.take(links["a_ready"], inter_stage, at=(inter_stage, inter_phase),
                            owns=sm(inter(inter_stage, 0), R) + sm(q_decay(decay_stage), R)
                            + sm(k_inv(decay_stage), R))
                    _tcgen_mma_ss(
                        tmem_base + _TMEM_DU,
                        do_amajor,
                        inter_a,
                        134579344,
                        m=128,
                        n=16,
                        k_extent=16,
                        a_transpose=True,
                        b_transpose=True,
                        accumulate=has_dstate,
                    )
                    # DU, and DSTATE to this warp's own wait below.
                    mk.give(links["du_acc_ready"], 0, at=(0,), owns=tm(TDU) + tm(DSTATE, when=has_dstate),
                            completion="tcgen05", pred=txl.cuda.elect_sync())
                    mk.give(links["a_done"], inter_stage, at=(inter_stage,), owns=sm(inter(inter_stage, 0), R),
                            completion="tcgen05", pred=txl.cuda.elect_sync())
                    task.__exit__(None, None, None)
                    with txl.if_(has_dstate), txl.then_():
                        # The diagonal GEMMs (N=16) and the dstate GEMM below (N=128) on the same DSTATE columns
                        # are no pipelined pair: wait their completion, tracked by this commit (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 5),
                        # in a Task of its own (a give and its take belong to different Tiles), and return DSTATE to
                        # the launch for the GEMM below.
                        with mk.task("tcgen_diagonal_wait", (tile, chunk)):
                            mk.take(links["du_acc_ready"], 0, at=(0, serial & 1), owns=tm(DSTATE))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            mk.give(launcher, tile, owns=tm(DSTATE))
                    task = mk.task("tcgen_chunk", (tile, chunk))
                    task.__enter__()
                    mk.take(launcher, tile, owns=tm(DSTATE, when=has_dstate))
                    _tcgen_mma_ss(
                        tmem_base + _TMEM_DSTATE,
                        do_amajor,
                        q_decay_trans,
                        136414352,
                        m=128,
                        n=128,
                        k_extent=16,
                        a_transpose=True,
                        b_transpose=True,
                        accumulate=has_dstate,
                    )

                    # T_inv, and warp 12's K_DECAY and K_INV shares (records/cudnn_sm100_gdn2_bprop_f16/plan.md, relays).
                    mk.take(links["t_inv_ready"], inter_stage, at=(inter_stage, inter_phase),
                            owns=sm(inter(inter_stage, 512), R) + sm(k_decay(decay_stage), R)
                            + sm(k_inv(decay_stage), R))
                    mk.take(links["y_inp_ready"], 0, at=(y_consumer.stage, y_consumer.phase),
                            owns=tm(YND, R) + tm(SKD, when=sc))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    y_consumer.advance()
                    _tcgen_mma_ts(
                        tmem_base + _TMEM_U,
                        tmem_base + _TMEM_Y_NEG_DY,
                        inter_tinv,
                        134481040,
                        n=16,
                        k_extent=16,
                    )
                    mk.give(links["u_acc_ready"], 0, at=(0,),
                            owns=tm(TU) + tm(YND, R) + sm(ring(_SMEM_DO, raw_stage), R)
                            + sm(U_S, R, when=serial > 0) * 2, completion="tcgen05", pred=txl.cuda.elect_sync())
                    # dO's last MMA consumer: releases the raw stage for reload.
                    mk.give(links["do_mma_done"], raw_stage, at=(raw_stage,), owns=sm(ring(_SMEM_DO, raw_stage), R),
                            completion="tcgen05", pred=txl.cuda.elect_sync())

                    mk.take(links["du_inp_ready"], 0, at=(du_consumer.stage, du_consumer.phase),
                            owns=tm(DUI, R) + tm(TDU))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    du_consumer.advance()
                    _tcgen_mma_ts(
                        tmem_base + _TMEM_STATE_K_DY,
                        tmem_base + _TMEM_DU_INPUT,
                        inter_tinv,
                        134546576,
                        n=16,
                        k_extent=16,
                        b_transpose=True,
                    )
                    mk.give(links["dy_acc_ready"], 0, at=(0,), owns=tm(SKD) + tm(DUI, R), completion="tcgen05",
                            pred=txl.cuda.elect_sync())
                    mk.give(links["t_inv_done"], inter_stage, at=(inter_stage,), owns=sm(inter(inter_stage, 512), R),
                            completion="tcgen05", pred=txl.cuda.elect_sync())

                    # U TMEM is next written by G7 after NEG_DY_INP_READY's fence (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).
                    mk.take(links["u_smem_ready"], 0, at=(u_smem_consumer.stage, u_smem_consumer.phase),
                            owns=tm(TU) + sm(U_S, R))
                    u_smem_consumer.advance()
                    with txl.if_(has_dstate), txl.then_():
                        mk.take(links["dstate_smem_ready"], 0,
                                at=(dstate_smem_consumer.stage, dstate_smem_consumer.phase),
                                owns=sm(DSTATE_S, R))
                        dstate_smem_consumer.advance()
                        _tcgen_mma_ss(
                            tmem_base + _TMEM_DK_RESTORE,
                            dstate_alt,
                            u_lead,
                            134513808,
                            m=128,
                            n=16,
                            k_extent=128,
                            a_transpose=True,
                        )
                        mk.give(links["dk_restore_part_acc_ready"], 0, at=(0,), owns=tm(TDKR),
                                completion="tcgen05", pred=txl.cuda.elect_sync())
                        mk.give(links["dstate_smem_done"], 0, at=(0,), owns=sm(DSTATE_S, R),
                                completion="tcgen05", pred=txl.cuda.elect_sync())

                    # -dY, STATE_K_DY back, and this warp's DY share (records/cudnn_sm100_gdn2_bprop_f16/plan.md, forks).
                    mk.take(links["neg_dy_inp_ready"], 0, at=(neg_dy_consumer.stage, neg_dy_consumer.phase),
                            owns=tm(YND, R) + tm(SKD) + sm(DY_S, R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    neg_dy_consumer.advance()
                    _tcgen_mma_ts(
                        tmem_base + _TMEM_DSTATE,
                        tmem_base + _TMEM_Y_NEG_DY,
                        k_decay_trans,
                        136381584,
                        n=128,
                        k_extent=16,
                        b_transpose=True,
                        accumulate=True,
                    )
                    # This warp's own U share goes to CG1 here, after G9 (records/cudnn_sm100_gdn2_bprop_f16/plan.md, relays).
                    mk.give(links["dstate_acc_ready"], 0, at=(0,),
                            owns=tm(DSTATE) + tm(DSI, R, when=hd) + tm(YND, R) + sm(U_S, R),
                            completion="tcgen05", pred=txl.cuda.elect_sync())

                    # dA, and the epilogue's U share (records/cudnn_sm100_gdn2_bprop_f16/plan.md, relays).
                    mk.take(links["da_ready"], inter_stage, at=(inter_stage, inter_phase),
                            owns=sm(inter(inter_stage, 1024), R) + sm(U_S, R))
                    _tcgen_mma_ss(
                        tmem_base + _TMEM_DK_INV,
                        q_decay_trans,
                        inter_da,
                        134579344,
                        m=128,
                        n=16,
                        k_extent=16,
                        a_transpose=True,
                        b_transpose=True,
                    )
                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        _tcgen_mma_ss(
                            tmem_base + _TMEM_DQ,
                            k_inverse_amajor,
                            inter_da,
                            134513808,
                            m=128,
                            n=16,
                            k_extent=16,
                            a_transpose=True,
                            accumulate=True,
                        )
                    with txl.if_(chunk < first_state_chunk), txl.then_():
                        _tcgen_mma_ss(
                            tmem_base + _TMEM_DQ,
                            k_inverse_amajor,
                            inter_da,
                            134513808,
                            m=128,
                            n=16,
                            k_extent=16,
                            a_transpose=True,
                            accumulate=False,
                        )
                    # Without hd no G9: DK_RESTORE goes to CG2 here (records/cudnn_sm100_gdn2_bprop_f16/plan.md).
                    mk.give(links["dq_acc_ready"], 0, at=(0,),
                            owns=tm(TDQ) + tm(TDKR, when=False if use_dstate_in else reverse_index == 0),
                            completion="tcgen05", pred=txl.cuda.elect_sync())
                    mk.give(links["da_done"], inter_stage, at=(inter_stage,), owns=sm(inter(inter_stage, 1024), R),
                            completion="tcgen05", pred=txl.cuda.elect_sync())

                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        # The operand is the dedicated dY tile, so the edge is that
                        # tile's own release rather than the value-gradient staging
                        # buffer's, and it belongs inside this guard.
                        # Explicit phase from the chunk serial, not a cursor: the
                        # wait is guarded while the producer arrives every chunk,
                        # so a cursor would drift.
                        mk.take(links["dy_smem_ready"], 0, at=(0, serial % 2), owns=())
                        _tcgen_mma_ts(
                            tmem_base + _TMEM_DK_DECAY,
                            tmem_base + _TMEM_STATE_INPUT + (serial % 2) * 64,
                            dy_lead,
                            134481040,
                            n=16,
                            k_extent=128,
                        )
                    mk.give(links["state_inp_done"], serial % 2, at=(serial % 2,),
                            owns=tm(state_input(serial % 2), R), completion="tcgen05", pred=txl.cuda.elect_sync())

                    # dM and -dM, and warp 12's DY and U shares (records/cudnn_sm100_gdn2_bprop_f16/plan.md, relays).
                    mk.take(links["dm_ready"], inter_stage, at=(inter_stage, inter_phase),
                            owns=sm(inter(inter_stage, 1536, 1024), R) + sm(DY_S, R) + sm(U_S, R))
                    _tcgen_mma_ss(
                        tmem_base + _TMEM_DK_INV,
                        k_decay_trans,
                        inter_ndm,
                        134579344,
                        m=128,
                        n=16,
                        k_extent=16,
                        a_transpose=True,
                        b_transpose=True,
                        accumulate=True,
                    )
                    mk.give(links["dk_inv_part_acc_ready"], 0, at=(0,), owns=tm(TDKI), completion="tcgen05",
                            pred=txl.cuda.elect_sync())
                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        _tcgen_mma_ss(
                            tmem_base + _TMEM_DK_DECAY,
                            k_inverse_amajor,
                            inter_dm,
                            134513808,
                            m=128,
                            n=16,
                            k_extent=16,
                            a_transpose=True,
                            accumulate=True,
                        )
                    with txl.if_(chunk < first_state_chunk), txl.then_():
                        _tcgen_mma_ss(
                            tmem_base + _TMEM_DK_DECAY,
                            k_inverse_amajor,
                            inter_dm,
                            134513808,
                            m=128,
                            n=16,
                            k_extent=16,
                            a_transpose=True,
                            accumulate=False,
                        )
                    # The epilogue's and warp 12's U shares to CG2, relayed back on DQK_ACC_DONE (records/cudnn_sm100_gdn2_bprop_f16/plan.md, relays).
                    mk.give(links["dk_decay_part_acc_ready"], 0, at=(0,), owns=tm(TDKD) + sm(U_S, R) * 2,
                            completion="tcgen05", pred=txl.cuda.elect_sync())
                    # GDN-2 only: dK_decay consumes plain dY from SMEM, so the
                    # value group must be told before it overwrites the tile.
                    mk.give(links["dy_smem_done"], 0, at=(0,), owns=sm(DY_S, R) * 2, completion="tcgen05",
                            pred=txl.cuda.elect_sync())
                    mk.give(links["dm_done"], inter_stage, at=(inter_stage,),
                            owns=sm(inter(inter_stage, 1536, 1024), R), completion="tcgen05",
                            pred=txl.cuda.elect_sync())
                    # Every share of the decay stage: this warp's, warp 12's and the epilogue's (records/cudnn_sm100_gdn2_bprop_f16/plan.md, relays).
                    mk.give(links["decay_done"], decay_stage, at=(decay_stage,),
                            owns=sm(k_decay(decay_stage), R) * 2 + sm(k_inv(decay_stage), R) * 3
                            + sm(q_decay(decay_stage), R) * 2 + sm(k_restore(decay_stage), R)
                            + sm(diag_stage(decay_stage), R), completion="tcgen05", pred=txl.cuda.elect_sync())
                    mk.give(launcher, tile, owns=tm(SKD) + tm(TU) + tm(TDU))
                    task.__exit__(None, None, None)

                # Only after a row with chunks, as CG1 arrives (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 7).
                with txl.if_(num_chunks > 0), txl.then_(), mk.task("tcgen_row", tile):
                    # DSTATE is next written after the next row's STATE_INP_READY fence (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).
                    mk.take(links["dstate0_acc_stored"], 0, at=(dstate0_consumer.stage, dstate0_consumer.phase),
                            owns=() if use_dstate_in else tm(DSTATE, when=num_chunks > 0))
                    if not use_dstate_in:
                        mk.give(launcher, tile, owns=tm(DSTATE, when=num_chunks > 0))
                    dstate0_consumer.advance()
                txl.assign(serial_base, serial_base + num_chunks)
                sched_consume(sched_consumer, tile)
            _wait_barrier(arena, _BAR_TMEM_DONE, 0, 0)
            txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                txl.cast(tmem_base, "uint32"), txl.uint32(512)
            )
        with epilogue:
            rhs_row = lane % 8 + txl.if_then_else(lane // 16 != 0, 8, 0)
            rhs_col = txl.if_then_else((lane // 8) % 2 != 0, 8, 0)
            lhs_row = lane % 8 + txl.if_then_else((lane // 8) % 2 != 0, 8, 0)
            lhs_col = txl.if_then_else(lane // 8 >= 2, 8, 0)
            store_row = (lane & 7) + txl.if_then_else((lane // 8) & 1 != 0, 8, 0)
            store_col = txl.if_then_else(lane // 8 >= 2, 8, 0)
            store_linear = store_row * 16 + store_col
            store_swizzled = txl.bitwise_xor(
                store_linear,
                txl.shift_left(
                    txl.bitwise_and(txl.shift_right(store_linear, txl.uint32(6)), txl.uint32(1)),
                    txl.uint32(3),
                ),
            )
            row_lo = lane // 4
            row_hi = row_lo + 8
            tile = txl.local_scalar("int32", init=txl.cta_id())
            serial_base = txl.local_scalar("int32", init=txl.int32(0))
            sched_consumer = txl.PipelineState(8, phase=0)
            u_consumer = txl.PipelineState(1, phase=0)
            dq_store = txl.PipelineState(1, phase=0)
            dk_store = txl.PipelineState(1, phase=0)
            dgate_store = txl.PipelineState(1, phase=0)
            db_store = txl.PipelineState(1, phase=0)
            dv_store = txl.PipelineState(2, phase=0)
            dwo_store = txl.PipelineState(2, phase=0)

            def store_pending(
                pend_token,
                pend_writes,
                head,
                desc_dq,
                desc_dk,
                desc_dv,
                desc_dgate,
                desc_db,
                desc_dwo,
            ):
                task = mk.task("store_chunk", (tile, pend_token // 16))
                task.__enter__()
                # The six output boxes of the chunk (clipped to the sequence) and their descriptors: the bulk stores
                # write them until the launch ends, so the task keeps them.
                rows = (txl.min(pend_token, sequence_length), txl.min(pend_token + 16, sequence_length))

                def output(desc, array):
                    word = (txl.cast(array, "int64") * n_desc + batch) * _TENSOR_MAP_WORDS
                    return (W(tensor_map(desc, (0, 128), (head, head + 1), rows)),
                            R(descriptor_workspace[word : word + _TENSOR_MAP_WORDS]))

                mk.take(launcher, tile, owns=output(desc_dq, 7) + output(desc_dk, 8) + output(desc_dv, 9)
                        + output(desc_dgate, 10) + output(desc_dwo, 11) + output(desc_db, 12))
                issue_store = txl.And(pend_writes, _elected() != 0)
                mk.take(links["dq_tmastg_ready"], 0, at=(dq_store.stage, dq_store.phase), owns=sm(DQ_S, R))
                with txl.if_(issue_store), txl.then_():
                    for d_coord in (0, 64):
                        txl.ptx["cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group"](
                            desc_dq,
                            txl.int32(d_coord),
                            txl.cast(head, "int32"),
                            txl.cast(pend_token, "int32"),
                            arena.ptr_to([_SMEM_DQ + d_coord * 32]),
                        )
                    txl.ptx.cp.async_.bulk.commit_group()
                mk.take(links["dk_tmastg_ready"], 0, at=(dk_store.stage, dk_store.phase), owns=sm(DK_S, R))
                with txl.if_(issue_store), txl.then_():
                    for d_coord in (0, 64):
                        txl.ptx["cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group"](
                            desc_dk,
                            txl.int32(d_coord),
                            txl.cast(head, "int32"),
                            txl.cast(pend_token, "int32"),
                            arena.ptr_to([_SMEM_DK + d_coord * 32]),
                        )
                    txl.ptx.cp.async_.bulk.commit_group()
                mk.take(links["dgate_tmastg_ready"], 0, at=(dgate_store.stage, dgate_store.phase),
                        owns=sm(DGATE_S, R))
                with txl.if_(issue_store), txl.then_():
                    for d_coord in (0, 32, 64, 96):
                        txl.ptx["cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group"](
                            desc_dgate,
                            txl.int32(d_coord),
                            txl.cast(head, "int32"),
                            txl.cast(pend_token, "int32"),
                            arena.ptr_to([_SMEM_DGATE + d_coord * 64]),
                        )
                    txl.ptx.cp.async_.bulk.commit_group()
                mk.take(links["db_tmastg_ready"], 0, at=(db_store.stage, db_store.phase), owns=sm(DB_S, R))
                with txl.if_(issue_store), txl.then_():
                    for d_coord in (0, 64):
                        txl.ptx["cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group"](
                            desc_db,
                            txl.int32(d_coord),
                            txl.cast(head, "int32"),
                            txl.cast(pend_token, "int32"),
                            arena.ptr_to([_SMEM_DB + d_coord * 32]),
                        )
                    txl.ptx.cp.async_.bulk.commit_group()
                mk.take(links["dv_tmastg_ready"], dv_store.stage, at=(dv_store.stage, dv_store.phase),
                        owns=sm(ring(_SMEM_DV, dv_store.stage), R))
                with txl.if_(issue_store), txl.then_():
                    for d_coord in (0, 64):
                        txl.ptx["cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group"](
                            desc_dv,
                            txl.int32(d_coord),
                            txl.cast(head, "int32"),
                            txl.cast(pend_token, "int32"),
                            arena.ptr_to(
                                [_SMEM_DV + txl.cast(dv_store.stage, "int32") * 4096 + d_coord * 32]
                            ),
                        )
                    txl.ptx.cp.async_.bulk.commit_group()
                mk.take(links["dwo_tmastg_ready"], dwo_store.stage, at=(dwo_store.stage, dwo_store.phase),
                        owns=sm(ring(_SMEM_DWO, dwo_store.stage), R))
                with txl.if_(issue_store), txl.then_():
                    for d_coord in (0, 64):
                        txl.ptx["cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group"](
                            desc_dwo,
                            txl.int32(d_coord),
                            txl.cast(head, "int32"),
                            txl.cast(pend_token, "int32"),
                            arena.ptr_to(
                                [
                                    _SMEM_DWO
                                    + txl.cast(dwo_store.stage, "int32") * 4096
                                    + d_coord * 32
                                ]
                            ),
                        )
                    txl.ptx.cp.async_.bulk.commit_group()
                # Six staged releases, one staging buffer freed per step.
                txl.ptx.cp.async_.bulk.wait_group.read(5)
                mk.give(links["dq_tmastg_done"], 0, at=(dq_store.stage,), owns=sm(DQ_S, R))
                txl.ptx.cp.async_.bulk.wait_group.read(4)
                mk.give(links["dk_tmastg_done"], 0, at=(dk_store.stage,), owns=sm(DK_S, R))
                txl.ptx.cp.async_.bulk.wait_group.read(3)
                mk.give(links["dgate_tmastg_done"], 0, at=(dgate_store.stage,), owns=sm(DGATE_S, R))
                txl.ptx.cp.async_.bulk.wait_group.read(2)
                mk.give(links["db_tmastg_done"], 0, at=(db_store.stage,), owns=sm(DB_S, R))
                txl.ptx.cp.async_.bulk.wait_group.read(1)
                mk.give(links["dv_tmastg_done"], dv_store.stage, at=(dv_store.stage,),
                        owns=sm(ring(_SMEM_DV, dv_store.stage), R))
                txl.ptx.cp.async_.bulk.wait_group.read(0)
                mk.give(links["dwo_tmastg_done"], dwo_store.stage, at=(dwo_store.stage,),
                        owns=sm(ring(_SMEM_DWO, dwo_store.stage), R))
                task.__exit__(None, None, None)
                dq_store.advance()
                dk_store.advance()
                dgate_store.advance()
                db_store.advance()
                dv_store.advance()
                dwo_store.advance()

            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                batch = item[0]
                head = item[1]
                wstart = item[2]
                wend = item[3]
                cend = item[5]
                sequence_length = item[7] - item[6]
                num_chunks = cend - wstart
                desc_dq = _descriptor_slot(descriptor_workspace, n_desc, 7, batch)
                desc_dk = _descriptor_slot(descriptor_workspace, n_desc, 8, batch)
                desc_dv = _descriptor_slot(descriptor_workspace, n_desc, 9, batch)
                desc_dgate = _descriptor_slot(descriptor_workspace, n_desc, 10, batch)
                desc_dwo = _descriptor_slot(descriptor_workspace, n_desc, 11, batch)
                desc_db = _descriptor_slot(descriptor_workspace, n_desc, 12, batch)
                with txl.if_(_elected()), txl.then_():
                    for desc in (desc_dq, desc_dk, desc_dv, desc_dgate, desc_db, desc_dwo):
                        txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(desc)
                pending_token = txl.local_scalar("int32", init=txl.int32(0))
                pending_writes = txl.local_scalar("bool", init=txl.bool(False))
                with txl.serial(num_chunks, unroll=False) as reverse_index:
                    serial = serial_base + reverse_index
                    chunk = cend - 1 - reverse_index
                    token = chunk * 16
                    raw_stage = serial % 2
                    decay_stage = serial % 2
                    inter_stage = serial % 2

                    task = mk.task("causal", (tile, chunk))
                    task.__enter__()
                    mk.take(links["a_done"], inter_stage, at=(inter_stage, (serial // 2 + 1) & 1),
                            owns=sm(inter(inter_stage, 0)))
                    mk.take(links["q_decay_k_restore_ready"], decay_stage, at=(decay_stage, (serial // 2) & 1),
                            owns=sm(q_decay(decay_stage), R) + sm(k_inv(decay_stage), R))
                    a_acc = txl.alloc_local((8,), "float32")
                    for accum_index in range(8):
                        txl.assign(a_acc[accum_index], txl.float32(0.0))
                    with txl.unroll(8) as key_block:
                        a_frag = txl.alloc_local((4,), "uint32")
                        b_frag = txl.alloc_local((4,), "uint32")
                        a_channel = key_block * 16 + lhs_col
                        b_channel = key_block * 16 + rhs_col
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                            a_frag[0],
                            a_frag[1],
                            a_frag[2],
                            a_frag[3],
                            arena.ptr_to(
                                [_raw_bf16_byte(_SMEM_Q_DECAY, decay_stage, lhs_row, a_channel)]
                            ),
                        )
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                            b_frag[0],
                            b_frag[1],
                            b_frag[2],
                            b_frag[3],
                            arena.ptr_to(
                                [_raw_bf16_byte(_SMEM_K_INV, decay_stage, rhs_row, b_channel)]
                            ),
                        )
                        _mma_m16n16k16(a_acc, a_frag, b_frag)
                    a_words = txl.alloc_local((4,), "uint32")
                    for pair in range(4):
                        row_coord = row_hi if pair * 2 % 4 >= 2 else row_lo
                        for parity in range(2):
                            accum_index = pair * 2 + parity
                            row_coord = row_hi if accum_index % 4 >= 2 else row_lo
                            col_coord = (accum_index // 4) * 8 + 2 * (lane % 4) + (accum_index & 1)
                            txl.assign(
                                a_acc[accum_index],
                                txl.if_then_else(row_coord >= col_coord, a_acc[accum_index], 0.0),
                            )
                        txl.assign(
                            a_words[pair], _pack_bf16_pair(a_acc[pair * 2], a_acc[pair * 2 + 1])
                        )
                    txl.ptx.stmatrix.sync.aligned.m8n8.x4.shared.b16(
                        arena.ptr_to(
                            [_SMEM_INTERMEDIATE + inter_stage * 2560 + store_swizzled * 2]
                        ),
                        *[a_words[i] for i in range(4)],
                    )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    # A, and this warp's Q_DECAY and K_INV shares, which go back with DECAY_DONE (records/cudnn_sm100_gdn2_bprop_f16/plan.md, relays).
                    mk.give(links["a_ready"], inter_stage, at=(inter_stage,),
                            owns=sm(inter(inter_stage, 0)) + sm(q_decay(decay_stage), R) + sm(k_inv(decay_stage), R))

                    # U, and dO relayed from the TCGEN warp through CG1 (records/cudnn_sm100_gdn2_bprop_f16/plan.md, relays).
                    mk.take(links["u_smem_ready"], 0, at=(u_consumer.stage, u_consumer.phase),
                            owns=sm(U_S, R) + sm(ring(_SMEM_DO, raw_stage), R))
                    u_consumer.advance()
                    da_acc = txl.alloc_local((8,), "float32")
                    for accum_index in range(8):
                        txl.assign(da_acc[accum_index], txl.float32(0.0))
                    with txl.unroll(8) as value_block:
                        a_frag = txl.alloc_local((4,), "uint32")
                        b_frag = txl.alloc_local((4,), "uint32")
                        a_channel = value_block * 16 + lhs_col
                        b_channel = value_block * 16 + rhs_col
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                            a_frag[0],
                            a_frag[1],
                            a_frag[2],
                            a_frag[3],
                            arena.ptr_to([_raw_bf16_byte(_SMEM_DO, raw_stage, lhs_row, a_channel)]),
                        )
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                            b_frag[0],
                            b_frag[1],
                            b_frag[2],
                            b_frag[3],
                            arena.ptr_to([_raw_bf16_byte(_SMEM_U, 0, rhs_row, b_channel)]),
                        )
                        _mma_m16n16k16(da_acc, a_frag, b_frag)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["do_done"], raw_stage, at=(raw_stage,), owns=sm(ring(_SMEM_DO, raw_stage), R))
                    mk.take(links["da_done"], inter_stage, at=(inter_stage, (serial // 2 + 1) & 1),
                            owns=sm(inter(inter_stage, 1024)))
                    da_words = txl.alloc_local((4,), "uint32")
                    for pair in range(4):
                        for parity in range(2):
                            accum_index = pair * 2 + parity
                            row_coord = row_hi if accum_index % 4 >= 2 else row_lo
                            col_coord = (accum_index // 4) * 8 + 2 * (lane % 4) + (accum_index & 1)
                            txl.assign(
                                da_acc[accum_index],
                                txl.if_then_else(row_coord >= col_coord, da_acc[accum_index], 0.0),
                            )
                        txl.assign(
                            da_words[pair], _pack_bf16_pair(da_acc[pair * 2], da_acc[pair * 2 + 1])
                        )
                    txl.ptx.stmatrix.sync.aligned.m8n8.x4.shared.b16(
                        arena.ptr_to(
                            [_SMEM_INTERMEDIATE + inter_stage * 2560 + 1024 + store_swizzled * 2]
                        ),
                        *[da_words[i] for i in range(4)],
                    )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    # dA, and this warp's U share, which the TCGEN warp relays (records/cudnn_sm100_gdn2_bprop_f16/plan.md, relays).
                    mk.give(links["da_ready"], inter_stage, at=(inter_stage,),
                            owns=sm(inter(inter_stage, 1024)) + sm(U_S, R))
                    task.__exit__(None, None, None)

                    with txl.if_(reverse_index > 0), txl.then_():
                        store_pending(
                            pending_token,
                            pending_writes,
                            head,
                            desc_dq,
                            desc_dk,
                            desc_dv,
                            desc_dgate,
                            desc_db,
                            desc_dwo,
                        )
                    txl.assign(pending_token, token)
                    txl.assign(pending_writes, chunk < wend)

                with txl.if_(num_chunks > 0), txl.then_():
                    store_pending(
                        pending_token,
                        pending_writes,
                        head,
                        desc_dq,
                        desc_dk,
                        desc_dv,
                        desc_dgate,
                        desc_db,
                        desc_dwo,
                    )
                txl.assign(serial_base, serial_base + num_chunks)
                sched_consume(sched_consumer, tile)
        with cg0:
            txl.ptx.bar.sync(txl.uint32(3), txl.uint32(416))
            tmem_base = txl.local_scalar("int32")
            txl.ptx.ld.volatile.shared.s32(tmem_base, arena.ptr_to([_SMEM_TMEM_MAILBOX]))
            warp_in_group = txl.warp_id_in_role()
            channel = warp_in_group * 32 + lane
            value_channel = (warp % 4) * 32 + lane
            tmem_row = (tmem_base >> 16) + (warp % 4) * 32
            tmem_col = tmem_base & 0xFFFF
            tile = txl.local_scalar("int32", init=txl.cta_id())
            serial_base = txl.local_scalar("int32", init=txl.int32(0))
            sched_consumer = txl.PipelineState(8, phase=0)
            state_consumer = txl.PipelineState(1, phase=0)

            def tq(region, kind=W, when=True):
                """The warp's own 32 TMEM lanes of ``region`` (a warp accesses only its quadrant, PTX 9.7.18.8.1)."""
                return tm(region, kind, when, lanes=(warp_in_group * 32, warp_in_group * 32 + 32))

            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                batch = item[0]
                head = item[1]
                wstart = item[2]
                cend = item[5]
                bos = item[6]
                eos = item[7]
                sequence_length = eos - bos
                num_chunks = cend - wstart
                safe_a = txl.local_scalar("float32", init=txl.float32(1.0))
                safe_bias = txl.local_scalar("float32", init=txl.float32(0.0))
                if safe_gate:
                    with mk.task("cg0_row", tile):
                        mk.take(launcher, tile, owns=(R(a_log[head : head + 1]),
                                                      R(dt_bias[head * 128 : head * 128 + 128])))
                        with txl.if_(num_chunks > 0), txl.then_():
                            a_value = txl.local_scalar("float32")
                            txl.ptx.ld.global_.f32(a_value, a_log.ptr_to([head]))
                            txl.assign(safe_a, _exp2_approx(a_value * txl.float32(1.4426950408889634)))
                            txl.ptx.ld.global_.f32(
                                safe_bias, dt_bias.ptr_to([txl.cast(head, "int64") * 128 + channel])
                            )
                with txl.serial(num_chunks, unroll=False) as reverse_index:
                    serial = serial_base + reverse_index
                    chunk = cend - 1 - reverse_index
                    token_base = chunk * 16
                    raw_stage = serial % 2
                    decay_stage = serial % 2
                    task = mk.task("cg0_chunk", (tile, chunk))
                    task.__enter__()

                    mk.take(links["gate_ready"], raw_stage, at=(raw_stage, (serial // 2) & 1),
                            owns=sm(ring(_SMEM_GATE, raw_stage, 8192)))
                    mk.take(links["q_ready"], raw_stage, at=(raw_stage, (serial // 2) & 1),
                            owns=sm(ring(_SMEM_Q, raw_stage), R))
                    mk.take(links["k_ready"], raw_stage, at=(raw_stage, (serial // 2) & 1),
                            owns=sm(ring(_SMEM_K, raw_stage), R))
                    # GDN-2: the erase gate is a tile now, so this group must wait
                    # for its transfer before folding it into the decayed key.
                    mk.take(links["beta_ready"], raw_stage, at=(raw_stage, (serial // 2) & 1),
                            owns=sm(ring(_SMEM_BETA, raw_stage), R))

                    gate_prefix = txl.alloc_local((16,), "float32")
                    with txl.unroll(16) as row:
                        txl.ptx.ld.shared.f32(
                            gate_prefix[row],
                            arena.ptr_to([_raw_f32_byte(_SMEM_GATE, raw_stage, row, channel)]),
                        )
                    if safe_gate:
                        with txl.unroll(8) as row_pair:
                            row0 = row_pair * 2
                            row1 = row0 + 1
                            gate0 = (
                                _tanh_approx(safe_a * (gate_prefix[row0] + safe_bias) * 0.5) * 0.5
                                + 0.5
                            )
                            gate1 = (
                                _tanh_approx(safe_a * (gate_prefix[row1] + safe_bias) * 0.5) * 0.5
                                + 0.5
                            )
                            if full_tiles:
                                txl.assign(
                                    gate_prefix[row0], txl.float32(-7.213475204444817) * gate0
                                )
                                txl.assign(
                                    gate_prefix[row1], txl.float32(-7.213475204444817) * gate1
                                )
                            else:
                                txl.assign(
                                    gate_prefix[row0],
                                    txl.if_then_else(
                                        token_base + row0 < sequence_length,
                                        txl.float32(-7.213475204444817) * gate0,
                                        txl.float32(0.0),
                                    ),
                                )
                                txl.assign(
                                    gate_prefix[row1],
                                    txl.if_then_else(
                                        token_base + row1 < sequence_length,
                                        txl.float32(-7.213475204444817) * gate1,
                                        txl.float32(0.0),
                                    ),
                                )
                    else:
                        with txl.unroll(16) as row:
                            with txl.if_(token_base + row < sequence_length), txl.then_():
                                txl.assign(
                                    gate_prefix[row],
                                    gate_prefix[row] * txl.float32(1.4426950408889634),
                                )
                            with txl.if_(token_base + row >= sequence_length), txl.then_():
                                txl.assign(gate_prefix[row], txl.float32(0.0))
                    prefix = txl.local_scalar("float32", init=txl.float32(0.0))
                    with txl.unroll(8) as row_pair:
                        row0 = row_pair * 2
                        row1 = row0 + 1
                        prefix0, pair_sum = _fadd2(
                            prefix, gate_prefix[row0], gate_prefix[row0], gate_prefix[row1]
                        )
                        prefix1 = prefix + pair_sum
                        txl.assign(gate_prefix[row0], prefix0)
                        txl.assign(gate_prefix[row1], prefix1)
                        txl.assign(prefix, prefix1)
                    with txl.unroll(16) as row:
                        txl.assign(gate_prefix[row], _exp2_approx(gate_prefix[row]))

                    # The decay stage; this lane's diagonal row from the launch at the stage's first use (records/cudnn_sm100_gdn2_bprop_f16/plan.md).
                    mk.take(links["decay_done"], decay_stage, at=(decay_stage, (serial // 2 + 1) & 1),
                            owns=sm(k_decay(decay_stage)) + sm(k_inv(decay_stage)) + sm(q_decay(decay_stage))
                            + sm(k_restore(decay_stage)) + (diag_row(decay_stage, channel, W, serial >= 2),))
                    mk.take(launcher, tile, owns=diag_row(decay_stage, channel, W, serial < 2))
                    with txl.unroll(16) as row:
                        txl.ptx.st.shared.f32(
                            arena.ptr_to([_raw_f32_byte(_SMEM_GATE, raw_stage, row, channel)]),
                            gate_prefix[row],
                        )
                    diagonal_block = channel // 16
                    diagonal_coord = channel % 16
                    diagonal_linear = diagonal_block * 256 + diagonal_coord * 16 + diagonal_coord
                    diagonal_swizzled = txl.bitwise_xor(
                        diagonal_linear,
                        txl.shift_left(
                            txl.bitwise_and(
                                txl.shift_right(diagonal_linear, txl.uint32(6)), txl.uint32(1)
                            ),
                            txl.uint32(3),
                        ),
                    )
                    txl.ptx.st.shared.b16(
                        arena.ptr_to([_SMEM_DIAG + decay_stage * 4096 + diagonal_swizzled * 2]),
                        txl.reinterpret(txl.cast(gate_prefix[15], "bfloat16"), ty="uint16"),
                    )

                    qk_stage = serial % 4
                    mk.take(links["qk_raw_done"], qk_stage, at=(qk_stage, (serial // 4 + 1) & 1),
                            owns=tq(q_raw(qk_stage)) + tq(k_raw(qk_stage))
                            + (sm(norm(qk_stage)) if l2norm else ()))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    q_words = txl.alloc_local((8,), "uint32")
                    k_words = txl.alloc_local((8,), "uint32")
                    raw_segment = channel // 64
                    raw_channel = channel % 64
                    # Issue the whole raw Q/K fragment before packing any of it:
                    # packed a pair at a time, each pack sits one instruction
                    # behind its own two loads.
                    q_lo_stage = txl.alloc_local((8,), "uint16")
                    q_hi_stage = txl.alloc_local((8,), "uint16")
                    k_lo_stage = txl.alloc_local((8,), "uint16")
                    k_hi_stage = txl.alloc_local((8,), "uint16")
                    with txl.unroll(8) as pair:
                        txl.ptx.ld.shared.b16(
                            q_lo_stage[pair],
                            arena.ptr_to([_raw_bf16_byte(_SMEM_Q, raw_stage, pair * 2, channel)]),
                        )
                        txl.ptx.ld.shared.b16(
                            q_hi_stage[pair],
                            arena.ptr_to(
                                [_raw_bf16_byte(_SMEM_Q, raw_stage, pair * 2 + 1, channel)]
                            ),
                        )
                        txl.ptx.ld.shared.b16(
                            k_lo_stage[pair],
                            arena.ptr_to([_raw_bf16_byte(_SMEM_K, raw_stage, pair * 2, channel)]),
                        )
                        txl.ptx.ld.shared.b16(
                            k_hi_stage[pair],
                            arena.ptr_to(
                                [_raw_bf16_byte(_SMEM_K, raw_stage, pair * 2 + 1, channel)]
                            ),
                        )
                    with txl.unroll(8) as pair:
                        txl.assign(
                            q_words[pair],
                            txl.bitwise_or(
                                txl.cast(q_lo_stage[pair], "uint32"),
                                txl.shift_left(
                                    txl.cast(q_hi_stage[pair], "uint32"), txl.uint32(16)
                                ),
                            ),
                        )
                        txl.assign(
                            k_words[pair],
                            txl.bitwise_or(
                                txl.cast(k_lo_stage[pair], "uint32"),
                                txl.shift_left(
                                    txl.cast(k_hi_stage[pair], "uint32"), txl.uint32(16)
                                ),
                            ),
                        )
                    q_tmem = (
                        tmem_col
                        + _TMEM_Q_RAW
                        + qk_stage * 8
                        + txl.shift_left(tmem_row, txl.int32(16))
                    )
                    k_tmem = (
                        tmem_col
                        + _TMEM_K_RAW
                        + qk_stage * 8
                        + txl.shift_left(tmem_row, txl.int32(16))
                    )
                    txl.ptx["tcgen05.st.sync.aligned.32x32b.x8.b32"](
                        txl.cast(q_tmem, "uint32"), *[q_words[i] for i in range(8)]
                    )
                    txl.ptx["tcgen05.st.sync.aligned.32x32b.x8.b32"](
                        txl.cast(k_tmem, "uint32"), *[k_words[i] for i in range(8)]
                    )
                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    # The raw Q/K stores completed (wait above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["qk_raw_ready"], qk_stage, at=(qk_stage,),
                            owns=tq(q_raw(qk_stage)) + tq(k_raw(qk_stage)))
                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(128))

                    row_group_start = warp_in_group * 4
                    row_in_group = lane // 8
                    lane_in_group = lane % 8
                    decay_row = row_group_start + row_in_group
                    raw_q = txl.alloc_local((16,), "float32")
                    raw_k = txl.alloc_local((16,), "float32")
                    qk0_lo = txl.local_scalar("float32", init=_opaque_f32_zero())
                    qk0_hi = txl.local_scalar("float32", init=_opaque_f32_zero())
                    qk1_lo = txl.local_scalar("float32", init=_opaque_f32_zero())
                    qk1_hi = txl.local_scalar("float32", init=_opaque_f32_zero())
                    with txl.unroll(2) as half:
                        dim_base = half * 64 + lane_in_group * 8
                        q_fragment = txl.alloc_local((4,), "uint32")
                        k_fragment = txl.alloc_local((4,), "uint32")
                        txl.ptx.ld.shared.v4.b32(
                            q_fragment[0],
                            q_fragment[1],
                            q_fragment[2],
                            q_fragment[3],
                            arena.ptr_to([_raw_bf16_byte(_SMEM_Q, raw_stage, decay_row, dim_base)]),
                        )
                        txl.ptx.ld.shared.v4.b32(
                            k_fragment[0],
                            k_fragment[1],
                            k_fragment[2],
                            k_fragment[3],
                            arena.ptr_to([_raw_bf16_byte(_SMEM_K, raw_stage, decay_row, dim_base)]),
                        )
                        with txl.unroll(8) as dim_offset:
                            shift = txl.cast((dim_offset % 2) * 16, "uint32")
                            q_word = txl.shift_right(q_fragment[dim_offset // 2], shift)
                            k_word = txl.shift_right(k_fragment[dim_offset // 2], shift)
                            q_bits = txl.cast(q_word, "uint16")
                            k_bits = txl.cast(k_word, "uint16")
                            txl.ptx.cvt.f32.bf16(raw_q[half * 8 + dim_offset], q_bits)
                            txl.ptx.cvt.f32.bf16(raw_k[half * 8 + dim_offset], k_bits)
                            if l2norm:
                                if dim_offset % 2 == 0:
                                    next_q, next_k = _ffma2(
                                        raw_q[half * 8 + dim_offset],
                                        raw_k[half * 8 + dim_offset],
                                        raw_q[half * 8 + dim_offset],
                                        raw_k[half * 8 + dim_offset],
                                        qk0_lo,
                                        qk0_hi,
                                    )
                                    txl.assign(qk0_lo, next_q)
                                    txl.assign(qk0_hi, next_k)
                                else:
                                    next_q, next_k = _ffma2(
                                        raw_q[half * 8 + dim_offset],
                                        raw_k[half * 8 + dim_offset],
                                        raw_q[half * 8 + dim_offset],
                                        raw_k[half * 8 + dim_offset],
                                        qk1_lo,
                                        qk1_hi,
                                    )
                                    txl.assign(qk1_lo, next_q)
                                    txl.assign(qk1_hi, next_k)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["q_done"], raw_stage, at=(raw_stage,), owns=sm(ring(_SMEM_Q, raw_stage), R))
                    mk.give(links["k_done"], raw_stage, at=(raw_stage,), owns=sm(ring(_SMEM_K, raw_stage), R))
                    # beta_done carries CG0 + CG2 = 256: both groups read the tile.
                    # This group still reads beta below: its share goes to CG2 with K_DECAY_INV_READY (records/cudnn_sm100_gdn2_bprop_f16/plan.md).
                    mk.give(links["beta_done"], raw_stage, at=(raw_stage,), owns=())

                    q_inv_norm = txl.local_scalar("float32", init=txl.float32(1.0))
                    k_inv_norm = txl.local_scalar("float32", init=txl.float32(1.0))
                    if l2norm:
                        q_sum = txl.local_scalar("float32", init=qk0_lo + qk1_lo)
                        k_sum = txl.local_scalar("float32", init=qk0_hi + qk1_hi)
                        for delta in (4, 2, 1):
                            txl.assign(q_sum, q_sum + _shuffle_xor_f32(q_sum, delta))
                            txl.assign(k_sum, k_sum + _shuffle_xor_f32(k_sum, delta))
                        txl.assign(q_inv_norm, _rsqrt_approx(txl.max(q_sum, 1.0e-24)))
                        txl.assign(k_inv_norm, _rsqrt_approx(txl.max(k_sum, 1.0e-24)))
                        with txl.if_(lane_in_group == 0), txl.then_():
                            txl.ptx.st.shared.f32(
                                arena.ptr_to([_SMEM_NORM + (qk_stage * 32 + decay_row) * 4]),
                                q_inv_norm,
                            )
                            txl.ptx.st.shared.f32(
                                arena.ptr_to([_SMEM_NORM + (qk_stage * 32 + 16 + decay_row) * 4]),
                                k_inv_norm,
                            )
                    q_scale = q_inv_norm * scale

                    exp_g = txl.alloc_local((16,), "float32")
                    exp_last = txl.alloc_local((16,), "float32")
                    with txl.unroll(2) as half:
                        dim_base = half * 64 + lane_in_group * 8
                        with txl.unroll(2) as group:
                            fragment_base = half * 8 + group * 4
                            txl.ptx.ld.shared.v4.f32(
                                exp_g[fragment_base],
                                exp_g[fragment_base + 1],
                                exp_g[fragment_base + 2],
                                exp_g[fragment_base + 3],
                                arena.ptr_to(
                                    [
                                        _raw_f32_byte(
                                            _SMEM_GATE, raw_stage, decay_row, dim_base + group * 4
                                        )
                                    ]
                                ),
                            )
                            txl.ptx.ld.shared.v4.f32(
                                exp_last[fragment_base],
                                exp_last[fragment_base + 1],
                                exp_last[fragment_base + 2],
                                exp_last[fragment_base + 3],
                                arena.ptr_to(
                                    [_raw_f32_byte(_SMEM_GATE, raw_stage, 15, dim_base + group * 4)]
                                ),
                            )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    # The gate stage goes to CG2 with K_DECAY_INV_READY, and back from it on this barrier (records/cudnn_sm100_gdn2_bprop_f16/plan.md).
                    mk.give(links["gate_done"], raw_stage, at=(raw_stage,), owns=())

                    k_inverse_words = txl.alloc_local((8,), "uint32")
                    with txl.unroll(2) as half:
                        dim_base = half * 64 + lane_in_group * 8
                        decay_words = txl.alloc_local((4,), "uint32")
                        # The per-key erase gate arrives as a [BT, DK] tile and is
                        # folded into K_decay only; K_inv stays ungated.  Read it
                        # exactly like raw K: one vector load over this lane's eight
                        # channels, then unpacked by half-word shift.
                        raw_beta = txl.alloc_local((8,), "float32")
                        beta_fragment = txl.alloc_local((4,), "uint32")
                        txl.ptx.ld.shared.v4.b32(
                            beta_fragment[0],
                            beta_fragment[1],
                            beta_fragment[2],
                            beta_fragment[3],
                            arena.ptr_to(
                                [_raw_bf16_byte(_SMEM_BETA, raw_stage, decay_row, dim_base)]
                            ),
                        )
                        with txl.unroll(8) as beta_offset:
                            beta_shift = txl.cast((beta_offset % 2) * 16, "uint32")
                            beta_word = txl.shift_right(beta_fragment[beta_offset // 2], beta_shift)
                            txl.ptx.cvt.f32.bf16(
                                raw_beta[beta_offset], txl.cast(beta_word, "uint16")
                            )
                            if beta_sigmoid:
                                # The tile holds logits in this mode; the gate is
                                # sigmoid(beta) rounded through the I/O dtype, and
                                # every consumer must see the same rounded value.
                                txl.assign(
                                    raw_beta[beta_offset],
                                    _tanh_approx(raw_beta[beta_offset] * 0.5) * 0.5 + 0.5,
                                )
                                txl.assign(
                                    raw_beta[beta_offset],
                                    txl.cast(
                                        txl.cast(raw_beta[beta_offset], "bfloat16"), "float32"
                                    ),
                                )
                        with txl.unroll(4) as pair:
                            reg = half * 8 + pair * 2
                            k0, k1 = _fmul2(raw_k[reg], raw_k[reg + 1], k_inv_norm, k_inv_norm)
                            k_pair = _pack_bf16_pair(k0, k1)
                            beta0, beta1 = _fmul2(
                                k0, k1, raw_beta[pair * 2], raw_beta[pair * 2 + 1]
                            )
                            k_beta_pair = _pack_bf16_pair(beta0, beta1)
                            exp_pair = _pack_bf16_pair(exp_g[reg], exp_g[reg + 1])
                            inverse_pair = _pack_bf16_pair(
                                _rcp_approx(exp_g[reg]), _rcp_approx(exp_g[reg + 1])
                            )
                            txl.ptx.mul.bf16x2(decay_words[pair], k_beta_pair, exp_pair)
                            txl.ptx.mul.bf16x2(
                                k_inverse_words[half * 4 + pair], k_pair, inverse_pair
                            )
                        operand_byte = _raw_bf16_byte(
                            _SMEM_K_DECAY, decay_stage, decay_row, dim_base
                        )
                        txl.ptx.st.shared.v4.b32(
                            arena.ptr_to([operand_byte]),
                            decay_words[0],
                            decay_words[1],
                            decay_words[2],
                            decay_words[3],
                        )
                        txl.ptx.st.shared.v4.b32(
                            arena.ptr_to(
                                [_raw_bf16_byte(_SMEM_K_INV, decay_stage, decay_row, dim_base)]
                            ),
                            k_inverse_words[half * 4],
                            k_inverse_words[half * 4 + 1],
                            k_inverse_words[half * 4 + 2],
                            k_inverse_words[half * 4 + 3],
                        )
                    # K_INV goes to warp 12 and the TCGEN warp now and to the epilogue with Q_DECAY_K_RESTORE_READY:
                    # each lane's pieces back through the launch as two read shares (no instruction; records/cudnn_sm100_gdn2_bprop_f16/plan.md, forks).
                    mk.give(launcher, tile, owns=k_inv_pieces(decay_stage, decay_row, lane_in_group, W))
                    mk.take(launcher, tile, owns=k_inv_pieces(decay_stage, decay_row, lane_in_group, R) * 2)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["k_decay_inv_ready"], decay_stage, at=(decay_stage,),
                            owns=sm(k_decay(decay_stage)) + k_inv_pieces(decay_stage, decay_row, lane_in_group, R)
                            + sm(ring(_SMEM_GATE, raw_stage, 8192)) + sm(ring(_SMEM_BETA, raw_stage), R)
                            + (sm(norm(qk_stage)) if l2norm else ()))

                    with txl.unroll(2) as half:
                        dim_base = half * 64 + lane_in_group * 8
                        q_decay_words = txl.alloc_local((4,), "uint32")
                        restore_words = txl.alloc_local((4,), "uint32")
                        with txl.unroll(4) as pair:
                            reg = half * 8 + pair * 2
                            q0, q1 = _fmul2(raw_q[reg], raw_q[reg + 1], q_scale, q_scale)
                            q_pair = _pack_bf16_pair(q0, q1)
                            exp_pair = _pack_bf16_pair(exp_g[reg], exp_g[reg + 1])
                            txl.ptx.mul.bf16x2(q_decay_words[pair], q_pair, exp_pair)
                            last_pair = _pack_bf16_pair(exp_last[reg], exp_last[reg + 1])
                            txl.ptx.mul.bf16x2(
                                restore_words[pair], k_inverse_words[half * 4 + pair], last_pair
                            )
                        txl.ptx.st.shared.v4.b32(
                            arena.ptr_to(
                                [_raw_bf16_byte(_SMEM_Q_DECAY, decay_stage, decay_row, dim_base)]
                            ),
                            q_decay_words[0],
                            q_decay_words[1],
                            q_decay_words[2],
                            q_decay_words[3],
                        )
                        txl.ptx.st.shared.v4.b32(
                            arena.ptr_to(
                                [_raw_bf16_byte(_SMEM_K_RESTORE, decay_stage, decay_row, dim_base)]
                            ),
                            restore_words[0],
                            restore_words[1],
                            restore_words[2],
                            restore_words[3],
                        )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["q_decay_k_restore_ready"], decay_stage, at=(decay_stage,),
                            owns=sm(q_decay(decay_stage)) + sm(k_restore(decay_stage))
                            + k_inv_pieces(decay_stage, decay_row, lane_in_group, R)
                            + (diag_row(decay_stage, channel),))

                    # STATE_INPUT's two readers, the TCGEN warp's share then CG2's, joined through the launch
                    # (records/cudnn_sm100_gdn2_bprop_f16/plan.md, rejoins).
                    mk.take(links["state_inp_done"], serial % 2, at=(serial % 2, (serial // 2 + 1) & 1),
                            owns=tq(state_input(serial % 2), R))
                    mk.give(launcher, tile, owns=tq(state_input(serial % 2), R))
                    mk.take(links["state_inp_cg2_done"], serial % 2, at=(serial % 2, (serial // 2 + 1) & 1),
                            owns=tq(state_input(serial % 2), R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    mk.give(launcher, tile, owns=tq(state_input(serial % 2), R))
                    mk.take(launcher, tile, owns=tq(state_input(serial % 2)))
                    first_state_chunk = 0 if use_initial_state else 1
                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        mk.take(links["state_ready"], state_consumer.stage,
                                at=(state_consumer.stage, state_consumer.phase), owns=sm(STATE_S, R))
                        with txl.unroll(2) as value_segment:
                            with txl.unroll(8) as value_group:
                                state_words = txl.alloc_local((4,), "uint32")
                                with txl.unroll(4) as pair:
                                    lo_bits = txl.local_scalar("uint16")
                                    hi_bits = txl.local_scalar("uint16")
                                    key_lo = value_segment * 64 + value_group * 8 + pair * 2
                                    key_hi = key_lo + 1
                                    txl.ptx.ld.shared.b16(
                                        lo_bits,
                                        arena.ptr_to(
                                            [
                                                _SMEM_STATE
                                                + (
                                                    (value_channel // 64) * 8192
                                                    + key_lo * 64
                                                    + _swizzle_xor_128b(
                                                        key_lo, value_channel % 64, 2
                                                    )
                                                )
                                                * 2
                                            ]
                                        ),
                                    )
                                    txl.ptx.ld.shared.b16(
                                        hi_bits,
                                        arena.ptr_to(
                                            [
                                                _SMEM_STATE
                                                + (
                                                    (value_channel // 64) * 8192
                                                    + key_hi * 64
                                                    + _swizzle_xor_128b(
                                                        key_hi, value_channel % 64, 2
                                                    )
                                                )
                                                * 2
                                            ]
                                        ),
                                    )
                                    txl.assign(
                                        state_words[pair],
                                        txl.bitwise_or(
                                            txl.cast(lo_bits, "uint32"),
                                            txl.shift_left(
                                                txl.cast(hi_bits, "uint32"), txl.uint32(16)
                                            ),
                                        ),
                                    )
                                state_tmem = (
                                    tmem_col
                                    + _TMEM_STATE_INPUT
                                    + (serial % 2) * 64
                                    + value_segment * 32
                                    + value_group * 4
                                    + txl.shift_left(tmem_row, txl.int32(16))
                                )
                                txl.ptx["tcgen05.st.sync.aligned.32x32b.x4.b32"](
                                    txl.cast(state_tmem, "uint32"),
                                    state_words[0],
                                    state_words[1],
                                    state_words[2],
                                    state_words[3],
                                )
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                        # The state stores completed (wait above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["state_cg0_done"], state_consumer.stage, at=(state_consumer.stage,),
                                owns=sm(STATE_S, R))
                        state_consumer.advance()
                    mk.give(links["state_inp_ready"], serial % 2, at=(serial % 2,), owns=tq(state_input(serial % 2)))
                    task.__exit__(None, None, None)

                txl.assign(serial_base, serial_base + num_chunks)
                sched_consume(sched_consumer, tile)
        with cg2:
            txl.ptx.bar.sync(txl.uint32(3), txl.uint32(416))
            tmem_base = txl.local_scalar("int32")
            txl.ptx.ld.volatile.shared.s32(tmem_base, arena.ptr_to([_SMEM_TMEM_MAILBOX]))
            tmem_col = tmem_base & 0xFFFF
            tmem_alloc_row = tmem_base >> 16
            warp_in_group = txl.warp_id_in_role()
            subpartition = warp % 4
            channel = subpartition * 32 + lane
            tmem_row = tmem_alloc_row + subpartition * 32
            tile = txl.local_scalar("int32", init=txl.cta_id())
            serial_base = txl.local_scalar("int32", init=txl.int32(0))
            sched_consumer = txl.PipelineState(8, phase=0)
            dq_consumer = txl.PipelineState(1, phase=0)
            dk_decay_consumer = txl.PipelineState(1, phase=0)
            dk_inverse_consumer = txl.PipelineState(1, phase=0)
            dk_restore_consumer = txl.PipelineState(1, phase=0)
            dstate_smem_consumer = txl.PipelineState(1, phase=0)

            def tq(region, kind=W, when=True):
                """The warp's own 32 TMEM lanes of ``region`` (a warp accesses only its quadrant, PTX 9.7.18.8.1)."""
                return tm(region, kind, when, lanes=(subpartition * 32, subpartition * 32 + 32))

            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                wstart = item[2]
                wend = item[3]
                cend = item[5]
                num_chunks = cend - wstart
                with txl.serial(num_chunks, unroll=False) as reverse_index:
                    serial = serial_base + reverse_index
                    chunk = cend - 1 - reverse_index
                    raw_stage = serial % 2
                    decay_stage = serial % 2
                    has_dstate = reverse_index > 0
                    if use_dstate_in:
                        has_dstate = txl.bool(True)
                    hd = True if use_dstate_in else reverse_index > 0
                    task = mk.task("cg2_chunk", (tile, chunk))
                    task.__enter__()
                    if l2norm:
                        # The cross-warp reduction scratch, kept between chunks (records/cudnn_sm100_gdn2_bprop_f16/plan.md).
                        mk.take(launcher, tile, owns=sm(RED1_S))

                    # The gate stage (CG0 is done with it), CG0's beta share and the chunk's norms (records/cudnn_sm100_gdn2_bprop_f16/plan.md, relays).
                    mk.take(links["k_decay_inv_ready"], decay_stage, at=(decay_stage, (serial // 2) & 1),
                            owns=sm(ring(_SMEM_GATE, raw_stage, 8192)) + sm(ring(_SMEM_BETA, raw_stage), R)
                            + (sm(norm(serial % 4), R) if l2norm else ()))
                    gate_decay = txl.alloc_local((16,), "float32")
                    with txl.unroll(16) as token:
                        txl.ptx.ld.shared.f32(
                            gate_decay[token],
                            arena.ptr_to([_raw_f32_byte(_SMEM_GATE, raw_stage, token, channel)]),
                        )
                    gate_last = gate_decay[15]
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["gate_done"], raw_stage, at=(raw_stage,), owns=sm(ring(_SMEM_GATE, raw_stage, 8192)))

                    qk_stage = serial % 4
                    qraw_col = tmem_col + _TMEM_Q_RAW + qk_stage * 8
                    kraw_col = tmem_col + _TMEM_K_RAW + qk_stage * 8
                    # Fenced with STATE_INP_READY's take right after it (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).
                    mk.take(links["qk_raw_ready"], qk_stage, at=(qk_stage, (serial // 4) & 1),
                            owns=tq(q_raw(qk_stage), R) + tq(k_raw(qk_stage), R))

                    dgate_last = txl.local_scalar("float32", init=txl.float32(0.0))
                    mk.take(links["state_inp_ready"], serial % 2, at=(serial % 2, (serial // 2) & 1),
                            owns=tq(state_input(serial % 2), R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    with txl.if_(has_dstate), txl.then_():
                        mk.take(links["dstate_smem_ready"], 0,
                                at=(dstate_smem_consumer.stage, dstate_smem_consumer.phase),
                                owns=sm(DSTATE_S, R))
                        dstate_smem_consumer.advance()
                        with txl.unroll(2) as value_plane:
                            with txl.unroll(2) as row_half:
                                state_words = txl.alloc_local((16,), "uint32")
                                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x16.b32"](
                                    *[state_words[i] for i in range(16)],
                                    txl.cast(
                                        tmem_col
                                        + _TMEM_STATE_INPUT
                                        + (serial % 2) * 64
                                        + value_plane * 32
                                        + row_half * 16
                                        + txl.shift_left(tmem_row, txl.int32(16)),
                                        "uint32",
                                    ),
                                )
                                txl.ptx.tcgen05.wait__ld.sync.aligned()
                                hacc = txl.alloc_local((8,), "float32")
                                for accum_slot in range(8):
                                    txl.assign(hacc[accum_slot], _opaque_f32_zero())
                                with txl.unroll(16) as pair:
                                    state_lo = txl.cast(state_words[pair], "uint16")
                                    state_hi = txl.cast(
                                        txl.shift_right(state_words[pair], txl.uint32(16)), "uint16"
                                    )
                                    value0 = value_plane * 64 + row_half * 32 + pair * 2
                                    h0_bits = txl.local_scalar("uint16")
                                    h1_bits = txl.local_scalar("uint16")
                                    txl.ptx.ld.shared.b16(
                                        h0_bits,
                                        arena.ptr_to(
                                            [
                                                _SMEM_DSTATE
                                                + (
                                                    (channel // 64) * 8192
                                                    + value0 * 64
                                                    + _swizzle_xor_128b(value0, channel % 64, 2)
                                                )
                                                * 2
                                            ]
                                        ),
                                    )
                                    txl.ptx.ld.shared.b16(
                                        h1_bits,
                                        arena.ptr_to(
                                            [
                                                _SMEM_DSTATE
                                                + (
                                                    (channel // 64) * 8192
                                                    + (value0 + 1) * 64
                                                    + _swizzle_xor_128b(value0 + 1, channel % 64, 2)
                                                )
                                                * 2
                                            ]
                                        ),
                                    )
                                    accum_lo = (2 * pair) % 8
                                    accum_hi = (2 * pair + 1) % 8
                                    next_lo = txl.local_scalar("float32")
                                    next_hi = txl.local_scalar("float32")
                                    txl.ptx.fma.rn.f32.bf16(
                                        next_lo, h0_bits, state_lo, hacc[accum_lo]
                                    )
                                    txl.ptx.fma.rn.f32.bf16(
                                        next_hi, h1_bits, state_hi, hacc[accum_hi]
                                    )
                                    txl.assign(hacc[accum_lo], next_lo)
                                    txl.assign(hacc[accum_hi], next_hi)
                                pa0, pb0 = _fadd2(hacc[0], hacc[2], hacc[4], hacc[6])
                                pa1, pb1 = _fadd2(hacc[1], hacc[3], hacc[5], hacc[7])
                                part_a, part_b = _fadd2(pa0, pb0, pa1, pb1)
                                # Bracketed: the source adds the two partials to each
                                # other before folding, and the order is contractual.
                                txl.assign(dgate_last, dgate_last + (part_a + part_b))
                        mk.give(links["dstate_smem_cg2_done"], 0, at=(0,), owns=sm(DSTATE_S, R))
                    # The STATE_INPUT loads completed (waits above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["state_inp_cg2_done"], serial % 2, at=(serial % 2,),
                            owns=tq(state_input(serial % 2), R))

                    dq_values = txl.alloc_local((16,), "float32")
                    dk_values = txl.alloc_local((16,), "float32")
                    dgate_values = txl.alloc_local((16,), "float32")
                    last_dot = txl.alloc_local((4,), "float32")
                    for slot in range(4):
                        txl.assign(last_dot[slot], _opaque_f32_zero())
                    for token in range(16):
                        txl.assign(dk_values[token], txl.float32(0.0))

                    # One reciprocal per token, shared by the restore path and the
                    # inverse drain below.  has_dstate is a runtime predicate, so
                    # its two consumers sit in different basic blocks and the
                    # compiler cannot common the divides itself; issuing them as
                    # one pass also keeps each MUFU off its consumer's critical
                    # path.
                    rcp_gate = txl.alloc_local((16,), "float32")
                    with txl.unroll(16) as token:
                        txl.assign(rcp_gate[token], _rcp_approx(gate_decay[token]))

                    with txl.if_(has_dstate), txl.then_():
                        mk.take(links["dk_restore_part_acc_ready"], 0,
                                at=(dk_restore_consumer.stage, dk_restore_consumer.phase), owns=tq(TDKR))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        dk_restore_consumer.advance()
                        restore = txl.alloc_local((16,), "float32")
                        kraw = txl.alloc_local((8,), "uint32")
                        txl.ptx["tcgen05.ld.sync.aligned.32x32b.x16.b32"](
                            *[restore[i] for i in range(16)],
                            txl.cast(
                                tmem_col
                                + _TMEM_DK_RESTORE
                                + txl.shift_left(tmem_row, txl.int32(16)),
                                "uint32",
                            ),
                        )
                        txl.ptx["tcgen05.ld.sync.aligned.32x32b.x8.b32"](
                            *[kraw[i] for i in range(8)],
                            txl.cast(kraw_col + txl.shift_left(tmem_row, txl.int32(16)), "uint32"),
                        )
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        with txl.unroll(16) as token:
                            txl.assign(
                                dk_values[token], gate_last * rcp_gate[token] * restore[token]
                            )
                            k_lo = txl.local_scalar("float32")
                            k_hi = txl.local_scalar("float32")
                            _unpack_bf16_pair(kraw[token // 2], k_lo, k_hi)
                            k_value = txl.local_scalar("float32")
                            txl.assign(k_value, txl.if_then_else(token % 2 == 0, k_lo, k_hi))
                            if l2norm:
                                k_norm = txl.local_scalar("float32")
                                txl.ptx.ld.shared.f32(
                                    k_norm,
                                    arena.ptr_to([_SMEM_NORM + (qk_stage * 32 + 16 + token) * 4]),
                                )
                                txl.assign(k_value, k_value * k_norm)
                            txl.assign(
                                last_dot[token % 4],
                                last_dot[token % 4] + k_value * dk_values[token],
                            )

                    mk.take(links["dq_acc_ready"], 0, at=(dq_consumer.stage, dq_consumer.phase),
                            owns=tq(TDQ) + tq(TDKR, when=False if use_dstate_in else reverse_index == 0))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dq_consumer.advance()
                    dq_acc = txl.alloc_local((16,), "float32")
                    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x16.b32"](
                        *[dq_acc[i] for i in range(16)],
                        txl.cast(
                            tmem_col + _TMEM_DQ + txl.shift_left(tmem_row, txl.int32(16)), "uint32"
                        ),
                    )
                    with txl.unroll(8) as pair:
                        token = pair * 2
                        scaled_lo, scaled_hi = _fmul2(
                            gate_decay[token], gate_decay[token + 1], scale, scale
                        )
                        dq_lo, dq_hi = _fmul2(
                            scaled_lo, scaled_hi, dq_acc[token], dq_acc[token + 1]
                        )
                        txl.assign(dq_values[token], dq_lo)
                        txl.assign(dq_values[token + 1], dq_hi)

                    mk.take(links["dk_inv_part_acc_ready"], 0,
                            at=(dk_inverse_consumer.stage, dk_inverse_consumer.phase), owns=tq(TDKI))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dk_inverse_consumer.advance()
                    inverse = txl.alloc_local((16,), "float32")
                    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x16.b32"](
                        *[inverse[i] for i in range(16)],
                        txl.cast(
                            tmem_col + _TMEM_DK_INV + txl.shift_left(tmem_row, txl.int32(16)),
                            "uint32",
                        ),
                    )
                    with txl.unroll(16) as token:
                        txl.assign(
                            dk_values[token], dk_values[token] + inverse[token] * rcp_gate[token]
                        )

                    mk.take(links["dk_decay_part_acc_ready"], 0,
                            at=(dk_decay_consumer.stage, dk_decay_consumer.phase), owns=tq(TDKD) + sm(U_S, R) * 2)
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dk_decay_consumer.advance()
                    decay = txl.alloc_local((16,), "float32")
                    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x16.b32"](
                        *[decay[i] for i in range(16)],
                        txl.cast(
                            tmem_col + _TMEM_DK_DECAY + txl.shift_left(tmem_row, txl.int32(16)),
                            "uint32",
                        ),
                    )
                    # GDN-2 seeds BOTH dBeta and dGate from the dK_decay drain:
                    # dBeta is per key channel (k_n * dk_decay), and dGate takes the
                    # Beta-weighted share of the same product.  This group is the
                    # erase gate's second reader, which is why its ready barrier
                    # carries two compute groups' worth of arrivals.
                    mk.take(links["beta_ready"], raw_stage, at=(raw_stage, (serial // 2) & 1),
                            owns=sm(ring(_SMEM_BETA, raw_stage), R))
                    kd_words = txl.alloc_local((8,), "uint32")
                    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x8.b32"](
                        *[kd_words[i] for i in range(8)],
                        txl.cast(kraw_col + txl.shift_left(tmem_row, txl.int32(16)), "uint32"),
                    )
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    db_values = txl.alloc_local((16,), "float32")
                    beta_self = txl.alloc_local((16,), "float32")
                    # Issue the whole erase-gate fragment before converting any of
                    # it: one scalar load per token feeding its own cvt leaves the
                    # convert one instruction behind the load, and the resulting
                    # short-scoreboard stalls are the drain group's largest.
                    beta_bits_stage = txl.alloc_local((16,), "uint16")
                    with txl.unroll(16) as token:
                        txl.ptx.ld.shared.b16(
                            beta_bits_stage[token],
                            arena.ptr_to([_raw_bf16_byte(_SMEM_BETA, raw_stage, token, channel)]),
                        )
                    with txl.unroll(16) as token:
                        txl.ptx.cvt.f32.bf16(beta_self[token], beta_bits_stage[token])
                    if beta_sigmoid:
                        with txl.unroll(16) as token:
                            txl.assign(
                                beta_self[token], _tanh_approx(beta_self[token] * 0.5) * 0.5 + 0.5
                            )
                        # The source rounds sigmoid(beta) through the io dtype
                        # before using it, and the gradient depends on that.
                        with txl.unroll(16) as token:
                            txl.assign(
                                beta_self[token],
                                txl.cast(txl.cast(beta_self[token], "bfloat16"), "float32"),
                            )
                    with txl.unroll(16) as token:
                        beta_value = beta_self[token]

                        kd_lo = txl.local_scalar("float32")
                        kd_hi = txl.local_scalar("float32")
                        _unpack_bf16_pair(kd_words[token // 2], kd_lo, kd_hi)
                        k_native = txl.local_scalar("float32")
                        txl.assign(k_native, txl.if_then_else(token % 2 == 0, kd_lo, kd_hi))
                        if l2norm:
                            k_scale = txl.local_scalar("float32")
                            txl.ptx.ld.shared.f32(
                                k_scale,
                                arena.ptr_to([_SMEM_NORM + (qk_stage * 32 + 16 + token) * 4]),
                            )
                            txl.assign(k_native, k_native * k_scale)

                        dk_decay = txl.local_scalar("float32")
                        txl.assign(dk_decay, -gate_decay[token] * decay[token])
                        txl.assign(db_values[token], k_native * dk_decay)
                        txl.assign(dgate_values[token], beta_value * dk_decay)
                        txl.assign(dk_values[token], dk_values[token] + dgate_values[token])
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    # The accumulator loads completed (wait above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["dqk_acc_done"], 0, at=(0,),
                            owns=tq(TDQ) + tq(TDKD) + tq(TDKI) + tq(TDKR) + sm(U_S, R) * 2)

                    qraw = txl.alloc_local((8,), "uint32")
                    kraw = txl.alloc_local((8,), "uint32")
                    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x8.b32"](
                        *[qraw[i] for i in range(8)],
                        txl.cast(qraw_col + txl.shift_left(tmem_row, txl.int32(16)), "uint32"),
                    )
                    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x8.b32"](
                        *[kraw[i] for i in range(8)],
                        txl.cast(kraw_col + txl.shift_left(tmem_row, txl.int32(16)), "uint32"),
                    )
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    # Same staging as the decay drain above: the finalize is this
                    # group's second read of the erase gate, and it has the same
                    # load-to-use distance of one.
                    reload_bits_stage = txl.alloc_local((16,), "uint16")
                    beta_reload_stage = txl.alloc_local((16,), "float32")
                    with txl.unroll(16) as token:
                        txl.ptx.ld.shared.b16(
                            reload_bits_stage[token],
                            arena.ptr_to([_raw_bf16_byte(_SMEM_BETA, raw_stage, token, channel)]),
                        )
                    with txl.unroll(16) as token:
                        txl.ptx.cvt.f32.bf16(beta_reload_stage[token], reload_bits_stage[token])
                    if beta_sigmoid:
                        # Third of the three sigmoid sites: the operand build, the
                        # decay drain, and here.  Each reloads and rounds
                        # independently, which is what the reference does.
                        with txl.unroll(16) as token:
                            txl.assign(
                                beta_reload_stage[token],
                                _tanh_approx(beta_reload_stage[token] * 0.5) * 0.5 + 0.5,
                            )
                        with txl.unroll(16) as token:
                            txl.assign(
                                beta_reload_stage[token],
                                txl.cast(txl.cast(beta_reload_stage[token], "bfloat16"), "float32"),
                            )
                    with txl.unroll(16) as token:
                        q_lo = txl.local_scalar("float32")
                        q_hi = txl.local_scalar("float32")
                        k_lo = txl.local_scalar("float32")
                        k_hi = txl.local_scalar("float32")
                        _unpack_bf16_pair(qraw[token // 2], q_lo, q_hi)
                        _unpack_bf16_pair(kraw[token // 2], k_lo, k_hi)
                        q_value = txl.local_scalar("float32")
                        k_value = txl.local_scalar("float32")
                        txl.assign(q_value, txl.if_then_else(token % 2 == 0, q_lo, q_hi))
                        txl.assign(k_value, txl.if_then_else(token % 2 == 0, k_lo, k_hi))
                        if l2norm:
                            q_norm = txl.local_scalar("float32")
                            k_norm = txl.local_scalar("float32")
                            txl.ptx.ld.shared.f32(
                                q_norm, arena.ptr_to([_SMEM_NORM + (qk_stage * 32 + token) * 4])
                            )
                            txl.ptx.ld.shared.f32(
                                k_norm,
                                arena.ptr_to([_SMEM_NORM + (qk_stage * 32 + 16 + token) * 4]),
                            )
                            txl.assign(q_value, q_value * q_norm)
                            txl.assign(k_value, k_value * k_norm)
                        beta_reload = beta_reload_stage[token]
                        txl.assign(
                            dgate_values[token],
                            q_value * dq_values[token]
                            + beta_reload * db_values[token]
                            - k_value * (dk_values[token] - dgate_values[token]),
                        )
                        if beta_sigmoid:
                            # Applied AFTER dGate consumed db_values: the source
                            # feeds dGate the pre-chain-rule value, and swapping
                            # these silently corrupts dGate.
                            txl.assign(
                                db_values[token],
                                db_values[token] * (beta_reload - beta_reload * beta_reload),
                            )
                    # The erase-gate stage is released only now, after the finalize
                    # has reloaded it: this group is its second reader.
                    txl.ptx.fence.proxy.async_.shared__cta()
                    # This group's share and CG0's (records/cudnn_sm100_gdn2_bprop_f16/plan.md, relays).
                    mk.give(links["beta_done"], raw_stage, at=(raw_stage,), owns=sm(ring(_SMEM_BETA, raw_stage), R) * 2)
                    txl.assign(
                        dgate_values[15],
                        dgate_values[15]
                        + ((last_dot[0] + last_dot[1]) + (last_dot[2] + last_dot[3])),
                    )

                    if l2norm:
                        for grad, raw_column, norm_offset in (
                            (dq_values, qraw_col, 0),
                            (dk_values, kraw_col, 16),
                        ):
                            dots = txl.alloc_local((16,), "float32")
                            for half in range(2):
                                half_words = txl.alloc_local((4,), "uint32")
                                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x4.b32"](
                                    *[half_words[i] for i in range(4)],
                                    txl.cast(
                                        raw_column
                                        + half * 4
                                        + txl.shift_left(tmem_row, txl.int32(16)),
                                        "uint32",
                                    ),
                                )
                                for pair in range(4):
                                    token = half * 8 + pair * 2
                                    raw_lo = txl.local_scalar("float32")
                                    raw_hi = txl.local_scalar("float32")
                                    _unpack_bf16_pair(half_words[pair], raw_lo, raw_hi)
                                    norm_lo = txl.local_scalar("float32")
                                    norm_hi = txl.local_scalar("float32")
                                    txl.ptx.ld.shared.f32(
                                        norm_lo,
                                        arena.ptr_to(
                                            [_SMEM_NORM + (qk_stage * 32 + norm_offset + token) * 4]
                                        ),
                                    )
                                    txl.ptx.ld.shared.f32(
                                        norm_hi,
                                        arena.ptr_to(
                                            [
                                                _SMEM_NORM
                                                + (qk_stage * 32 + norm_offset + token + 1) * 4
                                            ]
                                        ),
                                    )
                                    product_lo, product_hi = _fmul2(
                                        grad[token], grad[token + 1], raw_lo, raw_hi
                                    )
                                    product_lo, product_hi = _fmul2(
                                        product_lo, product_hi, norm_lo, norm_hi
                                    )
                                    txl.assign(dots[token], product_lo)
                                    txl.assign(dots[token + 1], product_hi)
                            for delta in (1, 2, 4, 8, 16):
                                for pair in range(8):
                                    token = pair * 2
                                    other_lo = _shuffle_xor_f32(dots[token], delta)
                                    other_hi = _shuffle_xor_f32(dots[token + 1], delta)
                                    sum_lo, sum_hi = _fadd2(
                                        dots[token], dots[token + 1], other_lo, other_hi
                                    )
                                    txl.assign(dots[token], sum_lo)
                                    txl.assign(dots[token + 1], sum_hi)
                            with txl.if_(lane == 0), txl.then_():
                                for token in range(16):
                                    txl.ptx.st.shared.f32(
                                        arena.ptr_to(
                                            [_SMEM_RED1 + (subpartition * 16 + token) * 4]
                                        ),
                                        dots[token],
                                    )
                            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))
                            for half in range(2):
                                half_words = txl.alloc_local((4,), "uint32")
                                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x4.b32"](
                                    *[half_words[i] for i in range(4)],
                                    txl.cast(
                                        raw_column
                                        + half * 4
                                        + txl.shift_left(tmem_row, txl.int32(16)),
                                        "uint32",
                                    ),
                                )
                                for pair in range(4):
                                    token = half * 8 + pair * 2
                                    partials = txl.alloc_local((8,), "float32")
                                    for reduction_warp in range(4):
                                        txl.ptx.ld.shared.f32(
                                            partials[reduction_warp * 2],
                                            arena.ptr_to(
                                                [_SMEM_RED1 + (reduction_warp * 16 + token) * 4]
                                            ),
                                        )
                                        txl.ptx.ld.shared.f32(
                                            partials[reduction_warp * 2 + 1],
                                            arena.ptr_to(
                                                [_SMEM_RED1 + (reduction_warp * 16 + token + 1) * 4]
                                            ),
                                        )
                                    dot_lo, dot_hi = _fadd2(
                                        partials[0], partials[1], partials[2], partials[3]
                                    )
                                    dot_lo, dot_hi = _fadd2(
                                        dot_lo, dot_hi, partials[4], partials[5]
                                    )
                                    dot_lo, dot_hi = _fadd2(
                                        dot_lo, dot_hi, partials[6], partials[7]
                                    )
                                    raw_lo = txl.local_scalar("float32")
                                    raw_hi = txl.local_scalar("float32")
                                    _unpack_bf16_pair(half_words[pair], raw_lo, raw_hi)
                                    norm_lo = txl.local_scalar("float32")
                                    norm_hi = txl.local_scalar("float32")
                                    txl.ptx.ld.shared.f32(
                                        norm_lo,
                                        arena.ptr_to(
                                            [_SMEM_NORM + (qk_stage * 32 + norm_offset + token) * 4]
                                        ),
                                    )
                                    txl.ptx.ld.shared.f32(
                                        norm_hi,
                                        arena.ptr_to(
                                            [
                                                _SMEM_NORM
                                                + (qk_stage * 32 + norm_offset + token + 1) * 4
                                            ]
                                        ),
                                    )
                                    unit_lo, unit_hi = _fmul2(raw_lo, raw_hi, norm_lo, norm_hi)
                                    correction_lo, correction_hi = _fmul2(
                                        unit_lo, unit_hi, dot_lo, dot_hi
                                    )
                                    residual_lo, residual_hi = _fsub2(
                                        grad[token], grad[token + 1], correction_lo, correction_hi
                                    )
                                    result_lo, result_hi = _fmul2(
                                        residual_lo, residual_hi, norm_lo, norm_hi
                                    )
                                    txl.assign(grad[token], result_lo)
                                    txl.assign(grad[token + 1], result_hi)
                            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))

                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    # The raw Q/K loads completed (wait above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["qk_raw_done"], qk_stage, at=(qk_stage,),
                            owns=tq(q_raw(qk_stage), R) + tq(k_raw(qk_stage), R)
                            + (sm(norm(qk_stage), R) if l2norm else ()))
                    mk.take(links["dq_tmastg_done"], 0, at=(0, (serial + 1) & 1), owns=sm(DQ_S))
                    mk.take(links["dk_tmastg_done"], 0, at=(0, (serial + 1) & 1), owns=sm(DK_S))
                    # Round the whole fragment before storing any of it, and keep
                    # each destination's stores together: interleaving a convert
                    # with its own store puts every store one instruction behind
                    # the rounding it waits on.
                    dq_bits = txl.alloc_local((16,), "uint16")
                    dk_bits = txl.alloc_local((16,), "uint16")
                    with txl.unroll(16) as token:
                        txl.assign(
                            dq_bits[token],
                            txl.reinterpret(txl.cast(dq_values[token], "bfloat16"), ty="uint16"),
                        )
                    with txl.unroll(16) as token:
                        txl.assign(
                            dk_bits[token],
                            txl.reinterpret(txl.cast(dk_values[token], "bfloat16"), ty="uint16"),
                        )
                    with txl.unroll(16) as token:
                        txl.ptx.st.shared.b16(
                            arena.ptr_to([_raw_bf16_byte(_SMEM_DQ, 0, token, channel)]),
                            dq_bits[token],
                        )
                    with txl.unroll(16) as token:
                        txl.ptx.st.shared.b16(
                            arena.ptr_to([_raw_bf16_byte(_SMEM_DK, 0, token, channel)]),
                            dk_bits[token],
                        )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["dq_tmastg_ready"], 0, at=(0,), owns=sm(DQ_S))
                    mk.give(links["dk_tmastg_ready"], 0, at=(0,), owns=sm(DK_S))

                    first_state_chunk = 0 if use_initial_state else 1
                    with txl.if_(txl.And(has_dstate, chunk >= first_state_chunk)), txl.then_():
                        txl.assign(dgate_values[15], dgate_values[15] + gate_last * dgate_last)
                    suffix = txl.local_scalar("float32", init=txl.float32(0.0))
                    for reverse_token in range(16):
                        token = 15 - reverse_token
                        txl.assign(suffix, suffix + dgate_values[token])
                        txl.assign(dgate_values[token], suffix)
                    mk.take(links["dgate_tmastg_done"], 0, at=(0, (serial + 1) & 1), owns=sm(DGATE_S))
                    mk.take(links["db_tmastg_done"], 0, at=(0, (serial + 1) & 1), owns=sm(DB_S))
                    db_bits = txl.alloc_local((16,), "uint16")
                    with txl.unroll(16) as token:
                        txl.assign(
                            db_bits[token],
                            txl.reinterpret(txl.cast(db_values[token], "bfloat16"), ty="uint16"),
                        )
                    with txl.unroll(16) as token:
                        txl.ptx.st.shared.f32(
                            arena.ptr_to([_raw_f32_byte(_SMEM_DGATE, 0, token, channel)]),
                            dgate_values[token],
                        )
                    with txl.unroll(16) as token:
                        txl.ptx.st.shared.b16(
                            arena.ptr_to([_raw_bf16_byte(_SMEM_DB, 0, token, channel)]),
                            db_bits[token],
                        )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["dgate_tmastg_ready"], 0, at=(0,), owns=sm(DGATE_S))
                    mk.give(links["db_tmastg_ready"], 0, at=(0,), owns=sm(DB_S))
                    if l2norm:
                        mk.give(launcher, tile, owns=sm(RED1_S))
                    task.__exit__(None, None, None)

                txl.assign(serial_base, serial_base + num_chunks)
                sched_consume(sched_consumer, tile)
            # The last TMEM loads were fenced before QK_RAW_DONE (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).
            _arrive_barrier(arena, _BAR_TMEM_DONE)
        with cg1:
            txl.ptx.bar.sync(txl.uint32(3), txl.uint32(416))
            tmem_base = txl.local_scalar("int32")
            txl.ptx.ld.volatile.shared.s32(tmem_base, arena.ptr_to([_SMEM_TMEM_MAILBOX]))
            tmem_col = tmem_base & 0xFFFF
            tmem_alloc_row = tmem_base >> 16
            warp_in_group = txl.warp_id_in_role()
            subpartition = warp % 4
            value_dim = subpartition * 32 + lane
            value_base = subpartition * 32
            token_row = (lane // 16) * 8 + (lane & 7)
            value_col_offset = ((lane // 8) & 1) * 8
            group_thread = warp_in_group * 32 + lane
            tile = txl.local_scalar("int32", init=txl.cta_id())
            serial_base = txl.local_scalar("int32", init=txl.int32(0))
            sched_consumer = txl.PipelineState(8, phase=0)
            state_k_consumer = txl.PipelineState(1, phase=0)
            du_consumer = txl.PipelineState(1, phase=0)
            u_consumer = txl.PipelineState(1, phase=0)
            dy_consumer = txl.PipelineState(1, phase=0)
            dstate_consumer = txl.PipelineState(1, phase=0)
            dstate_smem_done = txl.PipelineState(1, phase=1)
            dbeta_m_consumer = txl.PipelineState(1, phase=0)
            dv_done_consumer = txl.PipelineState(2, phase=1)
            dwo_done_consumer = txl.PipelineState(2, phase=1)

            def tq(region, kind=W, when=True):
                """The warp's own 32 TMEM lanes of ``region`` (a warp accesses only its quadrant, PTX 9.7.18.8.1)."""
                return tm(region, kind, when, lanes=(value_base, value_base + 32))

            def urows(kind, when=True):
                """This warp's U bytes (its stmatrix rows): its own fork and rejoin (records/cudnn_sm100_gdn2_bprop_f16/plan.md)."""
                return value_rows(U_S, subpartition, kind, when)

            def dyrows(kind):
                """This warp's DY bytes (its stmatrix rows): its own fork and rejoin (records/cudnn_sm100_gdn2_bprop_f16/plan.md)."""
                return value_rows(DY_S, subpartition, kind)

            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                batch = item[0]
                head = item[1]
                wstart = item[2]
                wend = item[3]
                cend = item[5]
                bos = item[6]
                eos = item[7]
                sequence_length = eos - bos
                sequence_chunks = (sequence_length + 15) // 16
                num_chunks = cend - wstart
                dstate_index_base = (
                    (txl.cast(batch, "int64") * n_heads_out + head) * 128 + value_dim
                ) * 128

                state_slice = (txl.cast(batch, "int64") * n_heads_out + head) * 16384
                if use_dstate_in:
                    with txl.if_(num_chunks > 0), txl.then_(), mk.task("seed_dstate", tile):
                        # DSTATE smem's two readers, the TCGEN warp's share then CG2's, joined through the launch;
                        # DSTATE (kept since the last row) and DSTATE_INPUT's own and TCGEN shares (records/cudnn_sm100_gdn2_bprop_f16/plan.md, rejoins).
                        mk.take(links["dstate_smem_done"], 0, at=(dstate_smem_done.stage, dstate_smem_done.phase),
                                owns=sm(DSTATE_S, R))
                        mk.give(launcher, tile, owns=sm(DSTATE_S, R))
                        mk.take(links["dstate_smem_cg2_done"], 0,
                                at=(dstate_smem_done.stage, dstate_smem_done.phase), owns=sm(DSTATE_S, R))
                        mk.give(launcher, tile, owns=sm(DSTATE_S, R))
                        mk.take(launcher, tile, owns=sm(DSTATE_S) + tq(DSTATE) + tq(DSI)
                                + (R(d_final_state[state_slice : state_slice + 16384]),))
                        dstate_smem_done.advance()
                        seed_enabled = cend == sequence_chunks
                        seed_row = tmem_alloc_row + subpartition * 32
                        with txl.unroll(8) as key_subtile:
                            seed = txl.alloc_local((16,), "float32")
                            seed_pack = txl.alloc_local((8,), "uint32")
                            with txl.unroll(16) as key_offset:
                                txl.ptx.ld.global_.f32(
                                    seed[key_offset],
                                    d_final_state.ptr_to(
                                        [dstate_index_base + key_subtile * 16 + key_offset]
                                    ),
                                )
                                with txl.if_(txl.Not(seed_enabled)), txl.then_():
                                    txl.assign(seed[key_offset], txl.float32(0.0))
                            txl.ptx["tcgen05.st.sync.aligned.32x32b.x16.b32"](
                                txl.cast(
                                    tmem_col
                                    + _TMEM_DSTATE
                                    + key_subtile * 16
                                    + txl.shift_left(seed_row, txl.int32(16)),
                                    "uint32",
                                ),
                                *[seed[i] for i in range(16)],
                            )
                            for pair in range(8):
                                txl.assign(
                                    seed_pack[pair],
                                    _pack_bf16_pair(seed[pair * 2], seed[pair * 2 + 1]),
                                )
                            txl.ptx["tcgen05.st.sync.aligned.32x32b.x8.b32"](
                                txl.cast(
                                    tmem_col
                                    + _TMEM_DSTATE_INPUT
                                    + key_subtile * 8
                                    + txl.shift_left(seed_row, txl.int32(16)),
                                    "uint32",
                                ),
                                *[seed_pack[i] for i in range(8)],
                            )
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                        # The seed stores completed (wait above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        # DSTATE_INPUT to the TCGEN warp and this warp's own re-read below: two read shares through
                        # the launch (no instruction; records/cudnn_sm100_gdn2_bprop_f16/plan.md, forks).
                        mk.give(launcher, tile, owns=tq(DSI))
                        mk.take(launcher, tile, owns=tq(DSI, R) * 2)
                        mk.give(links["dstate_inp_ready"], 0, at=(0,), owns=tq(DSTATE) + tq(DSI, R))
                        with txl.unroll(8) as key_subtile:
                            seed_words = txl.alloc_local((8,), "uint32")
                            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x8.b32"](
                                *[seed_words[i] for i in range(8)],
                                txl.cast(
                                    tmem_col
                                    + _TMEM_DSTATE_INPUT
                                    + key_subtile * 8
                                    + txl.shift_left(seed_row, txl.int32(16)),
                                    "uint32",
                                ),
                            )
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            with txl.unroll(2) as half:
                                key_base = key_subtile * 16 + half * 8
                                txl.ptx.st.shared.v2.b64(
                                    arena.ptr_to(
                                        [
                                            _SMEM_DSTATE
                                            + (
                                                (key_base // 64) * 8192
                                                + value_dim * 64
                                                + _swizzle_xor_128b(value_dim, key_base % 64, 2)
                                            )
                                            * 2
                                        ]
                                    ),
                                    _pack_u32_pair(seed_words[half * 4], seed_words[half * 4 + 1]),
                                    _pack_u32_pair(
                                        seed_words[half * 4 + 2], seed_words[half * 4 + 3]
                                    ),
                                )
                        txl.ptx.fence.proxy.async_.shared__cta()
                        mk.give(links["dstate_smem_ready"], 0, at=(0,), owns=sm(DSTATE_S))
                        mk.give(launcher, tile, owns=tq(DSI, R))

                with txl.serial(num_chunks, unroll=False) as reverse_index:
                    serial = serial_base + reverse_index
                    chunk = cend - 1 - reverse_index
                    raw_stage = serial % 2
                    has_dstate = reverse_index > 0
                    if use_dstate_in:
                        has_dstate = txl.bool(True)
                    row_lo = tmem_alloc_row
                    row_hi = tmem_alloc_row + 16
                    projection_row0 = tmem_alloc_row + value_base
                    projection_row1 = projection_row0 + 16
                    hd = True if use_dstate_in else reverse_index > 0
                    sc = True if use_initial_state else chunk >= 1
                    task = mk.task("cg1_chunk", (tile, chunk))
                    task.__enter__()
                    # Y_NEG_DY and DU_INPUT, kept since the previous chunk (records/cudnn_sm100_gdn2_bprop_f16/plan.md).
                    mk.take(launcher, tile, owns=tq(YND) + tq(DUI))

                    mk.take(links["v_ready"], raw_stage, at=(raw_stage, (serial // 2) & 1),
                            owns=sm(ring(_SMEM_V, raw_stage), R))
                    raw_v0 = txl.alloc_local((4,), "uint32")
                    raw_v1 = txl.alloc_local((4,), "uint32")
                    txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                        raw_v0[0],
                        raw_v0[1],
                        raw_v0[2],
                        raw_v0[3],
                        arena.ptr_to(
                            [
                                _raw_bf16_byte(
                                    _SMEM_V, raw_stage, token_row, value_base + value_col_offset
                                )
                            ]
                        ),
                    )
                    txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                        raw_v1[0],
                        raw_v1[1],
                        raw_v1[2],
                        raw_v1[3],
                        arena.ptr_to(
                            [
                                _raw_bf16_byte(
                                    _SMEM_V,
                                    raw_stage,
                                    token_row,
                                    value_base + 16 + value_col_offset,
                                )
                            ]
                        ),
                    )

                    # The per-value write gate is read in the same transposed
                    # fragment form as V, so Y = W * V - state_k.
                    mk.take(links["w_ready"], raw_stage, at=(raw_stage, (serial // 2) & 1),
                            owns=sm(ring(_SMEM_W, raw_stage), R))
                    raw_w0 = txl.alloc_local((4,), "uint32")
                    raw_w1 = txl.alloc_local((4,), "uint32")
                    txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                        raw_w0[0],
                        raw_w0[1],
                        raw_w0[2],
                        raw_w0[3],
                        arena.ptr_to(
                            [
                                _raw_bf16_byte(
                                    _SMEM_W, raw_stage, token_row, value_base + value_col_offset
                                )
                            ]
                        ),
                    )
                    txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                        raw_w1[0],
                        raw_w1[1],
                        raw_w1[2],
                        raw_w1[3],
                        arena.ptr_to(
                            [
                                _raw_bf16_byte(
                                    _SMEM_W,
                                    raw_stage,
                                    token_row,
                                    value_base + 16 + value_col_offset,
                                )
                            ]
                        ),
                    )

                    difference0 = txl.alloc_local((4,), "uint32")
                    difference1 = txl.alloc_local((4,), "uint32")
                    y_pack0 = txl.alloc_local((4,), "uint32")
                    y_pack1 = txl.alloc_local((4,), "uint32")
                    for reg in range(4):
                        raw_matrix = (1 - reg // 2) * 2 + (reg & 1)
                        txl.assign(difference0[reg ^ 2], raw_v0[raw_matrix])
                        txl.assign(difference1[reg ^ 2], raw_v1[raw_matrix])
                        txl.ptx.mul.bf16x2(y_pack0[reg ^ 2], raw_w0[raw_matrix], raw_v0[raw_matrix])
                        txl.ptx.mul.bf16x2(y_pack1[reg ^ 2], raw_w1[raw_matrix], raw_v1[raw_matrix])
                    first_state_chunk = 0 if use_initial_state else 1
                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        mk.take(links["state_k_acc_ready"], 0, at=(state_k_consumer.stage, state_k_consumer.phase),
                                owns=tq(SKD))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        state_k_consumer.advance()
                        state0 = txl.alloc_local((8,), "float32")
                        state1 = txl.alloc_local((8,), "float32")
                        txl.ptx["tcgen05.ld.sync.aligned.16x256b.x2.b32"](
                            *[state0[i] for i in range(8)],
                            txl.cast(
                                tmem_col
                                + _TMEM_STATE_K_DY
                                + txl.shift_left(projection_row0, txl.int32(16)),
                                "uint32",
                            ),
                        )
                        txl.ptx["tcgen05.ld.sync.aligned.16x256b.x2.b32"](
                            *[state1[i] for i in range(8)],
                            txl.cast(
                                tmem_col
                                + _TMEM_STATE_K_DY
                                + txl.shift_left(projection_row1, txl.int32(16)),
                                "uint32",
                            ),
                        )
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        for reg in range(4):
                            raw_matrix = (1 - reg // 2) * 2 + (reg & 1)
                            frag_pair = (reg ^ 2) * 2
                            state_pair0 = _pack_bf16_pair(state0[frag_pair], state0[frag_pair + 1])
                            state_pair1 = _pack_bf16_pair(state1[frag_pair], state1[frag_pair + 1])
                            # Y = W * V - state_k: the write gate scales V, and the
                            # entering-state term is subtracted unscaled.
                            txl.ptx.mul.bf16x2(
                                difference0[reg ^ 2], raw_w0[raw_matrix], raw_v0[raw_matrix]
                            )
                            txl.ptx.mul.bf16x2(
                                difference1[reg ^ 2], raw_w1[raw_matrix], raw_v1[raw_matrix]
                            )
                            txl.ptx.sub.bf16x2(y_pack0[reg ^ 2], difference0[reg ^ 2], state_pair0)
                            txl.ptx.sub.bf16x2(y_pack1[reg ^ 2], difference1[reg ^ 2], state_pair1)
                    txl.ptx["tcgen05.st.sync.aligned.16x128b.x2.b32"](
                        txl.cast(
                            tmem_col + _TMEM_Y_NEG_DY + txl.shift_left(row_lo, txl.int32(16)),
                            "uint32",
                        ),
                        *[y_pack0[i] for i in range(4)],
                    )
                    txl.ptx["tcgen05.st.sync.aligned.16x128b.x2.b32"](
                        txl.cast(
                            tmem_col + _TMEM_Y_NEG_DY + txl.shift_left(row_hi, txl.int32(16)),
                            "uint32",
                        ),
                        *[y_pack1[i] for i in range(4)],
                    )
                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    # The K*S loads and the Y stores completed (waits above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["y_inp_ready"], 0, at=(0,), owns=tq(YND) + tq(SKD, when=sc))

                    mk.take(links["du_acc_ready"], 0, at=(du_consumer.stage, du_consumer.phase), owns=tq(TDU))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    du_consumer.advance()
                    du0 = txl.alloc_local((8,), "float32")
                    du1 = txl.alloc_local((8,), "float32")
                    txl.ptx["tcgen05.ld.sync.aligned.16x256b.x2.b32"](
                        *[du0[i] for i in range(8)],
                        txl.cast(
                            tmem_col + _TMEM_DU + txl.shift_left(projection_row0, txl.int32(16)),
                            "uint32",
                        ),
                    )
                    txl.ptx["tcgen05.ld.sync.aligned.16x256b.x2.b32"](
                        *[du1[i] for i in range(8)],
                        txl.cast(
                            tmem_col + _TMEM_DU + txl.shift_left(projection_row1, txl.int32(16)),
                            "uint32",
                        ),
                    )
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    du_pack0 = txl.alloc_local((4,), "uint32")
                    du_pack1 = txl.alloc_local((4,), "uint32")
                    for reg in range(4):
                        txl.assign(du_pack0[reg], _pack_bf16_pair(du0[2 * reg], du0[2 * reg + 1]))
                        txl.assign(du_pack1[reg], _pack_bf16_pair(du1[2 * reg], du1[2 * reg + 1]))
                    txl.ptx["tcgen05.st.sync.aligned.16x128b.x2.b32"](
                        txl.cast(
                            tmem_col + _TMEM_DU_INPUT + txl.shift_left(row_lo, txl.int32(16)),
                            "uint32",
                        ),
                        *[du_pack0[i] for i in range(4)],
                    )
                    txl.ptx["tcgen05.st.sync.aligned.16x128b.x2.b32"](
                        txl.cast(
                            tmem_col + _TMEM_DU_INPUT + txl.shift_left(row_hi, txl.int32(16)),
                            "uint32",
                        ),
                        *[du_pack1[i] for i in range(4)],
                    )
                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    # The dU loads and stores completed (waits above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["du_inp_ready"], 0, at=(0,), owns=tq(DUI) + tq(TDU))

                    # U; Y back; the epilogue's dO share to relay; the epilogue's and warp 12's U shares from the
                    # previous chunk, joined with the TCGEN warp's (returned on DSTATE_ACC_READY) into the write
                    # (records/cudnn_sm100_gdn2_bprop_f16/plan.md, rejoins).
                    mk.take(links["u_acc_ready"], 0, at=(u_consumer.stage, u_consumer.phase),
                            owns=tq(TU) + tq(YND) + sm(ring(_SMEM_DO, raw_stage), R) + urows(R, serial > 0) * 2)
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    mk.give(launcher, tile, owns=urows(R, serial > 0) * 2)
                    mk.take(launcher, tile, owns=urows(W))
                    u_consumer.advance()
                    u0 = txl.alloc_local((8,), "float32")
                    u1 = txl.alloc_local((8,), "float32")
                    txl.ptx["tcgen05.ld.sync.aligned.16x256b.x2.b32"](
                        *[u0[i] for i in range(8)],
                        txl.cast(
                            tmem_col + _TMEM_U + txl.shift_left(projection_row0, txl.int32(16)),
                            "uint32",
                        ),
                    )
                    txl.ptx["tcgen05.ld.sync.aligned.16x256b.x2.b32"](
                        *[u1[i] for i in range(8)],
                        txl.cast(
                            tmem_col + _TMEM_U + txl.shift_left(projection_row1, txl.int32(16)),
                            "uint32",
                        ),
                    )
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    u_pack0 = txl.alloc_local((4,), "uint32")
                    u_pack1 = txl.alloc_local((4,), "uint32")
                    for reg in range(4):
                        txl.assign(u_pack0[reg], _pack_bf16_pair(u0[2 * reg], u0[2 * reg + 1]))
                        txl.assign(u_pack1[reg], _pack_bf16_pair(u1[2 * reg], u1[2 * reg + 1]))
                    txl.ptx.stmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                        arena.ptr_to(
                            [_raw_bf16_byte(_SMEM_U, 0, token_row, value_base + value_col_offset)]
                        ),
                        *[u_pack0[i] for i in range(4)],
                    )
                    txl.ptx.stmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                        arena.ptr_to(
                            [
                                _raw_bf16_byte(
                                    _SMEM_U, 0, token_row, value_base + 16 + value_col_offset
                                )
                            ]
                        ),
                        *[u_pack1[i] for i in range(4)],
                    )
                    # U to the TCGEN warp and the epilogue now and to warp 12 with DY_SMEM_READY: two read shares
                    # through the launch (no instruction; records/cudnn_sm100_gdn2_bprop_f16/plan.md, forks).
                    mk.give(launcher, tile, owns=urows(W))
                    mk.take(launcher, tile, owns=urows(R) * 2)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    # The U loads completed (wait above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["u_smem_ready"], 0, at=(0,),
                            owns=tq(TU) + urows(R) + sm(ring(_SMEM_DO, raw_stage), R))

                    mk.take(links["dy_acc_ready"], 0, at=(dy_consumer.stage, dy_consumer.phase),
                            owns=tq(SKD) + tq(DUI))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dy_consumer.advance()
                    dy0 = txl.alloc_local((8,), "float32")
                    dy1 = txl.alloc_local((8,), "float32")
                    txl.ptx["tcgen05.ld.sync.aligned.16x256b.x2.b32"](
                        *[dy0[i] for i in range(8)],
                        txl.cast(
                            tmem_col
                            + _TMEM_STATE_K_DY
                            + txl.shift_left(projection_row0, txl.int32(16)),
                            "uint32",
                        ),
                    )
                    txl.ptx["tcgen05.ld.sync.aligned.16x256b.x2.b32"](
                        *[dy1[i] for i in range(8)],
                        txl.cast(
                            tmem_col
                            + _TMEM_STATE_K_DY
                            + txl.shift_left(projection_row1, txl.int32(16)),
                            "uint32",
                        ),
                    )
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    dy_pack0 = txl.alloc_local((4,), "uint32")
                    dy_pack1 = txl.alloc_local((4,), "uint32")
                    for reg in range(4):
                        txl.assign(dy_pack0[reg], _pack_bf16_pair(dy0[2 * reg], dy0[2 * reg + 1]))
                        txl.assign(dy_pack1[reg], _pack_bf16_pair(dy1[2 * reg], dy1[2 * reg + 1]))
                    dy_addr0 = _raw_bf16_byte(_SMEM_DY, 0, token_row, value_base + value_col_offset)
                    dy_addr1 = _raw_bf16_byte(
                        _SMEM_DY, 0, token_row, value_base + 16 + value_col_offset
                    )
                    # DY's readers: warp 12's and the TCGEN warp's shares (TCGEN's commit), this warp's own through
                    # the launch, joined into the write (records/cudnn_sm100_gdn2_bprop_f16/plan.md, rejoins).
                    mk.take(links["dy_smem_done"], 0, at=(0, (serial + 1) & 1), owns=sm(DY_S, R, when=serial > 0) * 2)
                    mk.give(launcher, tile, owns=sm(DY_S, R, when=serial > 0) * 2)
                    mk.take(launcher, tile, owns=dyrows(W))
                    txl.ptx.stmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                        arena.ptr_to([dy_addr0]), *[dy_pack0[i] for i in range(4)]
                    )
                    txl.ptx.stmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                        arena.ptr_to([dy_addr1]), *[dy_pack1[i] for i in range(4)]
                    )
                    # DY to warp 12 now, to the TCGEN warp with NEG_DY_INP_READY, and this warp's own reads below:
                    # three read shares through the launch (no instruction; records/cudnn_sm100_gdn2_bprop_f16/plan.md, forks).
                    mk.give(launcher, tile, owns=dyrows(W))
                    mk.take(launcher, tile, owns=dyrows(R) * 3)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["dy_smem_ready"], 0, at=(0,), owns=dyrows(R) + urows(R))

                    # GDN-2 stages plain -dY, not -(Beta * dY): the erase gate is
                    # already folded into the K_decay operand, and dV is formed
                    # separately from the write gate in the scalar pass below.
                    neg0 = txl.alloc_local((4,), "uint32")
                    neg1 = txl.alloc_local((4,), "uint32")
                    for pair in range(4):
                        txl.assign(neg0[pair], _pack_bf16_pair(-dy0[pair * 2], -dy0[pair * 2 + 1]))
                        txl.assign(neg1[pair], _pack_bf16_pair(-dy1[pair * 2], -dy1[pair * 2 + 1]))
                    txl.ptx["tcgen05.st.sync.aligned.16x128b.x2.b32"](
                        txl.cast(
                            tmem_col + _TMEM_Y_NEG_DY + txl.shift_left(row_lo, txl.int32(16)),
                            "uint32",
                        ),
                        *[neg0[i] for i in range(4)],
                    )
                    txl.ptx["tcgen05.st.sync.aligned.16x128b.x2.b32"](
                        txl.cast(
                            tmem_col + _TMEM_Y_NEG_DY + txl.shift_left(row_hi, txl.int32(16)),
                            "uint32",
                        ),
                        *[neg1[i] for i in range(4)],
                    )
                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    # The dY loads and the -dY stores completed (waits above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["neg_dy_inp_ready"], 0, at=(0,), owns=tq(YND) + tq(SKD) + dyrows(R))

                    # dV and dW_out come from one scalar pass over this lane's
                    # value channel: GDN-2 needs two different products of dY, so
                    # a single store from a gate-scaled dY does not suffice.  V and W
                    # stay live until after this pass.
                    dv_stage = serial % 2
                    dwo_stage = serial % 2
                    mk.take(links["dv_tmastg_done"], dv_done_consumer.stage,
                            at=(dv_done_consumer.stage, dv_done_consumer.phase), owns=sm(ring(_SMEM_DV, dv_stage)))
                    dv_done_consumer.advance()
                    mk.take(links["dwo_tmastg_done"], dwo_done_consumer.stage,
                            at=(dwo_done_consumer.stage, dwo_done_consumer.phase), owns=sm(ring(_SMEM_DWO, dwo_stage)))
                    dwo_done_consumer.advance()
                    txl.ptx.bar.sync(txl.uint32(4), txl.uint32(128))

                    value_segment = group_thread // 64
                    value_column = group_thread - value_segment * 64
                    # Issued a token at a time, each of the three reads is consumed
                    # one instruction later and the converts stall on shared memory.
                    # Stage the reads a half-fragment at a time instead: eight
                    # tokens keeps 24 loads in flight without stretching the live
                    # range far enough to spill this group's 184-register budget.
                    elements = [
                        value_segment * 1024
                        + token * 64
                        + _swizzle_xor_128b(token, value_column, 2)
                        for token in range(16)
                    ]
                    for half in range(1):
                        span = range(16)
                        dy_bits = txl.alloc_local((16,), "uint16")
                        w_bits = txl.alloc_local((16,), "uint16")
                        v_bits = txl.alloc_local((16,), "uint16")
                        for slot, token in enumerate(span):
                            txl.ptx.ld.shared.b16(
                                dy_bits[slot], arena.ptr_to([_SMEM_DY + elements[token] * 2])
                            )
                            txl.ptx.ld.shared.b16(
                                w_bits[slot],
                                arena.ptr_to([_SMEM_W + raw_stage * 4096 + elements[token] * 2]),
                            )
                            txl.ptx.ld.shared.b16(
                                v_bits[slot],
                                arena.ptr_to([_SMEM_V + raw_stage * 4096 + elements[token] * 2]),
                            )
                        dy_value = txl.alloc_local((16,), "float32")
                        w_value = txl.alloc_local((16,), "float32")
                        v_value = txl.alloc_local((16,), "float32")
                        for slot in range(16):
                            txl.assign(
                                dy_value[slot],
                                txl.cast(txl.reinterpret(dy_bits[slot], ty="bfloat16"), "float32"),
                            )
                        for slot in range(16):
                            txl.assign(
                                w_value[slot],
                                txl.cast(txl.reinterpret(w_bits[slot], ty="bfloat16"), "float32"),
                            )
                        for slot in range(16):
                            txl.assign(
                                v_value[slot],
                                txl.cast(txl.reinterpret(v_bits[slot], ty="bfloat16"), "float32"),
                            )
                        for slot, token in enumerate(span):
                            txl.ptx.st.shared.b16(
                                arena.ptr_to([_SMEM_DV + dv_stage * 4096 + elements[token] * 2]),
                                txl.reinterpret(
                                    txl.cast(w_value[slot] * dy_value[slot], "bfloat16"),
                                    ty="uint16",
                                ),
                            )
                        for slot, token in enumerate(span):
                            txl.ptx.st.shared.b16(
                                arena.ptr_to([_SMEM_DWO + dwo_stage * 4096 + elements[token] * 2]),
                                txl.reinterpret(
                                    txl.cast(v_value[slot] * dy_value[slot], "bfloat16"),
                                    ty="uint16",
                                ),
                            )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["dv_tmastg_ready"], dv_stage, at=(dv_stage,), owns=sm(ring(_SMEM_DV, dv_stage)))
                    mk.give(links["dwo_tmastg_ready"], dwo_stage, at=(dwo_stage,), owns=sm(ring(_SMEM_DWO, dwo_stage)))
                    mk.give(links["v_done"], raw_stage, at=(raw_stage,), owns=sm(ring(_SMEM_V, raw_stage), R))
                    mk.give(links["w_done"], raw_stage, at=(raw_stage,), owns=sm(ring(_SMEM_W, raw_stage), R))

                    # DSTATE; DSTATE_INPUT's and U's TCGEN shares (back to the launch, joined at their next write);
                    # -dY back (records/cudnn_sm100_gdn2_bprop_f16/plan.md, rejoins).
                    mk.take(links["dstate_acc_ready"], 0, at=(dstate_consumer.stage, dstate_consumer.phase),
                            owns=tq(DSTATE) + tq(DSI, R, when=hd) + tq(YND) + urows(R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    mk.give(launcher, tile, owns=tq(DSI, R, when=hd) + urows(R))
                    dstate_consumer.advance()
                    with txl.if_(reverse_index + 1 < num_chunks), txl.then_():
                        mk.take(links["dstate_smem_done"], 0, at=(dstate_smem_done.stage, dstate_smem_done.phase),
                                owns=sm(DSTATE_S, R))
                        mk.give(launcher, tile, owns=sm(DSTATE_S, R))
                        mk.take(links["dstate_smem_cg2_done"], 0,
                                at=(dstate_smem_done.stage, dstate_smem_done.phase), owns=sm(DSTATE_S, R))
                        mk.give(launcher, tile, owns=sm(DSTATE_S, R))
                        mk.take(launcher, tile, owns=sm(DSTATE_S) + tq(DSI))
                        dstate_smem_done.advance()
                        dstate_row = tmem_alloc_row + subpartition * 32
                        with txl.unroll(4) as key_subtile:
                            dstate_values = txl.alloc_local((32,), "float32")
                            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                                *[dstate_values[i] for i in range(32)],
                                txl.cast(
                                    tmem_col
                                    + _TMEM_DSTATE
                                    + key_subtile * 32
                                    + txl.shift_left(dstate_row, txl.int32(16)),
                                    "uint32",
                                ),
                            )
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            dstate_words = txl.alloc_local((16,), "uint32")
                            for pair in range(16):
                                txl.assign(
                                    dstate_words[pair],
                                    _pack_bf16_pair(
                                        dstate_values[pair * 2], dstate_values[pair * 2 + 1]
                                    ),
                                )
                            txl.ptx["tcgen05.st.sync.aligned.32x32b.x16.b32"](
                                txl.cast(
                                    tmem_col
                                    + _TMEM_DSTATE_INPUT
                                    + key_subtile * 16
                                    + txl.shift_left(dstate_row, txl.int32(16)),
                                    "uint32",
                                ),
                                *[dstate_words[i] for i in range(16)],
                            )
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                        # The DSTATE loads and DSTATE_INPUT stores completed (waits above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        # DSTATE_INPUT to the TCGEN warp and this warp's own re-read below: two read shares through
                        # the launch (no instruction; records/cudnn_sm100_gdn2_bprop_f16/plan.md, forks).
                        mk.give(launcher, tile, owns=tq(DSI))
                        mk.take(launcher, tile, owns=tq(DSI, R) * 2)
                        mk.give(links["dstate_inp_ready"], 0, at=(0,), owns=tq(DSTATE) + tq(DSI, R))

                        # The shared-memory copy re-reads the operand back out of
                        # tensor memory rather than reusing the registers that were
                        # just packed, matching the frozen source.
                        with txl.unroll(4) as key_subtile:
                            reread = txl.alloc_local((16,), "uint32")
                            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x16.b32"](
                                *[reread[i] for i in range(16)],
                                txl.cast(
                                    tmem_col
                                    + _TMEM_DSTATE_INPUT
                                    + key_subtile * 16
                                    + txl.shift_left(dstate_row, txl.int32(16)),
                                    "uint32",
                                ),
                            )
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            with txl.unroll(4) as half:
                                key_base = key_subtile * 32 + half * 8
                                txl.ptx.st.shared.v2.b64(
                                    arena.ptr_to(
                                        [
                                            _SMEM_DSTATE
                                            + (
                                                (key_base // 64) * 8192
                                                + value_dim * 64
                                                + _swizzle_xor_128b(value_dim, key_base % 64, 2)
                                            )
                                            * 2
                                        ]
                                    ),
                                    _pack_u32_pair(reread[half * 4], reread[half * 4 + 1]),
                                    _pack_u32_pair(reread[half * 4 + 2], reread[half * 4 + 3]),
                                )
                        txl.ptx.fence.proxy.async_.shared__cta()
                        mk.give(links["dstate_smem_ready"], 0, at=(0,), owns=sm(DSTATE_S))
                        mk.give(launcher, tile, owns=tq(DSI, R))
                    # This warp's lanes read their DY columns one by one above: joined before the warp returns its
                    # share (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 10). After the row's last chunk DSTATE stays (finish_row, or the next
                    # seed) (records/cudnn_sm100_gdn2_bprop_f16/plan.md).
                    txl.cuda.warp_sync()
                    mk.give(launcher, tile, owns=tq(YND) + tq(DUI) + dyrows(R)
                            + tq(DSTATE, when=reverse_index + 1 == num_chunks))
                    task.__exit__(None, None, None)

                with txl.if_(num_chunks > 0), txl.then_(), mk.task("finish_row", tile):
                    mk.take(launcher, tile, owns=tq(DSTATE, when=num_chunks > 0) + (
                        (W(d_initial_state[state_slice : state_slice
                                           + txl.if_then_else(txl.And(num_chunks > 0, wstart == 0), 16384, 0)]),)
                        if use_dstate0 else ()))
                    if use_dstate0:
                        with txl.if_(txl.And(num_chunks > 0, wstart == 0)), txl.then_():
                            dstate_row = tmem_alloc_row + subpartition * 32
                            with txl.unroll(4) as key_subtile:
                                dstate_values = txl.alloc_local((32,), "float32")
                                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                                    *[dstate_values[i] for i in range(32)],
                                    txl.cast(
                                        tmem_col
                                        + _TMEM_DSTATE
                                        + key_subtile * 32
                                        + txl.shift_left(dstate_row, txl.int32(16)),
                                        "uint32",
                                    ),
                                )
                                txl.ptx.tcgen05.wait__ld.sync.aligned()
                                for key_offset in range(32):
                                    txl.ptx.st.global_.f32(
                                        d_initial_state.ptr_to(
                                            [dstate_index_base + key_subtile * 32 + key_offset]
                                        ),
                                        dstate_values[key_offset],
                                    )
                    # The DSTATE loads completed (waits above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    # Only after a row with chunks: arrived after every row, it could run phases ahead of the TCGEN
                    # warp's wait over rows without chunks (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 7).
                    mk.give(links["dstate0_acc_stored"], 0, at=(0,),
                            owns=() if use_dstate_in else tq(DSTATE, when=num_chunks > 0))
                    if use_dstate_in:
                        mk.give(launcher, tile, owns=tq(DSTATE, when=num_chunks > 0))
                if use_dstate0:
                    with txl.if_(num_chunks == 0), txl.then_(), mk.task("copy_dstate0", tile):
                        mk.take(launcher, tile, owns=(W(d_initial_state[state_slice : state_slice + 16384]),) + (
                            (R(d_final_state[state_slice : state_slice + 16384]),) if use_dstate_in else ()))
                        with txl.unroll(128) as key:
                            passthrough = txl.local_scalar("float32", init=txl.float32(0.0))
                            if use_dstate_in:
                                txl.ptx.ld.global_.f32(
                                    passthrough, d_final_state.ptr_to([dstate_index_base + key])
                                )
                            txl.ptx.st.global_.f32(
                                d_initial_state.ptr_to([dstate_index_base + key]), passthrough
                            )
                txl.assign(serial_base, serial_base + num_chunks)
                sched_consume(sched_consumer, tile)
            # The last TMEM loads were fenced at the end of their row (finish_row) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).
            _arrive_barrier(arena, _BAR_TMEM_DONE)

    return main


def get_kernel(*, backend_config=None, **config):
    config = _normalized_config(config)
    num_sms = int(config.get("num_sms", 148))
    prologue = _make_prologue(
        run_order=bool(config.get("run_order", False)),
        order_generate=bool(config.get("order_generate", False)),
        dynamic_scheduler=bool(config.get("dynamic_scheduler", False)),
        n_heads_out=int(config.get("n_heads_out", config.get("heads", 1))),
        backend_config=backend_config,
    )
    main = _make_main(
        num_sms=num_sms,
        beta_sigmoid=bool(config.get("beta_sigmoid", False)),
        use_dstate_in=bool(config.get("use_dstate_in", False)),
        use_dstate0=bool(config.get("use_dstate0", False)),
        use_initial_state=bool(config.get("use_initial_state", False)),
        safe_gate=bool(config.get("safe_gate", False)),
        full_tiles=all(int(length) % _BT == 0 for length in config["seq_lens"]),
        dynamic_scheduler=bool(config.get("dynamic_scheduler", False)),
        l2norm=bool(config.get("l2norm", False)),
        n_heads_out=int(config.get("n_heads_out", config.get("heads", 1))),
        q_ratio=int(config.get("q_ratio", config["heads"] // config["q_heads"])),
        k_ratio=int(config.get("k_ratio", config["heads"] // config["k_heads"])),
        v_ratio=int(config.get("v_ratio", config["heads"] // config["v_heads"])),
        backend_config=backend_config,
    )
    return [prologue.func, main.func]
