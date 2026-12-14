# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 KDA FP16/BF16 backward: the original's prologue and persistent main kernel, their synchronization
declared as tasks and links (records/cudnn_sm100_kda_bprop_f16/plan.md). Helpers, constants and the host code are the original's."""

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import resolve_backend_config

from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import R, W, tensor_map

from tirx_kernels.ported.cudnn.linear_attention.kda_bprop_f16 import (
    _BT,
    _MAIN_SMEM_BYTES,
    _PROTOCOL,
    _SMEM_BETA,
    _SMEM_BETA_M,
    _SMEM_DGATE,
    _SMEM_DIAG,
    _SMEM_DK,
    _SMEM_DO,
    _SMEM_DQ,
    _SMEM_DSTATE,
    _SMEM_DV,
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
    _SMEM_RED0,
    _SMEM_RED1,
    _SMEM_SCHED,
    _SMEM_STATE,
    _SMEM_TMEM_MAILBOX,
    _SMEM_U,
    _SMEM_V,
    _TENSOR_MAP_WORDS,
    _TMA_G2S_3D,
    _TMA_G2S_4D,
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
    _TMEM_Y_NEG_BETA_DY,
    _TRY_WAIT_TICKS,
    _arrive_barrier,
    _barrier_ptr,
    _copy_tensormap,
    _descriptor_slot,
    _elected,
    _exp2_approx,
    _expect_tx,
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
    _tcgen_commit,
    _tcgen_mma_ss,
    _tcgen_mma_ts,
    _unpack_bf16_pair,
    _wait_barrier,
)


# The source's barrier words that carry a handoff, by byte offset, with their stages (its _PROTOCOL rows). 784 (the
# TMEM drain) and the ticket ring (792, 856) stay raw (records/cudnn_sm100_kda_bprop_f16/plan.md).
_LINKED = {
    "q_ready": (0, 2), "q_done": (16, 2), "k_ready": (32, 2), "k_done": (48, 2), "gate_ready": (64, 2),
    "gate_done": (80, 2), "do_ready": (96, 2), "do_done": (112, 2), "v_ready": (128, 2), "v_done": (144, 2),
    "state_ready": (160, 1), "state_mma_done": (168, 1), "state_cg0_done": (176, 1), "beta_ready": (184, 4),
    "beta_done": (216, 4), "state_k_ready": (248, 1), "du_ready": (256, 1), "u_ready": (264, 1),
    "dy_ready": (272, 1), "dq_ready": (280, 1), "dk_decay_ready": (288, 1), "dk_inv_ready": (296, 1),
    "dk_restore_ready": (304, 1), "dqk_done": (312, 1), "qk_ready": (320, 4), "qk_done": (352, 4),
    "state_input_ready": (384, 2), "state_input_mma_done": (400, 2), "state_input_cg2_done": (416, 2),
    "y_ready": (432, 1), "du_input_ready": (440, 1), "neg_beta_dy_ready": (448, 1), "decay_ready": (456, 2),
    "restore_ready": (472, 2), "decay_done": (488, 2), "tinv_ready": (504, 2), "tinv_done": (520, 2),
    "a_ready": (536, 2), "a_done": (552, 2), "da_ready": (568, 2), "da_done": (584, 2), "dm_ready": (600, 2),
    "dm_done": (616, 2), "u_smem_ready": (632, 1), "dy_smem_ready": (640, 1), "beta_m_ready": (648, 1),
    "dstate_ready": (656, 1), "dstate_input_ready": (664, 1), "dstate_smem_ready": (672, 1),
    "dstate_smem_mma_done": (680, 1), "dstate_smem_cg2_done": (688, 1), "dq_stg_ready": (696, 1),
    "dq_stg_done": (704, 1), "dk_stg_ready": (712, 1), "dk_stg_done": (720, 1), "dv_stg_ready": (728, 2),
    "dv_stg_done": (744, 2), "dgate_stg_ready": (760, 1), "dgate_stg_done": (768, 1), "row_done": (776, 1),
}
# Links whose handoffs carry Tensor Memory: their takes fence with tcgen05.fence::after_thread_sync.
_TMEM_LINKS = {
    "state_k_ready", "du_ready", "u_ready", "dy_ready", "dq_ready", "dk_decay_ready", "dk_inv_ready",
    "dk_restore_ready", "dqk_done", "qk_ready", "qk_done", "state_input_ready", "state_input_mma_done",
    "state_input_cg2_done", "y_ready", "du_input_ready", "neg_beta_dy_ready", "u_smem_ready", "dstate_ready",
    "dstate_input_ready", "row_done",
}


def _row_done(num_chunks):
    """Whether CG1 arrives ROW_DONE after a row and the MMA warp waits it: only after a row with chunks (records/cudnn_sm100_kda_bprop_f16/plan.md,
    change 11)."""
    return num_chunks > 0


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
        depth = _LINKED[name][1]
        views[name] = _Bar(at(offset, (depth,), "uint64"), depth)
    mailbox = at(_SMEM_TMEM_MAILBOX, (1,), "int32")
    return views, mailbox


def _make_prologue(
    *, run_order, order_generate, dynamic_scheduler, n_heads_out, backend_config=None
):
    prologue_warps = (
        10
        if resolve_backend_config(backend_config)["cuda"]["arch"] == "sm_110a" and not run_order
        else 32
    )

    @txl.kernel()
    def prologue(
        base_q: txl.Tensor((txl.int64(),), "int64"),
        base_k: txl.Tensor((txl.int64(),), "int64"),
        base_v: txl.Tensor((txl.int64(),), "int64"),
        base_gate: txl.Tensor((txl.int64(),), "int64"),
        base_do: txl.Tensor((txl.int64(),), "int64"),
        base_dq: txl.Tensor((txl.int64(),), "int64"),
        base_dk: txl.Tensor((txl.int64(),), "int64"),
        base_dv: txl.Tensor((txl.int64(),), "int64"),
        base_dgate: txl.Tensor((txl.int64(),), "int64"),
        base_checkpoint: txl.Tensor((txl.int64(),), "int64"),
        descriptor_workspace: txl.Tensor((txl.int64(),), "int64"),
        cu_seqlens: txl.Tensor((txl.int64(),), "int32"),
        q: txl.Tensor((txl.int64(),), "uint8"),
        k: txl.Tensor((txl.int64(),), "uint8"),
        v: txl.Tensor((txl.int64(),), "uint8"),
        gate: txl.Tensor((txl.int64(),), "uint8"),
        do: txl.Tensor((txl.int64(),), "uint8"),
        dq: txl.Tensor((txl.int64(),), "uint8"),
        dk: txl.Tensor((txl.int64(),), "uint8"),
        dv: txl.Tensor((txl.int64(),), "uint8"),
        dgate: txl.Tensor((txl.int64(),), "uint8"),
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
        dq_row_stride_bytes: "int32",
        dk_row_stride_bytes: "int32",
        dv_row_stride_bytes: "int32",
        dgate_row_stride_bytes: "int32",
        checkpoint_row_stride_bytes: "int32",
        checkpoint_every_n: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=1, block=prologue_warps * 32),
            backend_config=resolve_backend_config(backend_config),
        )

        launcher = mk.link()
        thread = txl.thread_id()
        warp = txl.warp_id()
        if run_order:
            order_arena = txl.alloc_tensor((32_776,), "uint8", scope="shared.dyn", align=16)
            order_work = mk.task("order_work", 0)
            order_work.__enter__()
            # Every row the CTA orders and writes, the arena of the network, the count and the four scheduler words:
            # one collective task, its passes joined by the source's __syncthreads.
            mk.take(launcher, 0, owns=(
                W(order_arena[0:32_776]),
                W(work_items[0 : work_items.shape[0]]),
                (W if order_generate else R)(work_count[0:1]),
                R(cu_seqlens[0 : n_batch + 1]) if order_generate
                else R(work_item_staging[0 : work_item_staging.shape[0]]),
                W(scheduler[0:4]),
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
        maps = (base_q, base_k, base_v, base_gate, base_do, base_dq, base_dk, base_dv, base_dgate)
        bases = (q, k, v, gate, do, dq, dk, dv, dgate)
        strides = (
            q_row_stride_bytes,
            k_row_stride_bytes,
            v_row_stride_bytes,
            gate_row_stride_bytes,
            do_row_stride_bytes,
            dq_row_stride_bytes,
            dk_row_stride_bytes,
            dv_row_stride_bytes,
            dgate_row_stride_bytes,
        )
        for array_index in range(9):
            with txl.if_(warp == array_index), txl.then_():
                with txl.if_(_elected()), txl.then_():
                  with mk.task("publish_descriptors", array_index):
                    # The base image and this array's descriptor of every sequence; the next launch reads them.
                    slots = (array_index * n_batch * _TENSOR_MAP_WORDS, (array_index + 1) * n_batch * _TENSOR_MAP_WORDS)
                    mk.take(launcher, array_index, owns=(
                        R(maps[array_index][0:16]), R(cu_seqlens[0 : n_batch + 1]),
                        W(descriptor_workspace[slots[0] : slots[1]]),
                    ))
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
        with txl.if_(warp == 9), txl.then_():
            with txl.if_(_elected()), txl.then_():
              with mk.task("publish_descriptors", 9):
                slots = (9 * n_batch * _TENSOR_MAP_WORDS, 10 * n_batch * _TENSOR_MAP_WORDS)
                mk.take(launcher, 9, owns=(
                    R(base_checkpoint[0:16]), R(cu_seqlens[0 : n_batch + 1]),
                    W(descriptor_workspace[slots[0] : slots[1]]),
                ))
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
                    slot = descriptor_workspace.ptr_to([(9 * n_batch + batch) * _TENSOR_MAP_WORDS])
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
    beta_dtype = "bfloat16" if beta_sigmoid else "float32"
    thor_state_path = resolve_backend_config(backend_config)["cuda"]["arch"] == "sm_110a" and (
        use_initial_state or use_dstate_in or use_dstate0
    )
    cg1_regs = 184 if thor_state_path else 168
    support_regs = 40 if thor_state_path else 56

    @txl.kernel()
    def main(
        descriptor_workspace: txl.Tensor((txl.int64(),), "int64"),
        n_desc: "int32",
        a_log: txl.Tensor((txl.int64(),), "float32"),
        dt_bias: txl.Tensor((txl.int64(),), "float32"),
        beta: txl.Tensor((txl.int64(),), beta_dtype),
        cu_seqlens: txl.Tensor((txl.int64(),), "int32"),
        dgate: txl.Tensor((txl.int64(),), "float32"),
        dbeta: txl.Tensor((txl.int64(),), beta_dtype),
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
            backend_config=resolve_backend_config(backend_config),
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

        # ---- links (records/cudnn_sm100_kda_bprop_f16/plan.md): each on the source's barrier word, as the source waits ------------------------
        bars, tmem_mailbox = _shared_views(pool.pool)
        links = {name: mk.link(mk.contracts.Mbarrier, bars[name], wait_hint=_TRY_WAIT_TICKS) for name in _LINKED}
        launcher = mk.link()
        # The source's __syncthreads after the diagonal zero fill publishes the fill to CG0.
        diagonal_join = mk.link(mk.contracts.NamedBarrier, count=512, rendezvous=True)

        def sm(offset, size, kind=W, when=True):
            """Shared bytes [offset, offset + size) of the arena; empty where ``when`` is false."""
            if when is False:
                return ()
            if when is not True:
                size = txl.if_then_else(when, size, 0)
            return (kind(arena[offset : offset + size]),)

        def tm(column, width, kind=W, when=True, lanes=(0, 128)):
            """TMEM columns [column, column + width) of ``lanes`` (all 128 by default); empty where ``when`` is
            false."""
            if when is False:
                return ()
            if when is not True:
                width = txl.if_then_else(when, width, 0)
            return (kind((tmem_mailbox, lanes[0], lanes[1], column, column + width)),)

        # Shared buffers (byte offset, size).
        def q_s(st): return (_SMEM_Q + st * 4096, 4096)
        def k_s(st): return (_SMEM_K + st * 4096, 4096)
        def gate_s(st): return (_SMEM_GATE + st * 8192, 8192)
        def do_s(st): return (_SMEM_DO + st * 4096, 4096)
        def v_s(st): return (_SMEM_V + st * 4096, 4096)
        def dv_s(st): return (_SMEM_DV + st * 4096, 4096)
        def beta_s(st): return (_SMEM_BETA + st * 64, 64)
        def norm_s(st): return (_SMEM_NORM + st * 128, 128)
        def k_decay_s(st): return (_SMEM_K_DECAY + st * 4096, 4096)
        def k_inv_s(st): return (_SMEM_K_INV + st * 4096, 4096)
        def k_restore_s(st): return (_SMEM_K_RESTORE + st * 4096, 4096)
        def q_decay_s(st): return (_SMEM_Q_DECAY + st * 4096, 4096)
        def diag_s(st): return (_SMEM_DIAG + st * 4096, 4096)
        def a_s(st): return (_SMEM_INTERMEDIATE + st * 2560, 512)
        def tinv_s(st): return (_SMEM_INTERMEDIATE + st * 2560 + 512, 512)
        def da_s(st): return (_SMEM_INTERMEDIATE + st * 2560 + 1024, 512)
        def dm_s(st): return (_SMEM_INTERMEDIATE + st * 2560 + 1536, 1024)
        STATE_S, DSTATE_S = (_SMEM_STATE, 32768), (_SMEM_DSTATE, 32768)
        U_S, DY_S, DQ_S, DK_S, DG_S = (_SMEM_U, 4096), (_SMEM_DY, 4096), (_SMEM_DQ, 4096), (_SMEM_DK, 4096), (_SMEM_DGATE, 8192)
        RED0_S, RED1_S, BETA_M_S = (_SMEM_RED0, 256), (_SMEM_RED1, 256), (_SMEM_BETA_M, 64)
        # Tensor Memory regions (first column, width).
        DSTATE, DSI = (_TMEM_DSTATE, 128), (_TMEM_DSTATE_INPUT, 64)
        def sti(st): return (_TMEM_STATE_INPUT + st * 64, 64)
        SKD, U_T, DU_T, DQ_T = (_TMEM_STATE_K_DY, 16), (_TMEM_U, 16), (_TMEM_DU, 16), (_TMEM_DQ, 16)
        DKD, DKI, DKR = (_TMEM_DK_DECAY, 16), (_TMEM_DK_INV, 16), (_TMEM_DK_RESTORE, 16)
        YN, DUI = (_TMEM_Y_NEG_BETA_DY, 8), (_TMEM_DU_INPUT, 8)
        def q_raw_t(st): return (_TMEM_Q_RAW + st * 8, 8)
        def k_raw_t(st): return (_TMEM_K_RAW + st * 8, 8)

        # The launch's give of each done barrier's first cycle (a ring's empty barrier starts complete).
        for st in range(2):
            mk.give(links["q_done"], st, at=(st, 1), completion="init", owns=sm(*q_s(st)))
            mk.give(links["k_done"], st, at=(st, 1), completion="init", owns=sm(*k_s(st)))
            mk.give(links["gate_done"], st, at=(st, 1), completion="init", owns=sm(*gate_s(st)))
            mk.give(links["do_done"], st, at=(st, 1), completion="init", owns=sm(*do_s(st)))
            mk.give(links["v_done"], st, at=(st, 1), completion="init", owns=sm(*v_s(st)))
            # Both readers of STATE_INPUT release it, each on its own barrier: each initial phase is one read share.
            mk.give(links["state_input_mma_done"], st, at=(st, 1), completion="init", owns=tm(*sti(st), R))
            mk.give(links["state_input_cg2_done"], st, at=(st, 1), completion="init", owns=tm(*sti(st), R))
            mk.give(links["decay_done"], st, at=(st, 1), completion="init",
                    owns=sm(*k_decay_s(st)) + sm(*k_inv_s(st)) + sm(*q_decay_s(st)) + sm(*k_restore_s(st)))
            mk.give(links["tinv_done"], st, at=(st, 1), completion="init", owns=sm(*tinv_s(st)))
            mk.give(links["a_done"], st, at=(st, 1), completion="init", owns=sm(*a_s(st)))
            mk.give(links["da_done"], st, at=(st, 1), completion="init", owns=sm(*da_s(st)))
            mk.give(links["dm_done"], st, at=(st, 1), completion="init", owns=sm(*dm_s(st)))
            mk.give(links["dv_stg_done"], st, at=(st, 1), completion="init", owns=sm(*dv_s(st)))
        for st in range(4):
            mk.give(links["beta_done"], st, at=(st, 1), completion="init", owns=sm(*beta_s(st)))
            mk.give(links["qk_done"], st, at=(st, 1), completion="init",
                    owns=tm(*q_raw_t(st)) + tm(*k_raw_t(st)) + (sm(*norm_s(st)) if l2norm else ()))
        mk.give(links["state_mma_done"], 0, at=(0, 1), completion="init", owns=sm(*STATE_S, R))
        mk.give(links["state_cg0_done"], 0, at=(0, 1), completion="init", owns=sm(*STATE_S, R))
        mk.give(links["dqk_done"], 0, at=(0, 1), completion="init",
                owns=tm(*DQ_T) + tm(*DKD) + tm(*DKI) + tm(*DKR))
        mk.give(links["dstate_smem_mma_done"], 0, at=(0, 1), completion="init", owns=sm(*DSTATE_S, R))
        mk.give(links["dstate_smem_cg2_done"], 0, at=(0, 1), completion="init", owns=sm(*DSTATE_S, R))
        mk.give(links["dq_stg_done"], 0, at=(0, 1), completion="init", owns=sm(*DQ_S))
        mk.give(links["dk_stg_done"], 0, at=(0, 1), completion="init", owns=sm(*DK_S))
        mk.give(links["dgate_stg_done"], 0, at=(0, 1), completion="init", owns=sm(*DG_S))

        # The two diagonal stages are born zero and later receive only their
        # diagonal entries from CG0.
        with mk.task("zero_diagonal", 0):
            mk.take(launcher, 0, owns=sm(_SMEM_DIAG, 8192))
            with txl.unroll(8) as diagonal_pass:
                element = thread + diagonal_pass * 512
                txl.ptx.st.shared.b16(arena.ptr_to([_SMEM_DIAG + element * 2]), txl.uint16(0))
            mk.give(diagonal_join, 0, at=(0,), owns=sm(_SMEM_DIAG, 8192))
        txl.ptx.fence.mbarrier_init.release.cluster()
        with mk.task("diagonal_join", 0):
            # CG0 writes the diagonal entries and hands the tiles to the MMA warp; the other roles take nothing.
            mk.take(diagonal_join, 0, at=(0,), owns=sm(_SMEM_DIAG, 8192, when=warp < 4))
            with txl.if_(warp < 4), txl.then_():
                mk.give(launcher, 0, owns=sm(_SMEM_DIAG, 8192))

        total_tiles = txl.local_scalar("int32")
        txl.ptx.ld.global_.s32(total_tiles, work_count.ptr_to([0]))
        roles = txl.specialize()
        cg0 = roles.role("cg0", warps=range(0, 4), regs=144)
        cg1 = roles.role("cg1", warps=range(4, 8), regs=cg1_regs)
        cg2 = roles.role("cg2", warps=range(8, 12), regs=144)
        super_mma = roles.role("super_mma", warps=[12], regs=support_regs)
        tcgen = roles.role("tcgen", warps=[13], regs=support_regs)
        tma = roles.role("tma", warps=[14], regs=support_regs)
        epilogue = roles.role("epilogue", warps=[15], regs=support_regs)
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
                    _wait_barrier(arena, 856, sched_producer.stage, sched_producer.phase)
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
                    with txl.if_(_elected()), txl.then_():
                        _arrive_barrier(arena, 792, sched_producer.stage)
                    sched_producer.advance()

                head_q = head if q_ratio == 1 else head // q_ratio
                head_k = head if k_ratio == 1 else head // k_ratio
                head_v = head if v_ratio == 1 else head // v_ratio
                desc_q = _descriptor_slot(descriptor_workspace, n_desc, 0, batch)
                desc_k = _descriptor_slot(descriptor_workspace, n_desc, 1, batch)
                desc_v = _descriptor_slot(descriptor_workspace, n_desc, 2, batch)
                desc_gate = _descriptor_slot(descriptor_workspace, n_desc, 3, batch)
                desc_do = _descriptor_slot(descriptor_workspace, n_desc, 4, batch)
                desc_state = _descriptor_slot(descriptor_workspace, n_desc, 9, batch)
                with txl.if_(_elected()), txl.then_():
                    for desc in (desc_q, desc_k, desc_v, desc_gate, desc_do, desc_state):
                        txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(desc)

                num_chunks = cend - wstart

                def descriptor_image(array):
                    """The 128-byte descriptor of ``array`` for this sequence (the prologue's image), read by the TMA."""
                    word = (txl.cast(array, "int64") * n_desc + batch) * _TENSOR_MAP_WORDS
                    return R(descriptor_workspace[word : word + _TENSOR_MAP_WORDS])

                def box(desc, head_index, token):
                    # The chunk's 16 tokens of the sequence, clipped by the descriptor.
                    return R(tensor_map(desc, (0, 128), (head_index, head_index + 1), (token, token + _BT)))

                with txl.serial(num_chunks, unroll=False) as reverse_index:
                    chunk = cend - 1 - reverse_index
                    token = chunk * _BT
                    raw_stage = raw.stage
                    raw_phase = raw.phase
                    with txl.if_(_elected()), txl.then_():
                      with mk.task("load_chunk", (tile, chunk)):
                        # The chunk's boxes and their descriptors; the copies read them after the issue, so the
                        # task keeps them.
                        mk.take(launcher, tile, owns=(
                            box(desc_q, head_q, token), box(desc_k, head_k, token), box(desc_gate, head, token),
                            box(desc_do, head, token), box(desc_v, head_v, token), descriptor_image(0),
                            descriptor_image(1), descriptor_image(2), descriptor_image(3), descriptor_image(4),
                        ))
                        mk.take(links["q_done"], raw_stage, at=(raw_stage, raw_phase), owns=sm(*q_s(raw_stage)))
                        mk.give(links["q_ready"], raw_stage, at=(raw_stage,), owns=(), completion="target", tx=4096)
                        for d_coord in (0, 64):
                            txl.ptx[_TMA_G2S_3D](
                                arena.ptr_to(
                                    [_SMEM_Q + txl.cast(raw_stage, "int32") * 4096 + d_coord * 32]
                                ),
                                desc_q,
                                txl.int32(d_coord),
                                txl.cast(head_q, "int32"),
                                txl.cast(token, "int32"),
                                _barrier_ptr(arena, 0, raw_stage),
                                txl.uint64(0),
                            )
                        mk.give(links["q_ready"], raw_stage, at=(raw_stage,), owns=sm(*q_s(raw_stage)),
                                completion="target")
                        mk.take(links["k_done"], raw_stage, at=(raw_stage, raw_phase), owns=sm(*k_s(raw_stage)))
                        mk.give(links["k_ready"], raw_stage, at=(raw_stage,), owns=(), completion="target", tx=4096)
                        for d_coord in (0, 64):
                            txl.ptx[_TMA_G2S_3D](
                                arena.ptr_to(
                                    [_SMEM_K + txl.cast(raw_stage, "int32") * 4096 + d_coord * 32]
                                ),
                                desc_k,
                                txl.int32(d_coord),
                                txl.cast(head_k, "int32"),
                                txl.cast(token, "int32"),
                                _barrier_ptr(arena, 32, raw_stage),
                                txl.uint64(0),
                            )
                        mk.give(links["k_ready"], raw_stage, at=(raw_stage,), owns=sm(*k_s(raw_stage)),
                                completion="target")
                        mk.take(links["gate_done"], raw_stage, at=(raw_stage, raw_phase), owns=sm(*gate_s(raw_stage)))
                        mk.give(links["gate_ready"], raw_stage, at=(raw_stage,), owns=(), completion="target",
                                tx=8192)
                        for d_coord in (0, 32, 64, 96):
                            txl.ptx[_TMA_G2S_3D](
                                arena.ptr_to(
                                    [
                                        _SMEM_GATE
                                        + txl.cast(raw_stage, "int32") * 8192
                                        + d_coord * 64
                                    ]
                                ),
                                desc_gate,
                                txl.int32(d_coord),
                                txl.cast(head, "int32"),
                                txl.cast(token, "int32"),
                                _barrier_ptr(arena, 64, raw_stage),
                                txl.uint64(0),
                            )
                        mk.give(links["gate_ready"], raw_stage, at=(raw_stage,), owns=sm(*gate_s(raw_stage)),
                                completion="target")
                        mk.take(links["do_done"], raw_stage, at=(raw_stage, raw_phase), owns=sm(*do_s(raw_stage)))
                        mk.give(links["do_ready"], raw_stage, at=(raw_stage,), owns=(), completion="target", tx=4096)
                        for d_coord in (0, 64):
                            txl.ptx[_TMA_G2S_3D](
                                arena.ptr_to(
                                    [_SMEM_DO + txl.cast(raw_stage, "int32") * 4096 + d_coord * 32]
                                ),
                                desc_do,
                                txl.int32(d_coord),
                                txl.cast(head, "int32"),
                                txl.cast(token, "int32"),
                                _barrier_ptr(arena, 96, raw_stage),
                                txl.uint64(0),
                            )
                        mk.give(links["do_ready"], raw_stage, at=(raw_stage,), owns=sm(*do_s(raw_stage)),
                                completion="target")
                        mk.take(links["v_done"], raw_stage, at=(raw_stage, raw_phase), owns=sm(*v_s(raw_stage)))
                        mk.give(links["v_ready"], raw_stage, at=(raw_stage,), owns=(), completion="target", tx=4096)
                        for d_coord in (0, 64):
                            txl.ptx[_TMA_G2S_3D](
                                arena.ptr_to(
                                    [_SMEM_V + txl.cast(raw_stage, "int32") * 4096 + d_coord * 32]
                                ),
                                desc_v,
                                txl.int32(d_coord),
                                txl.cast(head_v, "int32"),
                                txl.cast(token, "int32"),
                                _barrier_ptr(arena, 128, raw_stage),
                                txl.uint64(0),
                            )
                        mk.give(links["v_ready"], raw_stage, at=(raw_stage,), owns=sm(*v_s(raw_stage)),
                                completion="target")

                    first_state_chunk = 0 if use_initial_state else 1
                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        with txl.if_(_elected()), txl.then_():
                          with mk.task("load_chunk", (tile, chunk)):
                            mk.take(launcher, tile, owns=(
                                R(tensor_map(desc_state, (0, 128), (0, 128), (chunk, chunk + 1), (head, head + 1))),
                                descriptor_image(9),
                            ))
                            # Both readers release the checkpoint, each on its own barrier: one read share from
                            # each, then W back through the launcher.
                            mk.take(links["state_cg0_done"], state_cursor.stage,
                                    at=(state_cursor.stage, state_cursor.phase), owns=sm(*STATE_S, R))
                            mk.give(launcher, tile, owns=sm(*STATE_S, R))
                            mk.take(links["state_mma_done"], state_cursor.stage,
                                    at=(state_cursor.stage, state_cursor.phase), owns=sm(*STATE_S, R))
                            mk.give(launcher, tile, owns=sm(*STATE_S, R))
                            mk.take(launcher, tile, owns=sm(*STATE_S))
                            mk.give(links["state_ready"], state_cursor.stage, at=(state_cursor.stage,), owns=(),
                                    completion="target", tx=32768)
                            for value_coord in (0, 64):
                                txl.ptx[_TMA_G2S_4D](
                                    arena.ptr_to([_SMEM_STATE + value_coord * 256]),
                                    desc_state,
                                    txl.int32(value_coord),
                                    txl.int32(0),
                                    txl.cast(chunk, "int32"),
                                    txl.cast(head, "int32"),
                                    _barrier_ptr(arena, 160, state_cursor.stage),
                                    txl.uint64(0),
                                )
                            mk.give(links["state_ready"], state_cursor.stage, at=(state_cursor.stage,),
                                    owns=sm(*STATE_S), completion="target")
                        state_cursor.advance()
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
                    beta_stage = serial % 4
                    task = mk.task("super_mma", (tile, item[5] - 1 - reverse_index))
                    task.__enter__()
                    later = serial > 0
                    # The previous chunk's U and DY read shares, kept to this chunk's TINV_READY (records/cudnn_sm100_kda_bprop_f16/plan.md).
                    mk.take(launcher, tile, owns=sm(*U_S, R, when=later) + sm(*DY_S, R, when=later))
                    mk.take(links["tinv_done"], inter_stage, at=(inter_stage, (serial // 2 + 1) & 1),
                            owns=sm(*tinv_s(inter_stage)))
                    mk.take(links["decay_ready"], decay_stage, at=(decay_stage, (serial // 2) & 1),
                            owns=sm(*k_decay_s(decay_stage), R) + sm(*k_inv_s(decay_stage), R))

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

                    mk.take(links["beta_ready"], beta_stage, at=(beta_stage, (serial // 4) & 1),
                            owns=sm(*beta_s(beta_stage), R))
                    beta_lo = txl.local_scalar("float32")
                    beta_hi = txl.local_scalar("float32")
                    txl.ptx.ld.shared.f32(
                        beta_lo, arena.ptr_to([_SMEM_BETA + (beta_stage * 16 + row_lo) * 4])
                    )
                    txl.ptx.ld.shared.f32(
                        beta_hi, arena.ptr_to([_SMEM_BETA + (beta_stage * 16 + row_hi) * 4])
                    )
                    mk.give(links["beta_done"], beta_stage, at=(beta_stage,), owns=sm(*beta_s(beta_stage), R))

                    strict = txl.alloc_local((8,), "float32")
                    l_word = txl.alloc_local((4,), "uint32")
                    rounded = txl.alloc_local((8,), "float32")
                    tinv = txl.alloc_local((8,), "float32")
                    for accum_index in range(8):
                        row_coord = row_hi if accum_index % 4 >= 2 else row_lo
                        col_coord = (accum_index // 4) * 8 + 2 * (lane % 4)
                        if accum_index % 2:
                            col_coord = col_coord + 1
                        lower = txl.if_then_else(row_coord > col_coord, kk[accum_index], 0.0)
                        beta_value = beta_lo if accum_index % 4 < 2 else beta_hi
                        txl.assign(strict[accum_index], lower * beta_value)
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
                    mk.give(links["tinv_ready"], inter_stage, at=(inter_stage,),
                            owns=sm(*tinv_s(inter_stage)) + sm(*k_decay_s(decay_stage), R)
                            + sm(*k_inv_s(decay_stage), R) + sm(*U_S, R, when=later) + sm(*DY_S, R, when=later))

                    mk.take(links["dm_done"], inter_stage, at=(inter_stage, (serial // 2 + 1) & 1),
                            owns=sm(*dm_s(inter_stage)))
                    with txl.if_(serial == 0), txl.then_():
                        mk.take(launcher, tile, owns=sm(*BETA_M_S))
                    # U was released on U_SMEM_READY, before DY_SMEM_READY: a wait of that phase, complete already
                    # (records/cudnn_sm100_kda_bprop_f16/plan.md, change 12).
                    mk.take(links["u_smem_ready"], 0, at=(0, dy_smem_consumer.phase), owns=sm(*U_S, R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    mk.take(links["dy_smem_ready"], 0, at=(0, dy_smem_consumer.phase),
                            owns=sm(*DY_S, R) + sm(*BETA_M_S, when=later))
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
                    bsum_lo = txl.local_scalar("float32", init=txl.float32(0.0))
                    bsum_hi = txl.local_scalar("float32", init=txl.float32(0.0))
                    for accum_index in range(8):
                        row_coord = row_hi if accum_index % 4 >= 2 else row_lo
                        col_coord = (accum_index // 4) * 8 + 2 * (lane % 4)
                        if accum_index % 2:
                            col_coord = col_coord + 1
                        beta_value = beta_lo if accum_index % 4 < 2 else beta_hi
                        txl.assign(
                            strict[accum_index],
                            txl.if_then_else(
                                row_coord > col_coord, dm[accum_index] * beta_value, 0.0
                            ),
                        )
                        contribution = txl.if_then_else(
                            row_coord > col_coord, dm[accum_index] * kk[accum_index], 0.0
                        )
                        if accum_index % 4 < 2:
                            txl.assign(bsum_lo, bsum_lo + contribution)
                        else:
                            txl.assign(bsum_hi, bsum_hi + contribution)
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
                    mk.give(links["dm_ready"], inter_stage, at=(inter_stage,), owns=sm(*dm_s(inter_stage)))

                    txl.assign(bsum_lo, bsum_lo + _shuffle_xor_f32(bsum_lo, 1))
                    txl.assign(bsum_lo, bsum_lo + _shuffle_xor_f32(bsum_lo, 2))
                    txl.assign(bsum_hi, bsum_hi + _shuffle_xor_f32(bsum_hi, 1))
                    txl.assign(bsum_hi, bsum_hi + _shuffle_xor_f32(bsum_hi, 2))
                    with txl.if_(lane % 4 == 0), txl.then_():
                        txl.ptx.st.shared.f32(arena.ptr_to([_SMEM_BETA_M + row_lo * 4]), -bsum_lo)
                        txl.ptx.st.shared.f32(arena.ptr_to([_SMEM_BETA_M + row_hi * 4]), -bsum_hi)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["beta_m_ready"], 0, at=(0,), owns=sm(*BETA_M_S))
                    # The U and DY shares stay with this warp to the next chunk's TINV_READY.
                    mk.give(launcher, tile, owns=sm(*U_S, R) + sm(*DY_S, R))
                    task.__exit__(None, None, None)

                txl.assign(chunk_serial_base, chunk_serial_base + num_chunks)
                if dynamic_scheduler:
                    _wait_barrier(arena, 792, sched_consumer.stage, sched_consumer.phase)
                    txl.ptx.ld.shared.s32(
                        tile,
                        arena.ptr_to([_SMEM_SCHED + txl.cast(sched_consumer.stage, "int32") * 4]),
                    )
                    # Every lane read the ticket: joined before the elected lane releases the slot (records/cudnn_sm100_kda_bprop_f16/plan.md, change 7).
                    txl.cuda.warp_sync()
                    with txl.if_(_elected()), txl.then_():
                        _arrive_barrier(arena, 856, sched_consumer.stage)
                    sched_consumer.advance()
                else:
                    txl.assign(tile, tile + num_sms)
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
            neg_beta_dy_consumer = txl.PipelineState(1, phase=0)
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
                    dv_lead = _raw_smem_descriptor(
                        arena, _SMEM_DV + (serial % 2) * 4096, 16, 1024, 2
                    )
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

                    first_state_chunk = 0 if use_initial_state else 1
                    state_chunk = chunk >= first_state_chunk
                    later = serial > 0
                    task = mk.task("mma", (tile, chunk))
                    task.__enter__()
                    # The TMEM this warp keeps between chunks: STATE_K_DY, U and DU (from NEG_BETA_DY_READY,
                    # U_SMEM_READY and DU_INPUT_READY of the previous chunk), and DSTATE before a row's first chunk
                    # that has no incoming dstate (from the previous row's ROW_DONE).
                    mk.take(launcher, tile, owns=tm(*SKD) + tm(*U_T) + tm(*DU_T) + tm(*DSTATE, when=txl.Not(has_dstate)))
                    mk.take(links["decay_ready"], decay_stage, at=(decay_stage, decay_phase),
                            owns=sm(*k_decay_s(decay_stage), R) + sm(*k_inv_s(decay_stage), R))
                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        mk.take(links["state_ready"], state_consumer.stage,
                                at=(state_consumer.stage, state_consumer.phase), owns=sm(*STATE_S, R))
                        _tcgen_mma_ss(
                            tmem_base + _TMEM_STATE_K_DY,
                            state_direct,
                            k_decay_lead,
                            134481040,
                            m=128,
                            n=16,
                            k_extent=128,
                        )
                        mk.give(links["state_k_ready"], 0, at=(0,), owns=tm(*SKD), completion="tcgen05",
                                pred=txl.cuda.elect_sync())
                        mk.give(links["state_mma_done"], state_consumer.stage, at=(state_consumer.stage,),
                                owns=sm(*STATE_S, R), completion="tcgen05", pred=txl.cuda.elect_sync())
                        state_consumer.advance()

                    mk.take(links["dqk_done"], 0, at=(0, dqk_done_consumer.phase),
                            owns=tm(*DQ_T) + tm(*DKD) + tm(*DKI) + tm(*DKR))
                    dqk_done_consumer.advance()
                    mk.take(links["state_input_ready"], serial % 2, at=(serial % 2, (serial // 2) & 1),
                            owns=tm(*sti(serial % 2), R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    mk.take(links["do_ready"], raw_stage, at=(raw_stage, (serial // 2) & 1),
                            owns=sm(*do_s(raw_stage), R))
                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        _tcgen_mma_ts(
                            tmem_base + _TMEM_DQ,
                            tmem_base + _TMEM_STATE_INPUT + (serial % 2) * 64,
                            do_lead,
                            134481040,
                            n=16,
                            k_extent=128,
                        )

                    mk.take(links["restore_ready"], decay_stage, at=(decay_stage, decay_phase),
                            owns=sm(*q_decay_s(decay_stage), R) + sm(*k_restore_s(decay_stage), R)
                            + sm(*diag_s(decay_stage), R))
                    with txl.if_(has_dstate), txl.then_():
                        mk.take(links["dstate_input_ready"], 0, at=(0, dstate_input_consumer.phase),
                                owns=tm(*DSTATE) + tm(*DSI, R))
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

                    # A, and the epilogue's K_INV, Q_DECAY and (the previous chunk's) U shares.
                    mk.take(links["a_ready"], inter_stage, at=(inter_stage, inter_phase),
                            owns=sm(*a_s(inter_stage), R) + sm(*k_inv_s(decay_stage), R)
                            + sm(*q_decay_s(decay_stage), R) + sm(*U_S, R, when=later))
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
                    mk.give(links["du_ready"], 0, at=(0,), owns=tm(*DU_T) + tm(*DSTATE, when=has_dstate),
                            completion="tcgen05", pred=txl.cuda.elect_sync())
                    mk.give(links["a_done"], inter_stage, at=(inter_stage,), owns=sm(*a_s(inter_stage), R),
                            completion="tcgen05", pred=txl.cuda.elect_sync())
                    task.__exit__(None, None, None)
                    with txl.if_(has_dstate), txl.then_():
                        # The block-diagonal MMAs wrote DSTATE in N=16 slices; this N=128 MMA accumulates into it, a
                        # different shape and accumulator: not a pipelined pair (PTX 9.7.18.6.2). This warp waits
                        # the DU_READY commit that tracks them (records/cudnn_sm100_kda_bprop_f16/plan.md, change 13), in a Task of its own (a give and
                        # its take belong to different Tiles), and returns DSTATE to the launch for the MMA below.
                        with mk.task("mma_diagonal_wait", (tile, chunk)):
                            mk.take(links["du_ready"], 0, at=(0, serial & 1), owns=tm(*DSTATE))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            mk.give(launcher, tile, owns=tm(*DSTATE))
                    task = mk.task("mma", (tile, chunk))
                    task.__enter__()
                    mk.take(launcher, tile, owns=tm(*DSTATE, when=has_dstate))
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

                    # TINV, and super MMA's K_DECAY, K_INV and (the previous chunk's) U and DY shares.
                    mk.take(links["tinv_ready"], inter_stage, at=(inter_stage, inter_phase),
                            owns=sm(*tinv_s(inter_stage), R) + sm(*k_decay_s(decay_stage), R)
                            + sm(*k_inv_s(decay_stage), R) + sm(*U_S, R, when=later) + sm(*DY_S, R, when=later))
                    mk.take(links["y_ready"], 0, at=(0, y_consumer.phase),
                            owns=tm(*YN, R) + tm(*SKD, when=state_chunk))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    y_consumer.advance()
                    _tcgen_mma_ts(
                        tmem_base + _TMEM_U,
                        tmem_base + _TMEM_Y_NEG_BETA_DY,
                        inter_tinv,
                        134481040,
                        n=16,
                        k_extent=16,
                    )
                    # U, Y back, and the dO share (the last MMA reading dO is done); the epilogue's and super MMA's
                    # U and DY shares of the previous chunk relayed to their writer.
                    mk.give(links["u_ready"], 0, at=(0,),
                            owns=tm(*U_T) + tm(*YN, R) + sm(*do_s(raw_stage), R) + sm(*U_S, R, when=later)
                            + sm(*U_S, R, when=later) + sm(*DY_S, R, when=later),
                            completion="tcgen05", pred=txl.cuda.elect_sync())

                    mk.take(links["du_input_ready"], 0, at=(0, du_consumer.phase), owns=tm(*DUI, R) + tm(*DU_T))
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
                    mk.give(links["dy_ready"], 0, at=(0,), owns=tm(*SKD) + tm(*DUI, R), completion="tcgen05",
                            pred=txl.cuda.elect_sync())
                    mk.give(links["tinv_done"], inter_stage, at=(inter_stage,), owns=sm(*tinv_s(inter_stage), R),
                            completion="tcgen05", pred=txl.cuda.elect_sync())

                    mk.take(links["u_smem_ready"], 0, at=(0, u_smem_consumer.phase), owns=sm(*U_S, R) + tm(*U_T))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    u_smem_consumer.advance()
                    with txl.if_(has_dstate), txl.then_():
                        mk.take(links["dstate_smem_ready"], 0, at=(0, dstate_smem_consumer.phase),
                                owns=sm(*DSTATE_S, R))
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
                        mk.give(links["dk_restore_ready"], 0, at=(0,), owns=tm(*DKR), completion="tcgen05",
                                pred=txl.cuda.elect_sync())
                        mk.give(links["dstate_smem_mma_done"], 0, at=(0,), owns=sm(*DSTATE_S, R),
                                completion="tcgen05", pred=txl.cuda.elect_sync())

                    mk.take(links["neg_beta_dy_ready"], 0, at=(0, neg_beta_dy_consumer.phase),
                            owns=tm(*YN, R) + tm(*SKD))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    neg_beta_dy_consumer.advance()
                    _tcgen_mma_ts(
                        tmem_base + _TMEM_DSTATE,
                        tmem_base + _TMEM_Y_NEG_BETA_DY,
                        k_decay_trans,
                        136381584,
                        n=128,
                        k_extent=16,
                        b_transpose=True,
                        accumulate=True,
                    )
                    # DSTATE (and DSTATE_INPUT, Y back) to CG1, with this warp's U share (GEMM 10 is done).
                    mk.give(links["dstate_ready"], 0, at=(0,),
                            owns=tm(*DSTATE) + tm(*DSI, R, when=has_dstate) + tm(*YN, R) + sm(*U_S, R),
                            completion="tcgen05", pred=txl.cuda.elect_sync())

                    mk.take(links["da_ready"], inter_stage, at=(inter_stage, inter_phase),
                            owns=sm(*da_s(inter_stage), R))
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
                    # DQ; DK_RESTORE too when GEMM 10 did not run (CG2 returns all four on DQK_DONE).
                    mk.give(links["dq_ready"], 0, at=(0,), owns=tm(*DQ_T) + tm(*DKR, when=txl.Not(has_dstate)),
                            completion="tcgen05", pred=txl.cuda.elect_sync())
                    mk.give(links["da_done"], inter_stage, at=(inter_stage,), owns=sm(*da_s(inter_stage), R),
                            completion="tcgen05", pred=txl.cuda.elect_sync())

                    mk.take(links["dv_stg_ready"], serial % 2, at=(serial % 2, (serial // 2) & 1),
                            owns=sm(*dv_s(serial % 2), R))
                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        _tcgen_mma_ts(
                            tmem_base + _TMEM_DK_DECAY,
                            tmem_base + _TMEM_STATE_INPUT + (serial % 2) * 64,
                            dv_lead,
                            134481040,
                            n=16,
                            k_extent=128,
                        )
                    mk.give(links["state_input_mma_done"], serial % 2, at=(serial % 2,),
                            owns=tm(*sti(serial % 2), R), completion="tcgen05", pred=txl.cuda.elect_sync())

                    mk.take(links["dm_ready"], inter_stage, at=(inter_stage, inter_phase),
                            owns=sm(*dm_s(inter_stage), R))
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
                    mk.give(links["dk_inv_ready"], 0, at=(0,), owns=tm(*DKI), completion="tcgen05",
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
                    # DK_DECAY, with this warp's dV-staging share (GEMM 13 is done): CG2 relays it to the store.
                    mk.give(links["dk_decay_ready"], 0, at=(0,), owns=tm(*DKD) + sm(*dv_s(serial % 2), R),
                            completion="tcgen05", pred=txl.cuda.elect_sync())
                    mk.give(links["dm_done"], inter_stage, at=(inter_stage,), owns=sm(*dm_s(inter_stage), R),
                            completion="tcgen05", pred=txl.cuda.elect_sync())
                    # The decay tiles' read shares: this warp's, super MMA's and the epilogue's.
                    mk.give(links["decay_done"], decay_stage, at=(decay_stage,),
                            owns=sm(*k_decay_s(decay_stage), R) * 2 + sm(*k_inv_s(decay_stage), R) * 3
                            + sm(*q_decay_s(decay_stage), R) * 2 + sm(*k_restore_s(decay_stage), R)
                            + sm(*diag_s(decay_stage), R),
                            completion="tcgen05", pred=txl.cuda.elect_sync())
                    mk.give(launcher, tile, owns=tm(*SKD) + tm(*U_T) + tm(*DU_T))
                    task.__exit__(None, None, None)

                # CG1 returns DSTATE after the row (records/cudnn_sm100_kda_bprop_f16/plan.md, change 11: only after a row with chunks).
                with txl.if_(_row_done(num_chunks)), txl.then_():
                  with mk.task("mma", (tile, wstart)):
                    # This warp's next DSTATE access follows the next chunk's STATE_INPUT_READY take and its fence
                    # (records/cudnn_sm100_kda_bprop_f16/plan.md, change 1).
                    mk.take(links["row_done"], 0, at=(0, dstate0_consumer.phase),
                            owns=() if use_dstate_in else tm(*DSTATE))
                    dstate0_consumer.advance()
                    if not use_dstate_in:
                        mk.give(launcher, tile, owns=tm(*DSTATE))
                txl.assign(serial_base, serial_base + num_chunks)
                if dynamic_scheduler:
                    _wait_barrier(arena, 792, sched_consumer.stage, sched_consumer.phase)
                    txl.ptx.ld.shared.s32(
                        tile,
                        arena.ptr_to([_SMEM_SCHED + txl.cast(sched_consumer.stage, "int32") * 4]),
                    )
                    # Every lane read the ticket: joined before the elected lane releases the slot (records/cudnn_sm100_kda_bprop_f16/plan.md, change 7).
                    txl.cuda.warp_sync()
                    with txl.if_(_elected()), txl.then_():
                        _arrive_barrier(arena, 856, sched_consumer.stage)
                    sched_consumer.advance()
                else:
                    txl.assign(tile, tile + num_sms)
            _wait_barrier(arena, 784, 0, 0)
            txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                txl.cast(tmem_base, "uint32"), txl.uint32(512)
            )
        with epilogue:
            store_leader = txl.local_scalar("uint32", init=txl.cuda.elect_sync())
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
            dv_store = txl.PipelineState(2, phase=0)

            def store_pending(pend_token, pend_writes, head, desc_dq, desc_dk, desc_dv, desc_dgate, tile, batch,
                              length):
                issue_store = txl.And(pend_writes, store_leader != txl.uint32(0))
                task = mk.task("store_chunk", (tile, pend_token // _BT))
                task.__enter__()
                with txl.if_(pend_writes), txl.then_():
                    # The chunk's output boxes and their descriptors; the bulk stores write them until the launch
                    # ends, so the task keeps them.
                    images = []
                    for array in (5, 6, 7, 8):
                        word = (txl.cast(array, "int64") * n_desc + batch) * _TENSOR_MAP_WORDS
                        images.append(R(descriptor_workspace[word : word + _TENSOR_MAP_WORDS]))
                    mk.take(launcher, tile, owns=tuple(
                        W(tensor_map(desc, (0, 128), (head, head + 1), (pend_token, txl.min(pend_token + _BT, length))))
                        for desc in (desc_dq, desc_dk, desc_dgate, desc_dv)) + tuple(images))
                # The dQ staging, and the MMA warp's dV-staging share relayed by CG2.
                mk.take(links["dq_stg_ready"], 0, at=(0, dq_store.phase),
                        owns=sm(*DQ_S, R) + sm(*dv_s(dv_store.stage), R))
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
                mk.take(links["dk_stg_ready"], 0, at=(0, dk_store.phase), owns=sm(*DK_S, R))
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
                mk.take(links["dgate_stg_ready"], 0, at=(0, dgate_store.phase), owns=sm(*DG_S, R))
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
                mk.take(links["dv_stg_ready"], dv_store.stage, at=(dv_store.stage, dv_store.phase),
                        owns=sm(*dv_s(dv_store.stage), R))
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
                txl.ptx.cp.async_.bulk.wait_group.read(3)
                mk.give(links["dq_stg_done"], 0, at=(0,), owns=sm(*DQ_S, R))
                txl.ptx.cp.async_.bulk.wait_group.read(2)
                mk.give(links["dk_stg_done"], 0, at=(0,), owns=sm(*DK_S, R))
                txl.ptx.cp.async_.bulk.wait_group.read(1)
                mk.give(links["dgate_stg_done"], 0, at=(0,), owns=sm(*DG_S, R))
                txl.ptx.cp.async_.bulk.wait_group.read(0)
                mk.give(links["dv_stg_done"], dv_store.stage, at=(dv_store.stage,), owns=sm(*dv_s(dv_store.stage), R) * 2)
                task.__exit__(None, None, None)
                dq_store.advance()
                dk_store.advance()
                dgate_store.advance()
                dv_store.advance()

            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                batch = item[0]
                head = item[1]
                wstart = item[2]
                wend = item[3]
                cend = item[5]
                num_chunks = cend - wstart
                desc_dq = _descriptor_slot(descriptor_workspace, n_desc, 5, batch)
                desc_dk = _descriptor_slot(descriptor_workspace, n_desc, 6, batch)
                desc_dv = _descriptor_slot(descriptor_workspace, n_desc, 7, batch)
                desc_dgate = _descriptor_slot(descriptor_workspace, n_desc, 8, batch)
                with txl.if_(_elected()), txl.then_():
                    for desc in (desc_dq, desc_dk, desc_dv, desc_dgate):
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

                    later = serial > 0
                    task = mk.task("a_tiles", (tile, chunk))
                    task.__enter__()
                    # The previous chunk's U read share, kept to this chunk's A_READY (records/cudnn_sm100_kda_bprop_f16/plan.md).
                    mk.take(launcher, tile, owns=sm(*U_S, R, when=later))
                    mk.take(links["a_done"], inter_stage, at=(inter_stage, (serial // 2 + 1) & 1),
                            owns=sm(*a_s(inter_stage)))
                    # K_INV was released on DECAY_READY, before RESTORE_READY: a wait of that phase, complete already
                    # (records/cudnn_sm100_kda_bprop_f16/plan.md, change 12).
                    mk.take(links["decay_ready"], decay_stage, at=(decay_stage, (serial // 2) & 1),
                            owns=sm(*k_inv_s(decay_stage), R))
                    mk.take(links["restore_ready"], decay_stage, at=(decay_stage, (serial // 2) & 1),
                            owns=sm(*q_decay_s(decay_stage), R))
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
                    mk.give(links["a_ready"], inter_stage, at=(inter_stage,),
                            owns=sm(*a_s(inter_stage)) + sm(*k_inv_s(decay_stage), R) + sm(*q_decay_s(decay_stage), R)
                            + sm(*U_S, R, when=later))

                    mk.take(links["u_smem_ready"], 0, at=(0, u_consumer.phase),
                            owns=sm(*U_S, R) + sm(*do_s(raw_stage), R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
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
                    mk.give(links["do_done"], raw_stage, at=(raw_stage,), owns=sm(*do_s(raw_stage), R))
                    mk.take(links["da_done"], inter_stage, at=(inter_stage, (serial // 2 + 1) & 1),
                            owns=sm(*da_s(inter_stage)))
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
                    mk.give(links["da_ready"], inter_stage, at=(inter_stage,), owns=sm(*da_s(inter_stage)))
                    # The U share stays with this warp to the next chunk's A_READY.
                    mk.give(launcher, tile, owns=sm(*U_S, R))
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
                            tile,
                            batch,
                            item[7] - item[6],
                        )
                    txl.assign(pending_token, token)
                    txl.assign(pending_writes, chunk < wend)

                with txl.if_(num_chunks > 0), txl.then_():
                    store_pending(
                        pending_token, pending_writes, head, desc_dq, desc_dk, desc_dv, desc_dgate, tile, batch,
                        item[7] - item[6],
                    )
                txl.assign(serial_base, serial_base + num_chunks)
                if dynamic_scheduler:
                    _wait_barrier(arena, 792, sched_consumer.stage, sched_consumer.phase)
                    txl.ptx.ld.shared.s32(
                        tile,
                        arena.ptr_to([_SMEM_SCHED + txl.cast(sched_consumer.stage, "int32") * 4]),
                    )
                    # Every lane read the ticket: joined before the elected lane releases the slot (records/cudnn_sm100_kda_bprop_f16/plan.md, change 7).
                    txl.cuda.warp_sync()
                    with txl.if_(_elected()), txl.then_():
                        _arrive_barrier(arena, 856, sched_consumer.stage)
                    sched_consumer.advance()
                else:
                    txl.assign(tile, tile + num_sms)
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
            # A warp's own 32 TMEM lanes: a warp accesses only its quadrant (PTX 9.7.18.8.1); the four warps take
            # and give theirs each on its own (the barriers' counts join them).
            quadrant = ((warp % 4) * 32, (warp % 4) * 32 + 32)
            # (token, head) view of the beta input: the rows a chunk reads.
            beta_rows = txl.decl_tensor((beta.shape[0] // n_heads_out, n_heads_out), beta_dtype, data=beta.data)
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

                    with txl.if_(warp_in_group == 0), txl.then_():
                        beta_stage = serial % 4
                        mk.take(links["beta_done"], beta_stage, at=(beta_stage, (serial // 4 + 1) & 1),
                                owns=sm(*beta_s(beta_stage)))
                        # The chunk's beta rows of the sequence (the loads skip the rest); the warp keeps them.
                        first_token = bos + token_base
                        mk.take(launcher, tile,
                                owns=R(beta_rows[first_token : txl.min(first_token + _BT, eos), head]))
                        with txl.if_(lane < 16), txl.then_():
                            beta_value = txl.local_scalar("float32", init=txl.float32(0.0))
                            with txl.if_(token_base + lane < sequence_length), txl.then_():
                                beta_index = (
                                    txl.cast(bos + token_base + lane, "int64") * n_heads_out + head
                                )
                                if beta_sigmoid:
                                    beta_bits = txl.local_scalar("uint16")
                                    txl.ptx.ld.global_.b16(beta_bits, beta.ptr_to([beta_index]))
                                    txl.ptx.cvt.f32.bf16(beta_value, beta_bits)
                                    txl.assign(
                                        beta_value, _tanh_approx(beta_value * 0.5) * 0.5 + 0.5
                                    )
                                    # The source rounds sigmoid(beta) through BF16.
                                    beta_round = txl.cast(beta_value, "bfloat16")
                                    txl.assign(beta_value, txl.cast(beta_round, "float32"))
                                else:
                                    txl.ptx.ld.global_.f32(beta_value, beta.ptr_to([beta_index]))
                            txl.ptx.st.shared.f32(
                                arena.ptr_to([_SMEM_BETA + (beta_stage * 16 + lane) * 4]),
                                beta_value,
                            )
                        mk.give(links["beta_ready"], beta_stage, at=(beta_stage,), owns=sm(*beta_s(beta_stage)))

                    mk.take(links["gate_ready"], raw_stage, at=(raw_stage, (serial // 2) & 1),
                            owns=sm(*gate_s(raw_stage)))
                    mk.take(links["q_ready"], raw_stage, at=(raw_stage, (serial // 2) & 1), owns=sm(*q_s(raw_stage), R))
                    mk.take(links["k_ready"], raw_stage, at=(raw_stage, (serial // 2) & 1), owns=sm(*k_s(raw_stage), R))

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

                    # Every read share of the stage's decay tiles (the MMA warp relays super MMA's and the epilogue's);
                    # the diagonal tiles come from their zero fill before their first use.
                    first_use = serial < 2
                    mk.take(links["decay_done"], decay_stage, at=(decay_stage, (serial // 2 + 1) & 1),
                            owns=sm(*k_decay_s(decay_stage)) + sm(*k_inv_s(decay_stage)) + sm(*q_decay_s(decay_stage))
                            + sm(*k_restore_s(decay_stage)) + sm(*diag_s(decay_stage), when=txl.Not(first_use)))
                    with txl.if_(first_use), txl.then_():
                        mk.take(launcher, tile, owns=sm(*diag_s(decay_stage)))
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
                    mk.take(links["qk_done"], qk_stage, at=(qk_stage, (serial // 4 + 1) & 1),
                            owns=tm(*q_raw_t(qk_stage), lanes=quadrant) + tm(*k_raw_t(qk_stage), lanes=quadrant)
                            + (sm(*norm_s(qk_stage)) if l2norm else ()))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    q_words = txl.alloc_local((8,), "uint32")
                    k_words = txl.alloc_local((8,), "uint32")
                    raw_segment = channel // 64
                    raw_channel = channel % 64
                    with txl.unroll(8) as pair:
                        q_lo_bits = txl.local_scalar("uint16")
                        q_hi_bits = txl.local_scalar("uint16")
                        k_lo_bits = txl.local_scalar("uint16")
                        k_hi_bits = txl.local_scalar("uint16")
                        txl.ptx.ld.shared.b16(
                            q_lo_bits,
                            arena.ptr_to([_raw_bf16_byte(_SMEM_Q, raw_stage, pair * 2, channel)]),
                        )
                        txl.ptx.ld.shared.b16(
                            q_hi_bits,
                            arena.ptr_to(
                                [_raw_bf16_byte(_SMEM_Q, raw_stage, pair * 2 + 1, channel)]
                            ),
                        )
                        txl.ptx.ld.shared.b16(
                            k_lo_bits,
                            arena.ptr_to([_raw_bf16_byte(_SMEM_K, raw_stage, pair * 2, channel)]),
                        )
                        txl.ptx.ld.shared.b16(
                            k_hi_bits,
                            arena.ptr_to(
                                [_raw_bf16_byte(_SMEM_K, raw_stage, pair * 2 + 1, channel)]
                            ),
                        )
                        txl.assign(
                            q_words[pair],
                            txl.bitwise_or(
                                txl.cast(q_lo_bits, "uint32"),
                                txl.shift_left(txl.cast(q_hi_bits, "uint32"), txl.uint32(16)),
                            ),
                        )
                        txl.assign(
                            k_words[pair],
                            txl.bitwise_or(
                                txl.cast(k_lo_bits, "uint32"),
                                txl.shift_left(txl.cast(k_hi_bits, "uint32"), txl.uint32(16)),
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
                    # The stores completed; fenced before the release (records/cudnn_sm100_kda_bprop_f16/plan.md, change 2).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["qk_ready"], qk_stage, at=(qk_stage,),
                            owns=tm(*q_raw_t(qk_stage), lanes=quadrant) + tm(*k_raw_t(qk_stage), lanes=quadrant))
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
                    mk.give(links["q_done"], raw_stage, at=(raw_stage,), owns=sm(*q_s(raw_stage), R))
                    mk.give(links["k_done"], raw_stage, at=(raw_stage,), owns=sm(*k_s(raw_stage), R))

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
                    # The gate stage goes to CG2 on DECAY_READY (this warp's last access precedes it): this arrive
                    # releases nothing.
                    mk.give(links["gate_done"], raw_stage, at=(raw_stage,), owns=())

                    k_inverse_words = txl.alloc_local((8,), "uint32")
                    with txl.unroll(2) as half:
                        dim_base = half * 64 + lane_in_group * 8
                        decay_words = txl.alloc_local((4,), "uint32")
                        with txl.unroll(4) as pair:
                            reg = half * 8 + pair * 2
                            k0, k1 = _fmul2(raw_k[reg], raw_k[reg + 1], k_inv_norm, k_inv_norm)
                            k_pair = _pack_bf16_pair(k0, k1)
                            exp_pair = _pack_bf16_pair(exp_g[reg], exp_g[reg + 1])
                            inverse_pair = _pack_bf16_pair(
                                _rcp_approx(exp_g[reg]), _rcp_approx(exp_g[reg + 1])
                            )
                            txl.ptx.mul.bf16x2(decay_words[pair], k_pair, exp_pair)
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
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["decay_ready"], decay_stage, at=(decay_stage,),
                            owns=sm(*k_decay_s(decay_stage)) + sm(*k_inv_s(decay_stage)) + sm(*gate_s(raw_stage))
                            + (sm(*norm_s(qk_stage)) if l2norm else ()))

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
                    mk.give(links["restore_ready"], decay_stage, at=(decay_stage,),
                            owns=sm(*q_decay_s(decay_stage)) + sm(*k_restore_s(decay_stage)) + sm(*diag_s(decay_stage)))

                    # Both readers of STATE_INPUT release it, each on its own barrier: one read share from each,
                    # then W back through the launcher.
                    input_stage = serial % 2
                    mk.take(links["state_input_mma_done"], input_stage, at=(input_stage, (serial // 2 + 1) & 1),
                            owns=tm(*sti(input_stage), R, lanes=quadrant))
                    mk.give(launcher, tile, owns=tm(*sti(input_stage), R, lanes=quadrant))
                    mk.take(links["state_input_cg2_done"], input_stage, at=(input_stage, (serial // 2 + 1) & 1),
                            owns=tm(*sti(input_stage), R, lanes=quadrant))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    mk.give(launcher, tile, owns=tm(*sti(input_stage), R, lanes=quadrant))
                    mk.take(launcher, tile, owns=tm(*sti(input_stage), lanes=quadrant))
                    first_state_chunk = 0 if use_initial_state else 1
                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        mk.take(links["state_ready"], state_consumer.stage,
                                at=(state_consumer.stage, state_consumer.phase), owns=sm(*STATE_S, R))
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
                        # The checkpoint was read through the generic proxy; the TMA rewrites it (records/cudnn_sm100_kda_bprop_f16/plan.md, change 14).
                        txl.ptx.fence.proxy.async_.shared__cta()
                        mk.give(links["state_cg0_done"], state_consumer.stage, at=(state_consumer.stage,),
                                owns=sm(*STATE_S, R))
                        state_consumer.advance()
                    # The stores completed; fenced before the release (records/cudnn_sm100_kda_bprop_f16/plan.md, change 2).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["state_input_ready"], input_stage, at=(input_stage,),
                            owns=tm(*sti(input_stage), lanes=quadrant))
                    task.__exit__(None, None, None)

                txl.assign(serial_base, serial_base + num_chunks)
                if dynamic_scheduler:
                    _wait_barrier(arena, 792, sched_consumer.stage, sched_consumer.phase)
                    txl.ptx.ld.shared.s32(
                        tile,
                        arena.ptr_to([_SMEM_SCHED + txl.cast(sched_consumer.stage, "int32") * 4]),
                    )
                    # Every lane read the ticket: joined before the elected lane releases the slot (records/cudnn_sm100_kda_bprop_f16/plan.md, change 7).
                    txl.cuda.warp_sync()
                    with txl.if_(_elected()), txl.then_():
                        _arrive_barrier(arena, 856, sched_consumer.stage)
                    sched_consumer.advance()
                else:
                    txl.assign(tile, tile + num_sms)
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
            # A warp's own 32 TMEM lanes (PTX 9.7.18.8.1); the barriers' counts join the four warps' gives.
            quadrant = (subpartition * 32, subpartition * 32 + 32)

            def tq(column, width, kind=W, when=True):
                return tm(column, width, kind, when, lanes=quadrant)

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

                    qk_stage = serial % 4
                    input_stage = serial % 2
                    task = mk.task("cg2_chunk", (tile, chunk))
                    task.__enter__()
                    if l2norm:
                        # The cross-warp reduction scratch, CG2's own between chunks.
                        mk.take(launcher, tile, owns=sm(*RED1_S))
                    mk.take(links["decay_ready"], decay_stage, at=(decay_stage, (serial // 2) & 1),
                            owns=sm(*gate_s(raw_stage), R) + (sm(*norm_s(qk_stage), R) if l2norm else ()))
                    gate_decay = txl.alloc_local((16,), "float32")
                    with txl.unroll(16) as token:
                        txl.ptx.ld.shared.f32(
                            gate_decay[token],
                            arena.ptr_to([_raw_f32_byte(_SMEM_GATE, raw_stage, token, channel)]),
                        )
                    gate_last = gate_decay[15]
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["gate_done"], raw_stage, at=(raw_stage,), owns=sm(*gate_s(raw_stage), R))

                    qk_stage = serial % 4
                    qraw_col = tmem_col + _TMEM_Q_RAW + qk_stage * 8
                    kraw_col = tmem_col + _TMEM_K_RAW + qk_stage * 8
                    mk.take(links["qk_ready"], qk_stage, at=(qk_stage, (serial // 4) & 1),
                            owns=tq(*q_raw_t(qk_stage), R) + tq(*k_raw_t(qk_stage), R))

                    dgate_last = txl.local_scalar("float32", init=txl.float32(0.0))
                    mk.take(links["state_input_ready"], input_stage, at=(input_stage, (serial // 2) & 1),
                            owns=tq(*sti(input_stage), R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    with txl.if_(has_dstate), txl.then_():
                        mk.take(links["dstate_smem_ready"], 0, at=(0, dstate_smem_consumer.phase),
                                owns=sm(*DSTATE_S, R))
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
                                txl.assign(dgate_last, dgate_last + part_a + part_b)
                        mk.give(links["dstate_smem_cg2_done"], 0, at=(0,), owns=sm(*DSTATE_S, R))
                    # The loads completed; fenced before the release (records/cudnn_sm100_kda_bprop_f16/plan.md, change 2).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["state_input_cg2_done"], input_stage, at=(input_stage,),
                            owns=tq(*sti(input_stage), R))

                    dq_values = txl.alloc_local((16,), "float32")
                    dk_values = txl.alloc_local((16,), "float32")
                    dgate_values = txl.alloc_local((16,), "float32")
                    last_dot = txl.alloc_local((4,), "float32")
                    for slot in range(4):
                        txl.assign(last_dot[slot], txl.float32(0.0))
                    for token in range(16):
                        txl.assign(dk_values[token], txl.float32(0.0))

                    with txl.if_(has_dstate), txl.then_():
                        mk.take(links["dk_restore_ready"], 0, at=(0, dk_restore_consumer.phase),
                                owns=tq(*DKR, R))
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
                                dk_values[token],
                                gate_last * _rcp_approx(gate_decay[token]) * restore[token],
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

                    mk.take(links["dq_ready"], 0, at=(0, dq_consumer.phase),
                            owns=tq(*DQ_T, R) + tq(*DKR, R, when=txl.Not(has_dstate)))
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

                    mk.take(links["dk_inv_ready"], 0, at=(0, dk_inverse_consumer.phase), owns=tq(*DKI, R))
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
                            dk_values[token],
                            dk_values[token] + inverse[token] * _rcp_approx(gate_decay[token]),
                        )

                    # DK_DECAY, and the MMA warp's dV-staging share (relayed to the store on DQ_STG_READY).
                    mk.take(links["dk_decay_ready"], 0, at=(0, dk_decay_consumer.phase),
                            owns=tq(*DKD, R) + sm(*dv_s(input_stage), R))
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
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    with txl.unroll(16) as token:
                        txl.assign(dgate_values[token], -gate_decay[token] * decay[token])
                        txl.assign(dk_values[token], dk_values[token] + dgate_values[token])
                    # The loads completed; fenced before the release (records/cudnn_sm100_kda_bprop_f16/plan.md, change 2).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["dqk_done"], 0, at=(0,), owns=tq(*DQ_T, R) + tq(*DKD, R) + tq(*DKI, R) + tq(*DKR, R))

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
                        txl.assign(
                            dgate_values[token],
                            q_value * dq_values[token]
                            + k_value * (txl.float32(2.0) * dgate_values[token] - dk_values[token]),
                        )
                    txl.assign(
                        dgate_values[15],
                        dgate_values[15] + last_dot[0] + last_dot[1] + last_dot[2] + last_dot[3],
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
                    # The loads completed; fenced before the release (records/cudnn_sm100_kda_bprop_f16/plan.md, change 2).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["qk_done"], qk_stage, at=(qk_stage,),
                            owns=tq(*q_raw_t(qk_stage), R) + tq(*k_raw_t(qk_stage), R)
                            + (sm(*norm_s(qk_stage), R) if l2norm else ()))
                    mk.take(links["dq_stg_done"], 0, at=(0, (serial + 1) & 1), owns=sm(*DQ_S))
                    mk.take(links["dk_stg_done"], 0, at=(0, (serial + 1) & 1), owns=sm(*DK_S))
                    with txl.unroll(16) as token:
                        txl.ptx.st.shared.b16(
                            arena.ptr_to([_raw_bf16_byte(_SMEM_DQ, 0, token, channel)]),
                            txl.reinterpret(txl.cast(dq_values[token], "bfloat16"), ty="uint16"),
                        )
                        txl.ptx.st.shared.b16(
                            arena.ptr_to([_raw_bf16_byte(_SMEM_DK, 0, token, channel)]),
                            txl.reinterpret(txl.cast(dk_values[token], "bfloat16"), ty="uint16"),
                        )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["dq_stg_ready"], 0, at=(0,), owns=sm(*DQ_S) + sm(*dv_s(input_stage), R))
                    mk.give(links["dk_stg_ready"], 0, at=(0,), owns=sm(*DK_S))

                    first_state_chunk = 0 if use_initial_state else 1
                    with txl.if_(txl.And(has_dstate, chunk >= first_state_chunk)), txl.then_():
                        txl.assign(dgate_values[15], dgate_values[15] + gate_last * dgate_last)
                    suffix = txl.local_scalar("float32", init=txl.float32(0.0))
                    for reverse_token in range(16):
                        token = 15 - reverse_token
                        txl.assign(suffix, suffix + dgate_values[token])
                        txl.assign(dgate_values[token], suffix)
                    mk.take(links["dgate_stg_done"], 0, at=(0, (serial + 1) & 1), owns=sm(*DG_S))
                    with txl.unroll(16) as token:
                        txl.ptx.st.shared.f32(
                            arena.ptr_to([_raw_f32_byte(_SMEM_DGATE, 0, token, channel)]),
                            dgate_values[token],
                        )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["dgate_stg_ready"], 0, at=(0,), owns=sm(*DG_S))
                    if l2norm:
                        mk.give(launcher, tile, owns=sm(*RED1_S))
                    task.__exit__(None, None, None)

                txl.assign(serial_base, serial_base + num_chunks)
                if dynamic_scheduler:
                    _wait_barrier(arena, 792, sched_consumer.stage, sched_consumer.phase)
                    txl.ptx.ld.shared.s32(
                        tile,
                        arena.ptr_to([_SMEM_SCHED + txl.cast(sched_consumer.stage, "int32") * 4]),
                    )
                    # Every lane read the ticket: joined before the elected lane releases the slot (records/cudnn_sm100_kda_bprop_f16/plan.md, change 7).
                    txl.cuda.warp_sync()
                    with txl.if_(_elected()), txl.then_():
                        _arrive_barrier(arena, 856, sched_consumer.stage)
                    sched_consumer.advance()
                else:
                    txl.assign(tile, tile + num_sms)
            _arrive_barrier(arena, 784)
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
            # A warp's own 32 TMEM lanes (PTX 9.7.18.8.1); the barriers' counts join the four warps' gives.
            quadrant = (subpartition * 32, subpartition * 32 + 32)

            def tq(column, width, kind=W, when=True):
                return tm(column, width, kind, when, lanes=quadrant)

            # (token, head) view of the dbeta output: the rows a chunk writes.
            dbeta_rows = txl.decl_tensor((dbeta.shape[0] // n_heads_out, n_heads_out), beta_dtype, data=dbeta.data)

            def dsmem_back():
                """DSTATE smem's two read shares (the MMA warp's GEMM 10, CG2's dot), then W back through the
                launcher."""
                mk.take(links["dstate_smem_mma_done"], 0, at=(0, dstate_smem_done.phase), owns=sm(*DSTATE_S, R))
                mk.give(launcher, tile, owns=sm(*DSTATE_S, R))
                mk.take(links["dstate_smem_cg2_done"], 0, at=(0, dstate_smem_done.phase), owns=sm(*DSTATE_S, R))
                mk.give(launcher, tile, owns=sm(*DSTATE_S, R))
                mk.take(launcher, tile, owns=sm(*DSTATE_S))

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
                # The row's (sequence, head) state block; each thread reads or writes its row of it.
                state_block = (txl.cast(batch, "int64") * n_heads_out + head) * 16384

                if use_dstate_in:
                    with txl.if_(num_chunks > 0), txl.then_():
                      with mk.task("seed_dstate", tile):
                        # DSTATE and DSTATE_INPUT, this warp's between its rows (records/cudnn_sm100_kda_bprop_f16/plan.md).
                        mk.take(launcher, tile, owns=tq(*DSTATE) + tq(*DSI))
                        mk.take(launcher, tile, owns=R(d_final_state[state_block : state_block + 16384]))
                        dsmem_back()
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
                        # The stores completed; fenced before the release (records/cudnn_sm100_kda_bprop_f16/plan.md, change 3).
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        # The MMA warp reads DSTATE_INPUT while this warp reads it back: one read share each.
                        mk.give(launcher, tile, owns=tq(*DSI))
                        mk.take(launcher, tile, owns=tq(*DSI, R) * 2)
                        mk.give(links["dstate_input_ready"], 0, at=(0,), owns=tq(*DSTATE) + tq(*DSI, R))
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
                                txl.ptx.st.shared.v4.b32(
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
                                    seed_words[half * 4],
                                    seed_words[half * 4 + 1],
                                    seed_words[half * 4 + 2],
                                    seed_words[half * 4 + 3],
                                )
                        txl.ptx.fence.proxy.async_.shared__cta()
                        mk.give(links["dstate_smem_ready"], 0, at=(0,), owns=sm(*DSTATE_S))
                        mk.give(launcher, tile, owns=tq(*DSI, R))

                with txl.serial(num_chunks, unroll=False) as reverse_index:
                    serial = serial_base + reverse_index
                    chunk = cend - 1 - reverse_index
                    raw_stage = serial % 2
                    beta_stage = serial % 4
                    has_dstate = reverse_index > 0
                    if use_dstate_in:
                        has_dstate = txl.bool(True)
                    row_lo = tmem_alloc_row
                    row_hi = tmem_alloc_row + 16
                    projection_row0 = tmem_alloc_row + value_base
                    projection_row1 = projection_row0 + 16
                    first_state_chunk = 0 if use_initial_state else 1
                    state_chunk = chunk >= first_state_chunk
                    later = serial > 0
                    task = mk.task("cg1_chunk", (tile, chunk))
                    task.__enter__()
                    # Y/-beta*dY and DU_INPUT stay with this warp between chunks; its MMA-warp U share and the
                    # BETA_M share from the previous chunk; its reduction scratch.
                    mk.take(launcher, tile, owns=tq(*YN) + tq(*DUI))
                    mk.take(launcher, tile, owns=sm(*U_S, R, when=later) + sm(*BETA_M_S, R, when=later) + sm(*RED0_S))
                    mk.take(links["v_ready"], raw_stage, at=(raw_stage, (serial // 2) & 1), owns=sm(*v_s(raw_stage), R))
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
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["v_done"], raw_stage, at=(raw_stage,), owns=sm(*v_s(raw_stage), R))

                    mk.take(links["beta_ready"], beta_stage, at=(beta_stage, (serial // 4) & 1),
                            owns=sm(*beta_s(beta_stage), R))
                    beta_pairs = txl.alloc_local((2,), "uint32")
                    for half in range(2):
                        token0 = ((half * 4 + (lane & 3)) ^ 4) * 2
                        beta0 = txl.local_scalar("float32")
                        beta1 = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(
                            beta0, arena.ptr_to([_SMEM_BETA + (beta_stage * 16 + token0) * 4])
                        )
                        txl.ptx.ld.shared.f32(
                            beta1, arena.ptr_to([_SMEM_BETA + (beta_stage * 16 + token0 + 1) * 4])
                        )
                        txl.assign(beta_pairs[half], _pack_bf16_pair(beta0, beta1))

                    difference0 = txl.alloc_local((4,), "uint32")
                    difference1 = txl.alloc_local((4,), "uint32")
                    y_pack0 = txl.alloc_local((4,), "uint32")
                    y_pack1 = txl.alloc_local((4,), "uint32")
                    for reg in range(4):
                        raw_matrix = (1 - reg // 2) * 2 + (reg & 1)
                        txl.assign(difference0[reg ^ 2], raw_v0[raw_matrix])
                        txl.assign(difference1[reg ^ 2], raw_v1[raw_matrix])
                        txl.ptx.mul.bf16x2(
                            y_pack0[reg ^ 2], beta_pairs[reg // 2], raw_v0[raw_matrix]
                        )
                        txl.ptx.mul.bf16x2(
                            y_pack1[reg ^ 2], beta_pairs[reg // 2], raw_v1[raw_matrix]
                        )
                    with txl.if_(chunk >= first_state_chunk), txl.then_():
                        mk.take(links["state_k_ready"], 0, at=(0, state_k_consumer.phase), owns=tq(*SKD, R))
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
                            txl.ptx.sub.bf16x2(
                                difference0[reg ^ 2], raw_v0[raw_matrix], state_pair0
                            )
                            txl.ptx.sub.bf16x2(
                                difference1[reg ^ 2], raw_v1[raw_matrix], state_pair1
                            )
                            txl.ptx.mul.bf16x2(
                                y_pack0[reg ^ 2], beta_pairs[reg // 2], difference0[reg ^ 2]
                            )
                            txl.ptx.mul.bf16x2(
                                y_pack1[reg ^ 2], beta_pairs[reg // 2], difference1[reg ^ 2]
                            )
                    txl.ptx["tcgen05.st.sync.aligned.16x128b.x2.b32"](
                        txl.cast(
                            tmem_col + _TMEM_Y_NEG_BETA_DY + txl.shift_left(row_lo, txl.int32(16)),
                            "uint32",
                        ),
                        *[y_pack0[i] for i in range(4)],
                    )
                    txl.ptx["tcgen05.st.sync.aligned.16x128b.x2.b32"](
                        txl.cast(
                            tmem_col + _TMEM_Y_NEG_BETA_DY + txl.shift_left(row_hi, txl.int32(16)),
                            "uint32",
                        ),
                        *[y_pack1[i] for i in range(4)],
                    )
                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    # The state-K loads and the Y stores completed; fenced before the release (records/cudnn_sm100_kda_bprop_f16/plan.md, change 3).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["y_ready"], 0, at=(0,), owns=tq(*YN) + tq(*SKD, R, when=state_chunk))

                    mk.take(links["du_ready"], 0, at=(0, du_consumer.phase), owns=tq(*DU_T, R))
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
                    # The dU loads and the DU_INPUT stores completed; fenced before the release (change 3).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["du_input_ready"], 0, at=(0,), owns=tq(*DUI) + tq(*DU_T, R))

                    # U, Y back, the dO share (to relay), and the other readers' U and DY shares of the previous
                    # chunk: with this warp's MMA-warp share, U smem and DY smem come back as W.
                    mk.take(links["u_ready"], 0, at=(0, u_consumer.phase),
                            owns=tq(*U_T, R) + tq(*YN) + sm(*do_s(raw_stage), R) + sm(*U_S, R, when=later) * 2
                            + sm(*DY_S, R, when=later))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    u_consumer.advance()
                    mk.give(launcher, tile, owns=sm(*U_S, R, when=later) * 3 + sm(*DY_S, R, when=later))
                    mk.take(launcher, tile, owns=sm(*U_S) + sm(*DY_S))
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
                    txl.ptx.fence.proxy.async_.shared__cta()
                    # The U loads completed; fenced before the release (records/cudnn_sm100_kda_bprop_f16/plan.md, change 3).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["u_smem_ready"], 0, at=(0,), owns=sm(*U_S) + tq(*U_T, R) + sm(*do_s(raw_stage), R))

                    mk.take(links["dy_ready"], 0, at=(0, dy_consumer.phase), owns=tq(*SKD, R) + tq(*DUI))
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
                    txl.ptx.stmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                        arena.ptr_to([dy_addr0]), *[dy_pack0[i] for i in range(4)]
                    )
                    txl.ptx.stmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                        arena.ptr_to([dy_addr1]), *[dy_pack1[i] for i in range(4)]
                    )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["dy_smem_ready"], 0, at=(0,), owns=sm(*DY_S) + sm(*BETA_M_S, R, when=later))

                    beta_values = txl.alloc_local((4,), "float32")
                    for beta_slot, token_slot in enumerate((0, 1, 8, 9)):
                        txl.ptx.ld.shared.f32(
                            beta_values[beta_slot],
                            arena.ptr_to(
                                [_SMEM_BETA + (beta_stage * 16 + (lane % 4) * 2 + token_slot) * 4]
                            ),
                        )
                    beta_self = txl.local_scalar("float32", init=txl.float32(0.0))
                    if beta_sigmoid:
                        with txl.if_(group_thread < 16), txl.then_():
                            txl.ptx.ld.shared.f32(
                                beta_self,
                                arena.ptr_to([_SMEM_BETA + (beta_stage * 16 + group_thread) * 4]),
                            )
                    mk.give(links["beta_done"], beta_stage, at=(beta_stage,), owns=sm(*beta_s(beta_stage), R))

                    beta_dy0 = txl.alloc_local((8,), "float32")
                    beta_dy1 = txl.alloc_local((8,), "float32")
                    with txl.unroll(4) as pair:
                        beta_lo = txl.if_then_else(pair >= 2, beta_values[2], beta_values[0])
                        beta_hi = txl.if_then_else(pair >= 2, beta_values[3], beta_values[1])
                        product_lo, product_hi = _fmul2(
                            dy0[pair * 2], dy0[pair * 2 + 1], beta_lo, beta_hi
                        )
                        txl.assign(beta_dy0[pair * 2], product_lo)
                        txl.assign(beta_dy0[pair * 2 + 1], product_hi)
                        product_lo, product_hi = _fmul2(
                            dy1[pair * 2], dy1[pair * 2 + 1], beta_lo, beta_hi
                        )
                        txl.assign(beta_dy1[pair * 2], product_lo)
                        txl.assign(beta_dy1[pair * 2 + 1], product_hi)
                    neg0 = txl.alloc_local((4,), "uint32")
                    neg1 = txl.alloc_local((4,), "uint32")
                    dv_pack0 = txl.alloc_local((4,), "uint32")
                    dv_pack1 = txl.alloc_local((4,), "uint32")
                    for pair in range(4):
                        txl.assign(
                            neg0[pair],
                            _pack_bf16_pair(-beta_dy0[pair * 2], -beta_dy0[pair * 2 + 1]),
                        )
                        txl.assign(
                            neg1[pair],
                            _pack_bf16_pair(-beta_dy1[pair * 2], -beta_dy1[pair * 2 + 1]),
                        )
                        txl.assign(
                            dv_pack0[pair],
                            _pack_bf16_pair(beta_dy0[pair * 2], beta_dy0[pair * 2 + 1]),
                        )
                        txl.assign(
                            dv_pack1[pair],
                            _pack_bf16_pair(beta_dy1[pair * 2], beta_dy1[pair * 2 + 1]),
                        )
                    txl.ptx["tcgen05.st.sync.aligned.16x128b.x2.b32"](
                        txl.cast(
                            tmem_col + _TMEM_Y_NEG_BETA_DY + txl.shift_left(row_lo, txl.int32(16)),
                            "uint32",
                        ),
                        *[neg0[i] for i in range(4)],
                    )
                    txl.ptx["tcgen05.st.sync.aligned.16x128b.x2.b32"](
                        txl.cast(
                            tmem_col + _TMEM_Y_NEG_BETA_DY + txl.shift_left(row_hi, txl.int32(16)),
                            "uint32",
                        ),
                        *[neg1[i] for i in range(4)],
                    )
                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    # The dY loads and the -beta*dY stores completed; fenced before the release (change 3).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["neg_beta_dy_ready"], 0, at=(0,), owns=tq(*YN) + tq(*SKD, R))

                    token_sums = txl.alloc_local((4,), "float32")
                    for token_sum in range(4):
                        txl.assign(token_sums[token_sum], txl.float32(0.0))
                    for pair in range(4):
                        diff0_lo = txl.local_scalar("float32")
                        diff0_hi = txl.local_scalar("float32")
                        diff1_lo = txl.local_scalar("float32")
                        diff1_hi = txl.local_scalar("float32")
                        _unpack_bf16_pair(difference0[pair], diff0_lo, diff0_hi)
                        _unpack_bf16_pair(difference1[pair], diff1_lo, diff1_hi)
                        sum_lo = 2 * (pair // 2)
                        sum_hi = sum_lo + 1
                        accum_lo, accum_hi = _ffma2(
                            dy0[2 * pair],
                            dy0[2 * pair + 1],
                            diff0_lo,
                            diff0_hi,
                            token_sums[sum_lo],
                            token_sums[sum_hi],
                        )
                        accum_lo, accum_hi = _ffma2(
                            dy1[2 * pair], dy1[2 * pair + 1], diff1_lo, diff1_hi, accum_lo, accum_hi
                        )
                        txl.assign(token_sums[sum_lo], accum_lo)
                        txl.assign(token_sums[sum_hi], accum_hi)

                    dv_stage = serial % 2
                    mk.take(links["dv_stg_done"], dv_done_consumer.stage,
                            at=(dv_done_consumer.stage, dv_done_consumer.phase), owns=sm(*dv_s(dv_stage)))
                    dv_done_consumer.advance()
                    txl.ptx.stmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                        arena.ptr_to([_SMEM_DV + dv_stage * 4096 + (dy_addr0 - _SMEM_DY)]),
                        *[dv_pack0[i] for i in range(4)],
                    )
                    txl.ptx.stmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                        arena.ptr_to([_SMEM_DV + dv_stage * 4096 + (dy_addr1 - _SMEM_DY)]),
                        *[dv_pack1[i] for i in range(4)],
                    )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["dv_stg_ready"], dv_stage, at=(dv_stage,), owns=sm(*dv_s(dv_stage)))

                    txl.ptx.bar.sync(txl.uint32(4), txl.uint32(128))
                    mk.take(links["beta_m_ready"], 0, at=(0, dbeta_m_consumer.phase), owns=sm(*BETA_M_S, R))
                    dbeta_m_consumer.advance()
                    # The chunk's dbeta rows of the sequence (the stores skip the rest); the task keeps them.
                    first_token = bos + chunk * 16
                    mk.take(launcher, tile,
                            owns=W(dbeta_rows[first_token : txl.min(first_token + _BT, eos), head]))
                    for delta in (4, 8, 16):
                        for slot in range(4):
                            txl.assign(
                                token_sums[slot],
                                token_sums[slot] + _shuffle_xor_f32(token_sums[slot], delta),
                            )
                    with txl.if_(lane < 4), txl.then_():
                        for slot in range(4):
                            reduction_token = (lane % 4) * 2 + (slot % 2) + 8 * (slot // 2)
                            txl.ptx.st.shared.f32(
                                arena.ptr_to(
                                    [_SMEM_RED0 + (warp_in_group * 16 + reduction_token) * 4]
                                ),
                                token_sums[slot],
                            )
                    txl.ptx.bar.sync(txl.uint32(4), txl.uint32(128))
                    with txl.if_(group_thread < 16), txl.then_():
                        dbeta_value = txl.local_scalar("float32", init=txl.float32(0.0))
                        for reduction_warp in range(4):
                            partial = txl.local_scalar("float32")
                            txl.ptx.ld.shared.f32(
                                partial,
                                arena.ptr_to(
                                    [_SMEM_RED0 + (reduction_warp * 16 + group_thread) * 4]
                                ),
                            )
                            txl.assign(dbeta_value, dbeta_value + partial)
                        beta_m = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(
                            beta_m, arena.ptr_to([_SMEM_BETA_M + group_thread * 4])
                        )
                        txl.assign(dbeta_value, dbeta_value + beta_m)
                        if beta_sigmoid:
                            txl.assign(
                                dbeta_value, dbeta_value * (beta_self - beta_self * beta_self)
                            )
                        token_index = chunk * 16 + group_thread
                        with (
                            txl.if_(txl.And(token_index < sequence_length, chunk < wend)),
                            txl.then_(),
                        ):
                            output_index = txl.cast(bos + token_index, "int64") * n_heads_out + head
                            if beta_sigmoid:
                                txl.ptx.st.global_.b16(
                                    dbeta.ptr_to([output_index]),
                                    txl.reinterpret(txl.cast(dbeta_value, "bfloat16"), ty="uint16"),
                                )
                            else:
                                txl.ptx.st.global_.f32(dbeta.ptr_to([output_index]), dbeta_value)
                    txl.ptx.bar.sync(txl.uint32(4), txl.uint32(128))

                    # DSTATE (DSTATE_INPUT, -beta*dY back) and the MMA warp's U share.
                    mk.take(links["dstate_ready"], 0, at=(0, dstate_consumer.phase),
                            owns=tq(*DSTATE) + tq(*DSI, R, when=has_dstate) + tq(*YN) + sm(*U_S, R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dstate_consumer.advance()
                    with txl.if_(reverse_index + 1 < num_chunks), txl.then_():
                        # DSTATE smem back: the MMA warp's GEMM 10 read it (async proxy).
                        dsmem_back()
                        dstate_smem_done.advance()
                    mk.give(launcher, tile, owns=tq(*DSI, R, when=has_dstate))
                    with txl.if_(reverse_index + 1 < num_chunks), txl.then_():
                        mk.take(launcher, tile, owns=tq(*DSI))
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
                            with txl.unroll(4) as half:
                                key_base = key_subtile * 32 + half * 8
                                txl.ptx.st.shared.v4.b32(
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
                                    dstate_words[half * 4],
                                    dstate_words[half * 4 + 1],
                                    dstate_words[half * 4 + 2],
                                    dstate_words[half * 4 + 3],
                                )
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                        # The DSTATE loads and DSTATE_INPUT stores completed; fenced before the release (change 3).
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["dstate_input_ready"], 0, at=(0,), owns=tq(*DSTATE) + tq(*DSI, R))
                        txl.ptx.fence.proxy.async_.shared__cta()
                        mk.give(links["dstate_smem_ready"], 0, at=(0,), owns=sm(*DSTATE_S))
                    with txl.if_(reverse_index + 1 == num_chunks), txl.then_():
                        # The row's last chunk keeps DSTATE to the row's end (finish_row).
                        mk.give(launcher, tile, owns=tq(*DSTATE))
                    mk.give(launcher, tile, owns=tq(*YN) + tq(*DUI))
                    mk.give(launcher, tile, owns=sm(*U_S, R) + sm(*BETA_M_S, R) + sm(*RED0_S))
                    task.__exit__(None, None, None)

                # The row's end: d_initial_state, and DSTATE back to the MMA warp (records/cudnn_sm100_kda_bprop_f16/plan.md, change 11: only after a
                # row with chunks).
                with txl.if_(_row_done(num_chunks)), txl.then_():
                  with mk.task("finish_row", tile):
                    mk.take(launcher, tile, owns=tq(*DSTATE))
                    if use_dstate0:
                        with txl.if_(wstart == 0), txl.then_():
                            mk.take(launcher, tile, owns=W(d_initial_state[state_block : state_block + 16384]))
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
                            # The loads completed; fenced before the release (records/cudnn_sm100_kda_bprop_f16/plan.md, change 3).
                            txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["row_done"], 0, at=(0,), owns=() if use_dstate_in else tq(*DSTATE))
                    if use_dstate_in:
                        mk.give(launcher, tile, owns=tq(*DSTATE))
                if use_dstate0:
                    with txl.if_(num_chunks == 0), txl.then_():
                      with mk.task("copy_dstate0", tile):
                        mk.take(launcher, tile, owns=(W(d_initial_state[state_block : state_block + 16384]),) + (
                            (R(d_final_state[state_block : state_block + 16384]),) if use_dstate_in else ()))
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
                if dynamic_scheduler:
                    _wait_barrier(arena, 792, sched_consumer.stage, sched_consumer.phase)
                    txl.ptx.ld.shared.s32(
                        tile,
                        arena.ptr_to([_SMEM_SCHED + txl.cast(sched_consumer.stage, "int32") * 4]),
                    )
                    # Every lane read the ticket: joined before the elected lane releases the slot (records/cudnn_sm100_kda_bprop_f16/plan.md, change 7).
                    txl.cuda.warp_sync()
                    with txl.if_(_elected()), txl.then_():
                        _arrive_barrier(arena, 856, sched_consumer.stage)
                    sched_consumer.advance()
                else:
                    txl.assign(tile, tile + num_sms)
            _arrive_barrier(arena, 784)

    return main


def get_kernel(*, backend_config=None, **config):
    """The original's two launches (its get_kernel), built from this module's kernels."""
    config = _normalized_config(config, backend_config=backend_config)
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
