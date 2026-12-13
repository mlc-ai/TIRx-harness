# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 GDN FP16/BF16 prefill: the original's prologue and persistent main kernel, their synchronization
declared as tasks and links (records/cudnn_sm100_gdn_prefill_f16/plan.md). Helpers, constants and the host code are the original's."""

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import resolve_backend_config

from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import R, W, tensor_map

from tirx_kernels.ported.cudnn.linear_attention.gdn_prefill_f16 import (
    _ARENA_BYTES,
    _BAR_A_DONE,
    _BAR_A_READY,
    _BAR_BETA_DONE,
    _BAR_BETA_READY,
    _BAR_CG0_ACC_DONE,
    _BAR_CG0_ACC_READY,
    _BAR_CKPT_DONE,
    _BAR_CKPT_READY,
    _BAR_DECAY_U_READY,
    _BAR_GATE_DONE,
    _BAR_GATE_READY,
    _BAR_K_STATE_READY,
    _BAR_KQ_DONE,
    _BAR_KQ_READY,
    _BAR_O_ACC_READY,
    _BAR_O_FINAL_READY,
    _BAR_O_SCALE_DONE,
    _BAR_O_STG_DONE,
    _BAR_O_STG_READY,
    _BAR_SCHED_DONE,
    _BAR_SCHED_READY,
    _BAR_STATE_ACC_READY,
    _BAR_STATE_INP_READY,
    _BAR_STATE_SCALE_DONE,
    _BAR_T_INV_DONE,
    _BAR_T_INV_READY,
    _BAR_TMEM_DONE,
    _BAR_U_ACC_READY,
    _BAR_U_INP_READY,
    _BAR_V_DONE,
    _BAR_V_READY,
    _BAR_Y_INP_READY,
    _BETA_RING_BASE,
    _BT,
    _CKPT_BASE,
    _CUMPROD_BASE,
    _CUMSUMLOG_BASE,
    _IDESC_N128_BF16,
    _IDESC_N64_BF16,
    _KQ_BOX,
    _KQ_SEG,
    _O_BASE,
    _RCP_LN2,
    _SCHED_BASE,
    _TM_CG0,
    _TM_CG1,
    _TM_DECAY_U,
    _TM_QSTATE,
    _TM_STATE,
    _TM_STATE_INP,
    _TM_YU,
    _TMA_G2S_3D,
    _TMA_S2G_3D,
    _TMA_S2G_4D,
    _TMEM_MAILBOX,
    _TRY_WAIT_TICKS,
    _arrive_barrier,
    _barrier_ptr,
    _blockwise_8_to_16,
    _blockwise_16_to_32,
    _blockwise_32_to_64,
    _descriptor_slot,
    _elected,
    _exp2,
    _fmul2,
    _fsub2,
    _invert_diagonal_8x8,
    _ldmatrix_x4,
    _lg2,
    _load_cu,
    _load_state_value,
    _load_tensormap,
    _load_work_item,
    _normalized_config,
    _opaque_zero,
    _pack_io_pair,
    _raw_descriptor,
    _replace_tensormap_address,
    _replace_tensormap_dim,
    _shfl_idx_f32,
    _shfl_up_f32,
    _softplus,
    _stmatrix_x4,
    _store_tensormap,
    _sub_io_pair,
    _swizzle_xor_128b,
    _tanh,
    _tcgen_mma_ss,
    _tcgen_mma_ts,
    _unpack_io_pair,
    _wait_barrier,
    _work_rows,
)

# The source's barrier words that carry a handoff, by byte offset: (offset, stages). TMEM_DONE and the scheduler
# ring stay raw (records/cudnn_sm100_gdn_prefill_f16/plan.md).
_LINKED = {
    "kq_ready": _BAR_KQ_READY, "kq_done": _BAR_KQ_DONE, "v_ready": _BAR_V_READY, "v_done": _BAR_V_DONE,
    "gate_ready": _BAR_GATE_READY, "gate_done": _BAR_GATE_DONE, "beta_ready": _BAR_BETA_READY,
    "beta_done": _BAR_BETA_DONE, "state_acc_ready": _BAR_STATE_ACC_READY, "o_acc_ready": _BAR_O_ACC_READY,
    "o_final_ready": _BAR_O_FINAL_READY, "o_scale_done": _BAR_O_SCALE_DONE, "cg0_acc_ready": _BAR_CG0_ACC_READY,
    "cg0_acc_done": _BAR_CG0_ACC_DONE, "state_inp_ready": _BAR_STATE_INP_READY, "y_inp_ready": _BAR_Y_INP_READY,
    "u_inp_ready": _BAR_U_INP_READY, "decay_u_ready": _BAR_DECAY_U_READY, "t_inv_ready": _BAR_T_INV_READY,
    "t_inv_done": _BAR_T_INV_DONE, "a_ready": _BAR_A_READY, "a_done": _BAR_A_DONE,
    "k_state_ready": _BAR_K_STATE_READY, "u_acc_ready": _BAR_U_ACC_READY, "o_stg_ready": _BAR_O_STG_READY,
    "o_stg_done": _BAR_O_STG_DONE, "ckpt_ready": _BAR_CKPT_READY, "ckpt_done": _BAR_CKPT_DONE,
    "state_scale_done": _BAR_STATE_SCALE_DONE,
}
_TMEM_LINKS = {
    "cg0_acc_ready", "cg0_acc_done", "state_acc_ready", "o_acc_ready", "o_final_ready", "o_scale_done",
    "state_inp_ready", "y_inp_ready", "u_inp_ready", "decay_u_ready", "k_state_ready", "u_acc_ready",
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


def _shared_views(pool, depths):
    """Views of the barrier words that carry handoffs and of the TMEM mailbox, at the source's offsets (the pool is
    the arena's: no instruction, the addresses the source computes)."""
    order = sorted(((offset, name) for name, offset in _LINKED.items()))
    views = {}

    def at(offset, shape, dtype):
        pad = offset - pool.offset
        if pad < 0:
            raise AssertionError(f"shared views out of order at {offset}")
        if pad:
            pool.alloc((pad,), "uint8")
        return pool.alloc(shape, dtype)

    for offset, name in order:
        views[name] = _Bar(at(offset, (depths.get(name, 1),), "uint64"), depths.get(name, 1))
    mailbox = at(_TMEM_MAILBOX, (1,), "int32")
    return views, mailbox


def _make_prologue(
    *,
    run_order,
    order_generate,
    dynamic_scheduler,
    n_heads_out,
    checkpoints,
    cu_dtype,
    backend_config=None,
):
    cu_t = "int64" if cu_dtype == "int64" else "int32"

    @txl.kernel()
    def prologue(
        base_q: txl.Tensor((txl.int64(),), "int64"),
        base_k: txl.Tensor((txl.int64(),), "int64"),
        base_v: txl.Tensor((txl.int64(),), "int64"),
        base_o: txl.Tensor((txl.int64(),), "int64"),
        base_checkpoint: txl.Tensor((txl.int64(),), "int64"),
        descriptor_workspace: txl.Tensor((txl.int64(),), "int64"),
        cu_seqlens: txl.Tensor((txl.int64(),), cu_t),
        q: txl.Tensor((txl.int64(),), "uint8"),
        k: txl.Tensor((txl.int64(),), "uint8"),
        v: txl.Tensor((txl.int64(),), "uint8"),
        o: txl.Tensor((txl.int64(),), "uint8"),
        checkpoint: txl.Tensor((txl.int64(),), "uint8"),
        work_item_staging: txl.Tensor((txl.int64(),), "int32"),
        work_count: txl.Tensor((txl.int64(),), "int32"),
        work_items: txl.Tensor((txl.int64(),), "int32"),
        scheduler: txl.Tensor((txl.int64(),), "int32"),
        n_batch: "int32",
        q_row_stride_bytes: "int32",
        k_row_stride_bytes: "int32",
        v_row_stride_bytes: "int32",
        o_row_stride_bytes: "int32",
        checkpoint_row_stride_bytes: "int32",
        checkpoint_every_n: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=1, block=32 * 32),
            backend_config=resolve_backend_config(backend_config),
        )

        launcher = mk.link()
        thread = txl.thread_id()
        warp = txl.warp_id()
        map_payload = txl.alloc_local((16,), "uint64")
        preload_maps = (base_q, base_k, base_v, base_o) + (
            (base_checkpoint,) if checkpoints else ()
        )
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
            # Every row the CTA orders and writes, the arena of the network, the count and the ticket word: one
            # collective task, its passes joined by the source's __syncthreads.
            mk.take(launcher, 0, owns=(
                W(order_arena[0:32_776]),
                W(work_items[0 : work_items.shape[0]]),
                (W if order_generate else R)(work_count[0:1]),
                R(cu_seqlens[0 : n_batch + 1]) if order_generate
                else R(work_item_staging[0 : work_item_staging.shape[0]]),
            ) + ((W(scheduler[0:1]),) if dynamic_scheduler else ()))
            with txl.if_(thread == 0), txl.then_():
                if dynamic_scheduler:
                    txl.ptx.st.global_.s32(scheduler.ptr_to([0]), txl.int32(0))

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

        bases = (q, k, v, o)
        strides = (q_row_stride_bytes, k_row_stride_bytes, v_row_stride_bytes, o_row_stride_bytes)
        for array_index in range(4):
            with txl.if_(warp == array_index), txl.then_():
                with txl.if_(_elected()), txl.then_():
                    with mk.task("publish_descriptors", array_index):
                        # This array's descriptor of every sequence; the next launch reads them.
                        slots = (array_index * n_batch * 16, (array_index + 1) * n_batch * 16)
                        mk.take(launcher, array_index, owns=(
                            R(cu_seqlens[0 : n_batch + 1]), W(descriptor_workspace[slots[0] : slots[1]]),
                        ))
                        with txl.serial(n_batch) as batch:
                            begin = _load_cu(cu_seqlens, batch, cu_dtype)
                            end = _load_cu(cu_seqlens, batch + 1, cu_dtype)
                            slot = _descriptor_slot(descriptor_workspace, n_batch, array_index, batch)
                            _store_tensormap(slot, map_payload)
                            _replace_tensormap_address(
                                slot,
                                bases[array_index].ptr_to(
                                    [txl.cast(begin, "int64") * strides[array_index]]
                                ),
                            )
                            _replace_tensormap_dim(slot, 2, end - begin)
                        txl.ptx.fence.proxy.tensormap__generic.release.gpu()

        if checkpoints:
            with txl.if_(warp == 4), txl.then_():
                with txl.if_(_elected()), txl.then_():
                    with mk.task("publish_descriptors", 4):
                        slots = (4 * n_batch * 16, 5 * n_batch * 16)
                        mk.take(launcher, 4, owns=(
                            R(cu_seqlens[0 : n_batch + 1]), W(descriptor_workspace[slots[0] : slots[1]]),
                        ))
                        checkpoint_prefix = txl.local_scalar("int32", init=txl.int32(0))
                        with txl.serial(n_batch) as batch:
                            begin = _load_cu(cu_seqlens, batch, cu_dtype)
                            end = _load_cu(cu_seqlens, batch + 1, cu_dtype)
                            length = end - begin
                            count = txl.local_scalar("int32", init=txl.int32(0))
                            with txl.if_(length > 0), txl.then_():
                                txl.assign(count, (length - 1) // checkpoint_every_n + 1)
                            slot = _descriptor_slot(descriptor_workspace, n_batch, 4, batch)
                            _store_tensormap(slot, map_payload)
                            _replace_tensormap_address(
                                slot,
                                checkpoint.ptr_to(
                                    [txl.cast(checkpoint_prefix, "int64") * checkpoint_row_stride_bytes]
                                ),
                            )
                            _replace_tensormap_dim(slot, 2, count)
                            txl.assign(checkpoint_prefix, checkpoint_prefix + count)
                        txl.ptx.fence.proxy.tensormap__generic.release.gpu()

    return prologue


def _make_main(
    *,
    num_sms,
    io_dtype,
    state_dtype,
    cu_dtype,
    use_initial_state,
    store_final_state,
    checkpoints,
    log_gate,
    safe_gate,
    beta_sigmoid,
    dynamic_scheduler,
    q_ratio,
    k_ratio,
    v_ratio,
    n_heads_out,
    full_tiles,
    backend_config=None,
):
    io_t = "float16" if io_dtype == "float16" else "bfloat16"
    state_t = "bfloat16" if state_dtype == "bfloat16" else "float32"
    cu_t = "int64" if cu_dtype == "int64" else "int32"
    beta_t = io_t if beta_sigmoid else "float32"
    kq_stages = 3 if checkpoints else 4
    kq_base = _CKPT_BASE + (32768 if checkpoints else 0)
    tinv_base = kq_base + kq_stages * 32768
    a_base = tinv_base + 3 * 8192
    v_base = a_base + 3 * 8192
    idesc_delta = 1152 if io_dtype == "float16" else 0
    idesc_n64 = _IDESC_N64_BF16 - idesc_delta
    idesc_n128 = _IDESC_N128_BF16 - idesc_delta
    cg1_regs = 256 if use_initial_state else 232
    other_regs = 24 if use_initial_state else 48

    @txl.kernel()
    def main(
        descriptor_workspace: txl.Tensor((txl.int64(),), "int64"),
        n_desc: "int32",
        q: txl.Tensor((txl.int64(),), io_t),
        k: txl.Tensor((txl.int64(),), io_t),
        v: txl.Tensor((txl.int64(),), io_t),
        gate: txl.Tensor((txl.int64(),), "float32"),
        a_log: txl.Tensor((txl.int64(),), "float32"),
        dt_bias: txl.Tensor((txl.int64(),), "float32"),
        beta: txl.Tensor((txl.int64(),), beta_t),
        cu_seqlens: txl.Tensor((txl.int64(),), cu_t),
        initial_state: txl.Tensor((txl.int64(),), state_t),
        o: txl.Tensor((txl.int64(),), io_t),
        final_state: txl.Tensor((txl.int64(),), state_t),
        work_items: txl.Tensor((txl.int64(),), "int32"),
        work_count: txl.Tensor((txl.int64(),), "int32"),
        scheduler: txl.Tensor((txl.int64(),), "int32"),
        scale: "float32",
        checkpoint_every_n: "int32",
    ):
        # --- kernel body starts here ---
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=num_sms, block=12 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=resolve_backend_config(backend_config),
        )

        arena = txl.alloc_tensor((_ARENA_BYTES,), "uint8", scope="shared.dyn", align=1024)
        pool = txl.smem_pool(base=arena)
        thread = txl.thread_id()
        warp = txl.warp_id()
        lane = txl.lane_id()

        # Declaration-ordered physical mbarrier protocol; each row is
        # (byte offset, stages, arrive count, initializing warp).
        protocol = [
            (_BAR_KQ_READY, kq_stages, 1, 9),
            (_BAR_KQ_DONE, kq_stages, 1, 9),
            (_BAR_V_READY, 2, 1, 9),
            (_BAR_V_DONE, 2, 128, 9),
            (_BAR_SCHED_READY, 2, 1, 9),
            (_BAR_SCHED_DONE, 2, 11, 9),
            (_BAR_GATE_READY, 3, 32, 8),
            (_BAR_GATE_DONE, 3, 256, 8),
            (_BAR_BETA_READY, 3, 32, 8),
            (_BAR_BETA_DONE, 3, 128, 8),
            (_BAR_STATE_ACC_READY, 1, 1, 10),
            (_BAR_O_ACC_READY, 1, 1, 10),
            (_BAR_O_FINAL_READY, 1, 1, 10),
            (_BAR_CG0_ACC_READY, 2, 1, 10),
            (_BAR_CG0_ACC_DONE, 2, 64, 10),
            (_BAR_K_STATE_READY, 1, 1, 10),
            (_BAR_U_ACC_READY, 1, 1, 10),
            (_BAR_T_INV_DONE, 3, 1, 10),
            (_BAR_A_DONE, 3, 1, 10),
            (_BAR_T_INV_READY, 3, 128, 0),
            (_BAR_A_READY, 3, 64, 0),
            (_BAR_STATE_SCALE_DONE, 1, 128, 4),
            (_BAR_O_SCALE_DONE, 1, 128, 4),
            (_BAR_STATE_INP_READY, 1, 128, 4),
            (_BAR_Y_INP_READY, 1, 128, 4),
            (_BAR_U_INP_READY, 1, 128, 4),
            (_BAR_DECAY_U_READY, 1, 128, 4),
            (_BAR_TMEM_DONE, 1, 128, 4),
            (_BAR_O_STG_READY, 1, 128, 11),
            (_BAR_O_STG_DONE, 1, 32, 11),
            (_BAR_CKPT_READY, 1, 4, 11),
            (_BAR_CKPT_DONE, 1, 32, 11),
        ]
        for owner in (9, 8, 10, 0, 4, 11):
            with txl.if_(warp == owner), txl.then_():
                with txl.if_(_elected()), txl.then_():
                    for offset, stages, count, row_owner in protocol:
                        if row_owner != owner:
                            continue
                        for stage in range(stages):
                            txl.ptx.mbarrier.init.shared.b64(
                                _barrier_ptr(arena, offset, stage), txl.uint32(count)
                            )

        # ---- links (records/cudnn_sm100_gdn_prefill_f16/plan.md): each on the source's barrier word, as the source waits ------------------------
        depths = {"kq_ready": kq_stages, "kq_done": kq_stages, "v_ready": 2, "v_done": 2, "gate_ready": 3,
                  "gate_done": 3, "beta_ready": 3, "beta_done": 3, "cg0_acc_ready": 2, "cg0_acc_done": 2,
                  "t_inv_ready": 3, "t_inv_done": 3, "a_ready": 3, "a_done": 3}
        bars, tmem_mailbox = _shared_views(pool.pool, depths)
        links = {name: mk.link(mk.contracts.Mbarrier, bars[name], wait_hint=_TRY_WAIT_TICKS) for name in _LINKED}
        launcher = mk.link()

        def smem(offset, size, kind=W):
            return kind(arena[offset : offset + size])

        def kq_stage(stage, kind=W):
            return smem(kq_base + stage * 32768, 32768, kind)

        def v_stage(stage, kind=W):
            return smem(v_base + stage * 16384, 16384, kind)

        def gate_stage(stage, kind=W, cumprod=True):
            pieces = (smem(_CUMSUMLOG_BASE + stage * 256, 256, kind),)
            return pieces + ((smem(_CUMPROD_BASE + stage * 256, 256, kind),) if cumprod else ())

        def beta_stage(stage, kind=W):
            return smem(_BETA_RING_BASE + stage * 256, 256, kind)

        def tinv_stage(stage, kind=W):
            return smem(tinv_base + stage * 8192, 8192, kind)

        def a_stage(stage, kind=W):
            return smem(a_base + stage * 8192, 8192, kind)

        def o_staging(kind=W):
            return smem(_O_BASE, 16384, kind)

        def ckpt_staging(kind=W):
            return smem(_CKPT_BASE, 32768, kind)

        def tm(column, width, kind=W, when=True, lanes=(0, 128)):
            """TMEM columns [column, column + width) of ``lanes`` (all 128 by default); empty where ``when`` is
            false."""
            if when is False:
                return ()
            if when is not True:
                width = txl.if_then_else(when, width, 0)
            return (kind((tmem_mailbox, lanes[0], lanes[1], column, column + width)),)

        def cg0_acc(stage, kind=W):
            return tm(_TM_CG0 + stage * 64, 64, kind)

        STATE, QSTATE, STATE_INP = (_TM_STATE, 128), (_TM_QSTATE, 64), (_TM_STATE_INP, 64)
        CG1, YU, DECAY_U = (_TM_CG1, 64), (_TM_YU, 32), (_TM_DECAY_U, 32)

        # The launch's give of each empty ring's first cycle (a ring's empty barrier starts complete).
        for stage in range(kq_stages):
            mk.give(links["kq_done"], stage, at=(stage, 1), completion="init", owns=kq_stage(stage))
        for stage in range(2):
            mk.give(links["v_done"], stage, at=(stage, 1), completion="init", owns=v_stage(stage))
            mk.give(links["cg0_acc_done"], stage, at=(stage, 1), completion="init", owns=cg0_acc(stage))
        for stage in range(3):
            mk.give(links["gate_done"], stage, at=(stage, 1), completion="init", owns=gate_stage(stage))
            mk.give(links["beta_done"], stage, at=(stage, 1), completion="init", owns=beta_stage(stage))
            mk.give(links["t_inv_done"], stage, at=(stage, 1), completion="init", owns=tinv_stage(stage))
            mk.give(links["a_done"], stage, at=(stage, 1), completion="init", owns=a_stage(stage))
        mk.give(links["o_stg_done"], 0, at=(0, 1), completion="init", owns=o_staging())
        mk.give(links["state_scale_done"], 0, at=(0, 1), completion="init", owns=())
        if checkpoints:
            mk.give(links["ckpt_done"], 0, at=(0, 1), completion="init", owns=ckpt_staging())

        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()

        total_tiles = txl.local_scalar("int32")
        txl.ptx.ld.global_.s32(total_tiles, work_count.ptr_to([0]))

        roles = txl.specialize()
        cg0 = roles.role("cg0", warps=range(0, 4), regs=224)
        cg1 = roles.role("cg1", warps=range(4, 8), regs=cg1_regs)
        gate_beta = roles.role("gate_beta", warps=[8], regs=other_regs)
        mma = roles.role("mma", warps=[10], regs=other_regs)
        tma = roles.role("tma", warps=[9], regs=other_regs)
        epilogue = roles.role("epilogue", warps=[11], regs=other_regs)

        def sched_consume(sched_ps, tile):
            if dynamic_scheduler:
                _wait_barrier(arena, _BAR_SCHED_READY, sched_ps.stage, sched_ps.phase)
                txl.ptx.ld.shared.s32(tile, arena.ptr_to([_SCHED_BASE + sched_ps.stage * 4]))
                # Every lane read the ticket: joined before the elected lane releases the slot (records/cudnn_sm100_gdn_prefill_f16/plan.md, change 7).
                txl.cuda.warp_sync()
                with txl.if_(_elected()), txl.then_():
                    _arrive_barrier(arena, _BAR_SCHED_DONE, sched_ps.stage)
                sched_ps.advance()
            else:
                txl.assign(tile, tile + num_sms)

        # ================================================================
        # Warps 0..3 (CG0): T-pairwise, KK epilogue, pair inverse, A epilogue
        # ================================================================
        with cg0:
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(288))
            tmem_base = txl.local_scalar("int32")
            txl.ptx.ld.volatile.shared.s32(tmem_base, arena.ptr_to([_TMEM_MAILBOX]))
            tmem_col = tmem_base & 0xFFFF
            tmem_row = tmem_base >> 16
            cg0_tidx = thread
            inv_warp = warp % 2
            pair_half = warp // 2
            half_row_base = inv_warp * 32
            tidx_in_group = cg0_tidx % 8
            gj_d = (inv_warp * 32 + lane) // 8
            store_row_frag = lane % 16
            store_col = (lane // 16) * 8
            beta_scale_row = warp * 16 + lane % 16
            row_u0_lo = half_row_base + lane // 4
            mask_zero = _opaque_zero()
            gate_ps = txl.PipelineState(3, phase=0)
            beta_ps = txl.PipelineState(3, phase=0)
            cg0_ps = txl.PipelineState(2, phase=0)
            tinv_ps = txl.PipelineState(3, phase=1)
            a_ps = txl.PipelineState(3, phase=1)
            sched_ps = txl.PipelineState(2, phase=0)
            tile = txl.local_scalar("int32", init=txl.cta_id())
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                n_local = item[3] - item[4]
                n_pairs = (n_local + 1) // 2
                with txl.serial(n_pairs, unroll=False) as pair_i:
                  with mk.task("kkqk_pair", (tile, pair_i)):
                    have_m1 = pair_i * 2 + 1 < n_local
                    do_kk = txl.Or(have_m1, pair_half == 0)
                    do_a = txl.Or(have_m1, pair_half == 1)

                    # ---- gate acquires (ready waits per acquired stage) ----
                    gate0_idx = txl.local_scalar("int32", init=gate_ps.stage)
                    gate0_phase = txl.local_scalar("int32", init=gate_ps.phase)
                    gate_ps.advance()
                    mk.take(links["gate_ready"], gate0_idx, at=(gate0_idx, gate0_phase),
                            owns=gate_stage(gate0_idx, R, cumprod=False))
                    gate1_idx = txl.local_scalar("int32", init=gate0_idx)
                    with txl.if_(have_m1), txl.then_():
                        txl.assign(gate1_idx, gate_ps.stage)
                        mk.take(links["gate_ready"], gate1_idx, at=(gate1_idx, gate_ps.phase),
                                owns=gate_stage(gate1_idx, R, cumprod=False))
                        gate_ps.advance()
                    kk_gate_idx = txl.if_then_else(pair_half == 1, gate1_idx, gate0_idx)
                    a_gate_idx = txl.if_then_else(pair_half == 1, gate0_idx, gate1_idx)

                    # ---- T-pairwise decay fragments for both members -------
                    kk_rows = txl.alloc_local((4,), "float32")
                    a_rows = txl.alloc_local((4,), "float32")
                    row_offsets = [row_u0_lo, row_u0_lo + 8, row_u0_lo + 16, row_u0_lo + 24]
                    for index in range(4):
                        txl.ptx.ld.shared.f32(
                            kk_rows[index],
                            arena.ptr_to(
                                [_CUMSUMLOG_BASE + kk_gate_idx * 256 + row_offsets[index] * 4]
                            ),
                        )
                        txl.ptx.ld.shared.f32(
                            a_rows[index],
                            arena.ptr_to(
                                [_CUMSUMLOG_BASE + a_gate_idx * 256 + row_offsets[index] * 4]
                            ),
                        )
                    kk_cols = txl.alloc_local((16,), "float32")
                    a_cols = txl.alloc_local((16,), "float32")
                    for group in range(8):
                        col_base = (lane % 4) * 2 + group * 8
                        txl.ptx.ld.shared.v2.f32(
                            kk_cols[group * 2],
                            kk_cols[group * 2 + 1],
                            arena.ptr_to([_CUMSUMLOG_BASE + kk_gate_idx * 256 + col_base * 4]),
                        )
                        txl.ptx.ld.shared.v2.f32(
                            a_cols[group * 2],
                            a_cols[group * 2 + 1],
                            arena.ptr_to([_CUMSUMLOG_BASE + a_gate_idx * 256 + col_base * 4]),
                        )
                    decay_kk = txl.alloc_local((64,), "float32")
                    decay_a = txl.alloc_local((64,), "float32")
                    for member in range(2):
                        for cell in range(32):
                            hi_row = ((cell // 2) % 2) == 1
                            row_index = member * 2 + (1 if hi_row else 0)
                            col_index = (cell // 4) * 2 + (cell % 2)
                            crow = row_offsets[row_index]
                            ccol = (lane % 4) * 2 + ((cell // 4) * 8 + cell % 2)
                            kk_val = _exp2(kk_rows[row_index] - kk_cols[col_index])
                            a_val = _exp2(a_rows[row_index] - a_cols[col_index])
                            txl.assign(
                                decay_kk[member * 32 + cell],
                                txl.if_then_else(crow >= ccol, kk_val, mask_zero),
                            )
                            txl.assign(
                                decay_a[member * 32 + cell],
                                txl.if_then_else(crow >= ccol, a_val, mask_zero),
                            )
                    mk.give(links["gate_done"], gate0_idx, at=(gate0_idx,),
                            owns=gate_stage(gate0_idx, R, cumprod=False))
                    with txl.if_(have_m1), txl.then_():
                        mk.give(links["gate_done"], gate1_idx, at=(gate1_idx,),
                                owns=gate_stage(gate1_idx, R, cumprod=False))

                    # ---- beta acquires (ready waits per acquired stage) ----
                    beta0_idx = txl.local_scalar("int32", init=beta_ps.stage)
                    beta0_phase = txl.local_scalar("int32", init=beta_ps.phase)
                    beta_ps.advance()
                    mk.take(links["beta_ready"], beta0_idx, at=(beta0_idx, beta0_phase),
                            owns=beta_stage(beta0_idx, R))
                    beta1_idx = txl.local_scalar("int32", init=beta0_idx)
                    with txl.if_(have_m1), txl.then_():
                        txl.assign(beta1_idx, beta_ps.stage)
                        mk.take(links["beta_ready"], beta1_idx, at=(beta1_idx, beta_ps.phase),
                                owns=beta_stage(beta1_idx, R))
                        beta_ps.advance()
                    kk_beta_idx = txl.if_then_else(pair_half == 1, beta1_idx, beta0_idx)
                    kk_beta = txl.alloc_local((4,), "float32")
                    for index in range(4):
                        txl.ptx.ld.shared.f32(
                            kk_beta[index],
                            arena.ptr_to(
                                [_BETA_RING_BASE + kk_beta_idx * 256 + row_offsets[index] * 4]
                            ),
                        )

                    # ---- accumulator / T-inverse slot pairing --------------
                    acc0_idx = txl.local_scalar("int32", init=cg0_ps.stage)
                    acc0_phase = txl.local_scalar("int32", init=cg0_ps.phase)
                    cg0_ps.advance()
                    acc1_idx = txl.local_scalar("int32", init=acc0_idx)
                    acc1_phase = txl.local_scalar("int32", init=acc0_phase)
                    with txl.if_(have_m1), txl.then_():
                        txl.assign(acc1_idx, cg0_ps.stage)
                        txl.assign(acc1_phase, cg0_ps.phase)
                        cg0_ps.advance()
                    kk_acc_idx = txl.if_then_else(pair_half == 1, acc1_idx, acc0_idx)
                    kk_acc_phase = txl.if_then_else(pair_half == 1, acc1_phase, acc0_phase)
                    a_acc_idx = txl.if_then_else(pair_half == 1, acc0_idx, acc1_idx)
                    tinv0_idx = txl.local_scalar("int32", init=tinv_ps.stage)
                    tinv0_phase = txl.local_scalar("int32", init=tinv_ps.phase)
                    tinv_ps.advance()
                    tinv1_idx = txl.local_scalar("int32", init=tinv0_idx)
                    tinv1_phase = txl.local_scalar("int32", init=tinv0_phase)
                    with txl.if_(have_m1), txl.then_():
                        txl.assign(tinv1_idx, tinv_ps.stage)
                        txl.assign(tinv1_phase, tinv_ps.phase)
                        tinv_ps.advance()
                    kk_tinv_idx = txl.if_then_else(pair_half == 1, tinv1_idx, tinv0_idx)
                    kk_tinv_phase = txl.if_then_else(pair_half == 1, tinv1_phase, tinv0_phase)

                    # ---- KK epilogue into the T-inverse buffer -------------
                    with txl.if_(do_kk), txl.then_():
                        # The KK warps of a stage take it; the other half loads it for the A epilogue after the
                        # inverse's named barriers.
                        mk.take(links["cg0_acc_ready"], kk_acc_idx, at=(kk_acc_idx, kk_acc_phase),
                                owns=cg0_acc(kk_acc_idx, R))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        kk_vec0 = txl.alloc_local((32,), "float32")
                        kk_vec1 = txl.alloc_local((32,), "float32")
                        txl.ptx["tcgen05.ld.sync.aligned.16x256b.x8.b32"](
                            *[kk_vec0[i] for i in range(32)],
                            txl.cast(
                                tmem_col
                                + _TM_CG0
                                + kk_acc_idx * 64
                                + txl.shift_left(tmem_row + warp * 32, txl.int32(16)),
                                "uint32",
                            ),
                        )
                        txl.ptx["tcgen05.ld.sync.aligned.16x256b.x8.b32"](
                            *[kk_vec1[i] for i in range(32)],
                            txl.cast(
                                tmem_col
                                + _TM_CG0
                                + kk_acc_idx * 64
                                + txl.shift_left(tmem_row + warp * 32 + 16, txl.int32(16)),
                                "uint32",
                            ),
                        )
                        mk.take(links["t_inv_done"], kk_tinv_idx, at=(kk_tinv_idx, kk_tinv_phase),
                                owns=tinv_stage(kk_tinv_idx))
                        for member in range(2):
                            source_vec = kk_vec1 if member == 1 else kk_vec0
                            packs = txl.alloc_local((16,), "uint32")
                            for cell in range(16):
                                beta_row = kk_beta[member * 2 + (cell % 2)]
                                p0, p1 = _fmul2(
                                    source_vec[2 * cell],
                                    source_vec[2 * cell + 1],
                                    decay_kk[member * 32 + 2 * cell],
                                    decay_kk[member * 32 + 2 * cell + 1],
                                )
                                v0, v1 = _fmul2(p0, p1, beta_row, beta_row)
                                txl.assign(packs[cell], _pack_io_pair(v0, v1, io_dtype))
                            st_row = half_row_base + member * 16 + store_row_frag
                            for frag in range(4):
                                _stmatrix_x4(
                                    arena.ptr_to(
                                        [
                                            tinv_base
                                            + kk_tinv_idx * 8192
                                            + (
                                                st_row * 64
                                                + _swizzle_xor_128b(st_row, store_col + frag * 16)
                                            )
                                            * 2
                                        ]
                                    ),
                                    [packs[frag * 4 + j] for j in range(4)],
                                )
                        # The other half releases this stage after the inverse's barriers (records/cudnn_sm100_gdn_prefill_f16/plan.md, change 2).
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()

                    # ---- four-level hierarchical pair inverse --------------
                    inv_tinv_idx = txl.local_scalar("int32", init=tinv0_idx)
                    with txl.if_(have_m1), txl.then_():
                        with txl.if_(warp >= 2), txl.then_():
                            txl.assign(inv_tinv_idx, tinv1_idx)
                    do_inv = txl.Or(have_m1, warp < 2)
                    inv_byte_base = tinv_base + inv_tinv_idx * 8192
                    txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))
                    with txl.if_(do_inv), txl.then_():
                        _invert_diagonal_8x8(arena, inv_byte_base, gj_d, tidx_in_group, io_dtype)
                    txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))
                    _blockwise_8_to_16(
                        arena, tinv_base + tinv0_idx * 8192, warp * 16, lane, io_dtype
                    )
                    with txl.if_(have_m1), txl.then_():
                        _blockwise_8_to_16(
                            arena, tinv_base + tinv1_idx * 8192, warp * 16, lane, io_dtype
                        )
                    txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))
                    with txl.if_(do_inv), txl.then_():
                        _blockwise_16_to_32(arena, inv_byte_base, inv_warp * 32, lane, io_dtype)
                    txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))
                    _blockwise_32_to_64(arena, inv_byte_base, inv_warp, lane, io_dtype, do_inv)
                    txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))

                    # ---- post-inverse beta column scaling + publish --------
                    for stage_member in range(2):
                        publish = txl.bool(True) if stage_member == 0 else have_m1
                        stage_idx = tinv0_idx if stage_member == 0 else tinv1_idx
                        stage_beta = beta0_idx if stage_member == 0 else beta1_idx
                        with txl.if_(publish), txl.then_():
                            beta_col = txl.alloc_local((16,), "float32")
                            for group in range(8):
                                col_base = (lane % 4) * 2 + group * 8
                                txl.ptx.ld.shared.v2.f32(
                                    beta_col[group * 2],
                                    beta_col[group * 2 + 1],
                                    arena.ptr_to(
                                        [_BETA_RING_BASE + stage_beta * 256 + col_base * 4]
                                    ),
                                )
                            tinv_words = txl.alloc_local((16,), "uint32")
                            for frag in range(4):
                                chunk_words = txl.alloc_local((4,), "uint32")
                                _ldmatrix_x4(
                                    chunk_words,
                                    arena.ptr_to(
                                        [
                                            tinv_base
                                            + stage_idx * 8192
                                            + (
                                                beta_scale_row * 64
                                                + _swizzle_xor_128b(
                                                    beta_scale_row, store_col + frag * 16
                                                )
                                            )
                                            * 2
                                        ]
                                    ),
                                    trans=False,
                                )
                                for j in range(4):
                                    txl.assign(tinv_words[frag * 4 + j], chunk_words[j])
                            scaled = txl.alloc_local((16,), "uint32")
                            for j in range(16):
                                lo = txl.local_scalar("float32")
                                hi = txl.local_scalar("float32")
                                _unpack_io_pair(tinv_words[j], lo, hi, io_dtype)
                                s0, s1 = _fmul2(
                                    lo, hi, beta_col[(j // 2) * 2], beta_col[(j // 2) * 2 + 1]
                                )
                                txl.assign(scaled[j], _pack_io_pair(s0, s1, io_dtype))
                            for frag in range(4):
                                _stmatrix_x4(
                                    arena.ptr_to(
                                        [
                                            tinv_base
                                            + stage_idx * 8192
                                            + (
                                                beta_scale_row * 64
                                                + _swizzle_xor_128b(
                                                    beta_scale_row, store_col + frag * 16
                                                )
                                            )
                                            * 2
                                        ]
                                    ),
                                    [scaled[frag * 4 + j] for j in range(4)],
                                )
                            txl.ptx.fence.proxy.async_.shared__cta()
                            mk.give(links["t_inv_ready"], stage_idx, at=(stage_idx,), owns=tinv_stage(stage_idx))
                            mk.give(links["beta_done"], stage_beta, at=(stage_beta,), owns=beta_stage(stage_beta, R))

                    # ---- causal A epilogue (opposite member) ---------------
                    a0_idx = txl.local_scalar("int32", init=a_ps.stage)
                    a0_phase = txl.local_scalar("int32", init=a_ps.phase)
                    a_ps.advance()
                    a1_idx = txl.local_scalar("int32", init=a0_idx)
                    a1_phase = txl.local_scalar("int32", init=a0_phase)
                    with txl.if_(have_m1), txl.then_():
                        txl.assign(a1_idx, a_ps.stage)
                        txl.assign(a1_phase, a_ps.phase)
                        a_ps.advance()
                    my_a_idx = txl.if_then_else(pair_half == 1, a0_idx, a1_idx)
                    my_a_phase = txl.if_then_else(pair_half == 1, a0_phase, a1_phase)
                    with txl.if_(do_a), txl.then_():
                        # The other half observed this stage's commit; the barriers relay it (records/cudnn_sm100_gdn_prefill_f16/plan.md, change 2).
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        a_vec0 = txl.alloc_local((32,), "float32")
                        a_vec1 = txl.alloc_local((32,), "float32")
                        txl.ptx["tcgen05.ld.sync.aligned.16x256b.x8.b32"](
                            *[a_vec0[i] for i in range(32)],
                            txl.cast(
                                tmem_col
                                + _TM_CG0
                                + a_acc_idx * 64
                                + txl.shift_left(tmem_row + warp * 32, txl.int32(16)),
                                "uint32",
                            ),
                        )
                        txl.ptx["tcgen05.ld.sync.aligned.16x256b.x8.b32"](
                            *[a_vec1[i] for i in range(32)],
                            txl.cast(
                                tmem_col
                                + _TM_CG0
                                + a_acc_idx * 64
                                + txl.shift_left(tmem_row + warp * 32 + 16, txl.int32(16)),
                                "uint32",
                            ),
                        )
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["cg0_acc_done"], a_acc_idx, at=(a_acc_idx,), owns=cg0_acc(a_acc_idx, R))
                        mk.take(links["a_done"], my_a_idx, at=(my_a_idx, my_a_phase), owns=a_stage(my_a_idx))
                        for member in range(2):
                            source_vec = a_vec1 if member == 1 else a_vec0
                            packs = txl.alloc_local((16,), "uint32")
                            for cell in range(16):
                                p0, p1 = _fmul2(
                                    source_vec[2 * cell],
                                    source_vec[2 * cell + 1],
                                    decay_a[member * 32 + 2 * cell],
                                    decay_a[member * 32 + 2 * cell + 1],
                                )
                                v0, v1 = _fmul2(p0, p1, scale, scale)
                                txl.assign(packs[cell], _pack_io_pair(v0, v1, io_dtype))
                            st_row = half_row_base + member * 16 + store_row_frag
                            for frag in range(4):
                                _stmatrix_x4(
                                    arena.ptr_to(
                                        [
                                            a_base
                                            + my_a_idx * 8192
                                            + (
                                                st_row * 64
                                                + _swizzle_xor_128b(st_row, store_col + frag * 16)
                                            )
                                            * 2
                                        ]
                                    ),
                                    [packs[frag * 4 + j] for j in range(4)],
                                )
                        txl.ptx.fence.proxy.async_.shared__cta()
                        mk.give(links["a_ready"], my_a_idx, at=(my_a_idx,), owns=a_stage(my_a_idx))
                sched_consume(sched_ps, tile)
            for _ in range(3):
                _wait_barrier(arena, _BAR_T_INV_DONE, tinv_ps.stage, tinv_ps.phase)
                tinv_ps.advance()
            for _ in range(3):
                _wait_barrier(arena, _BAR_A_DONE, a_ps.stage, a_ps.phase)
                a_ps.advance()

        # ================================================================
        # Warps 4..7 (CG1): state seed/restage/rescale, Y, Q*S, U, O, final
        # ================================================================
        with cg1:
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(288))
            tmem_base = txl.local_scalar("int32")
            txl.ptx.ld.volatile.shared.s32(tmem_base, arena.ptr_to([_TMEM_MAILBOX]))
            tmem_col = tmem_base & 0xFFFF
            tmem_row = tmem_base >> 16
            cg1_tidx = thread - 128
            value_dim = cg1_tidx
            row_id = tmem_row + (cg1_tidx // 32) * 32
            v_o_tok = cg1_tidx % 8 + (cg1_tidx // 16 % 2) * 8
            v_o_col = (cg1_tidx // 8 % 2) * 8 + (cg1_tidx // 32 % 2) * 32
            v_o_sub_off = (cg1_tidx // 64) * 8192
            ckpt_elem_off = None
            if checkpoints:
                # The snapshot store offsets are chunk-invariant but live under
                # a runtime branch the compiler will not hoist across.
                ckpt_elem_off = txl.alloc_local((16,), "int32")
                for sub in range(4):
                    for group in range(4):
                        dk = sub * 32 + group * 8
                        element = (
                            (dk // 64) * 8192 + cg1_tidx * 64 + _swizzle_xor_128b(cg1_tidx, dk % 64)
                        )
                        txl.assign(ckpt_elem_off[sub * 4 + group], _CKPT_BASE + element * 2)
            v_ps = txl.PipelineState(2, phase=0)
            gate_ps = txl.PipelineState(3, phase=0)
            state_ps = txl.PipelineState(1, phase=0)
            seed_ps = txl.PipelineState(1, phase=1)
            oacc_ps = txl.PipelineState(1, phase=0)
            ofin_ps = txl.PipelineState(1, phase=0)
            kst_ps = txl.PipelineState(1, phase=0)
            uacc_ps = txl.PipelineState(1, phase=0)
            o_ps = txl.PipelineState(1, phase=1)
            sched_ps = txl.PipelineState(2, phase=0)
            ckpt_cnt = txl.local_scalar("int32", init=txl.int32(0))

            def arrive_state_scale_done():
                mk.give(links["state_scale_done"], 0, at=(0,), owns=())

            def consume_state_scale_done():
                """Wait the previous STATE_SCALE_DONE generation (records/cudnn_sm100_gdn_prefill_f16/plan.md, change 6): CG1's arrive that precedes the
                STATE_ACC_READY phase just waited (the wait follows that take; with as many STATE_ACC_READY waits
                as arrives, its parity is ``state_ps``'s). Already complete; the next arrive follows it."""
                mk.take(links["state_scale_done"], 0, at=(0, state_ps.phase), owns=())

            # A warp's own 32 TMEM lanes: a warp accesses only its quadrant (PTX 9.7.18.2.1), and the four warps
            # take and give theirs each on its own (the barriers' counts join them; nothing joins them before a
            # return to the launch).
            quadrant = (row_id - tmem_row, row_id - tmem_row + 32)

            def tq(column, width, kind=W, when=True):
                return tm(column, width, kind, when, lanes=quadrant)

            def held(first):
                """The TMEM CG1 keeps between its items: STATE_INP, YU and QSTATE between chunks, and STATE and DECAY_U
                as well before a row's first chunk (from the last chunk's STATE_ACC_READY)."""
                return (tq(*STATE_INP) + tq(*YU) + tq(*QSTATE)
                        + tq(*STATE, when=first) + tq(*DECAY_U, when=first))

            tile = txl.local_scalar("int32", init=txl.cta_id())
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                batch = item[0]
                head = item[1]
                wstart = item[2]
                wend = item[3]
                cstart = item[4]
                bos = item[6]
                eos = item[7]
                num_chunks_b = (eos - bos + _BT - 1) // _BT
                n_local = wend - cstart
                state_index = (
                    (txl.cast(batch, "int64") * n_heads_out + head) * 128 + value_dim
                ) * 128
                # The row's (sequence, head) state block; each thread reads and writes its row of it.
                state_block = (txl.cast(batch, "int64") * n_heads_out + head) * 16384
                ckpt_chunks = txl.local_scalar("int32", init=txl.int32(1))
                ckpt_mod = txl.local_scalar("int32", init=txl.int32(0))
                if checkpoints:
                    txl.assign(ckpt_chunks, checkpoint_every_n // _BT)
                    txl.assign(ckpt_mod, cstart % ckpt_chunks)
                with txl.if_(n_local > 0), txl.then_():
                    if use_initial_state:
                        # ---- initial-state seed: GMEM (or zero) -> TMEM ----
                        with mk.task("seed_state", tile):
                            mk.take(launcher, tile, owns=held(True))
                            mk.take(links["state_scale_done"], 0, at=(0, seed_ps.phase), owns=())
                            seed_ps.advance()
                            with txl.if_(cstart == 0), txl.then_():
                                mk.take(launcher, tile, owns=R(initial_state[state_block : state_block + 16384]))
                                for sub in range(4):
                                    seeded = txl.alloc_local((32,), "float32")
                                    for key in range(32):
                                        txl.assign(
                                            seeded[key],
                                            _load_state_value(
                                                initial_state, state_index + sub * 32 + key, state_dtype
                                            ),
                                        )
                                    txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                                        txl.cast(
                                            tmem_col
                                            + _TM_STATE
                                            + sub * 32
                                            + txl.shift_left(row_id, txl.int32(16)),
                                            "uint32",
                                        ),
                                        *[seeded[i] for i in range(32)],
                                    )
                            with txl.if_(cstart != 0), txl.then_():
                                for sub in range(4):
                                    txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                                        txl.cast(
                                            tmem_col
                                            + _TM_STATE
                                            + sub * 32
                                            + txl.shift_left(row_id, txl.int32(16)),
                                            "uint32",
                                        ),
                                        *[txl.float32(0.0) for _ in range(32)],
                                    )
                            txl.ptx.tcgen05.wait__st.sync.aligned()
                            txl.ptx.bar.sync(txl.uint32(4), txl.uint32(128))
                            mk.give(launcher, tile, owns=held(True))

                    def cg1_chunk(local_chunk, have_state, overlap_k_state, overlap_restage):
                        # ``have_state`` is txl.bool(False) for the peeled first
                        # chunk, txl.bool(True) for steady/initial-state chunks;
                        # constant guards fold out of the generated code.
                        chunk = cstart + local_chunk
                        # The same, statically: whether this chunk restages a state, and whether it is the row's
                        # first (it holds STATE and DECAY_U from the launch; with an initial state its
                        # STATE_ACC_READY is the MMA warp's empty commit).
                        state_chunk = use_initial_state or not isinstance(local_chunk, int)
                        first = (local_chunk == 0) if use_initial_state else isinstance(local_chunk, int)
                        later = (local_chunk != 0) if use_initial_state else True
                        task = mk.task("cg1_chunk", (tile, chunk))
                        task.__enter__()
                        mk.take(launcher, tile, owns=held(first))
                        do_ckpt_now = txl.local_scalar("int32", init=txl.int32(0))
                        if checkpoints:
                            txl.assign(do_ckpt_now, txl.cast(ckpt_mod == 0, "int32"))
                            txl.assign(ckpt_mod, ckpt_mod + 1)
                            with txl.if_(ckpt_mod == ckpt_chunks), txl.then_():
                                txl.assign(ckpt_mod, txl.int32(0))
                        if checkpoints and not use_initial_state:
                            with txl.if_(txl.And(chunk == 0, wstart == 0)), txl.then_():
                                mk.take(links["ckpt_done"], 0, at=(0, 1 - (ckpt_cnt & 1)), owns=ckpt_staging())
                                for zero_step in range(64):
                                    txl.ptx.st.shared.u32(
                                        arena.ptr_to(
                                            [_CKPT_BASE + (cg1_tidx + zero_step * 128) * 4]
                                        ),
                                        txl.uint32(0),
                                    )
                                txl.ptx.fence.proxy.async_.shared__cta()
                                txl.cuda.warp_sync()
                                with txl.if_(_elected()), txl.then_():
                                    mk.give(links["ckpt_ready"], 0, at=(0,), owns=ckpt_staging())
                                txl.assign(ckpt_cnt, ckpt_cnt + 1)
                        if use_initial_state:
                            seed_ps.advance()

                        gate_idx = txl.local_scalar("int32", init=gate_ps.stage)
                        gate_phase = txl.local_scalar("int32", init=gate_ps.phase)
                        gate_ps.advance()
                        mk.take(links["gate_ready"], gate_idx, at=(gate_idx, gate_phase), owns=gate_stage(gate_idx, R))
                        cumprod_total = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(
                            cumprod_total, arena.ptr_to([_CUMPROD_BASE + gate_idx * 256 + 63 * 4])
                        )

                        # ---- state restage + checkpoint + rescale ----------
                        state_vals = txl.alloc_local((128,), "float32")

                        def emit_state_load():
                            mk.take(links["state_acc_ready"], 0, at=(0, state_ps.phase),
                                    owns=tq(*STATE, when=later) + tq(*DECAY_U, when=later))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            state_ps.advance()
                            for sub in range(4):
                                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                                    *[state_vals[sub * 32 + i] for i in range(32)],
                                    txl.cast(
                                        tmem_col
                                        + _TM_STATE
                                        + sub * 32
                                        + txl.shift_left(row_id, txl.int32(16)),
                                        "uint32",
                                    ),
                                )
                            consume_state_scale_done()

                        def emit_state_rest():
                            for sub in range(4):
                                packed = txl.alloc_local((16,), "uint32")
                                for pair in range(16):
                                    txl.assign(
                                        packed[pair],
                                        _pack_io_pair(
                                            state_vals[sub * 32 + 2 * pair],
                                            state_vals[sub * 32 + 2 * pair + 1],
                                            io_dtype,
                                        ),
                                    )
                                txl.ptx["tcgen05.st.sync.aligned.32x32b.x16.b32"](
                                    txl.cast(
                                        tmem_col
                                        + _TM_STATE_INP
                                        + sub * 16
                                        + txl.shift_left(row_id, txl.int32(16)),
                                        "uint32",
                                    ),
                                    *[packed[i] for i in range(16)],
                                )
                            txl.ptx.tcgen05.wait__st.sync.aligned()
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            mk.give(links["state_inp_ready"], 0, at=(0,), owns=tq(*STATE_INP) + tq(*QSTATE))
                            if checkpoints:
                                with (
                                    txl.if_(
                                        txl.And(
                                            do_ckpt_now == 1, txl.And(chunk >= wstart, chunk < wend)
                                        )
                                    ),
                                    txl.then_(),
                                ):
                                    mk.take(links["ckpt_done"], 0, at=(0, 1 - (ckpt_cnt & 1)), owns=ckpt_staging())
                                    for sub in range(4):
                                        # state_vals still holds this chunk's
                                        # pre-rescale state from the restage
                                        # read in the same barrier window.
                                        for group in range(4):
                                            words = txl.alloc_local((4,), "uint32")
                                            for pair in range(4):
                                                txl.assign(
                                                    words[pair],
                                                    _pack_io_pair(
                                                        state_vals[sub * 32 + group * 8 + 2 * pair],
                                                        state_vals[
                                                            sub * 32 + group * 8 + 2 * pair + 1
                                                        ],
                                                        io_dtype,
                                                    ),
                                                )
                                            txl.ptx.st.shared.v4.b32(
                                                arena.ptr_to([ckpt_elem_off[sub * 4 + group]]),
                                                words[0],
                                                words[1],
                                                words[2],
                                                words[3],
                                            )
                                    txl.ptx.fence.proxy.async_.shared__cta()
                                    txl.cuda.warp_sync()
                                    with txl.if_(_elected()), txl.then_():
                                        mk.give(links["ckpt_ready"], 0, at=(0,), owns=ckpt_staging())
                                    txl.assign(ckpt_cnt, ckpt_cnt + 1)
                            for sub in range(4):
                                rescaled = txl.alloc_local((32,), "float32")
                                for pair in range(16):
                                    s0, s1 = _fmul2(
                                        state_vals[sub * 32 + 2 * pair],
                                        state_vals[sub * 32 + 2 * pair + 1],
                                        cumprod_total,
                                        cumprod_total,
                                    )
                                    txl.assign(rescaled[2 * pair], s0)
                                    txl.assign(rescaled[2 * pair + 1], s1)
                                txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                                    txl.cast(
                                        tmem_col
                                        + _TM_STATE
                                        + sub * 32
                                        + txl.shift_left(row_id, txl.int32(16)),
                                        "uint32",
                                    ),
                                    *[rescaled[i] for i in range(32)],
                                )
                            txl.ptx.tcgen05.wait__st.sync.aligned()
                            arrive_state_scale_done()

                        # 16 distinct column values; cell k maps to
                        # (k // 4) * 2 + (k % 2).
                        cumprod_vals = txl.alloc_local((16,), "float32")
                        decay_scale = txl.alloc_local((16,), "float32")

                        def emit_gate_regs():
                            # ---- per-row gate registers ------------------------
                            cumsum_cols = txl.alloc_local((16,), "float32")
                            for group in range(8):
                                col_base = (lane % 4) * 2 + group * 8
                                pair_lo = txl.local_scalar("float32")
                                pair_hi = txl.local_scalar("float32")
                                txl.ptx.ld.shared.v2.f32(
                                    pair_lo,
                                    pair_hi,
                                    arena.ptr_to([_CUMPROD_BASE + gate_idx * 256 + col_base * 4]),
                                )
                                txl.assign(cumprod_vals[group * 2], pair_lo)
                                txl.assign(cumprod_vals[group * 2 + 1], pair_hi)
                                txl.ptx.ld.shared.v2.f32(
                                    cumsum_cols[group * 2],
                                    cumsum_cols[group * 2 + 1],
                                    arena.ptr_to([_CUMSUMLOG_BASE + gate_idx * 256 + col_base * 4]),
                                )
                            last_cumsumlog = txl.local_scalar("float32")
                            txl.ptx.ld.shared.f32(
                                last_cumsumlog,
                                arena.ptr_to([_CUMSUMLOG_BASE + gate_idx * 256 + 63 * 4]),
                            )
                            for pair in range(8):
                                d0, d1 = _fsub2(
                                    last_cumsumlog,
                                    last_cumsumlog,
                                    cumsum_cols[pair * 2],
                                    cumsum_cols[pair * 2 + 1],
                                )
                                txl.assign(decay_scale[pair * 2], _exp2(d0))
                                txl.assign(decay_scale[pair * 2 + 1], _exp2(d1))
                            mk.give(links["gate_done"], gate_idx, at=(gate_idx,), owns=gate_stage(gate_idx, R))

                        if overlap_restage:
                            # Issue the 128-value state TMEM read, cover its latency
                            # with the independent gate-register shared loads, then
                            # repack/publish.
                            with txl.if_(have_state), txl.then_():
                                emit_state_load()
                            emit_gate_regs()
                            with txl.if_(have_state), txl.then_():
                                emit_state_rest()
                        else:
                            with txl.if_(have_state), txl.then_():
                                emit_state_load()
                                emit_state_rest()
                            emit_gate_regs()

                        # ---- Y = V - cumprod * (K*S), packed 16-bit --------
                        v_idx = txl.local_scalar("int32", init=v_ps.stage)
                        v_phase = txl.local_scalar("int32", init=v_ps.phase)
                        v_ps.advance()
                        k_state_vals = None
                        if overlap_k_state:
                            # Issue the recurrent (K*S)^T TMEM loads before the
                            # independent V shared-memory batch so the LDSM
                            # loads cover the TMEM latency.
                            mk.take(links["k_state_ready"], 0, at=(0, kst_ps.phase), owns=tq(*CG1, R))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            kst_ps.advance()
                            k_state_vals = txl.alloc_local((64,), "float32")
                            for sub in range(2):
                                txl.ptx["tcgen05.ld.sync.aligned.16x256b.x8.b32"](
                                    *[k_state_vals[sub * 32 + i] for i in range(32)],
                                    txl.cast(
                                        tmem_col
                                        + _TM_CG1
                                        + txl.shift_left(row_id + sub * 16, txl.int32(16)),
                                        "uint32",
                                    ),
                                )
                        mk.take(links["v_ready"], v_idx, at=(v_idx, v_phase), owns=v_stage(v_idx, R))
                        v_frags = txl.alloc_local((32,), "uint32")
                        for piece in range(8):
                            m0 = piece % 4
                            sub = piece // 4
                            frag = txl.alloc_local((4,), "uint32")
                            _ldmatrix_x4(
                                frag,
                                arena.ptr_to(
                                    [
                                        v_base
                                        + v_idx * 16384
                                        + v_o_sub_off
                                        + (
                                            (v_o_tok + m0 * 16) * 64
                                            + _swizzle_xor_128b(
                                                v_o_tok + m0 * 16, v_o_col + sub * 16
                                            )
                                        )
                                        * 2
                                    ]
                                ),
                                trans=True,
                            )
                            for i in range(4):
                                txl.assign(v_frags[(4 * m0 + i) * 2 + sub], frag[i])
                        with txl.if_(have_state), txl.then_():
                            if k_state_vals is None:
                                mk.take(links["k_state_ready"], 0, at=(0, kst_ps.phase), owns=tq(*CG1, R))
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                kst_ps.advance()
                            for sub in range(2):
                                if k_state_vals is None:
                                    k_state_vec = txl.alloc_local((32,), "float32")
                                    txl.ptx["tcgen05.ld.sync.aligned.16x256b.x8.b32"](
                                        *[k_state_vec[i] for i in range(32)],
                                        txl.cast(
                                            tmem_col
                                            + _TM_CG1
                                            + txl.shift_left(row_id + sub * 16, txl.int32(16)),
                                            "uint32",
                                        ),
                                    )
                                    source_vals = k_state_vec
                                    source_base = 0
                                else:
                                    source_vals = k_state_vals
                                    source_base = sub * 32
                                for j in range(16):
                                    s0, s1 = _fmul2(
                                        source_vals[source_base + 2 * j],
                                        source_vals[source_base + 2 * j + 1],
                                        cumprod_vals[(2 * j // 4) * 2 + (2 * j) % 2],
                                        cumprod_vals[((2 * j + 1) // 4) * 2 + (2 * j + 1) % 2],
                                    )
                                    word = _pack_io_pair(s0, s1, io_dtype)
                                    _sub_io_pair(
                                        v_frags[j * 2 + sub], v_frags[j * 2 + sub], word, io_dtype
                                    )
                        for sub in range(2):
                            txl.ptx["tcgen05.st.sync.aligned.16x128b.x8.b32"](
                                txl.cast(
                                    tmem_col
                                    + _TM_YU
                                    + txl.shift_left(row_id + sub * 16, txl.int32(16)),
                                    "uint32",
                                ),
                                *[v_frags[j * 2 + sub] for j in range(16)],
                            )
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        # The V stage's ldmatrix reads before the next TMA load rewrites it after V_DONE (records/cudnn_sm100_gdn_prefill_f16/plan.md,
                        # change 4): here no memory access of the lane is pending.
                        txl.ptx.fence.proxy.async_.shared__cta()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["y_inp_ready"], 0, at=(0,), owns=tq(*YU) + tq(*CG1, R, when=state_chunk)
                                + tq(*QSTATE, when=not state_chunk))

                        # ---- Q*S epilogue: acc *= cumprod * scale ----------
                        with txl.if_(have_state), txl.then_():
                            mk.take(links["o_acc_ready"], 0, at=(0, oacc_ps.phase),
                                    owns=tq(*QSTATE) + tq(*STATE_INP))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            oacc_ps.advance()
                            for sub in range(2):
                                q_state_vec = txl.alloc_local((32,), "float32")
                                txl.ptx["tcgen05.ld.sync.aligned.16x256b.x8.b32"](
                                    *[q_state_vec[i] for i in range(32)],
                                    txl.cast(
                                        tmem_col
                                        + _TM_QSTATE
                                        + txl.shift_left(row_id + sub * 16, txl.int32(16)),
                                        "uint32",
                                    ),
                                )
                                scaled = txl.alloc_local((32,), "float32")
                                for j in range(16):
                                    p0, p1 = _fmul2(
                                        q_state_vec[2 * j],
                                        q_state_vec[2 * j + 1],
                                        cumprod_vals[(2 * j // 4) * 2 + (2 * j) % 2],
                                        cumprod_vals[((2 * j + 1) // 4) * 2 + (2 * j + 1) % 2],
                                    )
                                    s0, s1 = _fmul2(p0, p1, scale, scale)
                                    txl.assign(scaled[2 * j], s0)
                                    txl.assign(scaled[2 * j + 1], s1)
                                txl.ptx["tcgen05.st.sync.aligned.16x256b.x8.b32"](
                                    txl.cast(
                                        tmem_col
                                        + _TM_QSTATE
                                        + txl.shift_left(row_id + sub * 16, txl.int32(16)),
                                        "uint32",
                                    ),
                                    *[scaled[i] for i in range(32)],
                                )
                            txl.ptx.tcgen05.wait__st.sync.aligned()
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            mk.give(links["o_scale_done"], 0, at=(0,), owns=tq(*QSTATE))

                        # ---- U epilogue + decayed-U publish ----------------
                        mk.take(links["u_acc_ready"], 0, at=(0, uacc_ps.phase), owns=tq(*CG1, R) + tq(*YU))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        uacc_ps.advance()
                        mk.give(links["v_done"], v_idx, at=(v_idx,), owns=v_stage(v_idx, R))
                        u_vals = txl.alloc_local((64,), "float32")
                        for sub in range(2):
                            txl.ptx["tcgen05.ld.sync.aligned.16x256b.x8.b32"](
                                *[u_vals[sub * 32 + i] for i in range(32)],
                                txl.cast(
                                    tmem_col
                                    + _TM_CG1
                                    + txl.shift_left(row_id + sub * 16, txl.int32(16)),
                                    "uint32",
                                ),
                            )
                        for sub in range(2):
                            u_pack = txl.alloc_local((16,), "uint32")
                            for j in range(16):
                                txl.assign(
                                    u_pack[j],
                                    _pack_io_pair(
                                        u_vals[sub * 32 + 2 * j],
                                        u_vals[sub * 32 + 2 * j + 1],
                                        io_dtype,
                                    ),
                                )
                            txl.ptx["tcgen05.st.sync.aligned.16x128b.x8.b32"](
                                txl.cast(
                                    tmem_col
                                    + _TM_YU
                                    + txl.shift_left(row_id + sub * 16, txl.int32(16)),
                                    "uint32",
                                ),
                                *[u_pack[i] for i in range(16)],
                            )
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["u_inp_ready"], 0, at=(0,), owns=tq(*YU) + tq(*CG1, R))
                        for sub in range(2):
                            decay_pack = txl.alloc_local((16,), "uint32")
                            for j in range(16):
                                d0, d1 = _fmul2(
                                    u_vals[sub * 32 + 2 * j],
                                    u_vals[sub * 32 + 2 * j + 1],
                                    decay_scale[(2 * j // 4) * 2 + (2 * j) % 2],
                                    decay_scale[((2 * j + 1) // 4) * 2 + (2 * j + 1) % 2],
                                )
                                txl.assign(decay_pack[j], _pack_io_pair(d0, d1, io_dtype))
                            txl.ptx["tcgen05.st.sync.aligned.16x128b.x8.b32"](
                                txl.cast(
                                    tmem_col
                                    + _TM_DECAY_U
                                    + txl.shift_left(row_id + sub * 16, txl.int32(16)),
                                    "uint32",
                                ),
                                *[decay_pack[i] for i in range(16)],
                            )
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["decay_u_ready"], 0, at=(0,), owns=tq(*DECAY_U) + tq(*STATE))

                        # ---- O epilogue: acc TMEM -> sO SMEM ---------------
                        mk.take(links["o_final_ready"], 0, at=(0, ofin_ps.phase), owns=tq(*QSTATE) + tq(*YU))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        ofin_ps.advance()
                        o_vals = txl.alloc_local((64,), "float32")
                        for sub in range(2):
                            txl.ptx["tcgen05.ld.sync.aligned.16x256b.x8.b32"](
                                *[o_vals[sub * 32 + i] for i in range(32)],
                                txl.cast(
                                    tmem_col
                                    + _TM_QSTATE
                                    + txl.shift_left(row_id + sub * 16, txl.int32(16)),
                                    "uint32",
                                ),
                            )
                        o_phase = txl.local_scalar("int32", init=o_ps.phase)
                        o_ps.advance()
                        # The o-ring release is independent of the accumulator
                        # read; waiting it first covers the TMEM load latency.
                        mk.take(links["o_stg_done"], 0, at=(0, o_phase), owns=o_staging())
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        for sub in range(2):
                            for m0 in range(4):
                                o_pack = txl.alloc_local((4,), "uint32")
                                for j in range(4):
                                    txl.assign(
                                        o_pack[j],
                                        _pack_io_pair(
                                            o_vals[sub * 32 + 8 * m0 + 2 * j],
                                            o_vals[sub * 32 + 8 * m0 + 2 * j + 1],
                                            io_dtype,
                                        ),
                                    )
                                txl.ptx.stmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                                    arena.ptr_to(
                                        [
                                            _O_BASE
                                            + v_o_sub_off
                                            + (
                                                (v_o_tok + m0 * 16) * 64
                                                + _swizzle_xor_128b(
                                                    v_o_tok + m0 * 16, v_o_col + sub * 16
                                                )
                                            )
                                            * 2
                                        ]
                                    ),
                                    o_pack[0],
                                    o_pack[1],
                                    o_pack[2],
                                    o_pack[3],
                                )
                        txl.ptx.fence.proxy.async_.shared__cta()
                        mk.give(links["o_stg_ready"], 0, at=(0,), owns=o_staging())
                        # The lanes' QSTATE loads completed (the wait above); fenced before the return to the launch,
                        # which the next chunk's give of QSTATE follows (records/cudnn_sm100_gdn_prefill_f16/plan.md, change 5).
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(launcher, tile, owns=held(False))
                        task.__exit__(None, None, None)

                    if use_initial_state:
                        with txl.serial(n_local, unroll=False) as local_chunk:
                            cg1_chunk(local_chunk, txl.bool(True), False, False)
                    else:
                        # Peel the first chunk so the recurrent state predicate
                        # is compile-time in the steady loop, which may then
                        # overlap the K*S TMEM reads with the V loads.
                        cg1_chunk(0, txl.bool(False), False, False)
                        with txl.serial(n_local - 1, unroll=False) as recurrent_chunk:
                            # Checkpoint builds keep the source load order: the
                            # snapshot traffic leaves no room for the overlap's
                            # extra live fragments.
                            cg1_chunk(
                                recurrent_chunk + 1,
                                txl.bool(True),
                                not checkpoints,
                                not checkpoints,
                            )

                    # ---- final state: TMEM -> GMEM after the last chunk ----
                    with mk.task("store_final_state", tile):
                        mk.take(launcher, tile, owns=held(False))
                        mk.take(links["state_acc_ready"], 0, at=(0, state_ps.phase),
                                owns=tq(*STATE) + tq(*DECAY_U))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        state_ps.advance()
                        consume_state_scale_done()
                        if store_final_state:
                            with txl.if_(wend == num_chunks_b), txl.then_():
                                mk.take(launcher, tile, owns=W(final_state[state_block : state_block + 16384]))
                                for sub in range(4):
                                    final_vals = txl.alloc_local((32,), "float32")
                                    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                                        *[final_vals[i] for i in range(32)],
                                        txl.cast(
                                            tmem_col
                                            + _TM_STATE
                                            + sub * 32
                                            + txl.shift_left(row_id, txl.int32(16)),
                                            "uint32",
                                        ),
                                    )
                                    if state_dtype == "float32":
                                        for group in range(8):
                                            key = group * 4
                                            txl.ptx.st.global_.v2.b64(
                                                final_state.ptr_to([state_index + sub * 32 + key]),
                                                txl.cuda.make_float2(
                                                    final_vals[key], final_vals[key + 1]
                                                ),
                                                txl.cuda.make_float2(
                                                    final_vals[key + 2], final_vals[key + 3]
                                                ),
                                            )
                                    else:
                                        for group in range(4):
                                            key = group * 8
                                            words = txl.alloc_local((4,), "uint32")
                                            for pair in range(4):
                                                txl.assign(
                                                    words[pair],
                                                    _pack_io_pair(
                                                        final_vals[key + pair * 2],
                                                        final_vals[key + pair * 2 + 1],
                                                        "bfloat16",
                                                    ),
                                                )
                                            txl.ptx.st.global_.v4.b32(
                                                final_state.ptr_to([state_index + sub * 32 + key]),
                                                words[0],
                                                words[1],
                                                words[2],
                                                words[3],
                                            )
                                txl.ptx.tcgen05.wait__ld.sync.aligned()
                                txl.ptx.tcgen05.fence__before_thread_sync()
                        arrive_state_scale_done()
                        mk.give(launcher, tile, owns=held(True))
                with txl.if_(n_local == 0), txl.then_():
                    if store_final_state:
                        with txl.if_(wend == num_chunks_b), txl.then_():
                          with mk.task("copy_final_state", tile):
                            mk.take(launcher, tile, owns=(W(final_state[state_block : state_block + 16384]),) + (
                                (R(initial_state[state_block : state_block + 16384]),) if use_initial_state else ()))
                            if state_dtype == "float32":
                                for group in range(32):
                                    key = group * 4
                                    quad = []
                                    for element in range(4):
                                        value = txl.local_scalar("float32", init=txl.float32(0.0))
                                        if use_initial_state:
                                            txl.assign(
                                                value,
                                                _load_state_value(
                                                    initial_state,
                                                    state_index + key + element,
                                                    state_dtype,
                                                ),
                                            )
                                        quad.append(value)
                                    txl.ptx.st.global_.v2.b64(
                                        final_state.ptr_to([state_index + key]),
                                        txl.cuda.make_float2(quad[0], quad[1]),
                                        txl.cuda.make_float2(quad[2], quad[3]),
                                    )
                            else:
                                for group in range(16):
                                    key = group * 8
                                    words = txl.alloc_local((4,), "uint32")
                                    for pair in range(4):
                                        lo = txl.local_scalar("float32", init=txl.float32(0.0))
                                        hi = txl.local_scalar("float32", init=txl.float32(0.0))
                                        if use_initial_state:
                                            txl.assign(
                                                lo,
                                                _load_state_value(
                                                    initial_state,
                                                    state_index + key + pair * 2,
                                                    state_dtype,
                                                ),
                                            )
                                            txl.assign(
                                                hi,
                                                _load_state_value(
                                                    initial_state,
                                                    state_index + key + pair * 2 + 1,
                                                    state_dtype,
                                                ),
                                            )
                                        txl.assign(words[pair], _pack_io_pair(lo, hi, "bfloat16"))
                                    txl.ptx.st.global_.v4.b32(
                                        final_state.ptr_to([state_index + key]),
                                        words[0],
                                        words[1],
                                        words[2],
                                        words[3],
                                    )
                sched_consume(sched_ps, tile)
            # CG1's observations of the MMA warp's commits, and its own TMEM loads, before the deallocation
            # (records/cudnn_sm100_gdn_prefill_f16/plan.md, change 3).
            txl.ptx.tcgen05.fence__before_thread_sync()
            _arrive_barrier(arena, _BAR_TMEM_DONE, 0)
            _wait_barrier(arena, _BAR_O_STG_DONE, 0, o_ps.phase)
            o_ps.advance()
            if checkpoints:
                _wait_barrier(arena, _BAR_CKPT_DONE, 0, 1 - (ckpt_cnt & 1))

        # ================================================================
        # Warp 8: gate/beta producer
        # ================================================================
        with gate_beta:
            gate_ps = txl.PipelineState(3, phase=1)
            beta_ps = txl.PipelineState(3, phase=1)
            sched_ps = txl.PipelineState(2, phase=0)
            lidx = lane
            a_l2 = txl.local_scalar("float32", init=txl.float32(0.0))
            bias = txl.local_scalar("float32", init=txl.float32(0.0))
            # (token, head) views of the gate and beta inputs: the rows a chunk reads.
            gate_rows = txl.decl_tensor((gate.shape[0] // n_heads_out, n_heads_out), "float32", data=gate.data)
            beta_rows = txl.decl_tensor((beta.shape[0] // n_heads_out, n_heads_out), beta_t, data=beta.data)
            tile = txl.local_scalar("int32", init=txl.cta_id())
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                head = item[1]
                cstart = item[4]
                wend = item[3]
                batch_start = item[6]
                batch_end = item[7]
                n_local = wend - cstart
                if safe_gate:
                    with txl.if_(n_local > 0), txl.then_():
                        a_value = txl.local_scalar("float32")
                        txl.ptx.ld.global_.f32(a_value, a_log.ptr_to([head]))
                        txl.assign(
                            a_l2, -_exp2(a_value * txl.float32(_RCP_LN2)) * txl.float32(_RCP_LN2)
                        )
                        txl.ptx.ld.global_.f32(bias, dt_bias.ptr_to([head]))
                with txl.if_(n_local > 0), txl.then_():
                    with txl.serial(n_local, unroll=False) as local_idx:
                        chunk = cstart + local_idx
                        chunk_offset = batch_start + chunk * _BT
                        # The chunk's tokens of the sequence (the loads skip the rest); the warp keeps them.
                        tokens = (chunk_offset, txl.min(chunk_offset + _BT, batch_end))
                        produce_gate = mk.task("produce_gate", (tile, chunk))
                        produce_gate.__enter__()
                        mk.take(launcher, tile, owns=R(gate_rows[tokens[0] : tokens[1], head]))
                        gate_idx = txl.local_scalar("int32", init=gate_ps.stage)
                        gate_phase = txl.local_scalar("int32", init=gate_ps.phase)
                        gate_ps.advance()
                        oob_neutral = 0.0 if log_gate else 1.0
                        gate_vals = txl.alloc_local((2,), "float32")
                        for col in range(2):
                            tok = chunk_offset + lidx + col * 32
                            txl.assign(gate_vals[col], txl.float32(oob_neutral))
                            with txl.if_(tok < batch_end), txl.then_():
                                clamped = txl.if_then_else(tok < batch_end - 1, tok, batch_end - 1)
                                txl.ptx.ld.global_.f32(
                                    gate_vals[col],
                                    gate.ptr_to([txl.cast(clamped, "int64") * n_heads_out + head]),
                                )
                        if safe_gate:
                            for col in range(2):
                                tok = chunk_offset + lidx + col * 32
                                contribution = a_l2 * _softplus(gate_vals[col] + bias)
                                txl.assign(
                                    gate_vals[col],
                                    txl.if_then_else(
                                        tok < batch_end, contribution, txl.float32(0.0)
                                    ),
                                )
                        elif log_gate:
                            for col in range(2):
                                txl.assign(gate_vals[col], gate_vals[col] * txl.float32(_RCP_LN2))
                        else:
                            for col in range(2):
                                txl.assign(
                                    gate_vals[col], _lg2(gate_vals[col] + txl.float32(1e-10))
                                )
                        for offset in (1, 2, 4, 8, 16):
                            for col in range(2):
                                neighbor = _shfl_up_f32(gate_vals[col], offset)
                                txl.assign(
                                    gate_vals[col],
                                    txl.if_then_else(
                                        lidx >= offset, gate_vals[col] + neighbor, gate_vals[col]
                                    ),
                                )
                        carry = _shfl_idx_f32(gate_vals[0], 31, 31)
                        txl.assign(gate_vals[1], gate_vals[1] + carry)
                        mk.take(links["gate_done"], gate_idx, at=(gate_idx, gate_phase), owns=gate_stage(gate_idx))
                        for col in range(2):
                            position = lidx + col * 32
                            txl.ptx.st.shared.f32(
                                arena.ptr_to([_CUMSUMLOG_BASE + gate_idx * 256 + position * 4]),
                                gate_vals[col],
                            )
                            txl.ptx.st.shared.f32(
                                arena.ptr_to([_CUMPROD_BASE + gate_idx * 256 + position * 4]),
                                _exp2(gate_vals[col]),
                            )
                        mk.give(links["gate_ready"], gate_idx, at=(gate_idx,), owns=gate_stage(gate_idx))
                        produce_gate.__exit__(None, None, None)

                        # ---- beta: cp.async per element or in-register sigmoid
                        with mk.task("produce_beta", (tile, chunk)):
                            mk.take(launcher, tile, owns=R(beta_rows[tokens[0] : tokens[1], head]))
                            beta_idx = txl.local_scalar("int32", init=beta_ps.stage)
                            mk.take(links["beta_done"], beta_idx, at=(beta_idx, beta_ps.phase),
                                    owns=beta_stage(beta_idx))
                            beta_ps.advance()
                            if beta_sigmoid:
                                for col in range(2):
                                    position = lidx + col * 32
                                    tok = chunk_offset + position
                                    beta_value = txl.local_scalar("float32", init=txl.float32(0.0))
                                    with txl.if_(tok < batch_end), txl.then_():
                                        raw_bits = txl.local_scalar("uint16")
                                        txl.ptx.ld.global_.b16(
                                            raw_bits,
                                            beta.ptr_to([txl.cast(tok, "int64") * n_heads_out + head]),
                                        )
                                        raw = txl.local_scalar("float32")
                                        if io_dtype == "float16":
                                            txl.assign(
                                                raw,
                                                txl.cast(
                                                    txl.reinterpret(raw_bits, ty="float16"), "float32"
                                                ),
                                            )
                                        else:
                                            txl.ptx.cvt.f32.bf16(raw, raw_bits)
                                        half_tanh = _tanh(raw * txl.float32(0.5)) * txl.float32(0.5)
                                        rounded_word = _pack_io_pair(
                                            half_tanh + txl.float32(0.5),
                                            half_tanh + txl.float32(0.5),
                                            io_dtype,
                                        )
                                        rounded_lo = txl.local_scalar("float32")
                                        rounded_hi = txl.local_scalar("float32")
                                        _unpack_io_pair(rounded_word, rounded_lo, rounded_hi, io_dtype)
                                        txl.assign(beta_value, rounded_lo)
                                    txl.ptx.st.shared.f32(
                                        arena.ptr_to([_BETA_RING_BASE + beta_idx * 256 + position * 4]),
                                        beta_value,
                                    )
                                mk.give(links["beta_ready"], beta_idx, at=(beta_idx,), owns=beta_stage(beta_idx))
                            else:
                                for col in range(2):
                                    position = lidx + col * 32
                                    tok = chunk_offset + position
                                    copy_size = txl.if_then_else(
                                        tok < batch_end, txl.uint32(4), txl.uint32(0)
                                    )
                                    txl.ptx["cp.async.ca.shared.global"](
                                        arena.ptr_to([_BETA_RING_BASE + beta_idx * 256 + position * 4]),
                                        beta.ptr_to([txl.cast(tok, "int64") * n_heads_out + head]),
                                        txl.uint32(4),
                                        copy_size,
                                    )
                                mk.give(links["beta_ready"], beta_idx, at=(beta_idx,), owns=beta_stage(beta_idx),
                                        completion="cp_async")
                sched_consume(sched_ps, tile)
            for _ in range(3):
                _wait_barrier(arena, _BAR_GATE_DONE, gate_ps.stage, gate_ps.phase)
                gate_ps.advance()
            for _ in range(3):
                _wait_barrier(arena, _BAR_BETA_DONE, beta_ps.stage, beta_ps.phase)
                beta_ps.advance()

        # ================================================================
        # Warp 10: sole tcgen05 issuer and TMEM lifecycle
        # ================================================================
        with mma:
            tcgen_lane = txl.local_scalar("uint32")
            tcgen_leader = txl.local_scalar("uint32")
            txl.ptx.elect_sync(tcgen_lane, tcgen_leader, txl.uint32(0xFFFFFFFF))
            txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                arena.ptr_to([_TMEM_MAILBOX]), txl.uint32(512)
            )
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(288))
            tmem_base = txl.local_scalar("int32")
            txl.ptx.ld.volatile.shared.s32(tmem_base, arena.ptr_to([_TMEM_MAILBOX]))
            oacc_ps = txl.PipelineState(1, phase=1)
            oscale_ps = txl.PipelineState(1, phase=0)
            kvacc_ps = txl.PipelineState(1, phase=1)
            kq_ps = txl.PipelineState(kq_stages, phase=0)
            cg0_ps = txl.PipelineState(2, phase=1)
            kqf_ps = txl.PipelineState(kq_stages, phase=0)
            tinv_ps = txl.PipelineState(3, phase=0)
            a_ps = txl.PipelineState(3, phase=0)
            sinp_ps = txl.PipelineState(1, phase=0)
            y_ps = txl.PipelineState(1, phase=0)
            u_ps = txl.PipelineState(1, phase=0)
            du_ps = txl.PipelineState(1, phase=0)
            sched_ps = txl.PipelineState(2, phase=0)
            leader = tcgen_leader
            tile = txl.local_scalar("int32", init=txl.cta_id())
            # STATE_SCALE_DONE's generations CG1 completes in the rows so far (records/cudnn_sm100_gdn_prefill_f16/plan.md, change 8).
            scale_generations = txl.local_scalar("int32", init=txl.int32(0))

            def fused_kk_qk(same_operand, chunk):
                # The KK/QK of ``chunk`` (its task's first entry): the chunk's KQ stage stays with the task until
                # its GEMM 7.
                with mk.task("mma", (tile, chunk)):
                    fused_idx = txl.local_scalar("int32", init=cg0_ps.stage)
                    mk.take(links["cg0_acc_done"], fused_idx, at=(fused_idx, cg0_ps.phase), owns=cg0_acc(fused_idx))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    cg0_ps.advance()
                    kqf_idx = txl.local_scalar("int32", init=kqf_ps.stage)
                    mk.take(links["kq_ready"], kqf_idx, at=(kqf_idx, kqf_ps.phase), owns=kq_stage(kqf_idx, R))
                    kqf_ps.advance()
                    pair_desc = _raw_descriptor(arena, kq_base + kqf_idx * 32768, 16, 1024, 2)
                    b_desc = pair_desc if same_operand else pair_desc + txl.uint64(_KQ_BOX)
                    destination = tmem_base + _TM_CG0 + fused_idx * 64
                    _tcgen_mma_ss(
                        destination, pair_desc, b_desc, idesc_n64, leader=leader, accumulate=0
                    )
                    _tcgen_mma_ss(
                        destination,
                        pair_desc + txl.uint64(_KQ_SEG),
                        b_desc + txl.uint64(_KQ_SEG),
                        idesc_n64,
                        leader=leader,
                        accumulate=1,
                    )
                    mk.give(links["cg0_acc_ready"], fused_idx, at=(fused_idx,), owns=cg0_acc(fused_idx),
                            completion="tcgen05", pred=leader)

            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                n_local = item[3] - item[4]
                cstart = item[4]
                with txl.if_(n_local > 0), txl.then_():
                    fused_kk_qk(True, cstart)
                with txl.if_(n_local > 1), txl.then_():
                    fused_kk_qk(False, cstart + 1)
                with txl.serial(n_local, unroll=False) as local_idx:
                    chunk = cstart + local_idx
                    member = local_idx % 2
                    task = mk.task("mma", (tile, chunk))
                    task.__enter__()
                    # The CG1 columns stay with this warp between chunks (from U_INP_READY to GEMM 3 or 5).
                    mk.take(launcher, tile, owns=tm(*CG1))
                    if use_initial_state:
                        with txl.if_(local_idx == 0), txl.then_():
                            # CG1 has consumed the previous row's last STATE_ACC_READY (its STATE_SCALE_DONE arrive
                            # follows that wait): this commit cannot complete a second phase ahead of the wait.
                            with txl.if_(scale_generations > 0), txl.then_():
                                mk.take(links["state_scale_done"], 0, at=(0, (scale_generations - 1) & 1), owns=())
                            mk.give(links["state_acc_ready"], 0, at=(0,), owns=(), completion="tcgen05",
                                    pred=leader)
                            kvacc_ps.advance()
                        have_state = txl.bool(True)
                        state_when, first_when = True, False
                    else:
                        have_state = local_idx > 0
                        state_when, first_when = have_state, local_idx == 0
                    kq_idx = txl.local_scalar("int32", init=kq_ps.stage)
                    kq_ps.advance()
                    base_desc = _raw_descriptor(arena, kq_base + kq_idx * 32768, 16, 1024, 2)
                    member_off = txl.cast(member * (_KQ_BOX * 16), "int32")
                    desc_k = base_desc + txl.cast(member * _KQ_BOX, "uint64")
                    desc_q = base_desc + txl.cast(_KQ_BOX - member * _KQ_BOX, "uint64")
                    desc_kt = _raw_descriptor(
                        arena, kq_base + kq_idx * 32768, 16384, 1024, 2
                    ) + txl.cast(member * _KQ_BOX, "uint64")
                    del member_off
                    task.__exit__(None, None, None)

                    with txl.if_(member == 1), txl.then_():
                        with txl.if_(local_idx + 2 < n_local), txl.then_():
                            fused_kk_qk(False, chunk + 2)

                    task = mk.task("mma", (tile, chunk))
                    task.__enter__()
                    # ---- GEMM 3: (K*S)^T = packed S^T @ K^T ----------------
                    with txl.if_(have_state), txl.then_():
                        mk.take(links["state_inp_ready"], 0, at=(0, sinp_ps.phase),
                                owns=tm(*STATE_INP, R) + tm(*QSTATE))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        sinp_ps.advance()
                        _tcgen_mma_ts(
                            tmem_base + _TM_CG1,
                            tmem_base + _TM_STATE_INP,
                            desc_k,
                            idesc_n64,
                            leader=leader,
                            accumulate=0,
                        )
                        _tcgen_mma_ts(
                            tmem_base + _TM_CG1,
                            tmem_base + _TM_STATE_INP + 32,
                            desc_k + txl.uint64(_KQ_SEG),
                            idesc_n64,
                            leader=leader,
                            accumulate=1,
                        )
                        mk.give(links["k_state_ready"], 0, at=(0,), owns=tm(*CG1), completion="tcgen05",
                                pred=leader)

                    # ---- GEMM 4: (Q*S)^T = packed S^T @ Q^T ----------------
                    oacc_ps.advance()
                    with txl.if_(have_state), txl.then_():
                        _tcgen_mma_ts(
                            tmem_base + _TM_QSTATE,
                            tmem_base + _TM_STATE_INP,
                            desc_q,
                            idesc_n64,
                            leader=leader,
                            accumulate=0,
                        )
                        _tcgen_mma_ts(
                            tmem_base + _TM_QSTATE,
                            tmem_base + _TM_STATE_INP + 32,
                            desc_q + txl.uint64(_KQ_SEG),
                            idesc_n64,
                            leader=leader,
                            accumulate=1,
                        )
                        mk.give(links["o_acc_ready"], 0, at=(0,), owns=tm(*QSTATE) + tm(*STATE_INP, R),
                                completion="tcgen05", pred=leader)

                    # ---- GEMM 5: U^T = packed Y^T @ T_inv^T ----------------
                    tinv_idx = txl.local_scalar("int32", init=tinv_ps.stage)
                    mk.take(links["t_inv_ready"], tinv_idx, at=(tinv_idx, tinv_ps.phase),
                            owns=tinv_stage(tinv_idx, R))
                    tinv_ps.advance()
                    # Y; the CG1 columns back after CG1's K*S loads; QSTATE in a row's first chunk without state.
                    mk.take(links["y_inp_ready"], 0, at=(0, y_ps.phase),
                            owns=tm(*YU, R) + tm(*CG1, when=state_when) + tm(*QSTATE, when=first_when))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    y_ps.advance()
                    _tcgen_mma_ts(
                        tmem_base + _TM_CG1,
                        tmem_base + _TM_YU,
                        _raw_descriptor(arena, tinv_base + tinv_idx * 8192, 16, 1024, 2),
                        idesc_n64,
                        leader=leader,
                        accumulate=0,
                    )
                    mk.give(links["u_acc_ready"], 0, at=(0,), owns=tm(*CG1) + tm(*YU, R), completion="tcgen05",
                            pred=leader)
                    mk.give(links["t_inv_done"], tinv_idx, at=(tinv_idx,), owns=tinv_stage(tinv_idx, R),
                            completion="tcgen05", pred=leader)
                    task.__exit__(None, None, None)

                    with txl.if_(member == 0), txl.then_():
                        with txl.if_(local_idx + 2 < n_local), txl.then_():
                            fused_kk_qk(True, chunk + 2)

                    task = mk.task("mma", (tile, chunk))
                    task.__enter__()
                    # ---- GEMM 6: O^T += packed U^T @ A^T -------------------
                    a_idx = txl.local_scalar("int32", init=a_ps.stage)
                    mk.take(links["a_ready"], a_idx, at=(a_idx, a_ps.phase), owns=a_stage(a_idx, R))
                    a_ps.advance()
                    with txl.if_(have_state), txl.then_():
                        mk.take(links["o_scale_done"], 0, at=(0, oscale_ps.phase), owns=tm(*QSTATE))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        oscale_ps.advance()
                    mk.take(links["u_inp_ready"], 0, at=(0, u_ps.phase), owns=tm(*YU, R) + tm(*CG1))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    u_ps.advance()
                    _tcgen_mma_ts(
                        tmem_base + _TM_QSTATE,
                        tmem_base + _TM_YU,
                        _raw_descriptor(arena, a_base + a_idx * 8192, 16, 1024, 2),
                        idesc_n64,
                        leader=leader,
                        accumulate=have_state,
                    )
                    mk.give(links["a_done"], a_idx, at=(a_idx,), owns=a_stage(a_idx, R), completion="tcgen05",
                            pred=leader)
                    mk.give(links["o_final_ready"], 0, at=(0,), owns=tm(*QSTATE) + tm(*YU, R),
                            completion="tcgen05", pred=leader)

                    # ---- GEMM 7: S^T += packed decayed-U^T @ K -------------
                    mk.take(links["decay_u_ready"], 0, at=(0, du_ps.phase), owns=tm(*DECAY_U, R) + tm(*STATE))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    du_ps.advance()
                    kvacc_ps.advance()
                    _tcgen_mma_ts(
                        tmem_base + _TM_STATE,
                        tmem_base + _TM_DECAY_U,
                        desc_kt,
                        idesc_n128,
                        leader=leader,
                        accumulate=have_state,
                        b_step_units=128,
                    )
                    mk.give(links["state_acc_ready"], 0, at=(0,), owns=tm(*STATE) + tm(*DECAY_U, R),
                            completion="tcgen05", pred=leader)
                    mk.give(links["kq_done"], kq_idx, at=(kq_idx,), owns=kq_stage(kq_idx, R), completion="tcgen05",
                            pred=leader)
                    mk.give(launcher, tile, owns=tm(*CG1))
                    task.__exit__(None, None, None)
                if use_initial_state:
                    # CG1 arrives once per chunk and once after the row.
                    txl.assign(scale_generations,
                               scale_generations + txl.if_then_else(n_local > 0, n_local + 1, 0))
                sched_consume(sched_ps, tile)
            _wait_barrier(arena, _BAR_TMEM_DONE, 0, 0)
            txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                txl.cast(tmem_base, "uint32"), txl.uint32(512)
            )

        def descriptor_image(array, batch):
            """The 128-byte descriptor of ``array`` for sequence ``batch`` (the prologue's image), read by the TMA."""
            word = (txl.cast(array, "int64") * n_desc + batch) * 16
            return R(descriptor_workspace[word : word + 16])

        # ================================================================
        # Warp 9: TMA-LDG and scheduler producer
        # ================================================================
        with tma:
            kq_ps = txl.PipelineState(kq_stages, phase=1)
            v_ps = txl.PipelineState(2, phase=1)
            sched_ps = txl.PipelineState(2, phase=1)
            tile = txl.local_scalar("int32", init=txl.cta_id())
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                batch = item[0]
                head = item[1]
                wend = item[3]
                cstart = item[4]
                head_q = head if q_ratio == 1 else head // q_ratio
                head_k = head if k_ratio == 1 else head // k_ratio
                head_v = head if v_ratio == 1 else head // v_ratio
                desc_q_slot = _descriptor_slot(descriptor_workspace, n_desc, 0, batch)
                desc_k_slot = _descriptor_slot(descriptor_workspace, n_desc, 1, batch)
                desc_v_slot = _descriptor_slot(descriptor_workspace, n_desc, 2, batch)
                with txl.if_(_elected()), txl.then_():
                    for slot in (desc_q_slot, desc_k_slot, desc_v_slot):
                        txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(slot)

                def kq_sources(tok):
                    """The chunk's K and Q boxes (64 tokens of the sequence, clipped by its descriptor) and the two
                    descriptors; the copies read them after the issue, so the task keeps them."""
                    return (
                        R(tensor_map(desc_k_slot, (0, 128), (head_k, head_k + 1), (tok, tok + _BT))),
                        R(tensor_map(desc_q_slot, (0, 128), (head_q, head_q + 1), (tok, tok + _BT))),
                        descriptor_image(1, batch), descriptor_image(0, batch),
                    )

                def v_sources(tok):
                    return (R(tensor_map(desc_v_slot, (0, 128), (head_v, head_v + 1), (tok, tok + _BT))),
                            descriptor_image(2, batch))

                def issue_kq(stage, k_first, tok):
                    first_slot = desc_k_slot if k_first else desc_q_slot
                    first_head = head_k if k_first else head_q
                    second_slot = desc_q_slot if k_first else desc_k_slot
                    second_head = head_q if k_first else head_k
                    for d_coord, byte_off in ((0, 0), (64, 16384)):
                        txl.ptx[_TMA_G2S_3D](
                            arena.ptr_to([kq_base + stage * 32768 + byte_off]),
                            first_slot,
                            txl.int32(d_coord),
                            first_head,
                            tok,
                            _barrier_ptr(arena, _BAR_KQ_READY, stage),
                        )
                    for d_coord, byte_off in ((0, 8192), (64, 24576)):
                        txl.ptx[_TMA_G2S_3D](
                            arena.ptr_to([kq_base + stage * 32768 + byte_off]),
                            second_slot,
                            txl.int32(d_coord),
                            second_head,
                            tok,
                            _barrier_ptr(arena, _BAR_KQ_READY, stage),
                        )

                def issue_v(stage, tok):
                    for d_coord, byte_off in ((0, 0), (64, 8192)):
                        txl.ptx[_TMA_G2S_3D](
                            arena.ptr_to([v_base + stage * 16384 + byte_off]),
                            desc_v_slot,
                            txl.int32(d_coord),
                            head_v,
                            tok,
                            _barrier_ptr(arena, _BAR_V_READY, stage),
                        )

                with txl.if_(wend > cstart), txl.then_():
                    with mk.task("load_kq", (tile, cstart)):
                        kq_idx = txl.local_scalar("int32", init=kq_ps.stage)
                        mk.take(links["kq_done"], kq_idx, at=(kq_idx, kq_ps.phase), owns=kq_stage(kq_idx))
                        kq_ps.advance()
                        mk.take(launcher, tile, owns=kq_sources(cstart * _BT))
                        with txl.if_(_elected()), txl.then_():
                            mk.give(links["kq_ready"], kq_idx, at=(kq_idx,), owns=(), completion="target", tx=32768)
                            issue_kq(kq_idx, True, cstart * _BT)
                            mk.give(links["kq_ready"], kq_idx, at=(kq_idx,), owns=kq_stage(kq_idx),
                                    completion="target")
                    with txl.serial(wend - cstart - 1, unroll=False) as ahead:
                        chunk = cstart + 1 + ahead
                        member = (chunk - cstart) % 2
                        with mk.task("load_kq", (tile, chunk)):
                            loop_kq_idx = txl.local_scalar("int32", init=kq_ps.stage)
                            mk.take(links["kq_done"], loop_kq_idx, at=(loop_kq_idx, kq_ps.phase),
                                    owns=kq_stage(loop_kq_idx))
                            kq_ps.advance()
                            mk.take(launcher, tile, owns=kq_sources(chunk * _BT))
                            with txl.if_(_elected()), txl.then_():
                                mk.give(links["kq_ready"], loop_kq_idx, at=(loop_kq_idx,), owns=(),
                                        completion="target", tx=32768)
                                with txl.if_(member == 0), txl.then_():
                                    issue_kq(loop_kq_idx, True, chunk * _BT)
                                with txl.if_(member == 1), txl.then_():
                                    issue_kq(loop_kq_idx, False, chunk * _BT)
                                mk.give(links["kq_ready"], loop_kq_idx, at=(loop_kq_idx,), owns=kq_stage(loop_kq_idx),
                                        completion="target")
                        with mk.task("load_v", (tile, chunk - 1)):
                            v_idx = txl.local_scalar("int32", init=v_ps.stage)
                            mk.take(links["v_done"], v_idx, at=(v_idx, v_ps.phase), owns=v_stage(v_idx))
                            v_ps.advance()
                            mk.take(launcher, tile, owns=v_sources((chunk - 1) * _BT))
                            with txl.if_(_elected()), txl.then_():
                                mk.give(links["v_ready"], v_idx, at=(v_idx,), owns=(), completion="target", tx=16384)
                                issue_v(v_idx, (chunk - 1) * _BT)
                                mk.give(links["v_ready"], v_idx, at=(v_idx,), owns=v_stage(v_idx), completion="target")
                    with mk.task("load_v", (tile, wend - 1)):
                        tail_v_idx = txl.local_scalar("int32", init=v_ps.stage)
                        mk.take(links["v_done"], tail_v_idx, at=(tail_v_idx, v_ps.phase), owns=v_stage(tail_v_idx))
                        v_ps.advance()
                        mk.take(launcher, tile, owns=v_sources((wend - 1) * _BT))
                        with txl.if_(_elected()), txl.then_():
                            mk.give(links["v_ready"], tail_v_idx, at=(tail_v_idx,), owns=(), completion="target",
                                    tx=16384)
                            issue_v(tail_v_idx, (wend - 1) * _BT)
                            mk.give(links["v_ready"], tail_v_idx, at=(tail_v_idx,), owns=v_stage(tail_v_idx),
                                    completion="target")
                if dynamic_scheduler:
                    _wait_barrier(arena, _BAR_SCHED_DONE, sched_ps.stage, sched_ps.phase)
                    with txl.if_(_elected()), txl.then_():
                        ticket = txl.local_scalar("uint32")
                        txl.ptx.atom.global_.add.u32(ticket, scheduler.ptr_to([0]), txl.uint32(1))
                        txl.ptx.st.shared.u32(
                            arena.ptr_to([_SCHED_BASE + sched_ps.stage * 4]),
                            txl.uint32(num_sms) + ticket,
                        )
                    txl.cuda.warp_sync()
                    txl.ptx.ld.shared.s32(tile, arena.ptr_to([_SCHED_BASE + sched_ps.stage * 4]))
                    with txl.if_(_elected()), txl.then_():
                        _arrive_barrier(arena, _BAR_SCHED_READY, sched_ps.stage)
                    sched_ps.advance()
                else:
                    txl.assign(tile, tile + num_sms)
            for _ in range(kq_stages):
                _wait_barrier(arena, _BAR_KQ_DONE, kq_ps.stage, kq_ps.phase)
                kq_ps.advance()
            for _ in range(2):
                _wait_barrier(arena, _BAR_V_DONE, v_ps.stage, v_ps.phase)
                v_ps.advance()

        # ================================================================
        # Warp 11: epilogue O and checkpoint TensorMap stores
        # ================================================================
        with epilogue:
            o_ps = txl.PipelineState(1, phase=0)
            sched_ps = txl.PipelineState(2, phase=0)
            ckpt_cnt = txl.local_scalar("int32", init=txl.int32(0))
            tile = txl.local_scalar("int32", init=txl.cta_id())
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                batch = item[0]
                head = item[1]
                wstart = item[2]
                wend = item[3]
                cstart = item[4]
                n_local = wend - cstart
                desc_o_slot = _descriptor_slot(descriptor_workspace, n_desc, 3, batch)
                with txl.if_(_elected()), txl.then_():
                    txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(desc_o_slot)
                desc_c_slot = _descriptor_slot(descriptor_workspace, n_desc, 4, batch)
                ckpt_chunks = txl.local_scalar("int32", init=txl.int32(1))
                ckpt_coord = txl.local_scalar("int32", init=txl.int32(0))
                ckpt_mod = txl.local_scalar("int32", init=txl.int32(0))
                if checkpoints:
                    txl.assign(ckpt_chunks, checkpoint_every_n // _BT)
                    txl.assign(ckpt_coord, (wstart + ckpt_chunks - 1) // ckpt_chunks)
                    txl.assign(ckpt_mod, (cstart + 1) % ckpt_chunks)
                    with txl.if_(_elected()), txl.then_():
                        txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(desc_c_slot)

                def checkpoint_box():
                    """The checkpoint's (value, key) block of this head; the bulk stores write it until the launch
                    ends, so the task keeps it."""
                    return (W(tensor_map(desc_c_slot, (0, 128), (0, 128), (ckpt_coord, ckpt_coord + 1),
                                         (head, head + 1))), descriptor_image(4, batch))

                with txl.if_(n_local > 0), txl.then_():
                    if checkpoints:
                        with txl.if_(wstart == 0), txl.then_():
                            with mk.task("store_initial_checkpoint", tile):
                                mk.take(links["ckpt_ready"], 0, at=(0, ckpt_cnt & 1), owns=ckpt_staging(R))
                                mk.take(launcher, tile, owns=checkpoint_box())
                                for value_coord, byte_off in ((0, 0), (64, 16384)):
                                    txl.ptx[_TMA_S2G_4D](
                                        desc_c_slot,
                                        txl.int32(value_coord),
                                        txl.int32(0),
                                        ckpt_coord,
                                        head,
                                        arena.ptr_to([_CKPT_BASE + byte_off]),
                                        pred=txl.cast(_elected(), "bool"),
                                    )
                                txl.ptx.cp.async_.bulk.commit_group()
                                txl.ptx.cp.async_.bulk.wait_group.read(0)
                                mk.give(links["ckpt_done"], 0, at=(0,), owns=ckpt_staging(R))
                            txl.assign(ckpt_coord, ckpt_coord + 1)
                            txl.assign(ckpt_cnt, ckpt_cnt + 1)
                    with txl.serial(n_local, unroll=False) as local_idx:
                        chunk = cstart + local_idx
                        store_chunk = mk.task("store_chunk", (tile, chunk))
                        store_chunk.__enter__()
                        did_o = txl.local_scalar("int32", init=txl.int32(0))
                        did_ckpt = txl.local_scalar("int32", init=txl.int32(0))
                        o_phase = txl.local_scalar("int32", init=o_ps.phase)
                        o_ps.advance()
                        mk.take(links["o_stg_ready"], 0, at=(0, o_phase), owns=o_staging(R))
                        with txl.if_(txl.And(chunk >= wstart, chunk < wend)), txl.then_():
                            # The chunk's output rows of this head (clipped to the sequence: the store writes no row past
                            # it); the bulk stores write them until the launch ends.
                            tokens = item[7] - item[6]
                            rows = (txl.min(chunk * _BT, tokens), txl.min(chunk * _BT + _BT, tokens))
                            mk.take(launcher, tile, owns=(
                                W(tensor_map(desc_o_slot, (0, 128), (head, head + 1), rows)),
                                descriptor_image(3, batch),
                            ))
                            for value_coord, byte_off in ((0, 0), (64, 8192)):
                                txl.ptx[_TMA_S2G_3D](
                                    desc_o_slot,
                                    txl.int32(value_coord),
                                    head,
                                    chunk * _BT,
                                    arena.ptr_to([_O_BASE + byte_off]),
                                    pred=txl.cast(_elected(), "bool"),
                                )
                            txl.ptx.cp.async_.bulk.commit_group()
                            txl.assign(did_o, txl.int32(1))
                        if checkpoints:
                            with (
                                txl.if_(
                                    txl.And(
                                        txl.And(chunk >= wstart - 1, chunk < wend - 1),
                                        ckpt_mod == 0,
                                    )
                                ),
                                txl.then_(),
                            ):
                                mk.take(links["ckpt_ready"], 0, at=(0, ckpt_cnt & 1), owns=ckpt_staging(R))
                                mk.take(launcher, tile, owns=checkpoint_box())
                                for value_coord, byte_off in ((0, 0), (64, 16384)):
                                    txl.ptx[_TMA_S2G_4D](
                                        desc_c_slot,
                                        txl.int32(value_coord),
                                        txl.int32(0),
                                        ckpt_coord,
                                        head,
                                        arena.ptr_to([_CKPT_BASE + byte_off]),
                                        pred=txl.cast(_elected(), "bool"),
                                    )
                                txl.ptx.cp.async_.bulk.commit_group()
                                txl.assign(ckpt_coord, ckpt_coord + 1)
                                txl.assign(did_ckpt, txl.int32(1))
                            txl.assign(ckpt_mod, ckpt_mod + 1)
                            with txl.if_(ckpt_mod == ckpt_chunks), txl.then_():
                                txl.assign(ckpt_mod, txl.int32(0))
                        if checkpoints:
                            with txl.if_(txl.And(did_o == 1, did_ckpt == 1)), txl.then_():
                                txl.ptx.cp.async_.bulk.wait_group.read(1)
                                mk.give(links["o_stg_done"], 0, at=(0,), owns=o_staging(R))
                                txl.ptx.cp.async_.bulk.wait_group.read(0)
                                mk.give(links["ckpt_done"], 0, at=(0,), owns=ckpt_staging(R))
                                txl.assign(ckpt_cnt, ckpt_cnt + 1)
                            with txl.if_(txl.And(did_o == 1, did_ckpt == 0)), txl.then_():
                                txl.ptx.cp.async_.bulk.wait_group.read(0)
                                mk.give(links["o_stg_done"], 0, at=(0,), owns=o_staging(R))
                            with txl.if_(did_o == 0), txl.then_():
                                with txl.if_(did_ckpt == 1), txl.then_():
                                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                                    mk.give(links["ckpt_done"], 0, at=(0,), owns=ckpt_staging(R))
                                    txl.assign(ckpt_cnt, ckpt_cnt + 1)
                                mk.give(links["o_stg_done"], 0, at=(0,), owns=o_staging(R))
                        else:
                            with txl.if_(did_o == 1), txl.then_():
                                txl.ptx.cp.async_.bulk.wait_group.read(0)
                            mk.give(links["o_stg_done"], 0, at=(0,), owns=o_staging(R))
                        store_chunk.__exit__(None, None, None)
                sched_consume(sched_ps, tile)

    return main


def get_kernel(*, backend_config=None, **config):
    """Return the source-ordered prologue and persistent main kernels."""
    config = _normalized_config(config)
    rows = _work_rows(config["seq_lens"], config["heads"], split=config["split"])
    num_ctas = min(int(config["num_sms"]), max(len(rows), 1))
    prologue = _make_prologue(
        run_order=True,
        order_generate=bool(config["order_generate"]),
        dynamic_scheduler=bool(config["dynamic_scheduler"]),
        n_heads_out=int(config["heads"]),
        checkpoints=int(config["checkpoint_every_n_tokens"]) > 0,
        cu_dtype=config["cu_dtype"],
        backend_config=backend_config,
    )
    main = _make_main(
        num_sms=num_ctas,
        io_dtype=config["io_dtype"],
        state_dtype=config["state_dtype"],
        cu_dtype=config["cu_dtype"],
        use_initial_state=bool(config["use_initial_state"]),
        store_final_state=bool(config["store_final_state"]),
        checkpoints=int(config["checkpoint_every_n_tokens"]) > 0,
        log_gate=bool(config["log_gate"]),
        safe_gate=bool(config["safe_gate"]),
        beta_sigmoid=bool(config["beta_sigmoid"]),
        dynamic_scheduler=bool(config["dynamic_scheduler"]),
        q_ratio=int(config["heads"]) // int(config["q_heads"]),
        k_ratio=int(config["heads"]) // int(config["k_heads"]),
        v_ratio=int(config["heads"]) // int(config["v_heads"]),
        n_heads_out=int(config["heads"]),
        full_tiles=all(length % _BT == 0 for length in config["seq_lens"]),
        backend_config=backend_config,
    )
    return [prologue.func, main.func]
