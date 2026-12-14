# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 GDN FP16/BF16 state recompute: the original's prologue and persistent main kernel, their
synchronization declared as tasks and links (records/cudnn_sm100_gdn_recompute_f16/plan.md). Helpers, constants and the host code are the original's."""

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import resolve_backend_config

from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import R, W, tensor_map

from tirx_kernels.ported.cudnn.linear_attention.gdn_recompute_f16 import (
    _ARENA_BYTES,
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
    _BAR_SCHED_DONE,
    _BAR_SCHED_READY,
    _BAR_STATE_ACC_READY,
    _BAR_STATE_INP_READY,
    _BAR_STATE_SCALE_DONE,
    _BAR_T_INV_DONE,
    _BAR_T_INV_READY,
    _BAR_TMEM_DONE,
    _BAR_U_ACC_READY,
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
    _RCP_LN2,
    _SCHED_ALL_CELLS,
    _SCHED_BASE,
    _TM_CG0,
    _TM_CG1,
    _TM_DECAY_U,
    _TM_STATE,
    _TM_STATE_INP,
    _TM_Y,
    _TMA_G2S_3D,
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
    _load_state_row,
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
    _store_state_row,
    _store_state_value,
    _store_tensormap,
    _sub_io_pair,
    _swizzle_xor_128b,
    _tanh,
    _tcgen_mma_ss,
    _tcgen_mma_ts,
    _unpack_io_pair,
    _wait_barrier,
    _warp_uniform_i32,
    _work_rows,
)

# The source's barrier words that carry a handoff, by byte offset. TMEM_DONE and the scheduler ring stay raw
# (records/cudnn_sm100_gdn_recompute_f16/plan.md).
_LINKED = {
    "kq_ready": _BAR_KQ_READY, "kq_done": _BAR_KQ_DONE, "v_ready": _BAR_V_READY, "v_done": _BAR_V_DONE,
    "gate_ready": _BAR_GATE_READY, "gate_done": _BAR_GATE_DONE, "beta_ready": _BAR_BETA_READY,
    "beta_done": _BAR_BETA_DONE, "state_acc_ready": _BAR_STATE_ACC_READY, "cg0_acc_ready": _BAR_CG0_ACC_READY,
    "cg0_acc_done": _BAR_CG0_ACC_DONE, "k_state_ready": _BAR_K_STATE_READY, "u_acc_ready": _BAR_U_ACC_READY,
    "t_inv_ready": _BAR_T_INV_READY, "t_inv_done": _BAR_T_INV_DONE, "state_inp_ready": _BAR_STATE_INP_READY,
    "y_inp_ready": _BAR_Y_INP_READY, "decay_u_ready": _BAR_DECAY_U_READY, "ckpt_ready": _BAR_CKPT_READY,
    "ckpt_done": _BAR_CKPT_DONE, "state_scale_done": _BAR_STATE_SCALE_DONE,
}
_TMEM_LINKS = {
    "cg0_acc_ready", "cg0_acc_done", "state_acc_ready", "state_inp_ready", "y_inp_ready", "decay_u_ready",
    "k_state_ready", "u_acc_ready",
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
    uniform_generated_order,
    n_heads_out,
    checkpoints,
    cu_dtype,
    backend_config=None,
):
    cu_t = "int64" if cu_dtype == "int64" else "int32"
    prologue_warps = 8 if uniform_generated_order else 32

    @txl.kernel()
    def prologue(
        base_k: txl.Tensor((txl.int64(),), "int64"),
        base_v: txl.Tensor((txl.int64(),), "int64"),
        base_checkpoint: txl.Tensor((txl.int64(),), "int64"),
        descriptor_workspace: txl.Tensor((txl.int64(),), "int64"),
        cu_seqlens: txl.Tensor((txl.int64(),), cu_t),
        k: txl.Tensor((txl.int64(),), "uint8"),
        v: txl.Tensor((txl.int64(),), "uint8"),
        checkpoint: txl.Tensor((txl.int64(),), "uint8"),
        work_item_staging: txl.Tensor((txl.int64(),), "int32"),
        work_count: txl.Tensor((txl.int64(),), "int32"),
        work_items: txl.Tensor((txl.int64(),), "int32"),
        scheduler: txl.Tensor((txl.int64(),), "int32"),
        n_batch: "int32",
        k_row_stride_bytes: "int32",
        v_row_stride_bytes: "int32",
        checkpoint_row_stride_bytes: "int32",
        checkpoint_every_n: "int32",
    ):
        # --- kernel body starts here ---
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
            # Every row the CTA orders and writes, the arena of the network, the count and the scheduler cells: one
            # collective task, its passes joined by the source's __syncthreads.
            mk.take(launcher, 0, owns=(
                W(order_arena[0:32_776]),
                W(work_items[0 : work_items.shape[0]]),
                (W if order_generate else R)(work_count[0:1]),
                R(cu_seqlens[0 : n_batch + 1]) if order_generate
                else R(work_item_staging[0 : work_item_staging.shape[0]]),
                W(scheduler[0:_SCHED_ALL_CELLS]),
            ))
            # The order pass owns both consumers' ticket rings: thread 0 walks
            # every cell serially, as the source's order_body does.
            with txl.if_(thread == 0), txl.then_():
                for cell in range(_SCHED_ALL_CELLS):
                    txl.ptx.st.global_.s32(scheduler.ptr_to([cell]), txl.int32(0))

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

            direct_condition = txl.bool(True) if uniform_generated_order else item_count > 4096
            with txl.if_(direct_condition), txl.then_():
                item = txl.local_scalar("int32", init=thread)
                with txl.while_(item < item_count):
                    write_work_item(item, item)
                    txl.assign(item, item + prologue_warps * 32)
            sort_condition = txl.bool(False) if uniform_generated_order else item_count <= 4096
            with txl.if_(sort_condition), txl.then_():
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

        # One descriptor array per warp: K, V, then the checkpoint series.
        # The elected lane reads the 128-byte base image once for the array and
        # replays it into every per-sequence slot, patching the global address
        # and the sequence extent.
        bases = (k, v)
        strides = (k_row_stride_bytes, v_row_stride_bytes)
        base_maps = (base_k, base_v)
        for array_index in range(2):
            with txl.if_(warp == array_index), txl.then_():
                with txl.if_(_elected()), txl.then_():
                  with mk.task("publish_descriptors", array_index):
                    # The base image, then this array's descriptor of every sequence; the next launch reads them.
                    slots = (array_index * n_batch * 16, (array_index + 1) * n_batch * 16)
                    mk.take(launcher, array_index, owns=(
                        R(base_maps[array_index][0:16]), R(cu_seqlens[0 : n_batch + 1]),
                        W(descriptor_workspace[slots[0] : slots[1]]),
                    ))
                    map_payload = txl.alloc_local((16,), "uint64")
                    _load_tensormap(map_payload, base_maps[array_index])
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
            # The checkpoint array's outer extent is the per-sequence entry
            # count, running-prefix-summed, matching emit_checkpoint_seq_descs.
            with txl.if_(warp == 2), txl.then_():
                with txl.if_(_elected()), txl.then_():
                  with mk.task("publish_descriptors", 2):
                    slots = (2 * n_batch * 16, 3 * n_batch * 16)
                    mk.take(launcher, 2, owns=(
                        R(base_checkpoint[0:16]), R(cu_seqlens[0 : n_batch + 1]),
                        W(descriptor_workspace[slots[0] : slots[1]]),
                    ))
                    map_payload = txl.alloc_local((16,), "uint64")
                    _load_tensormap(map_payload, base_checkpoint)
                    checkpoint_prefix = txl.local_scalar("int32", init=txl.int32(0))
                    with txl.serial(n_batch) as batch:
                        begin = _load_cu(cu_seqlens, batch, cu_dtype)
                        end = _load_cu(cu_seqlens, batch + 1, cu_dtype)
                        length = end - begin
                        count = txl.local_scalar("int32", init=txl.int32(0))
                        with txl.if_(length > 0), txl.then_():
                            txl.assign(count, (length - 1) // checkpoint_every_n + 1)
                        slot = _descriptor_slot(descriptor_workspace, n_batch, 2, batch)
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
    k_ratio,
    v_ratio,
    n_heads_out,
    backend_config=None,
):
    io_t = "float16" if io_dtype == "float16" else "bfloat16"
    state_t = "bfloat16" if state_dtype == "bfloat16" else "float32"
    cu_t = "int64" if cu_dtype == "int64" else "int32"
    beta_t = io_t if beta_sigmoid else "float32"
    # The checkpoint build trades one K stage for the staging buffer, so both
    # builds allocate the same arena.
    kq_stages = 3 if checkpoints else 4
    kq_base = _CKPT_BASE + (32768 if checkpoints else 0)
    tinv_base = kq_base + kq_stages * 32768
    v_base = tinv_base + 3 * 8192
    idesc_delta = 1152 if io_dtype == "float16" else 0
    idesc_n64 = _IDESC_N64_BF16 - idesc_delta
    idesc_n128 = _IDESC_N128_BF16 - idesc_delta
    cg1_regs = 256 if use_initial_state else 232
    other_regs = 24 if use_initial_state else 48

    @txl.kernel()
    def main(
        descriptor_workspace: txl.Tensor((txl.int64(),), "int64"),
        n_desc: "int32",
        k: txl.Tensor((txl.int64(),), io_t),
        v: txl.Tensor((txl.int64(),), io_t),
        gate: txl.Tensor((txl.int64(),), "float32"),
        a_log: txl.Tensor((txl.int64(),), "float32"),
        dt_bias: txl.Tensor((txl.int64(),), "float32"),
        beta: txl.Tensor((txl.int64(),), beta_t),
        cu_seqlens: txl.Tensor((txl.int64(),), cu_t),
        initial_state: txl.Tensor((txl.int64(),), state_t),
        final_state: txl.Tensor((txl.int64(),), state_t),
        work_items: txl.Tensor((txl.int64(),), "int32"),
        work_count: txl.Tensor((txl.int64(),), "int32"),
        scheduler: txl.Tensor((txl.int64(),), "int32"),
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
        if resolve_backend_config(backend_config)["cuda"]["arch"] == "sm_110a":
            thread = txl.local_scalar("int32", init=txl.thread_id(), name="thread")
            warp = _warp_uniform_i32(thread >> 5)
            lane = txl.local_scalar("int32", init=thread & 31, name="lane")
        else:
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
            (_BAR_CG0_ACC_READY, 2, 1, 10),
            (_BAR_CG0_ACC_DONE, 2, 64, 10),
            (_BAR_K_STATE_READY, 1, 1, 10),
            (_BAR_U_ACC_READY, 1, 1, 10),
            (_BAR_T_INV_DONE, 3, 1, 10),
            (_BAR_T_INV_READY, 3, 128, 0),
            (_BAR_STATE_SCALE_DONE, 1, 128, 4),
            (_BAR_STATE_INP_READY, 1, 128, 4),
            (_BAR_Y_INP_READY, 1, 128, 4),
            (_BAR_DECAY_U_READY, 1, 128, 4),
            (_BAR_TMEM_DONE, 1, 128, 4),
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

        # ---- links (records/cudnn_sm100_gdn_recompute_f16/plan.md): each on the source's barrier word, as the source waits ------------------------
        depths = {"kq_ready": kq_stages, "kq_done": kq_stages, "v_ready": 2, "v_done": 2, "gate_ready": 3,
                  "gate_done": 3, "beta_ready": 3, "beta_done": 3, "cg0_acc_ready": 2, "cg0_acc_done": 2,
                  "t_inv_ready": 3, "t_inv_done": 3}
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

        STATE, STATE_INP, CG1 = (_TM_STATE, 128), (_TM_STATE_INP, 64), (_TM_CG1, 64)
        Y, DECAY_U = (_TM_Y, 32), (_TM_DECAY_U, 32)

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
        if checkpoints:
            mk.give(links["ckpt_done"], 0, at=(0, 1), completion="init", owns=ckpt_staging())
        mk.give(links["state_scale_done"], 0, at=(0, 1), completion="init", owns=())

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
                _wait_barrier(
                    arena,
                    _BAR_SCHED_READY,
                    sched_ps.stage,
                    sched_ps.phase,
                    backend_config=backend_config,
                )
                txl.ptx.ld.shared.s32(tile, arena.ptr_to([_SCHED_BASE + sched_ps.stage * 4]))
                # Every lane read the ticket: joined before the elected lane releases the slot (records/cudnn_sm100_gdn_recompute_f16/plan.md, change 7).
                txl.cuda.warp_sync()
                with txl.if_(_elected()), txl.then_():
                    _arrive_barrier(arena, _BAR_SCHED_DONE, sched_ps.stage)
                sched_ps.advance()
            else:
                txl.assign(tile, tile + num_sms)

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
            sched_ps = txl.PipelineState(2, phase=0)
            tile = txl.local_scalar("int32", init=txl.cta_id())
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                n_local = item[3] - item[4]
                n_pairs = (n_local + 1) // 2
                with txl.serial(n_pairs, unroll=False) as pair_i:
                  with mk.task("kk_pair", (tile, pair_i)):
                    have_m1 = pair_i * 2 + 1 < n_local
                    do_kk = txl.Or(have_m1, pair_half == 0)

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

                    # ---- T-pairwise decay fragments for both members -------
                    kk_rows = txl.alloc_local((4,), "float32")
                    row_offsets = [row_u0_lo, row_u0_lo + 8, row_u0_lo + 16, row_u0_lo + 24]
                    for index in range(4):
                        txl.ptx.ld.shared.f32(
                            kk_rows[index],
                            arena.ptr_to(
                                [_CUMSUMLOG_BASE + kk_gate_idx * 256 + row_offsets[index] * 4]
                            ),
                        )
                    kk_cols = txl.alloc_local((16,), "float32")
                    for group in range(8):
                        col_base = (lane % 4) * 2 + group * 8
                        txl.ptx.ld.shared.v2.f32(
                            kk_cols[group * 2],
                            kk_cols[group * 2 + 1],
                            arena.ptr_to([_CUMSUMLOG_BASE + kk_gate_idx * 256 + col_base * 4]),
                        )
                    decay_kk = txl.alloc_local((64,), "float32")
                    for member in range(2):
                        for cell in range(32):
                            hi_row = ((cell // 2) % 2) == 1
                            row_index = member * 2 + (1 if hi_row else 0)
                            col_index = (cell // 4) * 2 + (cell % 2)
                            crow = row_offsets[row_index]
                            ccol = (lane % 4) * 2 + ((cell // 4) * 8 + cell % 2)
                            kk_val = _exp2(kk_rows[row_index] - kk_cols[col_index])
                            txl.assign(
                                decay_kk[member * 32 + cell],
                                txl.if_then_else(crow >= ccol, kk_val, mask_zero),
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
                        # The stage's KK warps take all its lanes (the MMA wrote 128, they load their 64) and return
                        # them themselves.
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
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        # The loads completed; fenced before the release (records/cudnn_sm100_gdn_recompute_f16/plan.md, change 2).
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["cg0_acc_done"], kk_acc_idx, at=(kk_acc_idx,), owns=cg0_acc(kk_acc_idx, R))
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

                sched_consume(sched_ps, tile)
            for _ in range(3):
                _wait_barrier(
                    arena,
                    _BAR_T_INV_DONE,
                    tinv_ps.stage,
                    tinv_ps.phase,
                    backend_config=backend_config,
                )
                tinv_ps.advance()

        # ================================================================
        # Warps 4..7 (CG1): state seed/restage/checkpoint/rescale, Y, U, final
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
            v_tok = cg1_tidx % 8 + (cg1_tidx // 16 % 2) * 8
            v_col = (cg1_tidx // 8 % 2) * 8 + (cg1_tidx // 32 % 2) * 32
            v_sub_off = (cg1_tidx // 64) * 8192
            v_ps = txl.PipelineState(2, phase=0)
            gate_ps = txl.PipelineState(3, phase=0)
            state_ps = txl.PipelineState(1, phase=0)
            seed_ps = txl.PipelineState(1, phase=1)
            kst_ps = txl.PipelineState(1, phase=0)
            uacc_ps = txl.PipelineState(1, phase=0)
            sched_ps = txl.PipelineState(2, phase=0)
            ckpt_cnt = txl.local_scalar("int32", init=txl.int32(0))

            def consume_state_scale_done():
                """Wait the previous STATE_SCALE_DONE generation (records/cudnn_sm100_gdn_recompute_f16/plan.md, change 6): CG1's arrive that precedes the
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
                """The TMEM CG1 keeps between its items: STATE_INP and Y between chunks, and STATE and DECAY_U as well
                before a row's first chunk (from the last chunk's STATE_ACC_READY)."""
                return tq(*STATE_INP) + tq(*Y) + tq(*STATE, when=first) + tq(*DECAY_U, when=first)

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
                                seeded = _load_state_row(
                                    initial_state, state_index + sub * 32, 32, state_dtype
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

                    with txl.serial(n_local, unroll=False) as local_idx:
                        chunk = cstart + local_idx
                        # Whether this chunk restages a state (statically where the source knows it), and whether
                        # it is the row's first (it holds STATE and DECAY_U from the launch; with an initial state
                        # its STATE_ACC_READY is the MMA warp's empty commit).
                        state_chunk = True if use_initial_state else local_idx > 0
                        later = (local_idx != 0) if use_initial_state else True
                        task = mk.task("cg1_chunk", (tile, chunk))
                        task.__enter__()
                        mk.take(launcher, tile, owns=held(local_idx == 0))
                        do_ckpt_now = txl.local_scalar("int32", init=txl.int32(0))
                        if checkpoints:
                            txl.assign(do_ckpt_now, txl.cast(ckpt_mod == 0, "int32"))
                            txl.assign(ckpt_mod, ckpt_mod + 1)
                            with txl.if_(ckpt_mod == ckpt_chunks), txl.then_():
                                txl.assign(ckpt_mod, txl.int32(0))
                        if checkpoints and not use_initial_state:
                            # The entering state of an unseeded sequence is zero
                            # and no TMEM read can supply it.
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
                                # Every lane wrote the tile: joined before the elected lane releases it (records/cudnn_sm100_gdn_recompute_f16/plan.md,
                                # change 9).
                                txl.cuda.warp_sync()
                                with txl.if_(_elected()), txl.then_():
                                    mk.give(links["ckpt_ready"], 0, at=(0,), owns=ckpt_staging())
                                txl.assign(ckpt_cnt, ckpt_cnt + 1)
                        if use_initial_state:
                            have_state = txl.bool(True)
                            seed_ps.advance()
                        else:
                            have_state = local_idx > 0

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
                        with txl.if_(have_state), txl.then_():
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
                            mk.give(links["state_inp_ready"], 0, at=(0,), owns=tq(*STATE_INP))
                            if checkpoints:
                                # The snapshot is taken before the rescale, so
                                # row j of the series is the state entering
                                # token j*N.  The source re-reads the cells the
                                # restage already holds; transcribed as-is.
                                with (
                                    txl.if_(
                                        txl.And(
                                            do_ckpt_now == 1, txl.And(chunk >= wstart, chunk < wend)
                                        )
                                    ),
                                    txl.then_(),
                                ):
                                    mk.take(links["ckpt_done"], 0, at=(0, 1 - (ckpt_cnt & 1)), owns=ckpt_staging())
                                    # ``state_vals`` still holds these cells:
                                    # the restage read them in this same
                                    # acquire window and nothing has stored to
                                    # them since, so the source's second read is
                                    # pure redundancy on the per-chunk critical
                                    # path.  The fragment stays live past this
                                    # point for the rescale, so forwarding it
                                    # costs no extra live range.
                                    for sub in range(4):
                                        for group in range(4):
                                            dk = sub * 32 + group * 8
                                            element = (
                                                (dk // 64) * 8192
                                                + cg1_tidx * 64
                                                + _swizzle_xor_128b(cg1_tidx, dk % 64)
                                            )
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
                                                arena.ptr_to([_CKPT_BASE + element * 2]),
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
                            mk.give(links["state_scale_done"], 0, at=(0,), owns=())

                        # ---- per-row gate registers ------------------------
                        cumprod_vals = txl.alloc_local((16,), "float32")
                        decay_scale = txl.alloc_local((16,), "float32")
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

                        # ---- Y = V - cumprod * (K*S), packed 16-bit --------
                        v_idx = txl.local_scalar("int32", init=v_ps.stage)
                        v_phase = txl.local_scalar("int32", init=v_ps.phase)
                        v_ps.advance()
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
                                        + v_sub_off
                                        + (
                                            (v_tok + m0 * 16) * 64
                                            + _swizzle_xor_128b(v_tok + m0 * 16, v_col + sub * 16)
                                        )
                                        * 2
                                    ]
                                ),
                                trans=True,
                            )
                            for i in range(4):
                                txl.assign(v_frags[(4 * m0 + i) * 2 + sub], frag[i])
                        with txl.if_(have_state), txl.then_():
                            mk.take(links["k_state_ready"], 0, at=(0, kst_ps.phase),
                                    owns=tq(*CG1, R) + tq(*STATE_INP))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            kst_ps.advance()
                            for sub in range(2):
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
                                for j in range(16):
                                    s0, s1 = _fmul2(
                                        k_state_vec[2 * j],
                                        k_state_vec[2 * j + 1],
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
                                    + _TM_Y
                                    + txl.shift_left(row_id + sub * 16, txl.int32(16)),
                                    "uint32",
                                ),
                                *[v_frags[j * 2 + sub] for j in range(16)],
                            )
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        # The V stage's ldmatrix reads before the next TMA load rewrites it after V_DONE (records/cudnn_sm100_gdn_recompute_f16/plan.md,
                        # change 4): here no memory access of the lane is pending.
                        txl.ptx.fence.proxy.async_.shared__cta()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["y_inp_ready"], 0, at=(0,), owns=tq(*Y) + tq(*CG1, R, when=state_chunk))

                        # ---- U epilogue: decayed-U publish -----------------
                        # Nothing consumes the undecayed U, so unlike the
                        # prefill sibling there is no second republish.
                        mk.take(links["u_acc_ready"], 0, at=(0, uacc_ps.phase), owns=tq(*CG1, R) + tq(*Y))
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
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["decay_u_ready"], 0, at=(0,), owns=tq(*DECAY_U) + tq(*STATE) + tq(*CG1, R))
                        mk.give(launcher, tile, owns=held(False))
                        task.__exit__(None, None, None)

                    # ---- final state: TMEM -> GMEM after the last chunk ----
                    # The wait/arrive pair runs whether or not the final state
                    # is stored; it also closes the last chunk's state edge.
                    task = mk.task("store_final_state", tile)
                    task.__enter__()
                    mk.take(launcher, tile, owns=held(False))
                    mk.take(links["state_acc_ready"], 0, at=(0, state_ps.phase), owns=tq(*STATE) + tq(*DECAY_U))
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
                                _store_state_row(
                                    final_state, state_index + sub * 32, final_vals, 32, state_dtype
                                )
                            # STATE is rewritten by the next row's GEMM 7 (records/cudnn_sm100_gdn_recompute_f16/plan.md, change 3).
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["state_scale_done"], 0, at=(0,), owns=())
                    mk.give(launcher, tile, owns=held(True))
                    task.__exit__(None, None, None)
                if store_final_state:
                    with txl.if_(n_local <= 0), txl.then_():
                        # Empty sequence: never touches TMEM; pass the initial
                        # state through when present, else store state zero.
                        with txl.if_(wend == num_chunks_b), txl.then_():
                          with mk.task("copy_final_state", tile):
                            mk.take(launcher, tile, owns=(W(final_state[state_block : state_block + 16384]),) + (
                                (R(initial_state[state_block : state_block + 16384]),) if use_initial_state else ()))
                            # A runtime loop, as the source writes it: this path
                            # runs only for empty sequences, and unrolling it
                            # would leave 256 unreachable global accesses inside
                            # CG1's persistent loop body.
                            with txl.serial(128, unroll=False) as key:
                                if use_initial_state:
                                    value = _load_state_value(
                                        initial_state, state_index + key, state_dtype
                                    )
                                else:
                                    value = txl.float32(0.0)
                                _store_state_value(
                                    final_state, state_index + key, value, state_dtype
                                )
                sched_consume(sched_ps, tile)
            # CG1's observations of the MMA warp's commits, and its own TMEM loads, before the deallocation
            # (records/cudnn_sm100_gdn_recompute_f16/plan.md, change 3).
            txl.ptx.tcgen05.fence__before_thread_sync()
            _arrive_barrier(arena, _BAR_TMEM_DONE, 0)
            if checkpoints:
                _wait_barrier(
                    arena, _BAR_CKPT_DONE, 0, 1 - (ckpt_cnt & 1), backend_config=backend_config
                )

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
                        produce_beta = mk.task("produce_beta", (tile, chunk))
                        produce_beta.__enter__()
                        mk.take(launcher, tile, owns=R(beta_rows[tokens[0] : tokens[1], head]))
                        beta_idx = txl.local_scalar("int32", init=beta_ps.stage)
                        mk.take(links["beta_done"], beta_idx, at=(beta_idx, beta_ps.phase), owns=beta_stage(beta_idx))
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
                        produce_beta.__exit__(None, None, None)
                sched_consume(sched_ps, tile)
            for _ in range(3):
                _wait_barrier(
                    arena,
                    _BAR_GATE_DONE,
                    gate_ps.stage,
                    gate_ps.phase,
                    backend_config=backend_config,
                )
                gate_ps.advance()
            for _ in range(3):
                _wait_barrier(
                    arena,
                    _BAR_BETA_DONE,
                    beta_ps.stage,
                    beta_ps.phase,
                    backend_config=backend_config,
                )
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
            kvacc_ps = txl.PipelineState(1, phase=1)
            kq_ps = txl.PipelineState(kq_stages, phase=0)
            cg0_ps = txl.PipelineState(2, phase=1)
            kqf_ps = txl.PipelineState(kq_stages, phase=0)
            tinv_ps = txl.PipelineState(3, phase=0)
            sinp_ps = txl.PipelineState(1, phase=0)
            y_ps = txl.PipelineState(1, phase=0)
            du_ps = txl.PipelineState(1, phase=0)
            sched_ps = txl.PipelineState(2, phase=0)
            leader = tcgen_leader
            tile = txl.local_scalar("int32", init=txl.cta_id())
            # STATE_SCALE_DONE's generations CG1 completes in the rows so far (records/cudnn_sm100_gdn_recompute_f16/plan.md, change 8).
            scale_generations = txl.local_scalar("int32", init=txl.int32(0))

            def fused_kk(member_one, chunk):
                # M=128 spans both pair boxes of the stage while N=64 spans only
                # the member's box, so half of each accumulator is never read.
                # The shape is inherited from the prefill kernel's genuinely
                # fused KK/QK pair and is kept: dropping it would change the
                # issue count and the accumulator ring geometry.
                # The KK of ``chunk`` (its task's first entry): the chunk's K stage stays with the task until its
                # GEMM 7.
                task = mk.task("mma", (tile, chunk))
                task.__enter__()
                fused_idx = txl.local_scalar("int32", init=cg0_ps.stage)
                mk.take(links["cg0_acc_done"], fused_idx, at=(fused_idx, cg0_ps.phase), owns=cg0_acc(fused_idx))
                txl.ptx.tcgen05.fence__after_thread_sync()
                cg0_ps.advance()
                kqf_idx = txl.local_scalar("int32", init=kqf_ps.stage)
                mk.take(links["kq_ready"], kqf_idx, at=(kqf_idx, kqf_ps.phase), owns=kq_stage(kqf_idx, R))
                kqf_ps.advance()
                pair_desc = _raw_descriptor(arena, kq_base + kqf_idx * 32768, 16, 1024, 2)
                b_desc = pair_desc + txl.uint64(_KQ_BOX) if member_one else pair_desc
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
                task.__exit__(None, None, None)

            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                n_local = item[3] - item[4]
                cstart = item[4]
                with txl.if_(n_local > 0), txl.then_():
                    fused_kk(False, cstart)
                with txl.if_(n_local > 1), txl.then_():
                    fused_kk(True, cstart + 1)
                with txl.serial(n_local, unroll=False) as local_idx:
                    chunk = cstart + local_idx
                    member = local_idx % 2
                    task = mk.task("mma", (tile, chunk))
                    task.__enter__()
                    # The CG1 columns stay with this warp between chunks (from DECAY_U_READY to GEMM 3 or 5).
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
                        state_when = True
                    else:
                        have_state = local_idx > 0
                        state_when = have_state
                    kq_idx = txl.local_scalar("int32", init=kq_ps.stage)
                    kq_ps.advance()
                    base_desc = _raw_descriptor(arena, kq_base + kq_idx * 32768, 16, 1024, 2)
                    desc_k = base_desc + txl.cast(member * _KQ_BOX, "uint64")
                    desc_kt = _raw_descriptor(
                        arena, kq_base + kq_idx * 32768, 16384, 1024, 2
                    ) + txl.cast(member * _KQ_BOX, "uint64")
                    task.__exit__(None, None, None)

                    with txl.if_(member == 1), txl.then_():
                        with txl.if_(local_idx + 2 < n_local), txl.then_():
                            fused_kk(True, chunk + 2)

                    task = mk.task("mma", (tile, chunk))
                    task.__enter__()
                    # ---- GEMM 3: (K*S)^T = packed S^T @ K^T ----------------
                    with txl.if_(have_state), txl.then_():
                        mk.take(links["state_inp_ready"], 0, at=(0, sinp_ps.phase), owns=tm(*STATE_INP, R))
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
                        mk.give(links["k_state_ready"], 0, at=(0,), owns=tm(*CG1) + tm(*STATE_INP, R),
                                completion="tcgen05", pred=leader)

                    # ---- GEMM 5: U^T = packed Y^T @ T_inv ------------------
                    tinv_idx = txl.local_scalar("int32", init=tinv_ps.stage)
                    mk.take(links["t_inv_ready"], tinv_idx, at=(tinv_idx, tinv_ps.phase),
                            owns=tinv_stage(tinv_idx, R))
                    tinv_ps.advance()
                    # Y; the CG1 columns back after CG1's K*S loads.
                    mk.take(links["y_inp_ready"], 0, at=(0, y_ps.phase), owns=tm(*Y, R) + tm(*CG1, when=state_when))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    y_ps.advance()
                    _tcgen_mma_ts(
                        tmem_base + _TM_CG1,
                        tmem_base + _TM_Y,
                        _raw_descriptor(arena, tinv_base + tinv_idx * 8192, 16, 1024, 2),
                        idesc_n64,
                        leader=leader,
                        accumulate=0,
                    )
                    mk.give(links["u_acc_ready"], 0, at=(0,), owns=tm(*CG1) + tm(*Y, R), completion="tcgen05",
                            pred=leader)
                    mk.give(links["t_inv_done"], tinv_idx, at=(tinv_idx,), owns=tinv_stage(tinv_idx, R),
                            completion="tcgen05", pred=leader)
                    task.__exit__(None, None, None)

                    with txl.if_(member == 0), txl.then_():
                        with txl.if_(local_idx + 2 < n_local), txl.then_():
                            fused_kk(False, chunk + 2)

                    task = mk.task("mma", (tile, chunk))
                    task.__enter__()
                    # ---- GEMM 7: S^T += packed decayed-U^T @ K -------------
                    mk.take(links["decay_u_ready"], 0, at=(0, du_ps.phase),
                            owns=tm(*DECAY_U, R) + tm(*STATE) + tm(*CG1))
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
            _wait_barrier(arena, _BAR_TMEM_DONE, 0, 0, backend_config=backend_config)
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
                head_k = head if k_ratio == 1 else head // k_ratio
                head_v = head if v_ratio == 1 else head // v_ratio
                desc_k_slot = _descriptor_slot(descriptor_workspace, n_desc, 0, batch)
                desc_v_slot = _descriptor_slot(descriptor_workspace, n_desc, 1, batch)
                with txl.if_(_elected()), txl.then_():
                    for slot in (desc_k_slot, desc_v_slot):
                        txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(slot)

                def k_sources(tok):
                    """The chunk's K box (64 tokens of the sequence, clipped by its descriptor) and the descriptor; the
                    copies read them after the issue, so the task keeps them."""
                    return (R(tensor_map(desc_k_slot, (0, 128), (head_k, head_k + 1), (tok, tok + _BT))),
                            descriptor_image(0, batch))

                def v_sources(tok):
                    return (R(tensor_map(desc_v_slot, (0, 128), (head_v, head_v + 1), (tok, tok + _BT))),
                            descriptor_image(1, batch))

                def issue_k(stage, box, tok):
                    # One chunk's K tile: two 8-KB 64-channel subtiles 16384 B
                    # apart inside the box the pair member owns.
                    for d_coord, byte_off in ((0, 0), (64, 16384)):
                        txl.ptx[_TMA_G2S_3D](
                            arena.ptr_to([kq_base + stage * 32768 + box * 8192 + byte_off]),
                            desc_k_slot,
                            txl.int32(d_coord),
                            head_k,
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
                  with mk.task("load_k", (tile, cstart)):
                    # The item's first chunk always lands in box 0 of its stage.
                    kq_idx = txl.local_scalar("int32", init=kq_ps.stage)
                    mk.take(links["kq_done"], kq_idx, at=(kq_idx, kq_ps.phase), owns=kq_stage(kq_idx))
                    kq_ps.advance()
                    mk.take(launcher, tile, owns=k_sources(cstart * _BT))
                    with txl.if_(_elected()), txl.then_():
                        mk.give(links["kq_ready"], kq_idx, at=(kq_idx,), owns=(), completion="target", tx=16384)
                        issue_k(kq_idx, 0, cstart * _BT)
                        mk.give(links["kq_ready"], kq_idx, at=(kq_idx,), owns=kq_stage(kq_idx), completion="target")
                  with txl.serial(wend - cstart - 1, unroll=False) as ahead:
                        chunk = cstart + 1 + ahead
                        member = (chunk - cstart) % 2
                        load_k = mk.task("load_k", (tile, chunk))
                        load_k.__enter__()
                        loop_kq_idx = txl.local_scalar("int32", init=kq_ps.stage)
                        mk.take(links["kq_done"], loop_kq_idx, at=(loop_kq_idx, kq_ps.phase),
                                owns=kq_stage(loop_kq_idx))
                        kq_ps.advance()
                        mk.take(launcher, tile, owns=k_sources(chunk * _BT))
                        with txl.if_(_elected()), txl.then_():
                            mk.give(links["kq_ready"], loop_kq_idx, at=(loop_kq_idx,), owns=(), completion="target",
                                    tx=16384)
                            # Member parity selects the box through two static
                            # sites, not one site with a runtime byte offset.
                            with txl.if_(member == 0), txl.then_():
                                issue_k(loop_kq_idx, 0, chunk * _BT)
                            with txl.if_(member == 1), txl.then_():
                                issue_k(loop_kq_idx, 1, chunk * _BT)
                            mk.give(links["kq_ready"], loop_kq_idx, at=(loop_kq_idx,), owns=kq_stage(loop_kq_idx),
                                    completion="target")
                        load_k.__exit__(None, None, None)
                        load_v = mk.task("load_v", (tile, chunk - 1))
                        load_v.__enter__()
                        v_idx = txl.local_scalar("int32", init=v_ps.stage)
                        mk.take(links["v_done"], v_idx, at=(v_idx, v_ps.phase), owns=v_stage(v_idx))
                        v_ps.advance()
                        mk.take(launcher, tile, owns=v_sources((chunk - 1) * _BT))
                        with txl.if_(_elected()), txl.then_():
                            mk.give(links["v_ready"], v_idx, at=(v_idx,), owns=(), completion="target", tx=16384)
                            issue_v(v_idx, (chunk - 1) * _BT)
                            mk.give(links["v_ready"], v_idx, at=(v_idx,), owns=v_stage(v_idx), completion="target")
                        load_v.__exit__(None, None, None)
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
                    _wait_barrier(
                        arena,
                        _BAR_SCHED_DONE,
                        sched_ps.stage,
                        sched_ps.phase,
                        backend_config=backend_config,
                    )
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
                _wait_barrier(
                    arena, _BAR_KQ_DONE, kq_ps.stage, kq_ps.phase, backend_config=backend_config
                )
                kq_ps.advance()
            for _ in range(2):
                _wait_barrier(
                    arena, _BAR_V_DONE, v_ps.stage, v_ps.phase, backend_config=backend_config
                )
                v_ps.advance()

        # ================================================================
        # Warp 11: epilogue checkpoint TensorMap stores
        # ================================================================
        with epilogue:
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
                if checkpoints:
                    desc_c_slot = _descriptor_slot(descriptor_workspace, n_desc, 2, batch)
                    ckpt_chunks = txl.local_scalar("int32", init=checkpoint_every_n // _BT)
                    # Pre-chunk indexing: the snapshot CG1 stages is the state
                    # entering the chunk, so the window is [wstart, wend) and
                    # the running modulus starts at cstart, with no pre-loop
                    # store.
                    ckpt_coord = txl.local_scalar(
                        "int32", init=(wstart + ckpt_chunks - 1) // ckpt_chunks
                    )
                    ckpt_mod = txl.local_scalar("int32", init=cstart % ckpt_chunks)
                    with txl.if_(_elected()), txl.then_():
                        txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(desc_c_slot)
                    with txl.if_(n_local > 0), txl.then_():
                        with txl.serial(n_local, unroll=False) as local_idx:
                            chunk = cstart + local_idx
                            store_chunk = mk.task("store_chunk", (tile, chunk))
                            store_chunk.__enter__()
                            did_ckpt = txl.local_scalar("int32", init=txl.int32(0))
                            with (
                                txl.if_(
                                    txl.And(txl.And(chunk >= wstart, chunk < wend), ckpt_mod == 0)
                                ),
                                txl.then_(),
                            ):
                                mk.take(links["ckpt_ready"], 0, at=(0, ckpt_cnt & 1), owns=ckpt_staging(R))
                                # The checkpoint's (value, key) block of this head and its descriptor; the bulk
                                # stores write it until the launch ends, so the task keeps them.
                                mk.take(launcher, tile, owns=(
                                    W(tensor_map(desc_c_slot, (0, 128), (0, 128), (ckpt_coord, ckpt_coord + 1),
                                                 (head, head + 1))),
                                    descriptor_image(2, batch),
                                ))
                                for value_coord, byte_off in ((0, 0), (64, 16384)):
                                    # Issued by the lane that acquired the descriptor (records/cudnn_sm100_gdn_recompute_f16/plan.md, change 10).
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
                            with txl.if_(did_ckpt == 1), txl.then_():
                                txl.ptx.cp.async_.bulk.wait_group.read(0)
                                mk.give(links["ckpt_done"], 0, at=(0,), owns=ckpt_staging(R))
                                txl.assign(ckpt_cnt, ckpt_cnt + 1)
                            store_chunk.__exit__(None, None, None)
                sched_consume(sched_ps, tile)

    return main



def get_kernel(*, backend_config=None, **config):
    """Return the source-ordered prologue and persistent main kernels."""
    config = _normalized_config(config, backend_config=backend_config)
    rows = _work_rows(config["seq_lens"], config["heads"], split=config["split"])
    num_ctas = min(int(config["num_sms"]), max(len(rows), 1))
    uniform_generated_order = (
        resolve_backend_config(backend_config)["cuda"]["arch"] == "sm_110a"
        and bool(config["order_generate"])
        and len(set(config["seq_lens"])) <= 1
    )
    prologue = _make_prologue(
        run_order=bool(config["run_order"]),
        order_generate=bool(config["order_generate"]),
        uniform_generated_order=uniform_generated_order,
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
        k_ratio=int(config["heads"]) // int(config["k_heads"]),
        v_ratio=int(config["heads"]) // int(config["v_heads"]),
        n_heads_out=int(config["heads"]),
        backend_config=backend_config,
    )
    return [prologue.func, main.func]
