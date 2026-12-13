# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 GDN2 FP16/BF16 state recompute: the original's prologue and persistent main kernel, their
synchronization declared as tasks and links (records/cudnn_sm100_gdn2_recompute_f16/plan.md). Helpers, constants and the host code are the original's."""

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import resolve_backend_config
from tvm_tirx.ir.type import PrimType, PtrType

from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import R, W, tensor_map

from tirx_kernels.ported.cudnn.linear_attention.gdn2_recompute_f16 import (
    _BT,
    _CHECKPOINT_PROTOCOL,
    _L2_NORM_EPS2,
    _LOG2_E,
    _NORMAL_PROTOCOL,
    _TENSOR_MAP_WORDS,
    _TMA_G2S_3D,
    _TMA_S2G_4D,
    _TRY_WAIT_TICKS,
    _arrive_barrier,
    _barrier_ptr,
    _copy_tensormap,
    _descriptor_slot,
    _elected,
    _exp2,
    _fadd2,
    _ffma2,
    _fmul2,
    _load_cu,
    _load_state_block_128b,
    _load_state_value,
    _load_work_item,
    _mma_m16n16k16,
    _movmatrix_b16,
    _mul_io_pair,
    _normalized_config,
    _opaque_one,
    _pack_io_pair,
    _raw_descriptor,
    _raw_f32_byte,
    _raw_io_byte,
    _rcp,
    _replace_tensormap_address,
    _replace_tensormap_dim,
    _rsqrt,
    _shuffle_xor_f32,
    _store_state_value,
    _sub_io_pair,
    _swizzle_xor_128b,
    _tanh,
    _tcgen_mma_ts,
    _unpack_io_pair,
    _wait_barrier,
)

# The source's barrier words by protocol entry (records/cudnn_sm100_gdn2_recompute_f16/plan.md): (ready name, done name). Entries 17 (TMEM_DONE) and 19
# (the scheduler ring) stay raw; 16 and 18 exist only in checkpoint builds.
_NAMES = {
    0: ("k_ready", "k_done"), 1: ("v_ready", "v_done"), 2: ("w_ready", "w_done"), 3: ("gate_ready", "gate_done"),
    4: ("beta_ready", "beta_done"), 5: ("k_state_ready", None), 6: ("u_acc_ready", None),
    7: ("state_inp_ready", None), 8: ("y_inp_ready", None), 9: ("u_inp_ready", None),
    10: ("decay_ready", "decay_done"), 11: ("kinv_done", None), 12: ("restore_done", None), 13: ("diag_ready", None),
    14: ("diag_done", None), 15: ("tinv_ready", "inter_done"), 16: ("state_read", None),
    18: ("ckpt_ready", "ckpt_done"),
}
_TMEM_LINKS = {
    "k_state_ready", "u_acc_ready", "state_inp_ready", "y_inp_ready", "u_inp_ready", "restore_done", "state_read",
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


def _shared_views(pool, protocol, checkpoints, tmem_mailbox):
    """Views of the barrier words that carry handoffs and of the TMEM mailbox, at the source's offsets (the pool is
    the arena's: no instruction, the addresses the source computes)."""
    words = []
    for index, (ready_off, done_off, ready_stages, done_stages, *_rest) in enumerate(protocol):
        if index not in _NAMES or (index in (16, 18) and not checkpoints):
            continue
        ready_name, done_name = _NAMES[index]
        words.append((ready_off, ready_name, ready_stages))
        if done_name is not None:
            words.append((done_off, done_name, done_stages))
    views = {}

    def at(offset, shape, dtype):
        pad = offset - pool.offset
        if pad < 0:
            raise AssertionError(f"shared views out of order at {offset}")
        if pad:
            pool.alloc((pad,), "uint8")
        return pool.alloc(shape, dtype)

    for offset, name, depth in sorted(words):
        views[name] = _Bar(at(offset, (depth,), "uint64"), depth)
    mailbox = at(tmem_mailbox, (1,), "int32")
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
        base_k: txl.Ptr(txl.TensorMap),
        base_v: txl.Ptr(txl.TensorMap),
        base_gate: txl.Ptr(txl.TensorMap),
        base_beta: txl.Ptr(txl.TensorMap),
        base_w: txl.Ptr(txl.TensorMap),
        base_checkpoint: txl.Ptr(txl.TensorMap),
        descriptor_workspace: txl.Tensor((txl.int64(),), "int64"),
        cu_seqlens: txl.Tensor((txl.int64(),), cu_t),
        k: txl.Tensor((txl.int64(),), "uint8"),
        v: txl.Tensor((txl.int64(),), "uint8"),
        gate: txl.Tensor((txl.int64(),), "uint8"),
        beta: txl.Tensor((txl.int64(),), "uint8"),
        w: txl.Tensor((txl.int64(),), "uint8"),
        checkpoint: txl.Tensor((txl.int64(),), "uint8"),
        work_item_staging: txl.Tensor((txl.int64(),), "int32"),
        work_count: txl.Tensor((txl.int64(),), "int32"),
        work_items: txl.Tensor((txl.int64(),), "int32"),
        scheduler: txl.Tensor((txl.int64(),), "int32"),
        n_batch: "int32",
        k_row_stride_bytes: "int32",
        v_row_stride_bytes: "int32",
        gate_row_stride_bytes: "int32",
        beta_row_stride_bytes: "int32",
        w_row_stride_bytes: "int32",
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
            ) + ((W(scheduler[0:4]),) if dynamic_scheduler else ()))
            with txl.if_(thread == 0), txl.then_():
                if dynamic_scheduler:
                    for slot in range(4):
                        txl.ptx.st.global_.s32(scheduler.ptr_to([slot]), txl.int32(0))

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

        maps = (base_k, base_v, base_gate, base_beta, base_w, base_checkpoint)
        bases = (k, v, gate, beta, w)
        strides = (
            k_row_stride_bytes,
            v_row_stride_bytes,
            gate_row_stride_bytes,
            beta_row_stride_bytes,
            w_row_stride_bytes,
        )
        def publication(array_index):
            """This array's descriptor of every sequence, from its base image (a grid-constant parameter); the next
            launch reads them."""
            slots = (array_index * n_batch * 16, (array_index + 1) * n_batch * 16)
            # The parameter's 128 bytes, as _copy_tensormap reads them (a view: no instruction).
            image = txl.decl_tensor((_TENSOR_MAP_WORDS,), "uint64", data=txl.reinterpret(
                txl.address_of(maps[array_index]), ty=PtrType(PrimType("uint64"))))
            return (R(image[0:_TENSOR_MAP_WORDS]), R(cu_seqlens[0 : n_batch + 1]),
                    W(descriptor_workspace[slots[0] : slots[1]]))

        for array_index in range(5):
            with txl.if_(warp == array_index), txl.then_():
                with txl.if_(_elected()), txl.then_(), mk.task("publish_descriptors", array_index):
                    mk.take(launcher, array_index, owns=publication(array_index))
                    with txl.serial(n_batch) as batch:
                        begin = _load_cu(cu_seqlens, batch, cu_dtype)
                        end = _load_cu(cu_seqlens, batch + 1, cu_dtype)
                        slot = _descriptor_slot(descriptor_workspace, n_batch, array_index, batch)
                        _copy_tensormap(maps[array_index], slot)
                        _replace_tensormap_address(
                            slot,
                            bases[array_index].ptr_to(
                                [txl.cast(begin, "int64") * strides[array_index]]
                            ),
                        )
                        _replace_tensormap_dim(slot, 2, end - begin)
                    txl.ptx.fence.proxy.tensormap__generic.release.gpu()

        if checkpoints:
            with txl.if_(warp == 5), txl.then_():
                with txl.if_(_elected()), txl.then_(), mk.task("publish_descriptors", 5):
                    mk.take(launcher, 5, owns=publication(5))
                    checkpoint_prefix = txl.local_scalar("int32", init=txl.int32(0))
                    with txl.serial(n_batch) as batch:
                        begin = _load_cu(cu_seqlens, batch, cu_dtype)
                        end = _load_cu(cu_seqlens, batch + 1, cu_dtype)
                        length = end - begin
                        count = txl.local_scalar("int32", init=txl.int32(0))
                        with txl.if_(length > 0), txl.then_():
                            txl.assign(count, (length - 1) // checkpoint_every_n + 1)
                        slot = _descriptor_slot(descriptor_workspace, n_batch, 5, batch)
                        _copy_tensormap(base_checkpoint, slot)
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
    peel_cg1_first_chunk,
    l2norm,
    safe_gate,
    gate_scale_log2,
    beta_sigmoid,
    dynamic_scheduler,
    k_ratio,
    v_ratio,
    n_heads_out,
    full_tiles,
    backend_config=None,
):
    io_t = "float16" if io_dtype == "float16" else "bfloat16"
    state_t = "bfloat16" if state_dtype == "bfloat16" else "float32"
    cu_t = "int64" if cu_dtype == "int64" else "int32"
    protocol = _CHECKPOINT_PROTOCOL if checkpoints else _NORMAL_PROTOCOL
    arena_bytes = 206_848 if checkpoints else 165_888
    raw_stages = 4 if checkpoints else 5
    raw_ready_stages = 4 if checkpoints else 6
    checkpoint_stages = 2 if checkpoints else 1
    tmem_mailbox = 696 if checkpoints else 800
    sched_base = 704 if checkpoints else 816
    k_decay_base = 1_024
    k_restore_base = 9_216
    intermediate_base = 17_408
    k_raw_base = 18_432
    v_raw_base = 34_816 if checkpoints else 38_912
    gate_raw_base = 51_200 if checkpoints else 59_392
    diag_base = 83_968 if checkpoints else 100_352
    k_inv_base = 100_352 if checkpoints else 116_736
    beta_raw_base = 108_544 if checkpoints else 124_928
    w_raw_base = 124_928 if checkpoints else 145_408
    checkpoint_base = 141_312
    idesc_ts = 0x08040010 if io_dtype == "float16" else 0x08040490
    idesc_final = 0x08210010 if io_dtype == "float16" else 0x08210490

    @txl.kernel()
    def main(
        descriptor_workspace: txl.Tensor((txl.int64(),), "int64"),
        n_desc: "int32",
        k: txl.Tensor((txl.int64(),), io_t),
        v: txl.Tensor((txl.int64(),), io_t),
        gate: txl.Tensor((txl.int64(),), "float32"),
        a_log: txl.Tensor((txl.int64(),), "float32"),
        dt_bias: txl.Tensor((txl.int64(),), "float32"),
        beta: txl.Tensor((txl.int64(),), io_t),
        w: txl.Tensor((txl.int64(),), io_t),
        cu_seqlens: txl.Tensor((txl.int64(),), cu_t),
        initial_state: txl.Tensor((txl.int64(),), state_t),
        final_state: txl.Tensor((txl.int64(),), state_t),
        work_items: txl.Tensor((txl.int64(),), "int32"),
        work_count: txl.Tensor((txl.int64(),), "int32"),
        scheduler: txl.Tensor((txl.int64(),), "int32"),
        checkpoint_every_n: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=num_sms, block=16 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=resolve_backend_config(backend_config),
        )

        arena = txl.alloc_tensor((arena_bytes,), "uint8", scope="shared.dyn", align=1024)
        pool = txl.smem_pool(base=arena)
        thread = txl.thread_id()
        warp = txl.warp_id()
        lane = txl.lane_id()

        # Declaration-ordered physical mbarrier table.  The normal source
        # compiles the checkpoint and state-read edges away entirely.
        for edge_index, edge in enumerate(protocol):
            ready_off, done_off, ready_stages, done_stages, ready_count, done_count, owner = edge
            if checkpoints or edge_index not in (16, 18):
                with txl.if_(warp == owner), txl.then_():
                    with txl.if_(_elected()), txl.then_():
                        for stage in range(ready_stages):
                            txl.ptx.mbarrier.init.shared.b64(
                                _barrier_ptr(arena, ready_off, stage), txl.uint32(ready_count)
                            )
                        if done_off is not None:
                            for stage in range(done_stages):
                                txl.ptx.mbarrier.init.shared.b64(
                                    _barrier_ptr(arena, done_off, stage), txl.uint32(done_count)
                                )

        # ---- links (records/cudnn_sm100_gdn2_recompute_f16/plan.md): each on the source's barrier word, as the source waits ------------------------
        views, tmem_mailbox_view = _shared_views(pool.pool, protocol, checkpoints, tmem_mailbox)
        links = {name: mk.link(mk.contracts.Mbarrier, bar, wait_hint=_TRY_WAIT_TICKS)
                 for name, bar in views.items()}
        launcher = mk.link()

        def smem(offset, size, kind=W):
            return kind(arena[offset : offset + size])

        def raw_tile(base, stage, kind=W, size=4096):
            return smem(base + stage * size, size, kind)

        def gate_stage(stage, kind=W):
            return raw_tile(gate_raw_base, stage, kind, 8192)

        def decay_tile(base, stage, kind=W, when=True):
            """K_DECAY, K_RESTORE or K_INV of a decay stage; empty where ``when`` is false."""
            width = 4096 if when is True else txl.if_then_else(when, 4096, 0)
            return kind(arena[base + stage * 4096 : base + stage * 4096 + width])

        def tinv_tile(stage, kind=W):
            return smem(intermediate_base + stage * 512, 512, kind)

        def diag_tile(stage, kind=W, when=True):
            width = 4096 if when is True else txl.if_then_else(when, 4096, 0)
            return kind(arena[diag_base + stage * 4096 : diag_base + stage * 4096 + width])

        def diag_row(stage, row, kind=W, when=True):
            """Row ``row`` (32 bytes) of a diagonal stage: CG0 lane ``row`` writes its diagonal cell."""
            width = 32 if when is True else txl.if_then_else(when, 32, 0)
            return kind(arena[diag_base + stage * 4096 + row * 32 : diag_base + stage * 4096 + row * 32 + width])

        def ckpt_staging(stage, kind=W):
            return smem(checkpoint_base + stage * 32768, 32768, kind)

        def tm(column, width, kind=W, when=True, lanes=(0, 128)):
            """TMEM columns [column, column + width) of ``lanes`` (all 128 by default); empty where ``when`` is
            false."""
            if when is False:
                return ()
            if when is not True:
                width = txl.if_then_else(when, width, 0)
            return (kind((tmem_mailbox_view, lanes[0], lanes[1], column, column + width)),)

        STATE, STATE_INP, KSTATE, UACC, Y, UP = (0, 128), (128, 64), (192, 16), (208, 16), (224, 8), (232, 8)

        raw_arrays = (("k", k_raw_base, 4096), ("v", v_raw_base, 4096), ("w", w_raw_base, 4096),
                      ("gate", gate_raw_base, 8192), ("beta", beta_raw_base, 4096))

        # The launch's give of each ring's pre-completed first phase (a done barrier starts complete).
        for name, base, size in raw_arrays:
            for stage in range(raw_stages):
                mk.give(links[name + "_done"], stage, at=(stage, 1), completion="init",
                        owns=raw_tile(base, stage, W, size))
        for stage in range(2):
            mk.give(links["inter_done"], stage, at=(stage, 1), completion="init", owns=tinv_tile(stage))
            mk.give(links["kinv_done"], stage, at=(stage, 1), completion="init",
                    owns=(decay_tile(k_inv_base, stage), decay_tile(k_decay_base, stage)))
            mk.give(links["decay_done"], stage, at=(stage, 1), completion="init", owns=())
            mk.give(links["restore_done"], stage, at=(stage, 1), completion="init",
                    owns=decay_tile(k_restore_base, stage))
        for stage in range(4):
            # The first use of a diagonal stage takes its rows from the zero fill (records/cudnn_sm100_gdn2_recompute_f16/plan.md).
            mk.give(links["diag_done"], stage, at=(stage, 1), completion="init", owns=())
        if checkpoints:
            for stage in range(checkpoint_stages):
                mk.give(links["ckpt_done"], stage, at=(stage, 1), completion="init", owns=ckpt_staging(stage))

        # Four diagonal stages, eight 16x16 blocks per stage. Every thread zero-fills 16 cells; the CTA barrier
        # after them hands each 32-byte row of every stage to CG0 group 0's lane of that row (records/cudnn_sm100_gdn2_recompute_f16/plan.md).

        diagonal_init = mk.link(mk.contracts.NamedBarrier, count=512, rendezvous=True)
        zero_cells = tuple(smem(diag_base + (thread + diagonal_pass * 512) * 2, 2) for diagonal_pass in range(16))
        group0_rows = tuple(diag_row(stage, thread, W, warp < 4) for stage in range(4))
        with mk.task("zero_diagonal", thread):
            mk.take(launcher, thread, owns=zero_cells)
            with txl.unroll(16) as diagonal_pass:
                element = thread + diagonal_pass * 512
                txl.ptx.st.shared.b16(arena.ptr_to([diag_base + element * 2]), txl.uint16(0))
            mk.give(diagonal_init, 0, at=(0,), owns=zero_cells)
            txl.ptx.fence.mbarrier_init.release.cluster()
        # The rows come back in the next occurrence (a give and its take belong to different Tile occurrences).
        with mk.task("diagonal_rows", thread):
            mk.take(diagonal_init, 0, at=(0,), owns=group0_rows)
            mk.give(launcher, thread, owns=group0_rows)

        total_tiles = txl.local_scalar("int32")
        txl.ptx.ld.global_.s32(total_tiles, work_count.ptr_to([0]))
        roles = txl.specialize()
        cg0 = roles.role("cg0", warps=range(0, 8), regs=160)
        cg1 = roles.role("cg1", warps=range(8, 12), regs=136)
        super_mma = roles.role("super_mma", warps=[12], regs=56)
        tcgen = roles.role("tcgen", warps=[13], regs=56)
        tma = roles.role("tma", warps=[14], regs=56)
        epilogue = roles.role("epilogue", warps=[15], regs=56)

        def descriptor_image(array, batch):
            """The 128-byte descriptor of ``array`` for sequence ``batch`` (the prologue's image), read by the TMA."""
            word = (txl.cast(array, "int64") * n_desc + batch) * 16
            return R(descriptor_workspace[word : word + 16])

        def sched_consume(sched_consumer, tile):
            if dynamic_scheduler:
                _wait_barrier(
                    arena, protocol[19][0], sched_consumer.stage, sched_consumer.phase
                )
                txl.ptx.ld.shared.s32(
                    tile, arena.ptr_to([sched_base + sched_consumer.stage * 4])
                )
                # Every lane read the ticket: joined before the elected lane releases the slot (records/cudnn_sm100_gdn2_recompute_f16/plan.md, change 4).
                txl.cuda.warp_sync()
                with txl.if_(_elected()), txl.then_():
                    _arrive_barrier(arena, protocol[19][1], sched_consumer.stage)
                sched_consumer.advance()
            else:
                txl.assign(tile, tile + num_sms)

        # Warp 14: descriptor acquire, five input TMA rings, scheduler producer.
        with tma:
            raw = txl.PipelineState(raw_stages, phase=1)
            raw_ready = txl.PipelineState(raw_ready_stages, phase=0)
            sched_producer = txl.PipelineState(8, phase=1)
            tile = txl.local_scalar("int32", init=txl.cta_id())
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                batch = item[0]
                head = item[1]
                cstart = item[4]
                wend = item[3]
                head_k = head if k_ratio == 1 else head // k_ratio
                head_v = head if v_ratio == 1 else head // v_ratio
                desc_k = _descriptor_slot(descriptor_workspace, n_desc, 0, batch)
                desc_v = _descriptor_slot(descriptor_workspace, n_desc, 1, batch)
                desc_gate = _descriptor_slot(descriptor_workspace, n_desc, 2, batch)
                desc_beta = _descriptor_slot(descriptor_workspace, n_desc, 3, batch)
                desc_w = _descriptor_slot(descriptor_workspace, n_desc, 4, batch)
                with txl.if_(_elected()), txl.then_():
                    for desc in (desc_k, desc_v, desc_gate, desc_beta, desc_w):
                        txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(desc)

                with txl.serial(wend - cstart, unroll=False) as local_chunk:
                    chunk = cstart + local_chunk
                    token = chunk * _BT
                    raw_stage = raw.stage
                    ready_stage = raw_ready.stage

                    def load(name, index, base, desc, array, head_coord, nbytes, coords):
                        """One array's chunk: the stage's done wait, the arming arrive, the boxes. The boxes'
                        sources (clipped by the sequence's descriptor) and the descriptor stay with the task: the
                        copies read them after the issue."""
                        mk.take(links[name + "_done"], raw_stage, at=(raw_stage, raw.phase),
                                owns=raw_tile(base, raw_stage, W, nbytes))
                        mk.take(launcher, tile, owns=(
                            R(tensor_map(desc, (0, 128), (head_coord, head_coord + 1), (token, token + _BT))),
                            descriptor_image(array, batch)))
                        mk.give(links[name + "_ready"], ready_stage, at=(ready_stage,), owns=(),
                                completion="target", tx=nbytes)
                        step = 32 if nbytes == 4096 else 64
                        for d_coord in coords:
                            txl.ptx[_TMA_G2S_3D](
                                arena.ptr_to([base + raw_stage * nbytes + d_coord * step]),
                                desc,
                                txl.int32(d_coord),
                                head_coord,
                                token,
                                _barrier_ptr(arena, protocol[index][0], ready_stage),
                            )
                        mk.give(links[name + "_ready"], ready_stage, at=(ready_stage,),
                                owns=raw_tile(base, raw_stage, W, nbytes), completion="target")

                    with txl.if_(_elected()), txl.then_(), mk.task("load_raw", (tile, chunk)):
                        load("k", 0, k_raw_base, desc_k, 0, head_k, 4096, (0, 64))
                        load("v", 1, v_raw_base, desc_v, 1, head_v, 4096, (0, 64))
                        load("beta", 4, beta_raw_base, desc_beta, 3, head, 4096, (0, 64))
                        load("w", 2, w_raw_base, desc_w, 4, head, 4096, (0, 64))
                        load("gate", 3, gate_raw_base, desc_gate, 2, head, 8192, (0, 32, 64, 96))
                    raw.advance()
                    raw_ready.advance()

                if dynamic_scheduler:
                    _wait_barrier(
                        arena, protocol[19][1], sched_producer.stage, sched_producer.phase
                    )
                    with txl.if_(_elected()), txl.then_():
                        ticket = txl.local_scalar("uint32")
                        txl.ptx.atom.global_.add.u32(ticket, scheduler.ptr_to([0]), txl.uint32(1))
                        txl.ptx.st.shared.u32(
                            arena.ptr_to([sched_base + sched_producer.stage * 4]),
                            txl.uint32(num_sms) + ticket,
                        )
                    txl.cuda.warp_sync()
                    txl.ptx.ld.shared.s32(
                        tile, arena.ptr_to([sched_base + sched_producer.stage * 4])
                    )
                    with txl.if_(_elected()), txl.then_():
                        _arrive_barrier(arena, protocol[19][0], sched_producer.stage)
                    sched_producer.advance()
                else:
                    txl.assign(tile, tile + num_sms)

        # Warp 12: register KK, strict-lower L, and three Neumann rounds.
        with super_mma:
            rhs_row = lane % 8 + txl.if_then_else(lane // 16 != 0, 8, 0)
            rhs_col = txl.if_then_else((lane // 8) % 2 != 0, 8, 0)
            lhs_row = lane % 8 + txl.if_then_else((lane // 8) % 2 != 0, 8, 0)
            lhs_col = txl.if_then_else(lane // 8 >= 2, 8, 0)
            store_row = (lane & 7) + txl.if_then_else((lane // 8) & 1 != 0, 8, 0)
            store_col = txl.if_then_else(lane // 8 >= 2, 8, 0)
            store_linear = store_row * 16 + (store_col ^ 8)
            store_swizzled = txl.bitwise_xor(
                store_linear,
                txl.shift_left(
                    txl.bitwise_and(txl.shift_right(store_linear, txl.uint32(6)), txl.uint32(1)),
                    txl.uint32(3),
                ),
            )
            row_lo = lane // 4
            row_hi = row_lo + 8
            serial_base = txl.local_scalar("int32", init=txl.int32(0))
            sched_consumer = txl.PipelineState(8, phase=0)
            tile = txl.local_scalar("int32", init=txl.cta_id())
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                num_chunks = item[3] - item[4]
                cstart = item[4]
                with txl.serial(num_chunks, unroll=False) as local_chunk:
                    serial = serial_base + local_chunk
                    decay_stage = serial % 2
                    inter_stage = serial % 2
                    task = mk.task("kk_inverse", (tile, cstart + local_chunk))
                    task.__enter__()
                    mk.take(links["decay_ready"], decay_stage, at=(decay_stage, (serial // 2) & 1),
                            owns=(decay_tile(k_decay_base, decay_stage, R), decay_tile(k_inv_base, decay_stage, R)))

                    kk = txl.alloc_local((8,), "float32")
                    for accum in range(8):
                        txl.assign(kk[accum], txl.float32(0.0))
                    with txl.unroll(8) as key_block:
                        a = txl.alloc_local((4,), "uint32")
                        b = txl.alloc_local((4,), "uint32")
                        inv_channel = key_block * 16 + rhs_col
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                            b[0],
                            b[1],
                            b[2],
                            b[3],
                            arena.ptr_to(
                                [_raw_io_byte(k_inv_base, decay_stage, rhs_row, inv_channel)]
                            ),
                        )
                        storage_key = txl.bitwise_xor(key_block * 16 + lhs_col, txl.int32(8))
                        storage_slice = storage_key // 64
                        decay_element = storage_slice * 1024 + _swizzle_xor_128b(
                            lhs_row, lhs_row * 64 + storage_key - storage_slice * 64, 2
                        )
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                            a[0],
                            a[1],
                            a[2],
                            a[3],
                            arena.ptr_to([k_decay_base + decay_stage * 4096 + decay_element * 2]),
                        )
                        _mma_m16n16k16(kk, a, b, io_dtype)

                    l_words = txl.alloc_local((4,), "uint32")
                    rounded_l = txl.alloc_local((8,), "float32")
                    tinv = txl.alloc_local((8,), "float32")
                    for pair in range(4):
                        idx0 = pair * 2
                        idx1 = idx0 + 1
                        row0 = row_hi if idx0 % 4 >= 2 else row_lo
                        row1 = row_hi if idx1 % 4 >= 2 else row_lo
                        col0 = (idx0 // 4) * 8 + 2 * (lane % 4) + (idx0 & 1)
                        col1 = (idx1 // 4) * 8 + 2 * (lane % 4) + (idx1 & 1)
                        l0 = txl.if_then_else(row0 > col0, kk[idx0], txl.float32(0.0))
                        l1 = txl.if_then_else(row1 > col1, kk[idx1], txl.float32(0.0))
                        txl.assign(l_words[pair], _pack_io_pair(l0, l1, io_dtype))
                        _unpack_io_pair(l_words[pair], rounded_l[idx0], rounded_l[idx1], io_dtype)
                        txl.assign(
                            tinv[idx0],
                            txl.if_then_else(row0 == col0, txl.float32(1.0), txl.float32(0.0))
                            - rounded_l[idx0],
                        )
                        txl.assign(
                            tinv[idx1],
                            txl.if_then_else(row1 == col1, txl.float32(1.0), txl.float32(0.0))
                            - rounded_l[idx1],
                        )

                    l_power = txl.alloc_local((4,), "uint32")
                    l_power_t = txl.alloc_local((4,), "uint32")
                    for pair in range(4):
                        txl.assign(l_power[pair], l_words[pair])
                        txl.assign(l_power_t[pair], _movmatrix_b16(l_power[pair]))
                    for _ in range(3):
                        square = txl.alloc_local((8,), "float32")
                        for accum in range(8):
                            txl.assign(square[accum], txl.float32(0.0))
                        _mma_m16n16k16(square, l_power, l_power_t, io_dtype)
                        for pair in range(4):
                            txl.assign(
                                l_power[pair],
                                _pack_io_pair(square[pair * 2], square[pair * 2 + 1], io_dtype),
                            )
                            txl.assign(l_power_t[pair], _movmatrix_b16(l_power[pair]))

                        tinv_words = txl.alloc_local((4,), "uint32")
                        for pair in range(4):
                            txl.assign(
                                tinv_words[pair],
                                _pack_io_pair(tinv[pair * 2], tinv[pair * 2 + 1], io_dtype),
                            )
                        update = txl.alloc_local((8,), "float32")
                        for accum in range(8):
                            txl.assign(update[accum], txl.float32(0.0))
                        _mma_m16n16k16(update, tinv_words, l_power_t, io_dtype)
                        for pair in range(4):
                            old_lo = txl.local_scalar("float32")
                            old_hi = txl.local_scalar("float32")
                            _unpack_io_pair(tinv_words[pair], old_lo, old_hi, io_dtype)
                            next_lo, next_hi = _fadd2(
                                old_lo, old_hi, update[pair * 2], update[pair * 2 + 1]
                            )
                            txl.assign(tinv[pair * 2], next_lo)
                            txl.assign(tinv[pair * 2 + 1], next_hi)

                    mk.take(links["inter_done"], inter_stage, at=(inter_stage, (serial // 2 + 1) & 1),
                            owns=tinv_tile(inter_stage))
                    tinv_out = txl.alloc_local((4,), "uint32")
                    for pair in range(4):
                        txl.assign(
                            tinv_out[pair],
                            _pack_io_pair(tinv[pair * 2], tinv[pair * 2 + 1], io_dtype),
                        )
                    txl.ptx.stmatrix.sync.aligned.m8n8.x4.shared.b16(
                        arena.ptr_to([intermediate_base + inter_stage * 512 + store_swizzled * 2]),
                        tinv_out[0],
                        tinv_out[1],
                        tinv_out[2],
                        tinv_out[3],
                    )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["tinv_ready"], inter_stage, at=(inter_stage,), owns=tinv_tile(inter_stage))
                    mk.give(links["kinv_done"], decay_stage, at=(decay_stage,),
                            owns=(decay_tile(k_decay_base, decay_stage, R), decay_tile(k_inv_base, decay_stage, R)))
                    task.__exit__(None, None, None)

                txl.assign(serial_base, serial_base + num_chunks)
                sched_consume(sched_consumer, tile)

        # Warp 13: TMEM lifecycle and the four source-ordered tcgen05 GEMM chains.
        with tcgen:
            tcgen_lane = txl.local_scalar("uint32")
            tcgen_leader = txl.local_scalar("uint32")
            txl.ptx.elect_sync(tcgen_lane, tcgen_leader, txl.uint32(0xFFFFFFFF))
            txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                arena.ptr_to([tmem_mailbox]), txl.uint32(512)
            )
            txl.ptx.bar.sync(txl.uint32(3), txl.uint32(160))
            tmem_base = txl.local_scalar("int32")
            txl.ptx.ld.volatile.shared.s32(tmem_base, arena.ptr_to([tmem_mailbox]))
            state_inp = txl.PipelineState(1, phase=0)
            state_read = txl.PipelineState(1, phase=0)
            y_inp = txl.PipelineState(1, phase=0)
            u_inp = txl.PipelineState(1, phase=0)
            qk_scale = txl.PipelineState(4, phase=0)
            sched_consumer = txl.PipelineState(8, phase=0)
            serial_base = txl.local_scalar("int32", init=txl.int32(0))
            tile = txl.local_scalar("int32", init=txl.cta_id())
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                num_chunks = item[3] - item[4]
                cstart = item[4]
                with txl.serial(num_chunks, unroll=False) as local_chunk:
                    serial = serial_base + local_chunk
                    have_state = txl.bool(True) if use_initial_state else local_chunk > 0
                    state_when = True if use_initial_state else have_state
                    task = mk.task("tcgen_chunk", (tile, cstart + local_chunk))
                    task.__enter__()
                    # KSTATE and UACC stay with this warp between chunks (from Y_INP_READY / U_INP_READY to the next
                    # chunk's GEMMs).
                    mk.take(launcher, tile, owns=tm(*KSTATE) + tm(*UACC))
                    decay_stage = serial % 2
                    inter_stage = serial % 2
                    diag_stage = qk_scale.stage
                    k_decay_desc = _raw_descriptor(
                        arena, k_decay_base + decay_stage * 4096, 16, 1024, 2
                    )
                    k_restore_desc = _raw_descriptor(
                        arena, k_restore_base + decay_stage * 4096, 2048, 1024, 2
                    )
                    tinv_desc = _raw_descriptor(
                        arena, intermediate_base + inter_stage * 512, 16, 256, 6
                    )

                    # state_k_acc = state(T) @ K_decay.T
                    mk.take(links["decay_ready"], decay_stage, at=(decay_stage, (serial // 2) & 1),
                            owns=decay_tile(k_decay_base, decay_stage, R, state_when))
                    with txl.if_(have_state), txl.then_():
                        mk.take(links["state_inp_ready"], 0, at=(state_inp.stage, state_inp.phase),
                                owns=tm(*STATE_INP, R) + (() if checkpoints else tm(*STATE)))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        state_inp.advance()
                        _tcgen_mma_ts(
                            tmem_base + 192,
                            tmem_base + 128,
                            k_decay_desc,
                            idesc_ts,
                            n=16,
                            k_extent=128,
                            leader=tcgen_leader,
                        )
                        mk.give(links["k_state_ready"], 0, at=(0,), owns=tm(*KSTATE), completion="tcgen05",
                                pred=tcgen_leader)
                    mk.give(links["decay_done"], decay_stage, at=(decay_stage,),
                            owns=decay_tile(k_decay_base, decay_stage, R, state_when), completion="tcgen05",
                            pred=tcgen_leader)

                    if checkpoints:
                        with txl.if_(have_state), txl.then_():
                            mk.take(links["state_read"], 0, at=(state_read.stage, state_read.phase),
                                    owns=tm(*STATE))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            state_read.advance()

                    # state decay = state(T) @ diag(exp2(g_last))
                    mk.take(links["diag_ready"], diag_stage, at=(diag_stage, qk_scale.phase),
                            owns=(decay_tile(k_restore_base, decay_stage, R), diag_tile(diag_stage, R, state_when)))
                    with txl.if_(have_state), txl.then_():
                        for key_block in range(8):
                            diag_desc = _raw_descriptor(
                                arena, diag_base + diag_stage * 4096 + key_block * 512, 16, 256, 6
                            )
                            _tcgen_mma_ts(
                                tmem_base + key_block * 16,
                                tmem_base + 128 + key_block * 8,
                                diag_desc,
                                idesc_ts,
                                n=16,
                                k_extent=16,
                                leader=tcgen_leader,
                            )
                    # DIAG to CG0; STATE to this warp's own wait below.
                    mk.give(links["diag_done"], diag_stage, at=(diag_stage,),
                            owns=(diag_tile(diag_stage, R, state_when),) + tm(*STATE, when=have_state),
                            completion="tcgen05", pred=tcgen_leader)

                    # u_acc = Y(T) @ T_inv.T
                    mk.take(links["tinv_ready"], inter_stage, at=(inter_stage, (serial // 2) & 1),
                            owns=tinv_tile(inter_stage, R))
                    mk.take(links["y_inp_ready"], 0, at=(y_inp.stage, y_inp.phase),
                            owns=tm(*Y, R) + tm(*KSTATE, when=state_when))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    y_inp.advance()
                    _tcgen_mma_ts(
                        tmem_base + 208,
                        tmem_base + 224,
                        tinv_desc,
                        idesc_ts,
                        n=16,
                        k_extent=16,
                        leader=tcgen_leader,
                    )
                    mk.give(links["u_acc_ready"], 0, at=(0,), owns=tm(*UACC) + tm(*Y, R), completion="tcgen05",
                            pred=tcgen_leader)
                    mk.give(links["inter_done"], inter_stage, at=(inter_stage,), owns=tinv_tile(inter_stage, R),
                            completion="tcgen05", pred=tcgen_leader)

                    # state += U(T) @ K_restore
                    # A row's first chunk without a state: STATE comes with U_INP_READY (CG1 kept it since the last
                    # row).
                    task.__exit__(None, None, None)
                    with txl.if_(have_state), txl.then_():
                        # The diagonal GEMMs (N = 16) and the state update (N = 128) on the same STATE columns are no
                        # pipelined pair: wait their DIAG_DONE commit first; the U_INP_READY take's fence orders the
                        # state update after both waits (records/cudnn_sm100_gdn2_recompute_f16/plan.md, change 5). The wait is a Task of its own (a give and
                        # its take belong to different Tiles); it returns STATE to the launch for the state update.
                        with mk.task("tcgen_diagonal_wait", (tile, cstart + local_chunk)):
                            diagonal_written = tm(*STATE)
                            mk.take(links["diag_done"], diag_stage, at=(diag_stage, qk_scale.phase), owns=diagonal_written)
                            mk.give(launcher, tile, owns=diagonal_written)
                    task = mk.task("tcgen_chunk", (tile, cstart + local_chunk))
                    task.__enter__()
                    mk.take(launcher, tile, owns=tm(*STATE, when=have_state))
                    mk.take(links["u_inp_ready"], 0, at=(u_inp.stage, u_inp.phase),
                            owns=tm(*UP, R) + tm(*UACC)
                            + (() if use_initial_state else tm(*STATE, when=txl.Not(have_state))))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    u_inp.advance()
                    _tcgen_mma_ts(
                        tmem_base,
                        tmem_base + 232,
                        k_restore_desc,
                        idesc_final,
                        n=128,
                        k_extent=16,
                        leader=tcgen_leader,
                        b_transpose=True,
                        accumulate=have_state,
                    )
                    mk.give(links["restore_done"], decay_stage, at=(decay_stage,),
                            owns=(decay_tile(k_restore_base, decay_stage, R),) + tm(*STATE)
                            + tm(*STATE_INP, R, when=state_when) + tm(*UP, R),
                            completion="tcgen05", pred=tcgen_leader)
                    mk.give(launcher, tile, owns=tm(*KSTATE) + tm(*UACC))
                    task.__exit__(None, None, None)
                    qk_scale.advance()

                txl.assign(serial_base, serial_base + num_chunks)
                sched_consume(sched_consumer, tile)
            _wait_barrier(arena, protocol[17][0], 0, 0)
            txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                txl.cast(tmem_base, "uint32"), txl.uint32(512)
            )

        # Warp 15: checkpoint TMA store drain.
        with epilogue:
            checkpoint_ready = txl.PipelineState(checkpoint_stages, phase=0)
            sched_consumer = txl.PipelineState(8, phase=0)
            tile = txl.local_scalar("int32", init=txl.cta_id())
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                batch = item[0]
                head = item[1]
                wstart = item[2]
                wend = item[3]
                cstart = item[4]
                num_chunks = wend - cstart
                if checkpoints:
                    desc_checkpoint = _descriptor_slot(descriptor_workspace, n_desc, 5, batch)
                    checkpoint_chunks = checkpoint_every_n // _BT
                    checkpoint_quot = txl.local_scalar(
                        "int32", init=(cstart + 1) // checkpoint_chunks
                    )
                    checkpoint_mod = txl.local_scalar(
                        "int32", init=(cstart + 1) % checkpoint_chunks
                    )
                    with txl.if_(_elected()), txl.then_():
                        txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(desc_checkpoint)

                    def checkpoint_box(index):
                        """The checkpoint's (key, value) block of this head; the bulk stores write it until the
                        launch ends, so the task keeps it."""
                        return (W(tensor_map(desc_checkpoint, (0, 128), (0, 128), (index, index + 1),
                                             (head, head + 1))), descriptor_image(5, batch))

                    with txl.if_(txl.And(num_chunks > 0, wstart == 0)), txl.then_(), \
                            mk.task("store_initial_checkpoint", tile):
                        cp_stage = txl.local_scalar("int32")
                        txl.ptx.mov.b32(cp_stage, checkpoint_ready.stage)
                        mk.take(links["ckpt_ready"], cp_stage, at=(checkpoint_ready.stage, checkpoint_ready.phase),
                                owns=ckpt_staging(cp_stage, R))
                        mk.take(launcher, tile, owns=checkpoint_box(0))
                        checkpoint_ready.advance()
                        for value_coord in (0, 64):
                            txl.ptx[_TMA_S2G_4D](
                                desc_checkpoint,
                                txl.int32(value_coord),
                                txl.int32(0),
                                txl.int32(0),
                                head,
                                arena.ptr_to(
                                    [checkpoint_base + cp_stage * 32768 + value_coord * 256]
                                ),
                                pred=txl.cast(_elected(), "bool"),
                            )
                        txl.ptx.cp.async_.bulk.commit_group()
                        txl.ptx.cp.async_.bulk.wait_group.read(0)
                        mk.give(links["ckpt_done"], cp_stage, at=(cp_stage,), owns=ckpt_staging(cp_stage, R))

                    with txl.serial(num_chunks, unroll=False) as local_chunk:
                        chunk = cstart + local_chunk
                        with txl.if_(local_chunk > 0), txl.then_():
                            do_checkpoint = txl.And(checkpoint_mod == 0, chunk >= wstart)
                            with txl.if_(do_checkpoint), txl.then_(), mk.task("store_chunk", (tile, chunk)):
                                cp_stage = txl.local_scalar("int32")
                                txl.ptx.mov.b32(cp_stage, checkpoint_ready.stage)
                                mk.take(links["ckpt_ready"], cp_stage,
                                        at=(checkpoint_ready.stage, checkpoint_ready.phase),
                                        owns=ckpt_staging(cp_stage, R))
                                mk.take(launcher, tile, owns=checkpoint_box(checkpoint_quot))
                                checkpoint_ready.advance()
                                for value_coord in (0, 64):
                                    txl.ptx[_TMA_S2G_4D](
                                        desc_checkpoint,
                                        txl.int32(value_coord),
                                        txl.int32(0),
                                        checkpoint_quot,
                                        head,
                                        arena.ptr_to(
                                            [checkpoint_base + cp_stage * 32768 + value_coord * 256]
                                        ),
                                        pred=txl.cast(_elected(), "bool"),
                                    )
                                txl.ptx.cp.async_.bulk.commit_group()
                                txl.ptx.cp.async_.bulk.wait_group.read(0)
                                mk.give(links["ckpt_done"], cp_stage, at=(cp_stage,), owns=ckpt_staging(cp_stage, R))
                            txl.assign(checkpoint_mod, checkpoint_mod + 1)
                            with txl.if_(checkpoint_mod == checkpoint_chunks), txl.then_():
                                txl.assign(checkpoint_mod, txl.int32(0))
                                txl.assign(checkpoint_quot, checkpoint_quot + 1)

                sched_consume(sched_consumer, tile)

        # Warps 0..7: two four-warp ping-pong CG0 groups.
        with cg0:
            cg0_warp = txl.warp_id_in_role()
            group = cg0_warp // 4
            local_warp = cg0_warp % 4
            prefix_dim = local_warp * 32 + lane
            decay_row = local_warp * 4 + lane // 8
            lane_in_row = lane % 8
            sched_consumer = txl.PipelineState(8, phase=0)
            serial_base = txl.local_scalar("int32", init=txl.int32(0))
            cg0_row = mk.link(mk.contracts.NamedBarrier, count=256, rendezvous=True)
            # Marker-only: the first serials of the CTA's last four rows with chunks. Without an initial state a
            # row's first chunk runs no state GEMM, so the TCGEN warp takes no share of that chunk's K_DECAY and
            # diagonal stage (records/cudnn_sm100_gdn2_recompute_f16/plan.md); the chunk that reuses the stage knows it from these.
            recent_starts = ([] if use_initial_state
                             else [txl.local_scalar("int32", init=txl.int32(-1)) for _ in range(4)])

            def first_chunk(t):
                """Serial ``t`` (at most four before the current row's chunks) is a row's first chunk."""
                cond = t == serial_base
                for start_serial in recent_starts:
                    cond = txl.Or(cond, t == start_serial)
                return cond

            def state_chunk(t):
                """Serial ``t`` ran the TCGEN warp's state GEMMs."""
                return True if use_initial_state else txl.Not(first_chunk(t))

            def diag_from_launch(t):
                """Serial ``t`` takes its diagonal row from the launch: the stage's first use, or its previous use
                ran no diagonal GEMM (CG0 group 0 kept the rows)."""
                return t < 4 if use_initial_state else txl.Or(t < 4, first_chunk(t - 4))

            tile = txl.local_scalar("int32", init=txl.cta_id())
            with txl.while_(tile < total_tiles):
                item = _load_work_item(work_items, tile)
                head = item[1]
                cstart = item[4]
                wend = item[3]
                bos = item[6]
                eos = item[7]
                sequence_length = eos - bos
                num_chunks = wend - cstart
                # One occurrence per group: the source group's give of a diagonal row and the target group's take
                # belong to different Tile occurrences.
                row_task = mk.task("cg0_row", (tile, group))
                row_task.__enter__()
                if safe_gate:
                    mk.take(launcher, tile, owns=(R(a_log[head : head + 1]),
                                                  R(dt_bias[head * 128 : head * 128 + 128])))
                a_log_exp = txl.local_scalar("float32", init=txl.float32(1.0))
                dt_value = txl.local_scalar("float32", init=txl.float32(0.0))
                if safe_gate:
                    with txl.if_(num_chunks > 0), txl.then_():
                        a_value = txl.local_scalar("float32")
                        txl.ptx.ld.global_.f32(a_value, a_log.ptr_to([head]))
                        txl.assign(a_log_exp, _exp2(a_value * txl.float32(_LOG2_E)))
                        txl.ptx.ld.global_.f32(
                            dt_value, dt_bias.ptr_to([txl.cast(head, "int64") * 128 + prefix_dim])
                        )

                # A diagonal stage whose first chunk (serial == stage) falls to group 1 in this row: group 0's lane
                # hands its row of the stage over at the row barrier (records/cudnn_sm100_gdn2_recompute_f16/plan.md, the diagonal stages).
                def handed(stage):
                    use = serial_base + (stage - serial_base % 4 + 4) % 4
                    return txl.And(txl.And(use < serial_base + num_chunks, (use - serial_base) % 2 == 1),
                                   diag_from_launch(use))

                for stage in range(4):
                    with txl.if_(txl.And(group == 0, handed(stage))), txl.then_():
                        mk.take(launcher, tile, owns=diag_row(stage, prefix_dim))
                mk.give(cg0_row, tile, at=(5,), owns=tuple(
                    diag_row(stage, prefix_dim, W, txl.And(group == 0, handed(stage))) for stage in range(4)))
                # The row barrier's take in the next occurrence (a give and its take belong to different Tile
                # occurrences).
                row_task.__exit__(None, None, None)
                row_task = mk.task("cg0_row_after", (tile, group))
                row_task.__enter__()
                mk.take(cg0_row, tile, at=(5,), owns=tuple(
                    diag_row(stage, prefix_dim, W, txl.And(group == 1, handed(stage))) for stage in range(4)))
                for stage in range(4):
                    with txl.if_(txl.And(group == 1, handed(stage))), txl.then_():
                        mk.give(launcher, tile, owns=diag_row(stage, prefix_dim))
                row_task.__exit__(None, None, None)
                local_chunk = txl.local_scalar("int32", init=group)
                with txl.while_(local_chunk < num_chunks):
                    chunk = cstart + local_chunk
                    serial = serial_base + local_chunk
                    raw_stage = serial % raw_stages
                    ready_stage = serial % raw_ready_stages
                    ready_phase = (serial // raw_ready_stages) & 1
                    decay_stage = serial % 2
                    diag_stage = serial % 4
                    task = mk.task("cg0_chunk", (tile, chunk))
                    task.__enter__()
                    mk.take(links["gate_ready"], ready_stage, at=(ready_stage, ready_phase),
                            owns=gate_stage(raw_stage))

                    gate_prefix = txl.alloc_local((16,), "float32")
                    for row in range(16):
                        raw_gate = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(
                            raw_gate,
                            arena.ptr_to(
                                [_raw_f32_byte(gate_raw_base, raw_stage, row, prefix_dim)]
                            ),
                        )
                        if safe_gate:
                            txl.assign(raw_gate, a_log_exp * (raw_gate + dt_value))
                            sigmoid = _tanh(raw_gate * txl.float32(0.5)) * txl.float32(0.5)
                            txl.assign(
                                raw_gate,
                                (sigmoid + txl.float32(0.5)) * txl.float32(gate_scale_log2),
                            )
                            if not full_tiles:
                                with txl.if_(chunk * 16 + row >= sequence_length), txl.then_():
                                    txl.assign(raw_gate, txl.float32(0.0))
                        else:
                            txl.assign(raw_gate, raw_gate * txl.float32(_LOG2_E))
                            if not full_tiles:
                                with txl.if_(chunk * 16 + row >= sequence_length), txl.then_():
                                    txl.assign(raw_gate, txl.float32(0.0))
                        txl.assign(gate_prefix[row], raw_gate)

                    prefix_acc = txl.local_scalar("float32", init=txl.float32(0.0))
                    for pair in range(8):
                        row0 = pair * 2
                        row1 = row0 + 1
                        prefix0, pair_sum = _fadd2(
                            prefix_acc, gate_prefix[row0], gate_prefix[row0], gate_prefix[row1]
                        )
                        prefix1 = prefix_acc + pair_sum
                        txl.assign(gate_prefix[row0], prefix0)
                        txl.assign(gate_prefix[row1], prefix1)
                        txl.assign(prefix_acc, prefix1)
                    for row in range(16):
                        txl.assign(gate_prefix[row], _exp2(gate_prefix[row]))
                        txl.ptx.st.shared.f32(
                            arena.ptr_to(
                                [_raw_f32_byte(gate_raw_base, raw_stage, row, prefix_dim)]
                            ),
                            gate_prefix[row],
                        )
                    exp_last = gate_prefix[15]

                    # The stage's first use takes the zero-filled row (records/cudnn_sm100_gdn2_recompute_f16/plan.md, the diagonal stages).
                    from_launch = diag_from_launch(serial)
                    with txl.if_(from_launch), txl.then_():
                        mk.take(launcher, tile, owns=diag_row(diag_stage, prefix_dim))
                    mk.take(links["diag_done"], diag_stage, at=(diag_stage, (serial // 4 + 1) & 1),
                            owns=diag_row(diag_stage, prefix_dim, W, txl.Not(from_launch)))
                    block = prefix_dim // 16
                    coord = prefix_dim - block * 16
                    storage_col = coord ^ 8
                    diagonal_linear = block * 256 + coord * 16 + storage_col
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
                        arena.ptr_to([diag_base + diag_stage * 4096 + diagonal_swizzled * 2]),
                        txl.reinterpret(txl.cast(exp_last, io_dtype), ty="uint16"),
                    )
                    txl.ptx.bar.sync(txl.cast(1 + group, "uint32"), txl.uint32(128))

                    mk.take(links["k_ready"], ready_stage, at=(ready_stage, ready_phase),
                            owns=raw_tile(k_raw_base, raw_stage, R))
                    mk.take(links["beta_ready"], ready_stage, at=(ready_stage, ready_phase),
                            owns=raw_tile(beta_raw_base, raw_stage, R))
                    raw_k = txl.alloc_local((16,), "float32")
                    raw_beta = txl.alloc_local((16,), "float32")
                    if l2norm:
                        kk_lo = txl.local_scalar("float32", init=txl.float32(0.0))
                        kk_hi = txl.local_scalar("float32", init=txl.float32(0.0))
                    for dim_half in range(2):
                        dim_base = dim_half * 64 + lane_in_row * 8
                        k_words = txl.alloc_local((4,), "uint32")
                        beta_words = txl.alloc_local((4,), "uint32")
                        txl.ptx.ld.shared.v4.b32(
                            k_words[0],
                            k_words[1],
                            k_words[2],
                            k_words[3],
                            arena.ptr_to(
                                [_raw_io_byte(k_raw_base, raw_stage, decay_row, dim_base)]
                            ),
                        )
                        txl.ptx.ld.shared.v4.b32(
                            beta_words[0],
                            beta_words[1],
                            beta_words[2],
                            beta_words[3],
                            arena.ptr_to(
                                [_raw_io_byte(beta_raw_base, raw_stage, decay_row, dim_base)]
                            ),
                        )
                        for pair in range(4):
                            reg = dim_half * 8 + pair * 2
                            _unpack_io_pair(k_words[pair], raw_k[reg], raw_k[reg + 1], io_dtype)
                            _unpack_io_pair(
                                beta_words[pair], raw_beta[reg], raw_beta[reg + 1], io_dtype
                            )
                            if beta_sigmoid:
                                for parity in range(2):
                                    beta_value = _tanh(
                                        raw_beta[reg + parity] * txl.float32(0.5)
                                    ) * txl.float32(0.5) + txl.float32(0.5)
                                    rounded = _pack_io_pair(beta_value, beta_value, io_dtype)
                                    rounded_lo = txl.local_scalar("float32")
                                    rounded_hi = txl.local_scalar("float32")
                                    _unpack_io_pair(rounded, rounded_lo, rounded_hi, io_dtype)
                                    txl.assign(raw_beta[reg + parity], rounded_lo)
                            if l2norm:
                                next_lo, next_hi = _ffma2(
                                    raw_k[reg],
                                    raw_k[reg + 1],
                                    raw_k[reg],
                                    raw_k[reg + 1],
                                    kk_lo,
                                    kk_hi,
                                )
                                txl.assign(kk_lo, next_lo)
                                txl.assign(kk_hi, next_hi)

                    k_inv_norm = txl.local_scalar("float32", init=_opaque_one())
                    if l2norm:
                        k_sum = txl.local_scalar("float32", init=kk_lo + kk_hi)
                        for delta in (4, 2, 1):
                            txl.assign(k_sum, k_sum + _shuffle_xor_f32(k_sum, delta))
                        k_floor = txl.if_then_else(
                            k_sum > txl.float32(_L2_NORM_EPS2), k_sum, txl.float32(_L2_NORM_EPS2)
                        )
                        txl.assign(k_inv_norm, _rsqrt(k_floor))

                    exp_g = txl.alloc_local((16,), "float32")
                    exp_g_last = txl.alloc_local((16,), "float32")
                    k_inv_words = txl.alloc_local((8,), "uint32")
                    for dim_half in range(2):
                        dim_base = dim_half * 64 + lane_in_row * 8
                        reg_base = dim_half * 8
                        exp_neg_g = txl.alloc_local((8,), "float32")
                        for group4 in range(2):
                            dim4 = dim_base + group4 * 4
                            values = txl.alloc_local((4,), "float32")
                            lasts = txl.alloc_local((4,), "float32")
                            txl.ptx.ld.shared.v4.f32(
                                values[0],
                                values[1],
                                values[2],
                                values[3],
                                arena.ptr_to(
                                    [_raw_f32_byte(gate_raw_base, raw_stage, decay_row, dim4)]
                                ),
                            )
                            txl.ptx.ld.shared.v4.f32(
                                lasts[0],
                                lasts[1],
                                lasts[2],
                                lasts[3],
                                arena.ptr_to([_raw_f32_byte(gate_raw_base, raw_stage, 15, dim4)]),
                            )
                            for offset in range(4):
                                half_reg = group4 * 4 + offset
                                reg = reg_base + half_reg
                                txl.assign(exp_g[reg], values[offset])
                                txl.assign(exp_neg_g[half_reg], _rcp(values[offset]))
                                txl.assign(exp_g_last[reg], lasts[offset])

                        decay_words = txl.alloc_local((4,), "uint32")
                        for pair in range(4):
                            reg = reg_base + pair * 2
                            k0, k1 = _fmul2(raw_k[reg], raw_k[reg + 1], k_inv_norm, k_inv_norm)
                            kb0, kb1 = _fmul2(k0, k1, raw_beta[reg], raw_beta[reg + 1])
                            k_beta = _pack_io_pair(kb0, kb1, io_dtype)
                            exp_pair = _pack_io_pair(exp_g[reg], exp_g[reg + 1], io_dtype)
                            _mul_io_pair(decay_words[pair], k_beta, exp_pair, io_dtype)
                            inv_pair = _pack_io_pair(
                                exp_neg_g[pair * 2], exp_neg_g[pair * 2 + 1], io_dtype
                            )
                            k_pair = _pack_io_pair(k0, k1, io_dtype)
                            _mul_io_pair(
                                k_inv_words[dim_half * 4 + pair], k_pair, inv_pair, io_dtype
                            )

                        if dim_half == 0:
                            # KINV_DONE returns warp 12's read shares (K_INV, K_DECAY), DECAY_DONE the TCGEN
                            # warp's (K_DECAY); the two K_DECAY shares rejoin through the launch, as
                            # kda_backward_packed's DHB (records/cudnn_sm100_gdn2_recompute_f16/plan.md). A stage's first use takes it from the launch.
                            # (A stage's first use: both shares from the launch's give on KINV_DONE. After a chunk
                            # without a state the TCGEN warp took no share.)
                            tcgen_share = (serial >= 2 if use_initial_state
                                           else txl.And(serial >= 2, state_chunk(serial - 2)))
                            mk.take(links["kinv_done"], decay_stage, at=(decay_stage, (serial // 2 + 1) & 1),
                                    owns=(decay_tile(k_inv_base, decay_stage), decay_tile(k_decay_base, decay_stage, R),
                                          decay_tile(k_decay_base, decay_stage, R, serial < 2)))
                            mk.take(links["decay_done"], decay_stage, at=(decay_stage, (serial // 2 + 1) & 1),
                                    owns=decay_tile(k_decay_base, decay_stage, R, tcgen_share))
                            mk.give(launcher, tile, owns=(decay_tile(k_decay_base, decay_stage, R),
                                                          decay_tile(k_decay_base, decay_stage, R,
                                                                     txl.Or(serial < 2, tcgen_share))))
                            mk.take(launcher, tile, owns=decay_tile(k_decay_base, decay_stage))
                        txl.ptx.st.shared.v4.b32(
                            arena.ptr_to(
                                [_raw_io_byte(k_inv_base, decay_stage, decay_row, dim_base)]
                            ),
                            k_inv_words[dim_half * 4],
                            k_inv_words[dim_half * 4 + 1],
                            k_inv_words[dim_half * 4 + 2],
                            k_inv_words[dim_half * 4 + 3],
                        )
                        storage_key = txl.bitwise_xor(dim_base, txl.int32(8))
                        storage_slice = storage_key // 64
                        decay_element = storage_slice * 1024 + _swizzle_xor_128b(
                            decay_row, decay_row * 64 + storage_key - storage_slice * 64, 2
                        )
                        txl.ptx.st.shared.v4.b32(
                            arena.ptr_to([k_decay_base + decay_stage * 4096 + decay_element * 2]),
                            decay_words[0],
                            decay_words[1],
                            decay_words[2],
                            decay_words[3],
                        )

                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(links["decay_ready"], decay_stage, at=(decay_stage,),
                            owns=(decay_tile(k_decay_base, decay_stage), decay_tile(k_inv_base, decay_stage)))
                    mk.give(links["k_done"], raw_stage, at=(raw_stage,), owns=raw_tile(k_raw_base, raw_stage, R))
                    mk.give(links["gate_done"], raw_stage, at=(raw_stage,), owns=gate_stage(raw_stage))
                    mk.give(links["beta_done"], raw_stage, at=(raw_stage,), owns=raw_tile(beta_raw_base, raw_stage, R))

                    mk.take(links["restore_done"], decay_stage, at=(decay_stage, (serial // 2 + 1) & 1),
                            owns=decay_tile(k_restore_base, decay_stage))
                    for dim_half in range(2):
                        dim_base = dim_half * 64 + lane_in_row * 8
                        reg_base = dim_half * 8
                        restore_words = txl.alloc_local((4,), "uint32")
                        for pair in range(4):
                            reg = reg_base + pair * 2
                            last_pair = _pack_io_pair(
                                exp_g_last[reg], exp_g_last[reg + 1], io_dtype
                            )
                            _mul_io_pair(
                                restore_words[pair],
                                k_inv_words[dim_half * 4 + pair],
                                last_pair,
                                io_dtype,
                            )
                        storage_row = decay_row ^ 8
                        txl.ptx.st.shared.v4.b32(
                            arena.ptr_to(
                                [_raw_io_byte(k_restore_base, decay_stage, storage_row, dim_base)]
                            ),
                            restore_words[0],
                            restore_words[1],
                            restore_words[2],
                            restore_words[3],
                        )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    state_now = True if use_initial_state else local_chunk > 0
                    mk.give(links["diag_ready"], diag_stage, at=(diag_stage,),
                            owns=(decay_tile(k_restore_base, decay_stage), diag_row(diag_stage, prefix_dim, W, state_now)))
                    if not use_initial_state:
                        # No diagonal GEMM reads this row (a row's first chunk): group 0 keeps it.
                        with txl.if_(local_chunk == 0), txl.then_():
                            mk.give(launcher, tile, owns=diag_row(diag_stage, prefix_dim))
                    task.__exit__(None, None, None)
                    txl.assign(local_chunk, local_chunk + 2)

                if recent_starts:
                    with txl.if_(num_chunks > 0), txl.then_():
                        for index in range(3, 0, -1):
                            txl.assign(recent_starts[index], recent_starts[index - 1])
                        txl.assign(recent_starts[0], serial_base)
                txl.assign(serial_base, serial_base + num_chunks)
                sched_consume(sched_consumer, tile)

        # Warps 8..11: recurrent state owner, Y/U repack, checkpoint staging.
        with cg1:
            txl.ptx.bar.sync(txl.uint32(3), txl.uint32(160))
            tmem_base = txl.local_scalar("int32")
            txl.ptx.ld.volatile.shared.s32(tmem_base, arena.ptr_to([tmem_mailbox]))
            tmem_col = tmem_base & 0xFFFF
            tmem_row = tmem_base >> 16
            subpartition = warp % 4
            value_base = subpartition * 32
            value_dim = value_base + lane
            frag_row = (lane // 16) * 8 + (lane & 7)
            frag_col = ((lane // 8) & 1) * 8
            row_id = tmem_row + value_base
            state_k_cursor = txl.PipelineState(1, phase=0)
            u_acc_cursor = txl.PipelineState(1, phase=0)
            k_restore_cursor = txl.PipelineState(2, phase=0)
            raw_cursor = txl.PipelineState(raw_stages, phase=0)
            raw_ready_cursor = txl.PipelineState(raw_ready_stages, phase=0)
            checkpoint_done = txl.PipelineState(checkpoint_stages, phase=1)
            sched_consumer = txl.PipelineState(8, phase=0)
            serial_base = txl.local_scalar("int32", init=txl.int32(0))
            # A warp's own 32 TMEM lanes: a warp accesses only its quadrant (PTX 9.7.18.2.1), and the four warps
            # take and give theirs each on its own (the barriers' counts join them).
            quadrant = (value_base, value_base + 32)

            def tq(column, width, kind=W, when=True):
                return tm(column, width, kind, when, lanes=quadrant)

            def stage_y(have_state, raw_stage, ready_stage, ready_phase, state_when):
                mk.take(links["v_ready"], ready_stage, at=(ready_stage, ready_phase),
                        owns=raw_tile(v_raw_base, raw_stage, R))
                raw_v0 = txl.alloc_local((4,), "uint32")
                raw_v1 = txl.alloc_local((4,), "uint32")
                txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                    raw_v0[0],
                    raw_v0[1],
                    raw_v0[2],
                    raw_v0[3],
                    arena.ptr_to(
                        [_raw_io_byte(v_raw_base, raw_stage, frag_row, value_base + frag_col)]
                    ),
                )
                txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                    raw_v1[0],
                    raw_v1[1],
                    raw_v1[2],
                    raw_v1[3],
                    arena.ptr_to(
                        [_raw_io_byte(v_raw_base, raw_stage, frag_row, value_base + 16 + frag_col)]
                    ),
                )
                state_k0 = txl.alloc_local((8,), "float32")
                state_k1 = txl.alloc_local((8,), "float32")
                mk.take(links["w_ready"], ready_stage, at=(ready_stage, ready_phase),
                        owns=raw_tile(w_raw_base, raw_stage, R))
                raw_w0 = txl.alloc_local((4,), "uint32")
                raw_w1 = txl.alloc_local((4,), "uint32")
                txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                    raw_w0[0],
                    raw_w0[1],
                    raw_w0[2],
                    raw_w0[3],
                    arena.ptr_to(
                        [_raw_io_byte(w_raw_base, raw_stage, frag_row, value_base + frag_col)]
                    ),
                )
                txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                    raw_w1[0],
                    raw_w1[1],
                    raw_w1[2],
                    raw_w1[3],
                    arena.ptr_to(
                        [_raw_io_byte(w_raw_base, raw_stage, frag_row, value_base + 16 + frag_col)]
                    ),
                )
                with txl.if_(have_state), txl.then_():
                    mk.take(links["k_state_ready"], 0, at=(state_k_cursor.stage, state_k_cursor.phase),
                            owns=tq(*KSTATE))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    state_k_cursor.advance()
                    txl.ptx["tcgen05.ld.sync.aligned.16x256b.x2.b32"](
                        *[state_k0[i] for i in range(8)],
                        txl.cast(tmem_col + 192 + txl.shift_left(row_id, txl.int32(16)), "uint32"),
                    )
                    txl.ptx["tcgen05.ld.sync.aligned.16x256b.x2.b32"](
                        *[state_k1[i] for i in range(8)],
                        txl.cast(
                            tmem_col + 192 + txl.shift_left(row_id + 16, txl.int32(16)), "uint32"
                        ),
                    )

                y0 = txl.alloc_local((4,), "uint32")
                y1 = txl.alloc_local((4,), "uint32")
                for reg in range(4):
                    raw_matrix = (1 - reg // 2) * 2 + (reg & 1)
                    frag_pair = (reg ^ 2) * 2
                    state_pair0 = txl.local_scalar("uint32", init=txl.uint32(0))
                    state_pair1 = txl.local_scalar("uint32", init=txl.uint32(0))
                    with txl.if_(have_state), txl.then_():
                        txl.assign(
                            state_pair0,
                            _pack_io_pair(state_k0[frag_pair], state_k0[frag_pair + 1], io_dtype),
                        )
                        txl.assign(
                            state_pair1,
                            _pack_io_pair(state_k1[frag_pair], state_k1[frag_pair + 1], io_dtype),
                        )
                    product0 = txl.local_scalar("uint32")
                    product1 = txl.local_scalar("uint32")
                    _mul_io_pair(product0, raw_w0[raw_matrix], raw_v0[raw_matrix], io_dtype)
                    _mul_io_pair(product1, raw_w1[raw_matrix], raw_v1[raw_matrix], io_dtype)
                    _sub_io_pair(y0[reg], product0, state_pair0, io_dtype)
                    _sub_io_pair(y1[reg], product1, state_pair1, io_dtype)
                txl.ptx["tcgen05.st.sync.aligned.16x128b.x2.b32"](
                    txl.cast(tmem_col + 224 + txl.shift_left(tmem_row, txl.int32(16)), "uint32"),
                    y0[0],
                    y0[1],
                    y0[2],
                    y0[3],
                )
                txl.ptx["tcgen05.st.sync.aligned.16x128b.x2.b32"](
                    txl.cast(
                        tmem_col + 224 + txl.shift_left(tmem_row + 16, txl.int32(16)), "uint32"
                    ),
                    y1[0],
                    y1[1],
                    y1[2],
                    y1[3],
                )
                txl.ptx.tcgen05.wait__st.sync.aligned()
                # The K*S loads completed before KSTATE goes back (records/cudnn_sm100_gdn2_recompute_f16/plan.md, change 1).
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                # The K*S loads and the Y stores completed (waits above) (records/cudnn_sm100_gdn2_recompute_f16/plan.md, change 1).
                txl.ptx.tcgen05.fence__before_thread_sync()
                mk.give(links["y_inp_ready"], 0, at=(0,), owns=tq(*Y) + tq(*KSTATE, when=state_when))
                # The V and w stages' ldmatrix reads before the next TMA load rewrites them; fenced and released
                # after Y_INP_READY, off the recurrence (records/cudnn_sm100_gdn2_recompute_f16/plan.md, change 3).
                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(links["v_done"], raw_stage, at=(raw_stage,), owns=raw_tile(v_raw_base, raw_stage, R))
                mk.give(links["w_done"], raw_stage, at=(raw_stage,), owns=raw_tile(w_raw_base, raw_stage, R))

            def stage_u(first_without_state):
                mk.take(links["u_acc_ready"], 0, at=(u_acc_cursor.stage, u_acc_cursor.phase),
                        owns=tq(*UACC) + tq(*Y))
                txl.ptx.tcgen05.fence__after_thread_sync()
                u_acc_cursor.advance()
                values = txl.alloc_local((16,), "float32")
                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x16.b32"](
                    *[values[i] for i in range(16)],
                    txl.cast(tmem_col + 208 + txl.shift_left(row_id, txl.int32(16)), "uint32"),
                )
                packed = txl.alloc_local((8,), "uint32")
                for column in range(8):
                    source_pair = column ^ 4
                    txl.assign(
                        packed[column],
                        _pack_io_pair(
                            values[source_pair * 2], values[source_pair * 2 + 1], io_dtype
                        ),
                    )
                txl.ptx["tcgen05.st.sync.aligned.32x32b.x8.b32"](
                    txl.cast(tmem_col + 232 + txl.shift_left(tmem_row, txl.int32(16)), "uint32"),
                    *[packed[i] for i in range(8)],
                )
                txl.ptx.tcgen05.wait__st.sync.aligned()
                # The U loads completed before UACC goes back (records/cudnn_sm100_gdn2_recompute_f16/plan.md, change 1).
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                txl.ptx.tcgen05.fence__before_thread_sync()
                # A row's first chunk without a state hands STATE to its state-update GEMM.
                mk.give(links["u_inp_ready"], 0, at=(0,),
                        owns=tq(*UP) + tq(*UACC) + tq(*STATE, when=first_without_state))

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
                sequence_length = eos - bos
                sequence_chunks = (sequence_length + 15) // 16
                num_chunks = wend - cstart
                state_index = (
                    (txl.cast(batch, "int64") * n_heads_out + head) * 128 + value_dim
                ) * 128
                # The row's (sequence, head) state block; each thread reads and writes its row of it.
                state_block = (txl.cast(batch, "int64") * n_heads_out + head) * 16384

                with txl.if_(num_chunks > 0), txl.then_():
                    if use_initial_state:
                        seed = mk.task("seed_state", tile)
                        seed.__enter__()
                        mk.take(launcher, tile, owns=tq(*STATE) + tq(*STATE_INP)
                                + (R(initial_state[state_block : state_block + 16384]),))
                        for key_block in range(4):
                            seed_values = txl.alloc_local((32,), "float32")
                            for key in range(32):
                                txl.assign(seed_values[key], txl.float32(0.0))
                            with txl.if_(cstart == 0), txl.then_():
                                _load_state_block_128b(
                                    initial_state,
                                    state_index + key_block * 32,
                                    seed_values,
                                    state_dtype,
                                )
                            txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                                txl.cast(
                                    tmem_col
                                    + key_block * 32
                                    + txl.shift_left(row_id, txl.int32(16)),
                                    "uint32",
                                ),
                                *[seed_values[i] for i in range(32)],
                            )
                        txl.ptx.tcgen05.wait__st.sync.aligned()

                        # Preserve all eight source fragments across state-input
                        # publication; checkpoints are staged only after the
                        # epilogue has released the selected checkpoint slot.
                        state_values = txl.alloc_local((8, 16), "float32")
                        for key_block in range(8):
                            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x16.b32"](
                                *[state_values[key_block, i] for i in range(16)],
                                txl.cast(
                                    tmem_col
                                    + key_block * 16
                                    + txl.shift_left(row_id, txl.int32(16)),
                                    "uint32",
                                ),
                            )
                        for key_block in range(8):
                            packed = txl.alloc_local((8,), "uint32")
                            for column in range(8):
                                source_pair = column ^ 4
                                txl.assign(
                                    packed[column],
                                    _pack_io_pair(
                                        state_values[key_block, source_pair * 2],
                                        state_values[key_block, source_pair * 2 + 1],
                                        io_dtype,
                                    ),
                                )
                            txl.ptx["tcgen05.st.sync.aligned.32x32b.x8.b32"](
                                txl.cast(
                                    tmem_col
                                    + 128
                                    + key_block * 8
                                    + txl.shift_left(tmem_row, txl.int32(16)),
                                    "uint32",
                                ),
                                *[packed[i] for i in range(8)],
                            )
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                        # The state loads completed before STATE goes on (records/cudnn_sm100_gdn2_recompute_f16/plan.md, change 1).
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["state_inp_ready"], 0, at=(0,),
                                owns=tq(*STATE_INP) + (() if checkpoints else tq(*STATE)))

                        if checkpoints:
                            cp_stage = txl.local_scalar("int32", init=txl.int32(0))
                            txl.ptx.mov.b32(cp_stage, checkpoint_done.stage)
                            with txl.if_(wstart == 0), txl.then_():
                                mk.take(links["ckpt_done"], cp_stage,
                                        at=(checkpoint_done.stage, checkpoint_done.phase),
                                        owns=ckpt_staging(cp_stage))
                                checkpoint_done.advance()
                                for key_block in range(8):
                                    for half in range(2):
                                        checkpoint_words = txl.alloc_local((4,), "uint32")
                                        for pair in range(4):
                                            txl.assign(
                                                checkpoint_words[pair],
                                                _pack_io_pair(
                                                    state_values[key_block, half * 8 + pair * 2],
                                                    state_values[
                                                        key_block, half * 8 + pair * 2 + 1
                                                    ],
                                                    io_dtype,
                                                ),
                                            )
                                        dk = key_block * 16 + half * 8
                                        cp_element = (
                                            (dk // 64) * 8192
                                            + value_dim * 64
                                            + _swizzle_xor_128b(value_dim, dk % 64, 2)
                                        )
                                        txl.ptx.st.shared.v4.b32(
                                            arena.ptr_to(
                                                [
                                                    checkpoint_base
                                                    + cp_stage * 32768
                                                    + cp_element * 2
                                                ]
                                            ),
                                            checkpoint_words[0],
                                            checkpoint_words[1],
                                            checkpoint_words[2],
                                            checkpoint_words[3],
                                        )
                                txl.ptx.tcgen05.wait__ld.sync.aligned()
                                txl.ptx.fence.proxy.async_.shared__cta()
                                mk.give(links["ckpt_ready"], cp_stage, at=(cp_stage,), owns=ckpt_staging(cp_stage))
                            mk.give(links["state_read"], 0, at=(0,), owns=tq(*STATE))
                        seed.__exit__(None, None, None)
                    elif checkpoints:
                        with txl.if_(wstart == 0), txl.then_(), mk.task("seed_state", tile):
                            cp_stage = txl.local_scalar("int32")
                            txl.ptx.mov.b32(cp_stage, checkpoint_done.stage)
                            mk.take(links["ckpt_done"], cp_stage, at=(cp_stage, checkpoint_done.phase),
                                    owns=ckpt_staging(cp_stage))
                            checkpoint_done.advance()
                            for key_block in range(8):
                                for half in range(2):
                                    dk = key_block * 16 + half * 8
                                    cp_element = (
                                        (dk // 64) * 8192
                                        + value_dim * 64
                                        + _swizzle_xor_128b(value_dim, dk % 64, 2)
                                    )
                                    txl.ptx.st.shared.v4.b32(
                                        arena.ptr_to(
                                            [checkpoint_base + cp_stage * 32768 + cp_element * 2]
                                        ),
                                        txl.uint32(0),
                                        txl.uint32(0),
                                        txl.uint32(0),
                                        txl.uint32(0),
                                    )
                            txl.ptx.fence.proxy.async_.shared__cta()
                            mk.give(links["ckpt_ready"], cp_stage, at=(cp_stage,), owns=ckpt_staging(cp_stage))

                    checkpoint_chunks = txl.local_scalar("int32", init=txl.int32(1))
                    checkpoint_mod = txl.local_scalar("int32", init=txl.int32(0))
                    if checkpoints:
                        txl.assign(checkpoint_chunks, checkpoint_every_n // 16)
                        txl.assign(checkpoint_mod, (cstart + 1) % checkpoint_chunks)

                    def chunk_task(local_chunk, first):
                        """Enter the chunk's task and take what CG1 kept since its last item: Y and UP, and STATE
                        and STATE_INP (with an initial state the first chunk's are with the TCGEN warp since the
                        seed)."""
                        task = mk.task("cg1_chunk", (tile, cstart + local_chunk))
                        task.__enter__()
                        if not use_initial_state or first is False:
                            kept = True
                        else:
                            kept = False if first is True else txl.Not(first)
                        mk.take(launcher, tile, owns=tq(*Y) + tq(*UP) + tq(*STATE, when=kept)
                                + tq(*STATE_INP, when=kept))
                        return task

                    def chunk_end(task, state_when):
                        """The state update's completion: STATE, UP (and STATE_INP after a state chunk) back to
                        CG1, which keeps them with Y until its next item."""
                        mk.take(links["restore_done"], k_restore_cursor.stage,
                                at=(k_restore_cursor.stage, k_restore_cursor.phase),
                                owns=tq(*STATE) + tq(*STATE_INP, when=state_when) + tq(*UP))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        k_restore_cursor.advance()
                        mk.give(launcher, tile, owns=tq(*Y) + tq(*UP) + tq(*STATE) + tq(*STATE_INP))
                        task.__exit__(None, None, None)

                    if peel_cg1_first_chunk:
                        raw_stage = raw_cursor.stage
                        ready_stage = raw_ready_cursor.stage
                        ready_phase = raw_ready_cursor.phase
                        task = chunk_task(0, True)
                        if use_initial_state:
                            stage_y(txl.bool(True), raw_stage, ready_stage, ready_phase, True)
                        else:
                            stage_y(txl.bool(False), raw_stage, ready_stage, ready_phase, False)
                        stage_u(not use_initial_state)
                        chunk_end(task, use_initial_state)
                        raw_cursor.advance()
                        raw_ready_cursor.advance()
                        recurrent_chunks = num_chunks - 1
                        first_recurrent_chunk = 1
                    else:
                        recurrent_chunks = num_chunks
                        first_recurrent_chunk = 0

                    with txl.serial(recurrent_chunks, unroll=False) as recurrent_chunk:
                        local_chunk = recurrent_chunk + first_recurrent_chunk
                        serial = serial_base + local_chunk
                        raw_stage = raw_cursor.stage
                        ready_stage = raw_ready_cursor.stage
                        ready_phase = raw_ready_cursor.phase
                        task = chunk_task(local_chunk, False if peel_cg1_first_chunk else local_chunk == 0)

                        def stage_recurrent_prefix():
                            do_checkpoint = txl.local_scalar("bool", init=txl.bool(False))
                            cp_stage = txl.local_scalar("int32", init=txl.int32(0))
                            if checkpoints:
                                txl.assign(
                                    do_checkpoint,
                                    txl.And(checkpoint_mod == 0, cstart + local_chunk >= wstart),
                                )
                                txl.assign(checkpoint_mod, checkpoint_mod + 1)
                                with txl.if_(checkpoint_mod == checkpoint_chunks), txl.then_():
                                    txl.assign(checkpoint_mod, txl.int32(0))

                            # Eight x16 reads feed only the packed state operand.
                            state_values = txl.alloc_local((8, 16), "float32")
                            for key_block in range(8):
                                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x16.b32"](
                                    *[state_values[key_block, i] for i in range(16)],
                                    txl.cast(
                                        tmem_col
                                        + key_block * 16
                                        + txl.shift_left(row_id, txl.int32(16)),
                                        "uint32",
                                    ),
                                )
                            for key_block in range(8):
                                packed = txl.alloc_local((8,), "uint32")
                                for column in range(8):
                                    source_pair = column ^ 4
                                    txl.assign(
                                        packed[column],
                                        _pack_io_pair(
                                            state_values[key_block, source_pair * 2],
                                            state_values[key_block, source_pair * 2 + 1],
                                            io_dtype,
                                        ),
                                    )
                                txl.ptx["tcgen05.st.sync.aligned.32x32b.x8.b32"](
                                    txl.cast(
                                        tmem_col
                                        + 128
                                        + key_block * 8
                                        + txl.shift_left(tmem_row, txl.int32(16)),
                                        "uint32",
                                    ),
                                    *[packed[i] for i in range(8)],
                                )
                            txl.ptx.tcgen05.wait__st.sync.aligned()
                            # The state loads completed before STATE goes on (records/cudnn_sm100_gdn2_recompute_f16/plan.md, change 1).
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            mk.give(links["state_inp_ready"], 0, at=(0,),
                                    owns=tq(*STATE_INP) + (() if checkpoints else tq(*STATE)))

                            if checkpoints:
                                # The source waits for the checkpoint slot only
                                # after publishing state_inp, then deliberately
                                # re-reads four x32 state fragments.
                                with txl.if_(do_checkpoint), txl.then_():
                                    txl.ptx.mov.b32(cp_stage, checkpoint_done.stage)
                                    mk.take(links["ckpt_done"], cp_stage, at=(cp_stage, checkpoint_done.phase),
                                            owns=ckpt_staging(cp_stage))
                                    checkpoint_done.advance()
                                    for key_base in range(4):
                                        checkpoint_values = txl.alloc_local((32,), "float32")
                                        txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                                            *[checkpoint_values[i] for i in range(32)],
                                            txl.cast(
                                                tmem_col
                                                + key_base * 32
                                                + txl.shift_left(row_id, txl.int32(16)),
                                                "uint32",
                                            ),
                                        )
                                        for group8 in range(4):
                                            cp_words = txl.alloc_local((4,), "uint32")
                                            for pair in range(4):
                                                txl.assign(
                                                    cp_words[pair],
                                                    _pack_io_pair(
                                                        checkpoint_values[group8 * 8 + pair * 2],
                                                        checkpoint_values[
                                                            group8 * 8 + pair * 2 + 1
                                                        ],
                                                        io_dtype,
                                                    ),
                                                )
                                            dk = key_base * 32 + group8 * 8
                                            cp_element = (
                                                (dk // 64) * 8192
                                                + value_dim * 64
                                                + _swizzle_xor_128b(value_dim, dk % 64, 2)
                                            )
                                            txl.ptx.st.shared.v4.b32(
                                                arena.ptr_to(
                                                    [
                                                        checkpoint_base
                                                        + cp_stage * 32768
                                                        + cp_element * 2
                                                    ]
                                                ),
                                                cp_words[0],
                                                cp_words[1],
                                                cp_words[2],
                                                cp_words[3],
                                            )
                                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                                # The checkpoint's state loads completed (records/cudnn_sm100_gdn2_recompute_f16/plan.md, change 1).
                                txl.ptx.tcgen05.fence__before_thread_sync()
                                mk.give(links["state_read"], 0, at=(0,), owns=tq(*STATE))
                                with txl.if_(do_checkpoint), txl.then_():
                                    txl.ptx.fence.proxy.async_.shared__cta()
                                    mk.give(links["ckpt_ready"], cp_stage, at=(cp_stage,),
                                            owns=ckpt_staging(cp_stage))

                        if peel_cg1_first_chunk:
                            stage_recurrent_prefix()
                            stage_y(txl.bool(True), raw_stage, ready_stage, ready_phase, True)
                            state_when = True
                        else:
                            with txl.if_(local_chunk > 0), txl.then_():
                                stage_recurrent_prefix()
                            have_state = txl.bool(True) if use_initial_state else local_chunk > 0
                            state_when = True if use_initial_state else have_state
                            stage_y(have_state, raw_stage, ready_stage, ready_phase, state_when)
                        stage_u(False if use_initial_state or peel_cg1_first_chunk else local_chunk == 0)
                        chunk_end(task, state_when)
                        raw_cursor.advance()
                        raw_ready_cursor.advance()

                    if store_final_state:
                        with txl.if_(wend == sequence_chunks), txl.then_(), mk.task("store_final_state", tile):
                            mk.take(launcher, tile, owns=tq(*STATE)
                                    + (W(final_state[state_block : state_block + 16384]),))
                            for key_block in range(4):
                                values = txl.alloc_local((32,), "float32")
                                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                                    *[values[i] for i in range(32)],
                                    txl.cast(
                                        tmem_col
                                        + key_block * 32
                                        + txl.shift_left(row_id, txl.int32(16)),
                                        "uint32",
                                    ),
                                )
                                if state_dtype == "float32":
                                    for vector in range(8):
                                        key = vector * 4
                                        txl.ptx.st.global_.v4.f32(
                                            final_state.ptr_to(
                                                [state_index + key_block * 32 + key]
                                            ),
                                            values[key],
                                            values[key + 1],
                                            values[key + 2],
                                            values[key + 3],
                                        )
                                else:
                                    for vector in range(4):
                                        key = vector * 8
                                        words = txl.alloc_local((4,), "uint32")
                                        for pair in range(4):
                                            txl.assign(
                                                words[pair],
                                                _pack_io_pair(
                                                    values[key + pair * 2],
                                                    values[key + pair * 2 + 1],
                                                    "bfloat16",
                                                ),
                                            )
                                        txl.ptx.st.global_.v4.b32(
                                            final_state.ptr_to(
                                                [state_index + key_block * 32 + key]
                                            ),
                                            words[0],
                                            words[1],
                                            words[2],
                                            words[3],
                                        )
                            # The final-state loads completed before STATE goes on (records/cudnn_sm100_gdn2_recompute_f16/plan.md, change 1).
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            mk.give(launcher, tile, owns=tq(*STATE))
                if store_final_state:
                    with txl.if_(sequence_length == 0), txl.then_(), mk.task("copy_final_state", tile):
                        mk.take(launcher, tile, owns=(W(final_state[state_block : state_block + 16384]),) + (
                            (R(initial_state[state_block : state_block + 16384]),) if use_initial_state else ()))
                        for key in range(128):
                            value = txl.local_scalar("float32", init=txl.float32(0.0))
                            if use_initial_state:
                                txl.assign(
                                    value,
                                    _load_state_value(
                                        initial_state, state_index + key, state_dtype
                                    ),
                                )
                            _store_state_value(final_state, state_index + key, value, state_dtype)

                txl.assign(serial_base, serial_base + num_chunks)
                sched_consume(sched_consumer, tile)
            # CG1's observations of the TCGEN warp's commits and its own TMEM loads, before the deallocation
            # (records/cudnn_sm100_gdn2_recompute_f16/plan.md, change 1).
            txl.ptx.tcgen05.fence__before_thread_sync()
            _arrive_barrier(arena, protocol[17][0])

    return main


def get_kernel(*, backend_config=None, **config):
    """Return the source-ordered prologue and persistent main kernels."""
    config = _normalized_config(config, backend_config=backend_config)
    num_ctas = int(config["num_sms"])
    checkpoints = int(config["checkpoint_every_n_tokens"]) > 0
    prologue = _make_prologue(
        run_order=True,
        order_generate=bool(config["order_generate"]),
        dynamic_scheduler=True,
        n_heads_out=int(config["heads"]),
        checkpoints=checkpoints,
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
        checkpoints=checkpoints,
        peel_cg1_first_chunk=True,
        l2norm=bool(config["l2norm"]),
        safe_gate=bool(config["safe_gate"]),
        gate_scale_log2=float(config["gate_lower_bound"]) * _LOG2_E,
        beta_sigmoid=bool(config["beta_sigmoid"]),
        dynamic_scheduler=bool(config["dynamic_scheduler"]),
        k_ratio=int(config["heads"]) // int(config["k_heads"]),
        v_ratio=int(config["heads"]) // int(config["v_heads"]),
        n_heads_out=int(config["heads"]),
        full_tiles=all(length % _BT == 0 for length in config["seq_lens"]),
        backend_config=backend_config,
    )
    return [prologue.func, main.func]
