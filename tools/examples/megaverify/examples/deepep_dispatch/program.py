# This file is a TIRx port of code from DeepEP
# (https://github.com/deepseek-ai/DeepEP @ 01dc3aa), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""DeepEP dispatch (original.py) decomposed into Tasks. records/deepep_dispatch/plan.md: why.

Dispatch kernel (the notify warps run Residual code):
  send (dispatch warp, token)   the warp's metadata, the slot's drain and its store to the destination window
  load (dispatch warp, token)   the elected lane's TMA load of the token's hidden bytes; gives `loaded`
Copy epilogue:
  load (warp, token)            the slot's drain and the elected lane's TMA load of the received slot
  copy (warp, token)            the received token's outputs: top-k indices, hidden bytes, weights, source metadata
"""

from typing import Any

import tirx_kernels.tirx_lite as txl
from tvm_tirx.ir.type import PrimType, PtrType

from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import R, W

from tirx_kernels.ported.deepep.dispatch import (
    _BULK_G2S_CHAIN,
    _BULK_S2G_CHAIN,
    _EVICT_FIRST,
    _EVICT_NORMAL,
    HIDDEN_BYTES,
    NOTIFY_SMEM_BYTES,
    NUM_EXPERTS,
    NUM_NOTIFY_THREADS,
    NUM_NOTIFY_WARPS,
    NUM_RANKS,
    NUM_TOPK,
    SMEM_TOTAL,
    TIMEOUT_CYCLES,
    TOKEN_BYTES_GMEM,
    TOKEN_BYTES_SMEM,
    WS_BARRIER_COUNTER,
    WS_BARRIER_SIGNAL,
    WS_COUNT_RECV,
    WS_NOTIFY_REDUCTION,
    WS_SENDER_COUNTER,
    _device_num_sms,
    _gptr,
    _ld_acquire_sys_s32,
    _ld_shared_f32,
    _ld_shared_s32,
    _ld_volatile_s64,
    _ld_volatile_u64,
    _peer_u64,
    _shfl_idx,
    _st_shared_f32,
    _st_shared_s32,
    _warp_inclusive_sum,
)
from tirx_kernels.ported.deepep.utils._buffer import get_theoretical_num_sms


class _Bar(txl.TMABar):
    """The source's per-warp TMA barrier words (`tma_mbar`) as the Mbarrier contract names them: the shared pool
    viewed as 64-bit words, a stage being a word index. No instruction; the wait is the source's
    (`mbarrier_wait(tma_mbar, phase)`)."""

    def __init__(self, buf, depth):
        self.buf, self.depth = buf, depth
        self._remote_cta_id, self.phase_offset, self.leader = None, 0, None

    def _wait(self, stage, phase):
        txl.cuda.mbarrier_wait(self.buf.ptr_to([stage]), phase)


def _bytes(base_u64, size):
    """``size`` global bytes at the address ``base_u64`` (markers only)."""
    return txl.decl_tensor((size,), "uint8", data=txl.reinterpret(base_u64, ty=PtrType(PrimType("uint8"))))


# ---------------------------------------------------------------------------
# Kernel 1: dispatch_impl
# ---------------------------------------------------------------------------


def _build_dispatch_kernel(
    num_sms: int,
    num_max_tokens_per_rank: int,
    expert_alignment: int,
    num_ranks: int,
    *,
    backend_config=None,
) -> Any:
    """`dispatch_impl` for the direct single-domain path (frozen sketch kernel 1)."""

    # Rank-count-dependent constants, closure-specialized per world size. The
    # workspace byte offsets stay sized for 8 ranks, which is the worst case.
    NUM_RANKS = num_ranks
    EXPERTS_PER_RANK = NUM_EXPERTS // num_ranks
    NUM_COUNT_SLOTS = NUM_RANKS + NUM_EXPERTS

    num_dispatch_warps = min((SMEM_TOTAL - NOTIFY_SMEM_BYTES) // TOKEN_BYTES_SMEM, 28)
    num_threads = (NUM_NOTIFY_WARPS + num_dispatch_warps) * 32
    cluster = 2 - num_sms % 2
    recv_region_bytes_per_rank = num_max_tokens_per_rank * TOKEN_BYTES_GMEM

    @txl.kernel()
    def deepep_dispatch(
        x: txl.Tensor((txl.int64(),), "uint8"),
        topk_idx: txl.Tensor((txl.int64(),), "int64"),
        topk_weights: txl.Tensor((txl.int64(),), "float32"),
        copied_topk_idx: txl.Tensor((txl.int64(),), "int64"),
        psum_rank: txl.Tensor((NUM_RANKS,), "int32"),
        psum_expert: txl.Tensor((EXPERTS_PER_RANK + 1,), "int32"),
        num_unaligned: txl.Tensor((EXPERTS_PER_RANK,), "int32"),
        dst_slot_idx: txl.Tensor((txl.int64(),), "int32"),
        peer_ws_ptrs: txl.Tensor((NUM_RANKS,), "int64"),
        peer_buf_ptrs: txl.Tensor((NUM_RANKS,), "int64"),
        workspace_addr: "int64",
        buffer_addr: "int64",
        num_tokens: "int32",
        rank_idx: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=num_sms,
                block=num_threads // 32 * 32,
                cluster=(cluster,) if cluster > 1 else None,
                cooperative=True,
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        smem = txl.smem_pool().alloc([SMEM_TOTAL], "uint8")

        sm_idx = txl.cta_id()
        if cluster > 1:
            pass
        thread_idx = txl.thread_id()
        lane = txl.lane_id()

        # --- scalar helpers (module level: _gptr/_peer_u64/_ld_*/_shfl_idx) -
        ws_u64 = txl.cast(workspace_addr, "uint64")

        launch = mk.link()
        loaded = mk.link(mk.contracts.Mbarrier, _Bar(smem.view("uint64"), SMEM_TOTAL // 8))
        stored = mk.link(mk.contracts.BulkGroup)
        handed = mk.link(mk.contracts.WarpSync)

        # warp-uniform warp index (ptx.cuh: get_warp_idx)
        warp_u32 = txl.alloc_local([1], "uint32")
        _shfl_idx(warp_u32[0], thread_idx // 32, 0)
        warp = txl.cast(warp_u32[0], "int32")

        # --- NVLink barrier (comm.cuh:88-129), SM 0 only --------------------
        def nvlink_barrier(tag):
            with txl.if_(sm_idx == 0), txl.then_():
                counter_ptr = _gptr(ws_u64, WS_BARRIER_COUNTER)
                cnt = txl.alloc_local([1], "uint64")
                _ld_volatile_u64(cnt[0], counter_ptr)
                status = txl.cast(txl.bitwise_and(cnt[0], txl.uint64(3)), "int32")
                phase = txl.bitwise_and(status, 1)
                sign = status // 2
                with txl.if_(thread_idx < NUM_RANKS), txl.then_():
                    delta = txl.Select(sign == 0, txl.int32(1), txl.int32(-1))
                    txl.ptx.red.release.sys.global_.add.s32(
                        _gptr(_peer_u64(peer_ws_ptrs, thread_idx), WS_BARRIER_SIGNAL + phase * 4),
                        delta,
                    )
                # comm.cuh:107 __syncthreads (SM 0's CTA only)
                txl.ptx.bar.sync(txl.uint32(0), txl.uint32(num_threads))
                with txl.if_(thread_idx == 0), txl.then_():
                    old = txl.alloc_local([1], "uint64")
                    txl.ptx.atom.global_.add.u64(old[0], counter_ptr, txl.uint64(1))
                    target = txl.Select(sign == 0, txl.int32(NUM_RANKS), txl.int32(0))
                    sig = txl.alloc_local([1], "int32")
                    sig_ptr = _gptr(ws_u64, WS_BARRIER_SIGNAL + phase * 4)
                    _ld_acquire_sys_s32(sig[0], sig_ptr)
                    start_clock = txl.local_scalar("uint64", init=txl.cuda.clock64())
                    with txl.while_(sig[0] != target):
                        with (
                            txl.if_(txl.cuda.clock64() - start_clock >= txl.uint64(TIMEOUT_CYCLES)),
                            txl.then_(),
                        ):
                            txl.cuda.printf(
                                "DeepEP NVLink barrier timeout, tag: %d, nvl: %d, "
                                "signal: %d, phase: %d, target: %d\n",
                                txl.int32(tag),
                                rank_idx,
                                sig[0],
                                phase,
                                target,
                            )
                            txl.cuda.trap_when_assert_failed(False)
                        _ld_acquire_sys_s32(sig[0], sig_ptr)

        # -------------------------------------------------------------------
        # Entry NVLink barrier (tag0) + end grid sync (dispatch.cuh:73-76)
        # -------------------------------------------------------------------
        # Reset the atomic sender counters up front. Every CTA allocates only
        # after the following native grid sync, which is gated behind this
        # store on SM 0.
        with txl.if_(txl.And(sm_idx == 0, thread_idx < NUM_RANKS)), txl.then_():
            # Port: a strong store (records/deepep_dispatch/plan.md, difference 2).
            txl.ptx.st.relaxed.gpu.global_.s32(_gptr(ws_u64, WS_SENDER_COUNTER + thread_idx * 4), txl.int32(0))
        nvlink_barrier(2)
        txl.cuda.grid_sync()

        with txl.if_(warp < NUM_NOTIFY_WARPS):
            with txl.then_():
                # =================================================================
                # NOTIFY ROLE: warps 0..3 (dispatch.cuh:79-258)
                # =================================================================
                rank_expert_count = smem.view("int32")

                # Clean initial counts (dispatch.cuh:87-89)
                with txl.serial(0, 3) as i:
                    _st_shared_s32(
                        rank_expert_count, i * NUM_NOTIFY_THREADS + thread_idx, txl.int32(0)
                    )
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NUM_NOTIFY_THREADS))

                # Per-token counting (dispatch.cuh:94-107)
                atom_dst = txl.alloc_local([1], "int32")
                global_warp_idx = warp * num_sms + sm_idx
                notify_stride = NUM_NOTIFY_WARPS * num_sms
                notify_trips = txl.max(
                    txl.int32(0),
                    (num_tokens - global_warp_idx + notify_stride - 1) // notify_stride,
                )
                with txl.serial(0, notify_trips) as notify_it:
                    i = global_warp_idx + notify_it * notify_stride
                    e64 = txl.alloc_local([1], "int64")
                    txl.assign(e64[0], txl.int64(-1))
                    with txl.if_(lane < NUM_TOPK), txl.then_():
                        txl.ptx["ld.global.nc.s64"](e64[0], topk_idx.ptr_to([i * NUM_TOPK + lane]))
                    dst_expert = txl.cast(e64[0], "int32")
                    with txl.if_(dst_expert >= 0), txl.then_():
                        txl.ptx.atom.shared.add.s32(
                            atom_dst[0],
                            rank_expert_count.ptr_to([NUM_RANKS + dst_expert]),
                            txl.int32(1),
                        )
                    dst_rank = txl.Select(dst_expert >= 0, dst_expert // EXPERTS_PER_RANK, -1)
                    match_mask = txl.alloc_local([1], "uint32")
                    txl.ptx.match.any.sync.b32(match_mask[0], dst_rank, txl.uint32(0xFFFFFFFF))
                    master = txl.alloc_local([1], "uint32")
                    txl.ptx.bfind.u32(master[0], match_mask[0])
                    with (
                        txl.if_(txl.And(txl.cast(master[0], "int32") == lane, dst_rank >= 0)),
                        txl.then_(),
                    ):
                        txl.ptx.atom.shared.add.s32(
                            atom_dst[0], rank_expert_count.ptr_to([dst_rank]), txl.int32(1)
                        )
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NUM_NOTIFY_THREADS))

                # Full-grid reduction into workspace (dispatch.cuh:111-115)
                with txl.serial(
                    0, (NUM_COUNT_SLOTS - thread_idx + NUM_NOTIFY_THREADS - 1) // NUM_NOTIFY_THREADS
                ) as _it:
                    i = thread_idx + _it * NUM_NOTIFY_THREADS
                    txl.ptx.red.gpu.global_.add.u64(
                        _gptr(ws_u64, WS_NOTIFY_REDUCTION + i * 8),
                        (txl.uint64(1) << txl.uint64(32))
                        | txl.cast(
                            txl.cast(_ld_shared_s32(rank_expert_count, i), "uint32"), "uint64"
                        ),
                    )

                with txl.if_(sm_idx == 0), txl.then_():
                    # Wait all SMs, decode, clean (dispatch.cuh:121-147)
                    with txl.serial(
                        0,
                        (NUM_COUNT_SLOTS - thread_idx + NUM_NOTIFY_THREADS - 1)
                        // NUM_NOTIFY_THREADS,
                    ) as _it:
                        i = thread_idx + _it * NUM_NOTIFY_THREADS
                        status = txl.alloc_local([1], "uint64")
                        _ld_volatile_u64(status[0], _gptr(ws_u64, WS_NOTIFY_REDUCTION + i * 8))
                        start_clock = txl.local_scalar("uint64", init=txl.cuda.clock64())
                        with txl.while_(
                            txl.cast(status[0] >> txl.uint64(32), "int64") != txl.int64(num_sms)
                        ):
                            with (
                                txl.if_(
                                    txl.cuda.clock64() - start_clock >= txl.uint64(TIMEOUT_CYCLES)
                                ),
                                txl.then_(),
                            ):
                                txl.cuda.printf(
                                    "DeepEP notify (GPU reduction) timeout, rank: %d, "
                                    "thread: %d, status: %d\n",
                                    rank_idx,
                                    thread_idx,
                                    txl.cast(status[0], "int32"),
                                )
                                txl.cuda.trap_when_assert_failed(False)
                            _ld_volatile_u64(status[0], _gptr(ws_u64, WS_NOTIFY_REDUCTION + i * 8))
                        total = txl.cast(
                            txl.bitwise_and(status[0], txl.uint64(0xFFFFFFFF)), "int64"
                        )
                        encoded = txl.cast(-total - 1, "int32")
                        _st_shared_s32(rank_expert_count, i, encoded)
                        # Port: a strong store (records/deepep_dispatch/plan.md, difference 1).
                        txl.ptx.st.relaxed.gpu.global_.u64(
                            _gptr(ws_u64, WS_NOTIFY_REDUCTION + i * 8), txl.uint64(0)
                        )
                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NUM_NOTIFY_THREADS))

                    # Publish rank counters to every peer (dispatch.cuh:152-158)
                    with txl.serial(
                        0, (NUM_RANKS - thread_idx + NUM_NOTIFY_THREADS - 1) // NUM_NOTIFY_THREADS
                    ) as _it:
                        i = thread_idx + _it * NUM_NOTIFY_THREADS
                        txl.ptx.st.relaxed.sys.global_.u64(
                            _gptr(_peer_u64(peer_ws_ptrs, i), WS_COUNT_RECV + rank_idx * 8),
                            txl.cast(_ld_shared_s32(rank_expert_count, i), "uint64"),
                        )
                    txl.cuda.warp_sync()

                    # Publish per-expert counters (dispatch.cuh:162-170)
                    with txl.serial(
                        0, (NUM_EXPERTS - thread_idx + NUM_NOTIFY_THREADS - 1) // NUM_NOTIFY_THREADS
                    ) as _it:
                        i = thread_idx + _it * NUM_NOTIFY_THREADS
                        idx = EXPERTS_PER_RANK * rank_idx + i % EXPERTS_PER_RANK
                        txl.ptx.st.relaxed.sys.global_.u64(
                            _gptr(
                                _peer_u64(peer_ws_ptrs, i // EXPERTS_PER_RANK),
                                WS_COUNT_RECV + NUM_RANKS * 8 + idx * 8,
                            ),
                            txl.cast(_ld_shared_s32(rank_expert_count, NUM_RANKS + i), "uint64"),
                        )
                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NUM_NOTIFY_THREADS))

                    # Wait for every peer's counts; consume and clean (dispatch.cuh:184-201)
                    start_clock = txl.local_scalar("uint64", init=txl.cuda.clock64())
                    with txl.serial(
                        0,
                        (NUM_COUNT_SLOTS - thread_idx + NUM_NOTIFY_THREADS - 1)
                        // NUM_NOTIFY_THREADS,
                    ) as _it:
                        i = thread_idx + _it * NUM_NOTIFY_THREADS
                        count = txl.alloc_local([1], "int64")
                        _ld_volatile_s64(count[0], _gptr(ws_u64, WS_COUNT_RECV + i * 8))
                        decoded = txl.local_scalar("int64", init=-count[0] - 1)
                        with txl.while_(decoded < 0):
                            with (
                                txl.if_(
                                    txl.cuda.clock64() - start_clock >= txl.uint64(TIMEOUT_CYCLES)
                                ),
                                txl.then_(),
                            ):
                                txl.cuda.printf(
                                    "DeepEP notify timeout, rank: %d, thread: %d, count: %d\n",
                                    rank_idx,
                                    i,
                                    txl.cast(count[0], "int32"),
                                )
                                txl.cuda.trap_when_assert_failed(False)
                            txl.ptx.ld.volatile.global_.s64(
                                count[0], _gptr(ws_u64, WS_COUNT_RECV + i * 8)
                            )
                            txl.assign(decoded, -count[0] - 1)
                        txl.ptx.st.global_.u64(_gptr(ws_u64, WS_COUNT_RECV + i * 8), txl.uint64(0))
                        _st_shared_s32(rank_expert_count, i, txl.cast(decoded, "int32"))
                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NUM_NOTIFY_THREADS))

                    # Per-expert reduce across source ranks + align (dispatch.cuh:205-220)
                    with txl.serial(
                        0,
                        (EXPERTS_PER_RANK - thread_idx + NUM_NOTIFY_THREADS - 1)
                        // NUM_NOTIFY_THREADS,
                    ) as _it:
                        i = thread_idx + _it * NUM_NOTIFY_THREADS
                        total = txl.alloc_local([1], "int32")
                        txl.assign(total[0], 0)
                        with txl.serial(0, NUM_RANKS) as j:
                            txl.assign(
                                total[0],
                                total[0]
                                + _ld_shared_s32(
                                    rank_expert_count, NUM_RANKS + j * EXPERTS_PER_RANK + i
                                ),
                            )
                        txl.ptx.st.global_.s32(num_unaligned.ptr_to([i]), total[0])
                        _st_shared_s32(
                            rank_expert_count,
                            NUM_RANKS + i,
                            ((total[0] + expert_alignment - 1) // expert_alignment)
                            * expert_alignment,
                        )
                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NUM_NOTIFY_THREADS))

                    # (kDoCPUSync=false: host-workspace write compiled out)

                    # Prefix sums, one warp each (dispatch.cuh:234-257)
                    with txl.if_(warp == 0), txl.then_():
                        # Inclusive prefix over 8 rank counts -> psum_rank[0:8)
                        value = txl.alloc_local([1], "int32")
                        txl.assign(value[0], 0)
                        with txl.if_(lane < NUM_RANKS), txl.then_():
                            txl.assign(value[0], _ld_shared_s32(rank_expert_count, lane))
                        scan = _warp_inclusive_sum(value[0], lane)
                        with txl.if_(lane < NUM_RANKS), txl.then_():
                            txl.ptx.st.global_.s32(psum_rank.ptr_to([lane]), scan)
                    with txl.if_(warp == 1), txl.then_():
                        # Exclusive prefix over the expert counts -> psum_expert[0:EPR+1)
                        psum = txl.alloc_local([1], "int32")
                        txl.assign(psum[0], 0)
                        with txl.serial(0, (EXPERTS_PER_RANK + 1 + 31) // 32) as it:
                            idx = it * 32 + lane
                            value = txl.alloc_local([1], "int32")
                            txl.assign(value[0], 0)
                            with txl.if_(txl.And(idx >= 1, idx - 1 < EXPERTS_PER_RANK)), txl.then_():
                                txl.assign(
                                    value[0], _ld_shared_s32(rank_expert_count, NUM_RANKS + idx - 1)
                                )
                            scan = psum[0] + _warp_inclusive_sum(value[0], lane)
                            with txl.if_(idx < EXPERTS_PER_RANK + 1), txl.then_():
                                txl.ptx.st.global_.s32(psum_expert.ptr_to([idx]), scan)
                            carry = txl.alloc_local([1], "uint32")
                            _shfl_idx(carry[0], scan, 31)
                            txl.assign(psum[0], txl.cast(carry[0], "int32"))
            with txl.else_():
                # =================================================================
                # DISPATCH ROLE: one channel per warp (dispatch.cuh:259-394)
                # =================================================================
                dispatch_warp_idx = warp - NUM_NOTIFY_WARPS
                tok_off = NOTIFY_SMEM_BYTES + dispatch_warp_idx * TOKEN_BYTES_SMEM
                smem_i32 = smem.view("int32")
                smem_f32 = smem.view("float32")
                tma_topk_idx_base = (tok_off + 14336) // 4
                tma_topk_w_base = (tok_off + 14360) // 4
                tma_src_idx_base = (tok_off + 14384) // 4
                tma_mbar = smem.view("uint64").ptr_to([(tok_off + 14432) // 8])

                phase = txl.alloc_local([1], "uint32")
                txl.assign(phase[0], txl.uint32(0))
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    txl.ptx.mbarrier.init.shared.b64(tma_mbar, txl.uint32(1))
                    txl.ptx.fence.mbarrier_init.release.cluster()
                txl.cuda.warp_sync()

                slot_bytes = TOKEN_BYTES_GMEM
                hidden = W(smem[tok_off : tok_off + HIDDEN_BYTES])

                # Where this lane returned the slot after the previous token (records/deepep_dispatch/plan.md, Tasks): 2 its bulk group, 1 the
                # launch, 0 nowhere. Before the first token, lane 0 takes it from the launch.
                held = txl.alloc_local([1], "int32")
                txl.assign(held[0], txl.Select(lane == 0, 1, 0))
                # Whether the previous token was stored (by some lane): its group is then drained with a take.
                drains = txl.alloc_local([1], "int32")
                txl.assign(drains[0], 0)

                def holding(way):
                    return W(smem[tok_off : tok_off + txl.Select(held[0] == way, slot_bytes, 0)])

                token_start = dispatch_warp_idx * num_sms + sm_idx
                token_stride = num_dispatch_warps * num_sms
                token_trips = txl.max(
                    txl.int32(0), (num_tokens - token_start + token_stride - 1) // token_stride
                )
                with txl.serial(0, token_trips) as token_it:
                    token_idx = token_start + token_it * token_stride
                    # Drain prior TMA stores' SMEM reads before reusing the slot.
                    # Deliberate relaxation vs dispatch.cuh:284 (full wait_group 0):
                    # `.read` only waits for the TMA engine to finish reading the
                    # SMEM source, letting the previous NVLink store overlap the
                    # next token's load. Peer visibility is unaffected — the exit
                    # path still does a full commit+wait_group(0) before the
                    # tag1 grid/NVLink barriers.
                    with mk.task("send", (dispatch_warp_idx, token_idx)):
                        with txl.if_(drains[0] != 0):
                            with txl.then_():
                                mk.take(stored, token_idx - token_stride, at=(0, "read"), owns=holding(2))
                                mk.take(launch, 1, owns=holding(1))
                            with txl.else_():
                                # The warp's first token, or a token after one nobody stored: no store to drain
                                # (records/deepep_dispatch/plan.md, difference 4).
                                txl.ptx.cp.async_.bulk.wait_group.read(0)
                                mk.take(launch, 1, owns=holding(1))
                        mk.give(handed, token_idx,
                                owns=W(smem[tok_off : tok_off + txl.Select(held[0] != 0, HIDDEN_BYTES, 0)]))
                    txl.cuda.warp_sync()

                    # TMA-load the token's hidden bytes into SMEM (dispatch.cuh:288-291)
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        with mk.task("load", (dispatch_warp_idx, token_idx)):
                            mk.take(handed, token_idx, owns=hidden)
                            # The TMA's read-only source stays with this task.
                            mk.take(launch, 2, owns=R(x[token_idx * HIDDEN_BYTES : (token_idx + 1) * HIDDEN_BYTES]))
                            txl.ptx[_BULK_G2S_CHAIN](
                                smem.ptr_to([tok_off]),
                                x.ptr_to([token_idx * HIDDEN_BYTES]),
                                txl.uint32(HIDDEN_BYTES),
                                tma_mbar,
                                txl.uint64(_EVICT_FIRST),
                            )
                    txl.cuda.warp_sync()

                    # Load top-k into registers and SMEM metadata (dispatch.cuh:317-326)
                    stored_dst_rank = txl.alloc_local([1], "int32")
                    txl.assign(stored_dst_rank[0], -1)
                    with txl.if_(lane < NUM_TOPK), txl.then_(), mk.task("send", (dispatch_warp_idx, token_idx)):
                        k = token_idx * NUM_TOPK + lane
                        routing = (R(topk_idx[k : k + 1]), R(topk_weights[k : k + 1]), W(copied_topk_idx[k : k + 1]))
                        mk.take(launch, 3, owns=routing)
                        raw = txl.alloc_local([1], "int64")
                        txl.ptx["ld.global.nc.s64"](
                            raw[0], topk_idx.ptr_to([token_idx * NUM_TOPK + lane])
                        )
                        dst_expert = txl.cast(raw[0], "int32")
                        txl.assign(
                            stored_dst_rank[0],
                            txl.Select(dst_expert >= 0, dst_expert // EXPERTS_PER_RANK, -1),
                        )
                        _st_shared_s32(smem_i32, tma_topk_idx_base + lane, dst_expert)
                        w = txl.alloc_local([1], "float32")
                        txl.ptx["ld.global.nc.f32"](
                            w[0], topk_weights.ptr_to([token_idx * NUM_TOPK + lane])
                        )
                        _st_shared_f32(smem_f32, tma_topk_w_base + lane, w[0])
                        txl.ptx.st.global_.s64(
                            copied_topk_idx.ptr_to([token_idx * NUM_TOPK + lane]), raw[0]
                        )
                        mk.give(launch, 3, owns=routing)
                    txl.cuda.warp_sync()

                    # Source metadata; last SMEM write before the fence (dispatch.cuh:331-333)
                    with mk.task("send", (dispatch_warp_idx, token_idx)):
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            _st_shared_s32(
                                smem_i32,
                                tma_src_idx_base,
                                rank_idx * num_max_tokens_per_rank + token_idx,
                            )
                        txl.ptx.fence.proxy.async_.shared__cta()
                    txl.cuda.warp_sync()

                    # Deduplicate destination ranks and allocate slots (dispatch.cuh:337-351)
                    stored_slot = txl.alloc_local([1], "int32")
                    txl.assign(stored_slot[0], -1)
                    match_mask = txl.alloc_local([1], "uint32")
                    txl.ptx.match.any.sync.b32(
                        match_mask[0], stored_dst_rank[0], txl.uint32(0xFFFFFFFF)
                    )
                    master = txl.alloc_local([1], "uint32")
                    txl.ptx.bfind.u32(master[0], match_mask[0])
                    with (
                        txl.if_(
                            txl.And(txl.cast(master[0], "int32") == lane, stored_dst_rank[0] >= 0)
                        ),
                        txl.then_(),
                    ):
                        txl.ptx.atom.global_.add.s32(
                            stored_slot[0],
                            _gptr(ws_u64, WS_SENDER_COUNTER + stored_dst_rank[0] * 4),
                            txl.int32(1),
                        )
                    with txl.if_(lane < NUM_TOPK), txl.then_(), mk.task("send", (dispatch_warp_idx, token_idx)):
                        slot_idx = W(dst_slot_idx[token_idx * NUM_TOPK + lane : token_idx * NUM_TOPK + lane + 1])
                        mk.take(launch, 4, owns=slot_idx)
                        txl.ptx.st.global_.s32(
                            dst_slot_idx.ptr_to([token_idx * NUM_TOPK + lane]),
                            txl.Select(
                                stored_slot[0] >= 0,
                                rank_idx * num_max_tokens_per_rank + stored_slot[0],
                                -1,
                            ),
                        )
                        mk.give(launch, 4, owns=slot_idx)
                    txl.cuda.warp_sync()

                    # Publish expected bytes and wait TMA load arrival (dispatch.cuh:356-359)
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        at = ((tok_off + 14432) // 8, phase[0])
                        with mk.task("load", (dispatch_warp_idx, token_idx)):
                            mk.give(loaded, token_idx, at=at, owns=hidden, completion="target", tx=HIDDEN_BYTES)
                        with mk.task("send", (dispatch_warp_idx, token_idx)):
                            mk.take(loaded, token_idx, at=at, owns=hidden)
                            txl.assign(phase[0], phase[0] ^ txl.uint32(1))
                    txl.cuda.warp_sync()

                    # TMA-store the whole token slot to the destination rank (dispatch.cuh:372-379)
                    with mk.task("send", (dispatch_warp_idx, token_idx)):
                        with txl.if_(stored_slot[0] >= 0), txl.then_():
                            peer_entry = R(peer_buf_ptrs[stored_dst_rank[0] : stored_dst_rank[0] + 1])
                            mk.take(launch, 6, owns=peer_entry)
                            peer = _peer_u64(peer_buf_ptrs, stored_dst_rank[0])
                            mk.give(launch, 6, owns=peer_entry)
                            # The token's slot in the destination window: written once, it stays with this task (the
                            # exit's full wait retires the store).
                            target = peer + txl.cast(
                                rank_idx * recv_region_bytes_per_rank + stored_slot[0] * TOKEN_BYTES_GMEM, "uint64"
                            )
                            mk.take(launch, 5, owns=W(_bytes(target, TOKEN_BYTES_GMEM)[0:TOKEN_BYTES_GMEM]))
                            txl.ptx[_BULK_S2G_CHAIN](
                                _gptr(
                                    peer,
                                    rank_idx * recv_region_bytes_per_rank
                                    + stored_slot[0] * TOKEN_BYTES_GMEM,
                                ),
                                smem.ptr_to([tok_off]),
                                txl.uint32(TOKEN_BYTES_GMEM),
                                txl.uint64(_EVICT_NORMAL),
                            )
                        # The slot goes back with the storing lane's group; lane 0 returns it to the launch when no
                        # lane stores (every lane's destination is -1: each match mask is full).
                        nobody = txl.And(match_mask[0] == txl.uint32(0xFFFFFFFF), stored_dst_rank[0] < 0)
                        returned = txl.Select(txl.And(lane == 0, nobody), 1, 0)
                        txl.assign(held[0], txl.Select(stored_slot[0] >= 0, 2, returned))
                        txl.assign(drains[0], txl.Select(nobody, 0, 1))
                        with txl.if_(stored_slot[0] >= 0):
                            with txl.then_():
                                mk.give(stored, token_idx, owns=holding(2))
                            with txl.else_():
                                # Commits no operation (records/deepep_dispatch/plan.md, difference 6).
                                txl.ptx.cp.async_.bulk.commit_group()
                        mk.give(launch, 1, owns=holding(1))
                    txl.cuda.warp_sync()

        # -------------------------------------------------------------------
        # Exit barrier (tag1): TMA flush + start grid sync (dispatch.cuh:398-400)
        # -------------------------------------------------------------------
        txl.ptx.cp.async_.bulk.commit_group()
        txl.ptx.cp.async_.bulk.wait_group(0)
        txl.cuda.warp_sync()
        txl.cuda.grid_sync()
        nvlink_barrier(3)

        # Chain the copy epilogue (dispatch.cuh:403)
        txl.ptx.griddepcontrol.launch_dependents()

    return deepep_dispatch.func


def _build_epilogue_kernel(
    num_sms: int,
    num_max_tokens_per_rank: int,
    expert_alignment: int,
    num_ranks: int,
    *,
    backend_config=None,
) -> Any:
    """`dispatch_copy_epilogue_impl` (frozen sketch kernel 2)."""

    NUM_RANKS = num_ranks
    EXPERTS_PER_RANK = NUM_EXPERTS // num_ranks

    num_warps = min(SMEM_TOTAL // TOKEN_BYTES_SMEM, 32)
    num_threads = num_warps * 32
    recv_region_bytes_per_rank = num_max_tokens_per_rank * TOKEN_BYTES_GMEM

    @txl.kernel()
    def deepep_dispatch_copy_epilogue(
        buffer_addr: "int64",
        psum_rank: txl.Tensor((NUM_RANKS,), "int32"),
        psum_expert: txl.Tensor((EXPERTS_PER_RANK,), "int32"),
        recv_x: txl.Tensor((txl.int64(),), "uint8"),
        recv_topk_idx: txl.Tensor((txl.int64(),), "int64"),
        recv_topk_weights: txl.Tensor((txl.int64(),), "float32"),
        recv_src_metadata: txl.Tensor((txl.int64(),), "int32"),
        num_unaligned: txl.Tensor((EXPERTS_PER_RANK,), "int32"),
        num_recv_tokens: "int32",
        rank_idx: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=num_sms, block=num_warps * 32, programmatic_stream_serialization=True
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        smem = txl.smem_pool().alloc([SMEM_TOTAL], "uint8")

        sm_idx = txl.cta_id()
        thread_idx = txl.thread_id()
        lane = txl.lane_id()

        buf_u64 = txl.cast(buffer_addr, "uint64")

        launch = mk.link()
        loaded = mk.link(mk.contracts.Mbarrier, _Bar(smem.view("uint64"), SMEM_TOTAL // 8))
        stored = mk.link(mk.contracts.BulkGroup)
        handed = mk.link(mk.contracts.WarpSync)
        window = _bytes(buf_u64, NUM_RANKS * recv_region_bytes_per_rank)

        warp_u32 = txl.alloc_local([1], "uint32")
        txl.ptx.shfl_sync.idx.b32(
            warp_u32[0], thread_idx // 32, txl.uint32(0), txl.uint32(31), txl.uint32(0xFFFFFFFF)
        )
        warp = txl.cast(warp_u32[0], "int32")
        global_warp_idx = warp * num_sms + sm_idx

        tok_off = warp * TOKEN_BYTES_SMEM
        smem_i32 = smem.view("int32")
        smem_f32 = smem.view("float32")
        tma_topk_w_base = (tok_off + 14360) // 4
        tma_src_idx_base = (tok_off + 14384) // 4
        tma_mbar = smem.view("uint64").ptr_to([(tok_off + 14432) // 8])
        slot = W(smem[tok_off : tok_off + TOKEN_BYTES_GMEM])

        def meta(on):
            return W(smem[tok_off + HIDDEN_BYTES : tok_off + txl.Select(on, TOKEN_BYTES_GMEM, HIDDEN_BYTES)])

        def source(on):
            """The slot's hidden bytes a token's output store reads, issued by lane 0 (the elected lane)."""
            return W(smem[tok_off : tok_off + txl.Select(on, HIDDEN_BYTES, 0)])

        phase = txl.alloc_local([1], "uint32")
        txl.assign(phase[0], txl.uint32(0))
        with txl.if_(txl.cuda.elect_sync()), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(tma_mbar, txl.uint32(1))
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.warp_sync()

        # Block until kernel 1 finished and all data is visible (epilogue.cuh:60)
        txl.ptx.griddepcontrol.wait()

        # Worst-case host count -> read the real count from the GPU prefix (epilogue.cuh:63-64)
        # Plain ld.global (no .nc): PDL visibility rule (epilogue.cuh:59).
        num_recv_reg = txl.alloc_local([1], "int32")
        txl.ptx.ld.global_.s32(num_recv_reg[0], psum_rank.ptr_to([NUM_RANKS - 1]))
        num_recv = txl.Select(
            num_recv_tokens == NUM_RANKS * num_max_tokens_per_rank, num_recv_reg[0], num_recv_tokens
        )

        # Per-warp strided loop over received tokens (epilogue.cuh:67-208)
        current_rank = txl.alloc_local([1], "int32")
        rank_start = txl.alloc_local([1], "int32")
        rank_end = txl.alloc_local([1], "int32")
        stored_psum = txl.alloc_local([1], "int32")
        txl.assign(current_rank[0], -1)
        txl.assign(rank_start[0], 0)
        txl.assign(rank_end[0], 0)
        txl.assign(stored_psum[0], 0)
        epi_stride = num_warps * num_sms
        epi_trips = txl.max(
            txl.int32(0), (num_recv - global_warp_idx + epi_stride - 1) // epi_stride
        )
        with txl.serial(0, epi_trips) as epi_it:
            i = global_warp_idx + epi_it * epi_stride
            # Locate the source rank of received token i via the inclusive prefix
            with txl.while_(i >= rank_end[0]):
                txl.assign(current_rank[0], current_rank[0] + 1)
                txl.cuda.trap_when_assert_failed(current_rank[0] < NUM_RANKS)
                stored_lane = current_rank[0] % 32
                with (
                    txl.if_(txl.And(stored_lane == 0, current_rank[0] + lane < NUM_RANKS)),
                    txl.then_(),
                ):
                    # Plain ld.global (no .nc): PDL visibility rule (epilogue.cuh:59).
                    txl.ptx.ld.global_.s32(
                        stored_psum[0], psum_rank.ptr_to([current_rank[0] + lane])
                    )
                txl.assign(rank_start[0], rank_end[0])
                shuffled = txl.alloc_local([1], "uint32")
                txl.ptx.shfl_sync.idx.b32(
                    shuffled[0],
                    stored_psum[0],
                    txl.cast(stored_lane, "uint32"),
                    txl.uint32(31),
                    txl.uint32(0xFFFFFFFF),
                )
                txl.assign(rank_end[0], txl.cast(shuffled[0], "int32"))

            token_off = (
                current_rank[0] * recv_region_bytes_per_rank
                + (i - rank_start[0]) * TOKEN_BYTES_GMEM
            )

            # Drain prior TMA stores' SMEM reads before reusing the SMEM slot.
            # Deliberate relaxation vs epilogue.cuh:84 (full wait_group 0):
            # `.read` only waits for the TMA engine to finish reading the SMEM
            # source, so the previous store's HBM write overlaps the next
            # token's TMA load. End-of-kernel store drain semantics are
            # unchanged (same as the source: no trailing full wait).
            with mk.task("load", (warp, i)):
                with txl.if_(epi_it > 0):
                    with txl.then_():
                        # The previous token's metadata readers joined at its last __syncwarp; its store has read
                        # the slot.
                        mk.take(handed, i - epi_stride, owns=meta(lane == 0))
                        mk.take(stored, i - epi_stride, at=(0, "read"), owns=source(lane == 0))
                    with txl.else_():
                        # The warp's first token: no store to drain (records/deepep_dispatch/plan.md, difference 4).
                        txl.ptx.cp.async_.bulk.wait_group.read(0)
                        mk.take(launch, 1, owns=W(smem[tok_off : tok_off + txl.Select(lane == 0, TOKEN_BYTES_GMEM, 0)]))
            txl.cuda.warp_sync()

            # TMA-load the full token slot (hidden + metadata) (epilogue.cuh:89-93)
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                at = ((tok_off + 14432) // 8, phase[0])
                with mk.task("load", (warp, i)):
                    # Port: the previous token's generic metadata reads before this async-proxy overwrite (records/deepep_dispatch/plan.md,
                    # defect of the original).
                    txl.ptx.fence.proxy.async_.shared__cta()
                    # The TMA's read-only source stays with this task.
                    mk.take(launch, 2, owns=R(window[token_off : token_off + TOKEN_BYTES_GMEM]))
                    txl.ptx[_BULK_G2S_CHAIN](
                        smem.ptr_to([tok_off]),
                        _gptr(buf_u64, token_off),
                        txl.uint32(TOKEN_BYTES_GMEM),
                        tma_mbar,
                        txl.uint64(_EVICT_FIRST),
                    )
                    mk.give(loaded, i, at=at, owns=slot, completion="target", tx=TOKEN_BYTES_GMEM)
            txl.cuda.warp_sync()

            # Read target expert indices early, DIRECTLY FROM THE GMEM token slot,
            # to tolerate TMA latency (epilogue.cuh:96-100; plain ld, no .nc)
            dst_expert = txl.alloc_local([1], "int32")
            txl.assign(dst_expert[0], -1)
            with txl.if_(lane < NUM_TOPK), txl.then_(), mk.task("copy", (warp, i)):
                route = R(window[token_off + 14336 + lane * 4 : token_off + 14336 + lane * 4 + 4])
                mk.take(launch, 3, owns=route)
                txl.ptx.ld.global_.s32(dst_expert[0], _gptr(buf_u64, token_off + 14336 + lane * 4))
                mk.give(launch, 3, owns=route)
            txl.cuda.warp_sync()

            # Validate, localize, and check per-token rank uniqueness (epilogue.cuh:104-109)
            expert_start = EXPERTS_PER_RANK * rank_idx
            in_range = txl.And(
                dst_expert[0] >= expert_start, dst_expert[0] < expert_start + EXPERTS_PER_RANK
            )
            ballot = txl.alloc_local([1], "uint32")
            txl.ptx.vote_sync.ballot.b32(ballot[0], in_range, txl.uint32(0xFFFFFFFF))
            master_lane = txl.alloc_local([1], "uint32")
            txl.ptx.bfind.u32(master_lane[0], ballot[0])
            txl.assign(dst_expert[0], txl.Select(in_range, dst_expert[0] - expert_start, -1))
            dedup_mask = txl.alloc_local([1], "uint32")
            txl.ptx.match.any.sync.b32(dedup_mask[0], dst_expert[0], txl.uint32(0xFFFFFFFF))
            dedup_master = txl.alloc_local([1], "uint32")
            txl.ptx.bfind.u32(dedup_master[0], dedup_mask[0])
            txl.cuda.trap_when_assert_failed(
                txl.Or(txl.cast(dedup_master[0], "int32") == lane, dst_expert[0] == -1)
            )
            with txl.if_(lane < NUM_TOPK), txl.then_(), mk.task("copy", (warp, i)):
                topk_out = W(recv_topk_idx[i * NUM_TOPK + lane : i * NUM_TOPK + lane + 1])
                mk.take(launch, 4, owns=topk_out)
                txl.ptx.st.global_.s64(
                    recv_topk_idx.ptr_to([i * NUM_TOPK + lane]), txl.cast(dst_expert[0], "int64")
                )
                mk.give(launch, 4, owns=topk_out)
            txl.cuda.warp_sync()

            # Wait TMA arrival (epilogue.cuh:126-127)
            with txl.if_(txl.cuda.elect_sync()), txl.then_(), mk.task("copy", (warp, i)):
                mk.take(loaded, i, at=at, owns=slot)
                txl.assign(phase[0], phase[0] ^ txl.uint32(1))
            txl.cuda.warp_sync()

            # TMA-store hidden to the output tensor (epilogue.cuh:138-142)
            with txl.if_(txl.cuda.elect_sync()), txl.then_(), mk.task("copy", (warp, i)):
                # The output row: written once, it stays with this task.
                mk.take(launch, 5, owns=W(recv_x[i * HIDDEN_BYTES : (i + 1) * HIDDEN_BYTES]))
                txl.ptx[_BULK_S2G_CHAIN](
                    recv_x.ptr_to([i * HIDDEN_BYTES]),
                    smem.ptr_to([tok_off]),
                    txl.uint32(HIDDEN_BYTES),
                    txl.uint64(_EVICT_NORMAL),
                )
                mk.give(stored, i, owns=source(True))
            txl.cuda.warp_sync()

            # Store top-k weights (epilogue.cuh:182-184)
            with txl.if_(lane < NUM_TOPK), txl.then_(), mk.task("copy", (warp, i)):
                weight_out = W(recv_topk_weights[i * NUM_TOPK + lane : i * NUM_TOPK + lane + 1])
                mk.take(launch, 6, owns=weight_out)
                txl.ptx.st.global_.f32(
                    recv_topk_weights.ptr_to([i * NUM_TOPK + lane]),
                    _ld_shared_f32(smem_f32, tma_topk_w_base + lane),
                )
                mk.give(launch, 6, owns=weight_out)
            txl.cuda.warp_sync()

            # Write source metadata, non-cached mode (epilogue.cuh:192-201)
            with txl.if_(txl.cuda.elect_sync()), txl.then_(), mk.task("copy", (warp, i)):
                source_out = W(recv_src_metadata[i * (2 + NUM_TOPK) : i * (2 + NUM_TOPK) + 2])
                mk.take(launch, 7, owns=source_out)
                txl.ptx.st.global_.s32(
                    recv_src_metadata.ptr_to([i * (2 + NUM_TOPK) + 0]),
                    _ld_shared_s32(smem_i32, tma_src_idx_base),
                )
                txl.ptx.st.global_.s32(
                    recv_src_metadata.ptr_to([i * (2 + NUM_TOPK) + 1]),
                    current_rank[0] * NUM_TOPK + txl.cast(master_lane[0], "int32"),
                )
                mk.give(launch, 7, owns=source_out)
                # The metadata bytes, read by lanes 0-5 and this lane, to the next token's load.
                mk.give(handed, i, owns=meta(True))
            txl.cuda.warp_sync()

    return deepep_dispatch_copy_epilogue.func


# ---------------------------------------------------------------------------
# Module entries (tirx-kernels conventions)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Module entries (tirx-kernels conventions)
# ---------------------------------------------------------------------------


def get_kernel(
    world_size: int = NUM_RANKS,
    num_tokens: int = 4096,
    hidden: int = 7168,
    num_experts: int = NUM_EXPERTS,
    num_topk: int = NUM_TOPK,
    expert_alignment: int = 1,
    num_sms: int = 0,
    *,
    backend_config=None,
    **_: Any,
) -> list[Any]:
    """Return the dispatch kernel pair (main + copy epilogue), closure-specialized."""

    if num_experts != NUM_EXPERTS or num_topk != NUM_TOPK:
        raise ValueError("config is outside the ported specialization boundary")
    if hidden * 2 != HIDDEN_BYTES:
        raise ValueError("config is outside the ported specialization boundary")
    if num_experts % world_size != 0:
        raise ValueError(f"num_experts={num_experts} not divisible by world_size={world_size}")
    if num_sms == 0:
        num_sms = get_theoretical_num_sms(world_size, num_experts, num_topk)
    # Source parity: the copy epilogue always launches with full device SMs
    # (buffer.hpp "Launch copy kernels with full SMs": device_runtime->get_num_sms()),
    # not the dispatch kernel's num_sms.
    epilogue_num_sms = _device_num_sms()
    return [
        _build_dispatch_kernel(
            num_sms, num_tokens, expert_alignment, world_size, backend_config=backend_config
        ),
        _build_epilogue_kernel(
            epilogue_num_sms,
            num_tokens,
            expert_alignment,
            world_size,
            backend_config=backend_config,
        ),
    ]
