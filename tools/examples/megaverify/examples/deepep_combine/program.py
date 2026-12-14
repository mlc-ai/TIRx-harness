# This file is a TIRx port of code from DeepEP
# (https://github.com/deepseek-ai/DeepEP @ 01dc3aa), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""DeepEP combine (original.py) decomposed into Tasks. records/deepep_combine/plan.md: why.

Combine kernel:
  load (warp, token)     the elected lane's TMA load of the token into the warp's slot; gives `loaded`
  sends (CTA)            every window write of the CTA: the elected lanes' bulk stores, lanes 0-5's top-k weights;
                         thread 0 gives the CTA's window share to the exit grid round `sent`
  sends_acquire (CTA)    thread 0's take of `sent` (SM 0: every window)
Reduce epilogue:
  reduce (token)         one warp's reduction of one token into its slot and the slot's bulk store
"""

from typing import Any

import tirx_kernels.tirx_lite as txl
from tvm_tirx.ir.type import PrimType, PtrType

from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import APPEND, R, W

from tirx_kernels.ported.deepep.combine import (
    _BULK_G2S_CHAIN,
    _BULK_S2G_CHAIN,
    _EVICT_FIRST,
    _EVICT_NORMAL,
    _GEZ_VEC_LOAD,
    COMBINE_TOKEN_BYTES,
    COMBINE_TOKEN_SMEM,
    HIDDEN_BYTES,
    NUM_EXPERTS,
    NUM_RANKS,
    NUM_THREADS,
    NUM_TOKENS_IN_LAYOUT,
    NUM_TOPK,
    NUM_WARPS,
    OUTPUT_TOKEN_BYTES,
    SMEM_TOTAL,
    TIMEOUT_CYCLES,
    WS_BARRIER_COUNTER,
    WS_BARRIER_SIGNAL,
    WS_PORT_SCRATCH,
    _device_num_sms,
    _gptr,
    _peer_u64,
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
# Kernel 1: combine_impl
# ---------------------------------------------------------------------------


def _build_combine_kernel(
    num_sms: int, num_max_tokens_per_rank: int, num_ranks: int, *, backend_config=None
) -> Any:
    """`combine_impl` (frozen sketch kernel 1)."""

    NUM_RANKS_ = num_ranks
    cluster = 2 - num_sms % 2
    WINDOW_BYTES = NUM_TOKENS_IN_LAYOUT * num_max_tokens_per_rank * COMBINE_TOKEN_BYTES

    @txl.kernel()
    def deepep_combine(
        x: txl.Tensor((txl.int64(),), "uint8"),
        topk_weights: txl.Tensor((txl.int64(),), "float32"),
        src_metadata: txl.Tensor((txl.int64(),), "int32"),
        psum_rank: txl.Tensor((NUM_RANKS_,), "int32"),
        peer_ws: txl.Tensor((NUM_RANKS_,), "int64"),
        peer_buf: txl.Tensor((NUM_RANKS_,), "int64"),
        workspace_addr: "int64",
        buffer_addr: "int64",
        num_reduced_tokens: "int32",
        rank_idx: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=num_sms, block=NUM_WARPS * 32, cluster=(cluster,) if cluster > 1 else None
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

        ws_u64 = txl.cast(workspace_addr, "uint64")
        buf_u64 = txl.cast(buffer_addr, "uint64")

        launch = mk.link()
        loaded = mk.link(mk.contracts.Mbarrier, _Bar(smem.view("uint64"), SMEM_TOTAL // 8))
        stored = mk.link(mk.contracts.BulkGroup)
        # The exit grid barrier on the low word of its slot (records/deepep_combine/plan.md, difference 2).
        exit_word = txl.decl_tensor(
            (1,), "uint32",
            data=txl.reinterpret(ws_u64 + txl.uint64(WS_PORT_SCRATCH + 8), ty=PtrType(PrimType("uint32"))),
            scope="global",
            elem_offset=0,
        )
        sent = mk.link(mk.contracts.Counter, exit_word, sense=True)

        def window_share():
            """The CTA's share of every peer's receive window: its sends write disjoint token slots."""
            return tuple(
                APPEND(_bytes(txl.cast(peer_buf[r], "uint64"), WINDOW_BYTES)[0:WINDOW_BYTES])
                for r in range(NUM_RANKS_)
            )

        def windows_received():
            """What the exit round hands SM 0, which signals the peers: every window this rank's CTAs wrote."""
            size = txl.Select(sm_idx == 0, WINDOW_BYTES, 0)
            return tuple(
                W(_bytes(txl.cast(peer_buf[r], "uint64"), WINDOW_BYTES)[0:size]) for r in range(NUM_RANKS_)
            )

        # Rotated warp index (combine.cuh:39)
        warp_u32 = txl.alloc_local([1], "uint32")
        txl.ptx.shfl_sync.idx.b32(
            warp_u32[0], thread_idx // 32, txl.uint32(0), txl.uint32(31), txl.uint32(0xFFFFFFFF)
        )
        warp = (txl.cast(warp_u32[0], "int32") + rank_idx) % NUM_WARPS
        global_warp_idx = warp * num_sms + sm_idx

        # --- NVLink barrier (comm.cuh:88-129), SM 0 only --------------------
        def nvlink_barrier(tag):
            with txl.if_(sm_idx == 0), txl.then_():
                counter_ptr = _gptr(ws_u64, WS_BARRIER_COUNTER)
                # Plain low-word read of the counter (comm.cuh:98; reviewer r2)
                status32 = txl.alloc_local([1], "uint32")
                txl.ptx["ld.global.b32"](status32[0], counter_ptr)
                status = txl.cast(txl.bitwise_and(status32[0], txl.uint32(3)), "int32")
                bphase = txl.bitwise_and(status, 1)
                bsign = status // 2
                with txl.if_(thread_idx < NUM_RANKS_), txl.then_():
                    delta = txl.Select(bsign == 0, txl.int32(1), txl.int32(-1))
                    txl.ptx.red.release.sys.global_.add.s32(
                        _gptr(_peer_u64(peer_ws, thread_idx), WS_BARRIER_SIGNAL + bphase * 4), delta
                    )
                # comm.cuh:107 __syncthreads (SM 0's CTA only)
                txl.ptx.bar.sync(txl.uint32(0), txl.uint32(NUM_THREADS))
                with txl.if_(thread_idx == 0), txl.then_():
                    old = txl.alloc_local([1], "uint64")
                    txl.ptx.atom.global_.add.u64(old[0], counter_ptr, txl.uint64(1))
                    target = txl.Select(bsign == 0, txl.int32(NUM_RANKS_), txl.int32(0))
                    sig = txl.alloc_local([1], "int32")
                    sig_ptr = _gptr(ws_u64, WS_BARRIER_SIGNAL + bphase * 4)
                    txl.ptx["ld.acquire.sys.L1::no_allocate.global.s32"](sig[0], sig_ptr)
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
                                bphase,
                                target,
                            )
                            txl.cuda.trap_when_assert_failed(False)
                        txl.ptx["ld.acquire.sys.L1::no_allocate.global.s32"](sig[0], sig_ptr)

        # --- Software grid barrier (dispatch substitution 2) -----------------
        def grid_barrier(site):
            # The counter is a declared synchronization word. It is addressed
            # by byte offset into the workspace, so `ptx_type` states its
            # width rather than respelling a known one.
            counter_ptr = _gptr(ws_u64, WS_PORT_SCRATCH + site * 8)
            with txl.if_(thread_idx == 0), txl.then_():
                c0 = txl.alloc_local([1], "uint64")
                txl.ptx.ld.acquire.gpu.global_.u64(c0[0], counter_ptr)
                target = (c0[0] // txl.uint64(num_sms) + txl.uint64(1)) * txl.uint64(num_sms)
                txl.ptx.red.release.gpu.global_.add.u64(counter_ptr, txl.uint64(1))
                now = txl.alloc_local([1], "uint64")
                txl.cuda.wait_until(
                    now[0], counter_ptr, now[0] >= target, scope="gpu", ptx_type="u64"
                )
            txl.ptx.bar.sync(txl.uint32(0), txl.uint32(NUM_THREADS))

        # Real received-token count from the GPU prefix (combine.cuh:45-46);
        # kernel 1 has no PDL edge, so `__ldg` is legal here
        num_red_reg = txl.alloc_local([1], "int32")
        txl.ptx["ld.global.nc.s32"](num_red_reg[0], psum_rank.ptr_to([NUM_RANKS_ - 1]))
        num_reduced = txl.Select(
            num_reduced_tokens == NUM_RANKS_ * num_max_tokens_per_rank,
            num_red_reg[0],
            num_reduced_tokens,
        )

        tok_off = warp * COMBINE_TOKEN_SMEM
        tma_mbar = smem.view("uint64").ptr_to([(tok_off + COMBINE_TOKEN_BYTES) // 8])

        phase = txl.alloc_local([1], "uint32")
        txl.assign(phase[0], txl.uint32(0))
        with txl.if_(txl.cuda.elect_sync()), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(tma_mbar, txl.uint32(1))
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.warp_sync()

        # The CTA's window share; the entry grid barrier's bar.sync orders it before every lane's sends.
        with txl.if_(thread_idx == 0), txl.then_():
            with mk.task("sends", sm_idx):
                mk.take(launch, 0, owns=window_share())

        # Entry barrier (combine.cuh:77-80): gpu_barrier<tag0, false, false, true>
        nvlink_barrier(4)
        grid_barrier(0)

        # Contiguous token chunks per warp (combine.cuh:83-85: NOT a strided loop)
        num_tokens_per_warp = (num_reduced + num_sms * NUM_WARPS - 1) // (num_sms * NUM_WARPS)
        token_start = num_tokens_per_warp * global_warp_idx
        token_end = txl.min(token_start + num_tokens_per_warp, num_reduced)
        chunk_trips = txl.max(txl.int32(0), token_end - token_start)
        with txl.serial(0, chunk_trips) as it:
            i = token_start + it
            # Source routing indices (combine.cuh:88-92)
            meta0 = txl.alloc_local([1], "int32")
            txl.ptx["ld.global.nc.s32"](meta0[0], src_metadata.ptr_to([i * 8 + 0]))
            src_token_idx = meta0[0] % num_max_tokens_per_rank
            meta1 = txl.alloc_local([1], "int32")
            txl.ptx["ld.global.nc.s32"](meta1[0], src_metadata.ptr_to([i * 8 + 1]))
            src_rank_idx = meta1[0] // NUM_TOPK
            src_topk_idx = meta1[0] % NUM_TOPK

            # Master slot on the SOURCE rank's combine recv region (combine.cuh:96-106)
            master_u64 = _peer_u64(peer_buf, src_rank_idx) + txl.cast(
                (src_topk_idx * num_max_tokens_per_rank + src_token_idx) * COMBINE_TOKEN_BYTES,
                "uint64",
            )

            # no_local_reduce is always true in this specialization (combine.cuh:125-127)
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                slot = W(smem[tok_off : tok_off + HIDDEN_BYTES])
                at = ((tok_off + COMBINE_TOKEN_BYTES) // 8, phase[0])
                with mk.task("load", (warp, i)):
                    # Drain the previous token's TMA store before reusing the SMEM slot
                    with txl.if_(it > 0):
                        with txl.then_():
                            mk.take(stored, i - 1, at=(0,), owns=slot)
                        with txl.else_():
                            # The warp's first token: no store to drain (records/deepep_combine/plan.md, difference 3).
                            txl.ptx.cp.async_.bulk.wait_group(0)
                            mk.take(launch, 1, owns=slot)
                    # The TMA's read-only source stays with this task.
                    mk.take(launch, 2, owns=R(x[i * HIDDEN_BYTES : (i + 1) * HIDDEN_BYTES]))
                    txl.ptx[_BULK_G2S_CHAIN](
                        smem.ptr_to([tok_off]),
                        x.ptr_to([i * HIDDEN_BYTES]),
                        txl.uint32(HIDDEN_BYTES),
                        tma_mbar,
                        txl.uint64(_EVICT_FIRST),
                    )
                    mk.give(loaded, i, at=at, owns=slot, completion="target", tx=HIDDEN_BYTES)
                with mk.task("sends", sm_idx):
                    mk.take(loaded, i, at=at, owns=slot)
                    txl.assign(phase[0], phase[0] ^ txl.uint32(1))
                    txl.ptx[_BULK_S2G_CHAIN](
                        txl.reinterpret(master_u64, ty="handle"),
                        smem.ptr_to([tok_off]),
                        txl.uint32(HIDDEN_BYTES),
                        txl.uint64(_EVICT_NORMAL),
                    )
                    mk.give(stored, i, owns=slot)
            txl.cuda.warp_sync()

            # Write this token's top-k weights into the same remote slot
            # (combine.cuh:216-226)
            with txl.if_(lane < NUM_TOPK), txl.then_():
                with mk.task("sends", sm_idx):
                    weight = R(topk_weights[i * NUM_TOPK + lane : i * NUM_TOPK + lane + 1])
                    mk.take(launch, 3, owns=weight)
                    w = txl.alloc_local([1], "float32")
                    txl.ptx["ld.global.nc.f32"](w[0], topk_weights.ptr_to([i * NUM_TOPK + lane]))
                    txl.ptx.st.global_.b32(
                        _gptr(master_u64, 14360 + lane * 4), txl.cuda.float_as_uint(w[0])
                    )
                    mk.give(launch, 3, owns=weight)
            txl.cuda.warp_sync()

        # Exit barrier (combine.cuh:239-242): gpu_barrier<tag1, true, true, false>
        with mk.task("sends", sm_idx):
            txl.ptx.cp.async_.bulk.commit_group()
            txl.ptx.cp.async_.bulk.wait_group(0)
            txl.cuda.warp_sync()
            # Port: every warp's window writes before thread 0's arrival (records/deepep_combine/plan.md, defect of the original).
            txl.ptx.bar.sync(txl.uint32(0), txl.uint32(NUM_THREADS))
            with txl.if_(thread_idx == 0), txl.then_():
                mk.give(sent, 0, at=(0, num_sms), flip=sm_idx == 0, owns=window_share())
        with txl.if_(thread_idx == 0), txl.then_():
            with mk.task("sends_acquire", sm_idx):
                mk.take(sent, 0, at=(0, num_sms), owns=windows_received())
                mk.give(launch, 4, owns=windows_received())
        txl.ptx.bar.sync(txl.uint32(0), txl.uint32(NUM_THREADS))
        nvlink_barrier(5)
        # No PDL trigger in kernel 1 (combine.cuh has none): kernel 2's
        # griddepcontrol.wait releases at kernel-1 completion.

    return deepep_combine.func


# ---------------------------------------------------------------------------
# Kernel 2: combine_reduce_epilogue_impl
# ---------------------------------------------------------------------------


def _build_reduce_epilogue_kernel(
    num_sms: int, num_max_tokens_per_rank: int, num_ranks: int, *, backend_config=None
) -> Any:
    """`combine_reduce_epilogue_impl` (frozen sketch kernel 2)."""

    NUM_RANKS_ = num_ranks
    EXPERTS_PER_RANK = NUM_EXPERTS // num_ranks
    WINDOW_BYTES = NUM_TOKENS_IN_LAYOUT * num_max_tokens_per_rank * COMBINE_TOKEN_BYTES

    @txl.kernel()
    def deepep_combine_reduce_epilogue(
        combined_x: txl.Tensor((txl.int64(),), "uint8"),
        combined_topk_weights: txl.Tensor((txl.int64(),), "float32"),
        combined_topk_idx: txl.Tensor((txl.int64(),), "int32"),
        buffer_addr: "int64",
        num_combined_tokens: "int32",
    ):
        # The i64 top-k indices are passed as an int32 view; the source reads
        # only the little-endian low word of each entry (reviewer r2 finding 3)
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=num_sms, block=NUM_WARPS * 32, programmatic_stream_serialization=True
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
        stored = mk.link(mk.contracts.BulkGroup)
        window = _bytes(buf_u64, WINDOW_BYTES)

        warp_u32 = txl.alloc_local([1], "uint32")
        txl.ptx.shfl_sync.idx.b32(
            warp_u32[0], thread_idx // 32, txl.uint32(0), txl.uint32(31), txl.uint32(0xFFFFFFFF)
        )
        warp = txl.cast(warp_u32[0], "int32")
        global_warp_idx = warp * num_sms + sm_idx

        tok_off = warp * OUTPUT_TOKEN_BYTES

        # Block until kernel 1 finished and all peer data are visible (epilogue.cuh:59)
        txl.ptx.griddepcontrol.wait()

        epi_stride = NUM_WARPS * num_sms
        epi_trips = txl.max(
            txl.int32(0), (num_combined_tokens - global_warp_idx + epi_stride - 1) // epi_stride
        )
        with txl.serial(0, epi_trips) as epi_it:
            token_idx = global_warp_idx + epi_it * epi_stride

            def store(token, on):
                """A token's output store, issued by lane 0 (the elected lane): the slot it reads, the row it
                writes."""
                return (
                    W(smem[tok_off : tok_off + txl.Select(on, OUTPUT_TOKEN_BYTES, 0)]),
                    W(combined_x[token * OUTPUT_TOKEN_BYTES : token * OUTPUT_TOKEN_BYTES
                                 + txl.Select(on, OUTPUT_TOKEN_BYTES, 0)]),
                )

            def drain_previous_store():
                # The warp's previous store returns the slot; its output is final.
                with txl.if_(epi_it > 0):
                    with txl.then_():
                        previous = store(token_idx - epi_stride, lane == 0)
                        mk.take(stored, token_idx - epi_stride, at=(0,), owns=previous)
                        mk.give(launch, 0, owns=previous[1])
                    with txl.else_():
                        # The warp's first token: no store to drain (records/deepep_combine/plan.md, difference 3).
                        txl.ptx.cp.async_.bulk.wait_group(0)
                        mk.take(launch, 1, owns=store(token_idx, lane == 0)[0])

            # Dst expert/rank per top-k lane (epilogue.cuh:66-71; plain ld, NOT
            # __ldg: "PDL is used, please do not use __ldg")
            dst_expert = txl.alloc_local([1], "int32")
            txl.assign(dst_expert[0], -1)
            with txl.if_(lane < NUM_TOPK), txl.then_():
                with mk.task("reduce", token_idx):
                    route = R(combined_topk_idx[token_idx * NUM_TOPK * 2 + lane * 2 : token_idx * NUM_TOPK * 2
                                                + lane * 2 + 1])
                    mk.take(launch, 2, owns=route)
                    txl.ptx["ld.global.b32"](
                        dst_expert[0], combined_topk_idx.ptr_to([token_idx * NUM_TOPK * 2 + lane * 2])
                    )
                    mk.give(launch, 2, owns=route)
            txl.cuda.warp_sync()
            dst_rank = txl.Select(dst_expert[0] >= 0, dst_expert[0] // EXPERTS_PER_RANK, -1)

            # Dedup on dst rank (epilogue.cuh:82-84 else-branch, scaleout == 1)
            match_mask = txl.alloc_local([1], "uint32")
            txl.ptx.match.any.sync.b32(match_mask[0], dst_rank, txl.uint32(0xFFFFFFFF))
            master = txl.alloc_local([1], "uint32")
            txl.ptx.bfind.u32(master[0], match_mask[0])
            is_master = txl.cast(master[0], "int32") == lane
            ballot = txl.alloc_local([1], "uint32")
            txl.ptx.vote_sync.ballot.b32(
                ballot[0], txl.And(is_master, dst_rank >= 0), txl.uint32(0xFFFFFFFF)
            )

            # Sort valid top-k slots to front (combine_utils.cuh:43-53; fetch is
            # identity because kUseRankLayout=false)
            topk_slot = txl.alloc_local([NUM_TOKENS_IN_LAYOUT], "int32")
            mask = txl.alloc_local([1], "uint32")
            txl.assign(mask[0], ballot[0])
            with txl.unroll(NUM_TOKENS_IN_LAYOUT) as k:
                lowest = txl.cast(txl.cuda.ffs_u32(mask[0]), "int32") - 1
                txl.assign(topk_slot[k], txl.Select(lowest >= 0, lowest, -1))
                txl.assign(mask[0], txl.bitwise_and(mask[0], mask[0] - txl.uint32(1)))

            # The received rows the reduction reads: one loan of the warp.
            def row(k):
                start = txl.Select(
                    topk_slot[k] >= 0, (topk_slot[k] * num_max_tokens_per_rank + token_idx) * COMBINE_TOKEN_BYTES, 0
                )
                return R(window[start : start + txl.Select(topk_slot[k] >= 0, HIDDEN_BYTES, 0)])

            rows = tuple(row(k) for k in range(NUM_TOKENS_IN_LAYOUT))

            # combine_reduce<896, 4, 6, 6>: no bias in this specialization, so the
            # path selector is exactly (topk_slot[2] < 0) (utils.cuh:68-70)
            with mk.task("reduce", token_idx):
                mk.take(launch, 3, owns=rows)
                with txl.if_(topk_slot[2] < 0):
                    with txl.then_():
                        # --- bf16 hadd path (utils.cuh:73-110) ---
                        with txl.serial(0, 7) as c:
                            values_0 = txl.alloc_local([16], "int32", align=16)
                            values_1 = txl.alloc_local([16], "int32", align=16)
                            with txl.unroll(16) as j:
                                txl.assign(values_0[j], txl.uint32(0))
                                txl.assign(values_1[j], txl.uint32(0))
                            with txl.if_(topk_slot[0] >= 0), txl.then_():
                                base0 = buf_u64 + txl.cast(
                                    (topk_slot[0] * num_max_tokens_per_rank + token_idx)
                                    * COMBINE_TOKEN_BYTES,
                                    "uint64",
                                )
                                with txl.unroll(4) as j:
                                    txl.ptx[_GEZ_VEC_LOAD](
                                        values_0[j * 4],
                                        values_0[j * 4 + 1],
                                        values_0[j * 4 + 2],
                                        values_0[j * 4 + 3],
                                        txl.reinterpret(
                                            base0 + txl.cast((c * 128 + j * 32 + lane) * 16, "uint64"),
                                            ty="handle",
                                        ),
                                        txl.uint64(_EVICT_FIRST),
                                    )
                            with txl.if_(topk_slot[1] >= 0), txl.then_():
                                base1 = buf_u64 + txl.cast(
                                    (topk_slot[1] * num_max_tokens_per_rank + token_idx)
                                    * COMBINE_TOKEN_BYTES,
                                    "uint64",
                                )
                                with txl.unroll(4) as j:
                                    txl.ptx[_GEZ_VEC_LOAD](
                                        values_1[j * 4],
                                        values_1[j * 4 + 1],
                                        values_1[j * 4 + 2],
                                        values_1[j * 4 + 3],
                                        txl.reinterpret(
                                            base1 + txl.cast((c * 128 + j * 32 + lane) * 16, "uint64"),
                                            ty="handle",
                                        ),
                                        txl.uint64(_EVICT_FIRST),
                                    )
                            with txl.if_(c == 0), txl.then_():
                                # Drain the previous token's TMA store before reusing smem
                                drain_previous_store()
                                txl.cuda.warp_sync()
                            with txl.unroll(4) as j:
                                sums = txl.alloc_local([4], "uint32")
                                with txl.unroll(4) as w:
                                    txl.ptx["add.bf16x2"](
                                        sums[w],
                                        txl.cast(values_0[j * 4 + w], "uint32"),
                                        txl.cast(values_1[j * 4 + w], "uint32"),
                                    )
                                txl.ptx.st.shared_.v4.b32(
                                    smem.ptr_to([tok_off + (c * 128 + j * 32 + lane) * 16]),
                                    sums[0],
                                    sums[1],
                                    sums[2],
                                    sums[3],
                                )
                    with txl.else_():
                        # --- fp32 accumulate path (utils.cuh:111-168) ---
                        with txl.serial(0, 7) as c:
                            reduced = txl.alloc_local([32], "float32")
                            with txl.unroll(32) as j:
                                txl.assign(reduced[j], txl.float32(0.0))
                            with txl.unroll(NUM_TOKENS_IN_LAYOUT) as k:
                                values = txl.alloc_local([16], "int32", align=16)
                                with txl.unroll(16) as j:
                                    txl.assign(values[j], txl.uint32(0))
                                with txl.if_(topk_slot[k] >= 0), txl.then_():
                                    base_k = buf_u64 + txl.cast(
                                        (topk_slot[k] * num_max_tokens_per_rank + token_idx)
                                        * COMBINE_TOKEN_BYTES,
                                        "uint64",
                                    )
                                    with txl.unroll(4) as j:
                                        txl.ptx[_GEZ_VEC_LOAD](
                                            values[j * 4],
                                            values[j * 4 + 1],
                                            values[j * 4 + 2],
                                            values[j * 4 + 3],
                                            txl.reinterpret(
                                                base_k
                                                + txl.cast((c * 128 + j * 32 + lane) * 16, "uint64"),
                                                ty="handle",
                                            ),
                                            txl.uint64(_EVICT_FIRST),
                                        )
                                with txl.unroll(4) as j:
                                    with txl.unroll(4) as w:
                                        word_u32 = txl.cast(values[j * 4 + w], "uint32")
                                        lo = txl.cast(
                                            txl.bitwise_and(word_u32, txl.uint32(0xFFFF)), "uint16"
                                        )
                                        hi = txl.cast(word_u32 >> txl.uint32(16), "uint16")
                                        e = j * 8 + w * 2
                                        txl.ptx.add.rn.f32.bf16(reduced[e], lo, reduced[e])
                                        txl.ptx.add.rn.f32.bf16(reduced[e + 1], hi, reduced[e + 1])
                            with txl.if_(c == 0), txl.then_():
                                drain_previous_store()
                                txl.cuda.warp_sync()
                            with txl.unroll(4) as j:
                                casted = txl.alloc_local([4], "uint32")
                                with txl.unroll(4) as p:
                                    txl.assign(
                                        casted[p],
                                        txl.cuda.float22bfloat162_rn(
                                            reduced[j * 8 + p * 2], reduced[j * 8 + p * 2 + 1]
                                        ),
                                    )
                                txl.ptx.st.shared_.v4.b32(
                                    smem.ptr_to([tok_off + (c * 128 + j * 32 + lane) * 16]),
                                    casted[0],
                                    casted[1],
                                    casted[2],
                                    casted[3],
                                )

                # Async-proxy fence so the TMA engine sees the smem reduce output
                txl.ptx["fence.proxy.async.shared::cta"]()
                txl.cuda.warp_sync()

                # TMA-store the reduced token (epilogue.cuh:120-123)
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    this_store = store(token_idx, True)
                    mk.take(launch, 4, owns=this_store[1])
                    txl.ptx[_BULK_S2G_CHAIN](
                        combined_x.ptr_to([token_idx * OUTPUT_TOKEN_BYTES]),
                        smem.ptr_to([tok_off]),
                        txl.uint32(OUTPUT_TOKEN_BYTES),
                        txl.uint64(_EVICT_NORMAL),
                    )
                    mk.give(stored, token_idx, owns=this_store)
                txl.cuda.warp_sync()

                # Write combined top-k weights from the master lane's rank buffer
                # (epilogue.cuh:128-141)
                with txl.if_(lane < NUM_TOPK), txl.then_():
                    weight_offset = (
                        (txl.cast(master[0], "int32") * num_max_tokens_per_rank + token_idx)
                        * COMBINE_TOKEN_BYTES
                        + 14360
                        + lane * 4
                    )
                    weight_offset = txl.Select(dst_rank >= 0, weight_offset, 0)
                    master_weight = R(window[weight_offset : weight_offset + txl.Select(dst_rank >= 0, 4, 0)])
                    combined_weight = W(combined_topk_weights[token_idx * NUM_TOPK + lane :
                                                              token_idx * NUM_TOPK + lane + 1])
                    mk.take(launch, 5, owns=(master_weight, combined_weight))
                    w32 = txl.alloc_local([1], "uint32")
                    txl.assign(w32[0], txl.uint32(0))
                    with txl.if_(dst_rank >= 0), txl.then_():
                        txl.ptx["ld.global.b32"](
                            w32[0],
                            _gptr(
                                buf_u64,
                                (txl.cast(master[0], "int32") * num_max_tokens_per_rank + token_idx)
                                * COMBINE_TOKEN_BYTES
                                + 14360
                                + lane * 4,
                            ),
                        )
                    txl.ptx.st.global_.b32(
                        combined_topk_weights.ptr_to([token_idx * NUM_TOPK + lane]), w32[0]
                    )
                    mk.give(launch, 5, owns=(master_weight, combined_weight))
                txl.cuda.warp_sync()
                mk.give(launch, 3, owns=rows)

    return deepep_combine_reduce_epilogue.func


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
    """Return the combine kernel pair (main + reduce epilogue), closure-specialized."""

    if num_experts != NUM_EXPERTS or num_topk != NUM_TOPK:
        raise ValueError("config is outside the ported specialization boundary")
    if hidden * 2 != HIDDEN_BYTES:
        raise ValueError("config is outside the ported specialization boundary")
    if num_experts % world_size != 0:
        raise ValueError(f"num_experts={num_experts} not divisible by world_size={world_size}")
    if num_sms == 0:
        num_sms = get_theoretical_num_sms(
            world_size, num_experts, num_topk, prefer_overlap_with_compute=False
        )
    # Source parity: the reduce epilogue always launches with full device SMs
    # (buffer.hpp launch_combine_reduce_epilogue: device_runtime->get_num_sms()),
    # not the combine kernel's num_sms.
    epilogue_num_sms = _device_num_sms()
    return [
        _build_combine_kernel(num_sms, num_tokens, world_size, backend_config=backend_config),
        _build_reduce_epilogue_kernel(
            epilogue_num_sms, num_tokens, world_size, backend_config=backend_config
        ),
    ]
