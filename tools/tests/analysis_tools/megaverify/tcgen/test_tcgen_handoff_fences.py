"""M-tcgen (impl-contracts §1): Tensor Memory crosses an Mbarrier handoff only between tcgen05 fences.

A cross-CTA pair needs cluster scope on both sides; relaxed suffices for Tensor Memory but not for other memory.
"""

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    W,
    check,
    clean,
    cluster_rank,
    cuda_kernel,
    error,
    init_barriers,
    warning,
)
from tirx_harness import megaverify as mk

FENCE = r"tcgen05\.fence|M-tcgen"
# W-tcgen (user, 2026-11-21): a missing tcgen05 fence or wait with the synchronization in place is a warning.
UNFENCED = r"accepted: W-tcgen"


def _alloc(address, cta_group=1):
    txl.ptx[f"tcgen05.alloc.cta_group::{cta_group}.sync.aligned.shared::cta.b32"](
        address.ptr_to([0]), txl.uint32(32)
    )


def _base(address):
    base = txl.local_scalar(txl.u32)
    txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
    return base


def _dealloc(base, cta_group=1):
    txl.ptx[f"tcgen05.relinquish_alloc_permit.cta_group::{cta_group}.sync.aligned"]()
    txl.ptx[f"tcgen05.dealloc.cta_group::{cta_group}.sync.aligned.b32"](base, txl.uint32(32))


def _store_then_load(
    *, taker_fence=True, wait=True, lane_fence=True, warp_sync=True, each_lane=False
):
    """Warp 4 accesses the same TMEM lanes as warp 0."""

    @cuda_kernel(warps=5, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 32 if each_lane else 1))
        with txl.if_(warp == 0), txl.then_():
            _alloc(address)
        txl.cuda.cta_sync()
        base = _base(address)
        launcher = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        rows = W((address, 0, 32, 0, 32))
        with txl.if_(warp == 0), txl.then_(), mk.task("store"):
            mk.take(launcher, 0, owns=rows)
            txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                base, *(txl.uint32(7) for _ in range(32))
            )
            if wait:
                txl.ptx["tcgen05.wait::st.sync.aligned"]()
            if lane_fence:
                txl.ptx.tcgen05.fence__before_thread_sync()
            if warp_sync:
                txl.cuda.warp_sync()
            if each_lane:
                mk.give(full, 0, at=(0, 0), owns=rows)
            else:
                with txl.if_(lane == 0), txl.then_():
                    mk.give(full, 0, at=(0, 0), owns=rows)
        with txl.if_(warp == 4), txl.then_(), mk.task("load"):
            mk.take(full, 0, at=(0, 0), owns=rows)
            if taker_fence:
                txl.ptx.tcgen05.fence__after_thread_sync()
            values = txl.alloc_local((32,), txl.u32)
            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](*(values[i] for i in range(32)), base)
            txl.ptx["tcgen05.wait::ld.sync.aligned"]()
            mk.give(launcher, 1, owns=rows)
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            _dealloc(base)

    return kernel.func


def test_every_lane_fencing_before_its_own_arrival_is_clean():
    clean(check(_store_then_load(each_lane=True, warp_sync=False)))


def test_a_lane_arriving_without_its_fence_is_a_warning():
    warning(
        check(
            _store_then_load(taker_fence=False, each_lane=True, warp_sync=False, lane_fence=False)
        ),
        UNFENCED,
    )


def _two_warp_store_then_load(*, taker_fence=True, warp1_fence=True):
    @cuda_kernel(warps=5, grid=1, arch="sm_100a")
    def kernel():
        warp, _lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 64))
        with txl.if_(warp == 0), txl.then_():
            _alloc(address)
        txl.cuda.cta_sync()
        base = _base(address)
        launcher = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        rows = W((address, 0, 64, 0, 32))
        own = base + txl.cast((warp % 4) * 32 * 65536, "uint32")
        with txl.if_(warp < 2), txl.then_(), mk.task("store"):
            mk.take(launcher, 0, owns=rows)
            txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                own, *(txl.uint32(7) for _ in range(32))
            )
            txl.ptx["tcgen05.wait::st.sync.aligned"]()
            if warp1_fence:
                txl.ptx.tcgen05.fence__before_thread_sync()
            else:
                with txl.if_(warp == 0), txl.then_():
                    txl.ptx.tcgen05.fence__before_thread_sync()
            mk.give(full, 0, at=(0, 0), owns=rows)
        with txl.if_(warp == 4), txl.then_(), mk.task("load"):
            mk.take(full, 0, at=(0, 0), owns=rows)
            if taker_fence:
                txl.ptx.tcgen05.fence__after_thread_sync()
            values = txl.alloc_local((32,), txl.u32)
            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](*(values[i] for i in range(32)), own)
            txl.ptx["tcgen05.wait::ld.sync.aligned"]()
            mk.give(launcher, 1, owns=rows)
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            _dealloc(base)

    return kernel.func


def test_lanes_of_several_warps_each_fencing_before_their_own_arrival_are_clean():
    clean(check(_two_warp_store_then_load()))


def test_a_warp_arriving_without_fencing_its_own_stores_is_a_warning():
    warning(check(_two_warp_store_then_load(taker_fence=False, warp1_fence=False)), UNFENCED)


def test_fenced_store_handoff_is_clean():
    clean(check(_store_then_load()))


def test_a_handoff_without_the_taking_fence_is_a_warning():
    warning(check(_store_then_load(taker_fence=False, lane_fence=False)), UNFENCED)


# The separated checker reports the load's unordered Tensor Memory read: each lane's part of the warp-collective
# store is ordered only by that lane's wait, fence and synchronization with the arriving lane (impl-contracts H7).
UNORDERED_LOAD = r"unordered write/read on tmem.*tcgen05\.st"


def test_a_storing_lane_without_its_fence_is_a_warning():
    warning(check(_store_then_load(lane_fence=False)), UNFENCED)


def test_a_storing_lane_without_its_wait_st_is_an_error():
    # A missing tcgen05.wait::st stays an error (user, 2026-11-22).
    error(check(_store_then_load(wait=False)), UNORDERED_LOAD)


def test_every_storing_lane_must_reach_the_arriving_lane():
    error(check(_store_then_load(warp_sync=False)), FENCE + "|" + UNORDERED_LOAD)


def _copy_then_load(*, taker_fence=True):
    @cuda_kernel(warps=5, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        source = pool.alloc((1024,), txl.u32, align=1024)
        address = pool.alloc((1,), txl.u32)
        bar = txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        with txl.if_(warp == 0), txl.then_():
            _alloc(address)
        txl.cuda.cta_sync()
        base = _base(address)
        launcher = mk.link()
        copied = mk.link(mk.contracts.Mbarrier, bar)
        owns = (W((address, 0, 128, 0, 8)), W(source[:]))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_(), mk.task("copy"):
            mk.take(launcher, 0, owns=owns)
            with txl.serial(1024) as i:
                txl.ptx.st.shared.u32(source.ptr_to([i]), txl.uint32(1))
            txl.ptx.fence.proxy.async_.shared__cta()
            descriptor = txl.SmemDescriptor()
            descriptor.init(source.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
            txl.ptx["tcgen05.cp.cta_group::1.128x256b"](base, descriptor.desc)
            mk.give(copied, 0, at=(0, 0), owns=owns, completion="tcgen05")
        with txl.if_(warp == 4), txl.then_(), mk.task("load"):
            mk.take(copied, 0, at=(0, 0), owns=owns)
            if taker_fence:
                txl.ptx.tcgen05.fence__after_thread_sync()
            values = txl.alloc_local((8,), txl.u32)
            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x8.b32"](*(values[i] for i in range(8)), base)
            txl.ptx["tcgen05.wait::ld.sync.aligned"]()
            mk.give(launcher, 1, owns=owns)
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            _dealloc(base)

    return kernel.func


def test_a_commit_fences_its_copy_and_the_take_fences_the_load():
    clean(check(_copy_then_load()))


def test_a_commit_handoff_without_the_taking_fence_is_a_warning():
    warning(check(_copy_then_load(taker_fence=False)), UNFENCED)


def _peer_return(*, scope="cluster", generic=False, shared=False, giver_fence=True):
    """``giver_fence``: CTA 1 fences its loads before the arrival."""

    @cuda_kernel(warps=1, grid=2, arch="sm_100a", cluster=[2], preferred_cluster=[2])
    def kernel():
        rank = cluster_rank([2])
        lane = txl.lane_id()
        pool = txl.smem_pool()
        source = pool.alloc((1024,), txl.u32, align=1024)
        note = pool.alloc((32,), txl.u32)
        address = pool.alloc((1,), txl.u32)
        empty = txl.MBarrier(pool, 1)
        copied = txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((empty, 1), (copied, 1))
        _alloc(address, 2)
        txl.cuda.cluster_sync()
        base = _base(address)
        launch = mk.link()
        returned = mk.link(mk.contracts.Mbarrier, empty, remote=0, scope=scope, shared=shared)
        done = mk.link(mk.contracts.Mbarrier, copied, cta_group=2, cta_mask=3)
        rows = W((address, 0, 128, 0, 8))
        with txl.if_(rank == 1), txl.then_(), mk.task("load_peer"):
            given = (rows, W(note[:])) if generic else (rows,)
            mk.take(launch, 1, owns=given)
            values = txl.alloc_local((8,), txl.u32)
            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x8.b32"](*(values[i] for i in range(8)), base)
            txl.ptx["tcgen05.wait::ld.sync.aligned"]()
            if giver_fence:
                txl.ptx.tcgen05.fence__before_thread_sync()
            if generic:
                txl.ptx.st.shared.u32(note.ptr_to([lane]), values[0])
            txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                mk.give(returned, 0, at=(0, 0), owns=given)
        with txl.if_((rank == 0) & (lane == 0)), txl.then_(), mk.task("copy_pair"):
            peer = (W((address, 0, 128, 0, 8), ctas=(1, 2)),) + (
                (W(note[:], ctas=(1, 2)),) if generic else ()
            )
            inputs = W(source[:], ctas=(0, 2))
            target = W((address, 0, 128, 0, 8), ctas=(0, 1))
            mk.take(launch, 1, owns=(target, inputs))
            mk.take(returned, 0, at=(0, 0), owns=peer)
            txl.ptx.tcgen05.fence__after_thread_sync()
            descriptor = txl.SmemDescriptor()
            descriptor.init(source.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
            txl.ptx["tcgen05.cp.cta_group::2.128x256b"](base, descriptor.desc)
            mk.give(
                done,
                0,
                at=(0, 0),
                owns=(W((address, 0, 128, 0, 8), ctas=(0, 2)), inputs),
                completion="tcgen05",
            )
            mk.give(launch, 1, owns=peer[1:])
        with mk.task("read_copy", rank):
            mine = (W((address, 0, 128, 0, 8)), W(source[:]))
            mk.take(done, 0, at=(0, 0), owns=mine)
            txl.ptx.tcgen05.fence__after_thread_sync()
            values = txl.alloc_local((8,), txl.u32)
            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x8.b32"](*(values[i] for i in range(8)), base)
            txl.ptx["tcgen05.wait::ld.sync.aligned"]()
            mk.give(launch, 2, owns=mine)
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cluster_sync()
        _dealloc(base, 2)

    return kernel.func


def test_a_tmem_return_to_the_peer_is_clean_at_cluster_scope():
    clean(check(_peer_return(), workers=2, num_sm=2))


def test_a_tmem_return_to_the_peer_at_cta_scope_is_a_warning():
    # W-scope (user, 2026-11-21): a cross-CTA mbarrier handoff at .cta scope synchronizes, with a warning.
    warning(check(_peer_return(scope="cta"), workers=2, num_sm=2), r"accepted: W-scope")


def test_a_cluster_scope_release_carries_generic_memory():
    clean(check(_peer_return(generic=True), workers=2, num_sm=2))


def test_the_restricted_fence_carries_its_shared_memory_and_fenced_tensor_memory():
    # fence.release.sync_restrict::shared::cta.cluster releases CTA 1's shared word; the TMEM rows need no release
    # (PTX 9.7.18.6.4.4: tcgen05.fence::before_thread_sync; mbarrier.arrive.relaxed.cluster).
    clean(check(_peer_return(shared=True, generic=True), workers=2, num_sm=2))


def test_the_restricted_fence_without_the_tcgen05_fence_is_a_warning():
    # Without the fence CTA 1's tcgen05.ld reaches CTA 0's copy over the same columns only through the handoff (W-tcgen).
    warning(
        check(_peer_return(shared=True, generic=True, giver_fence=False), workers=2, num_sm=2),
        UNFENCED,
    )
