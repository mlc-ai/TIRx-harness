"""PTX 9.7.18.6.4.4: a thread that observes another thread's tcgen05 work through a synchronization executes
``tcgen05.fence::after_thread_sync`` before its own tcgen05 access; 9.7.18.6.4.2 (example 2) asks the same after the
thread's own commit is observed. Returns to the launch and retakes are no instructions: the fence may stand before
the return, between the return and the retake, or after the retake. 9.7.18.6.4.1: a pipelined successor of the
same thread's work needs "no explicit ordering mechanism", after a retake too.
"""

import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    check,
    clean,
    cuda_kernel,
    init_barriers,
    warning,
)
from tirx_harness import megaverify as mk

FENCE = r"M-tcgen"
# W-tcgen (user, 2026-11-21): a missing tcgen05 fence or wait with the synchronization in place is a warning.
UNFENCED = r"accepted: W-tcgen"


def _case(where):
    @cuda_kernel(warps=5, grid=1, arch="sm_100a")
    def kernel():
        warp = txl.warp_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        bars = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bars, 32))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        launcher = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bars)
        block = W((address, 0, 32, 0, 32))
        with txl.if_(warp == 0), txl.then_(), mk.task("store"):
            mk.take(launcher, 0, owns=block)
            txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                base, *(txl.uint32(7) for _ in range(32))
            )
            txl.ptx["tcgen05.wait::st.sync.aligned"]()
            txl.ptx.tcgen05.fence__before_thread_sync()
            mk.give(full, 0, at=(0, 0), owns=block)
        with txl.if_(warp == 4), txl.then_():
            with mk.task("receive"):
                mk.take(full, 0, at=(0, 0), owns=block)
                if where == "before_return":
                    txl.ptx.tcgen05.fence__after_thread_sync()
                mk.give(launcher, 1, owns=block)
            if where == "between":
                txl.ptx.tcgen05.fence__after_thread_sync()
            with mk.task("load"):
                mk.take(launcher, 1, owns=block)
                if where == "after_retake":
                    txl.ptx.tcgen05.fence__after_thread_sync()
                values = txl.alloc_local((32,), txl.u32)
                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                    *(values[i] for i in range(32)), base
                )
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                mk.give(launcher, 1, owns=block)
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func


@pytest.mark.parametrize("where", ["before_return", "between", "after_retake"])
def test_a_fence_anywhere_after_the_wait_is_clean(where):
    clean(check(_case(where)))


def test_a_launch_round_trip_without_the_fence_is_a_warning():
    warning(check(_case(None)), UNFENCED)


def _own_case(successor):
    """``successor``: "mma" reads A (cp -> mma A read is a pair of PTX 9.7.18.6.2); "copy" writes A again (cp -> cp
    is no pair)."""

    @cuda_kernel(warps=1, grid=1, arch="sm_100a")
    def kernel():
        lane = txl.lane_id()
        pool = txl.smem_pool()
        source = pool.alloc((1024,), txl.u32, align=1024)
        rhs = pool.alloc((1024,), txl.u32, align=1024)
        address = pool.alloc((1,), txl.u32)
        completed = txl.TCGen05Bar(pool, 2)
        pool.commit()
        init_barriers((completed, 1))
        launcher = mk.link()
        done = mk.link(mk.contracts.Mbarrier, completed)
        txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
            address.ptr_to([0]), txl.uint32(32)
        )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        a_desc, b_desc = txl.SmemDescriptor(), txl.SmemDescriptor()
        a_desc.init(source.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
        b_desc.init(rhs.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
        a = W((address, 0, 8))
        accumulator = W((address, 16, 32))

        with txl.if_(lane == 0), txl.then_():
            with mk.task("initialize"):
                mk.take(launcher, 0, owns=(W(source[:]), W(rhs[:])))
                with txl.serial(1024) as i:
                    txl.ptx.st.shared.u32(source.ptr_to([i]), txl.uint32(0))
                    txl.ptx.st.shared.u32(rhs.ptr_to([i]), txl.uint32(0))
                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(launcher, 0, owns=(W(source[:]), W(rhs[:])))
            with mk.task("fill"):
                owns = (R(source[:]), a)
                mk.take(launcher, 1, owns=owns)
                txl.ptx["tcgen05.cp.cta_group::1.128x256b"](base, a_desc.desc)
                mk.give(done, 0, at=(0, 0), owns=owns, completion="tcgen05")
            with mk.task("filled"):
                mk.take(done, 0, at=(0, 0), owns=owns)
                mk.give(launcher, 1, owns=owns)
            with mk.task("use"):
                if successor == "mma":
                    owns = (a, R(rhs[:]), accumulator)
                    mk.take(launcher, 2, owns=owns)
                    txl.ptx["tcgen05.mma.cta_group::1.kind::f16"](
                        base + txl.uint32(16),
                        base,
                        b_desc.desc,
                        txl.uint32(0x08040010),
                        *(txl.uint32(0) for _ in range(4)),
                        txl.ptx.pred(False),
                    )
                else:
                    owns = (a, R(source[:]))
                    mk.take(launcher, 1, owns=owns)
                    if successor == "fenced_copy":
                        txl.ptx.tcgen05.fence__after_thread_sync()
                    txl.ptx["tcgen05.cp.cta_group::1.128x256b"](base, a_desc.desc)
                mk.give(done, 1, at=(1, 0), owns=owns, completion="tcgen05")
            with mk.task("finish"):
                mk.take(done, 1, at=(1, 0), owns=owns)
                mk.give(launcher, 3, owns=owns)

        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func


@pytest.mark.parametrize("successor", ["mma", "fenced_copy"])
def test_own_work_after_a_round_trip_needs_the_fence_or_a_pipelined_successor(successor):
    clean(check(_own_case(successor)))


def test_own_unpipelined_successor_after_a_round_trip_without_the_fence_is_a_warning():
    warning(check(_own_case("copy")), UNFENCED)
