"""PTX 9.7.18.6.3: a tcgen05 operation after ``tcgen05.fence::after_thread_sync``
is ordered after every prior synchronization of the thread, so two Tensor Memory
takes may share one fence. Without a fence after a take's wait and before the
taking threads' first tcgen05 access the checker warns (W-tcgen).
"""

import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    W,
    check,
    clean,
    cuda_kernel,
    init_barriers,
    warning,
)
from tirx_harness import megaverify as mk

FENCE = r"tcgen05\.fence|M-tcgen"


def _case(first_fence, second_fence):
    @cuda_kernel(warps=5, grid=1, arch="sm_100a")
    def kernel():
        warp = txl.warp_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        bars = txl.MBarrier(pool, 2)
        pool.commit()
        init_barriers((bars, 32))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(64)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        launcher = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bars)
        blocks = (W((address, 0, 32, 0, 32)), W((address, 0, 32, 32, 64)))
        with txl.if_(warp == 0), txl.then_(), mk.task("store"):
            mk.take(launcher, 0, owns=blocks)
            for block in range(2):
                txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                    base + txl.uint32(32 * block), *(txl.uint32(7) for _ in range(32))
                )
            txl.ptx["tcgen05.wait::st.sync.aligned"]()
            txl.ptx.tcgen05.fence__before_thread_sync()
            for block in range(2):
                mk.give(full, block, at=(block, 0), owns=blocks[block])
        with txl.if_(warp == 4), txl.then_(), mk.task("load"):
            mk.take(full, 0, at=(0, 0), owns=blocks[0])
            if first_fence:
                txl.ptx.tcgen05.fence__after_thread_sync()
            mk.take(full, 1, at=(1, 0), owns=blocks[1])
            if second_fence:
                txl.ptx.tcgen05.fence__after_thread_sync()
            values = txl.alloc_local((32,), txl.u32)
            for block in range(2):
                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                    *(values[i] for i in range(32)), base + txl.uint32(32 * block)
                )
            txl.ptx["tcgen05.wait::ld.sync.aligned"]()
            mk.give(launcher, 1, owns=blocks)
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(64))

    return kernel.func


def test_one_fence_after_both_waits_is_clean():
    clean(check(_case(False, True)))


def test_both_takes_with_their_own_fence_are_clean():
    clean(check(_case(True, True)))


@pytest.mark.parametrize("fences", [(False, False), (True, False)])
def test_a_wait_without_a_later_fence_is_a_warning(fences):
    # W-tcgen (user, 2026-11-21): a missing tcgen05 fence with the synchronization in place is a warning.
    warning(check(_case(*fences)), r"accepted: W-tcgen")


def test_the_link_has_no_fence_options():
    # The fences are the program's own code (user, 2026-11-22: tmem removed).
    with pytest.raises(TypeError):
        mk.link(mk.contracts.Mbarrier, None, tmem=True)
    with pytest.raises(TypeError):
        mk.contracts.Mbarrier._take(
            mk.link(mk.contracts.Mbarrier, None).contract, 0, at=(0, 0), fence=False
        )
