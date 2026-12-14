import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.fixtures.tcgen_access import (
    _tcgen_load_16x256x8 as ld16,
)
from tests.analysis_tools.megaverify.fixtures.tcgen_access import (
    _tcgen_load_32x32x32 as ld32,
)
from tests.analysis_tools.megaverify.fixtures.tcgen_access import (
    _tcgen_store_32x32x32 as st32,
)
from tests.analysis_tools.megaverify.fixtures.tcgen_access import (
    _tcgen_wait_load as wait_ld,
)
from tests.analysis_tools.megaverify.fixtures.tcgen_access import (
    _tcgen_wait_store as wait_st,
)
from tests.analysis_tools.megaverify.support import (
    W,
    check,
    clean,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megaverify as mk


def _completed_stripes(mode, *, split=True, wait=True, shared_dependency=False):
    @cuda_kernel(warps=8, grid=1, arch="sm_100a")
    def kernel():
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.i32, align=4)
        scratch = pool.alloc((128,), txl.f32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        warp = txl.warp_id()
        launch = mk.link()
        done = mk.link(mk.contracts.Mbarrier, bar)
        joined = mk.link(mk.contracts.NamedBarrier, count=128, rendezvous=True)
        init_barriers((bar, 128))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(128)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar("int32")
        txl.ptx.ld.volatile.shared.s32(base, address.ptr_to([0]))
        row = warp % 4 * 32
        with txl.if_(warp < 4), txl.then_():
            with mk.task("initialize", warp):
                mk.take(launch, 0, owns=W((address, row, row + 32, 0, 128)))
                for sub in range(4):
                    st32(base + (row << 16) + sub * 32, [txl.float32(1) for _ in range(32)])
                wait_st()
                # Each lane fences its completed part before the handoff (impl-contracts H7).
                txl.ptx.tcgen05.fence__before_thread_sync()
                mk.give(launch, 0, owns=W((address, row, row + 32, 0, 128)))
            with mk.task("source_work", 0):
                mk.take(launch, 1, owns=W((address, row, row + 32, 0, 128)))
                if shared_dependency:
                    mk.take(
                        launch, 1, owns=W(scratch[row + txl.lane_id() : row + txl.lane_id() + 1])
                    )
                if mode == "read":
                    values = ld16(base + (row << 16))
                    if wait:
                        wait_ld()
                else:
                    for sub in range(4):
                        p = base + (row << 16) + sub * 32
                        values = ld32(p)
                        st32(p, [values[i] * txl.float32(2) for i in range(32)])
                    if wait:
                        wait_ld()
                        wait_st()
                if wait:
                    txl.ptx.tcgen05.fence__before_thread_sync()
                if shared_dependency:
                    txl.ptx.st.shared.f32(scratch.ptr_to([row + txl.lane_id()]), values[0])
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(
                        joined,
                        0,
                        at=(2,),
                        owns=W(scratch[row + txl.lane_id() : row + txl.lane_id() + 1]),
                    )
                mk.give(launch, 1, owns=W((address, row, row + 32, 0, 128)))
            with mk.task("publish", 0):
                mk.take(launch, 2, owns=W((address, row, row + 32, 0, 128)))
                if shared_dependency:
                    mk.take(
                        joined,
                        0,
                        at=(2,),
                        owns=W(scratch[row + txl.lane_id() : row + txl.lane_id() + 1]),
                    )
                else:
                    txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))
                mk.give(
                    done,
                    0,
                    at=(0, 0),
                    owns=(W((address, row, row + 32, 0, 128)),)
                    + (
                        (W(scratch[row + txl.lane_id() : row + txl.lane_id() + 1]),)
                        if shared_dependency
                        else ()
                    ),
                )
        with txl.if_(warp == 4), txl.then_():
            with mk.task("consume_completed", 0):
                owns = (
                    tuple(W((address, r, r + 32, 0, 128)) for r in range(0, 128, 32))
                    if split
                    else W((address, 0, 128))
                )
                if shared_dependency:
                    owns = (*owns, W(scratch[txl.lane_id() : txl.lane_id() + 1]))
                mk.take(done, 0, at=(0, 0), owns=owns)
                txl.ptx.tcgen05.fence__after_thread_sync()
                if shared_dependency:
                    value = txl.local_scalar(txl.f32)
                    txl.ptx.ld.shared.f32(value, scratch.ptr_to([txl.lane_id()]))
                    st32(base, [value for _ in range(32)])
                else:
                    st32(base, [txl.float32(3) for _ in range(32)])
                wait_st()
                txl.cuda.warp_sync()
                mk.give(launch, 3, owns=owns)
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(base, "uint32"), txl.uint32(128)
            )

    return kernel.func


@pytest.mark.parametrize("mode", ["read", "store"])
def test_completed_per_warp_stripes_reach_the_actual_consumer(mode):
    clean(check(_completed_stripes(mode), workers=2))


@pytest.mark.parametrize("mode", ["read", "store"])
def test_stripe_permissions_do_not_replace_actual_completion(mode):
    error(
        check(_completed_stripes(mode, wait=False), workers=2),
        "(unfinished|unordered|tcgen|in flight|different race)",
    )


@pytest.mark.parametrize("wait", [False, True])
def test_generic_shared_data_dependency_does_not_complete_tmem_read(wait):
    report = check(_completed_stripes("read", wait=wait, shared_dependency=True), workers=2)
    if wait:
        clean(report)
    else:
        error(report, "(unfinished|unordered|tcgen|in flight|different race)")
