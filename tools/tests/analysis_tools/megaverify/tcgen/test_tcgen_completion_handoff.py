import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    check,
    clean,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megaverify as mk


def _case(early_return=None, take_before_wait=False):
    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1024,), txl.u32, align=1024)
        address = pool.alloc((1,), txl.i32)
        loaded_bar, done_bar = txl.MBarrier(pool, 1), txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((loaded_bar, 1), (done_bar, 1))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        launch = mk.link()
        loaded = mk.link(mk.contracts.Mbarrier, loaded_bar)
        done = mk.link(mk.contracts.Mbarrier, done_bar)
        tm = W((address, 0, 8))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_(), mk.task("initialize"):
            mk.take(launch, 0, owns=W(data[:]))
            with txl.serial(1024) as i:
                txl.ptx.st.shared.u32(data.ptr_to([i]), txl.uint32(0))
            txl.ptx.fence.proxy.async_.shared__cta()
            mk.give(loaded, 0, at=(0, 0), owns=W(data[:]))
        with txl.if_((warp == 1) & (lane == 0)), txl.then_(), mk.task("copy"):
            mk.take(loaded, 0, at=(0, 0), owns=R(data[:]))
            mk.take(launch, 0, owns=tm)
            descriptor = txl.SmemDescriptor()
            descriptor.init(data.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
            txl.ptx["tcgen05.cp.cta_group::1.128x256b"](base, descriptor.desc)
            if early_return == "before_commit":
                mk.give(launch, 0, owns=R(data[:]))
            mk.give(
                done,
                0,
                at=(0, 0),
                owns=tm if early_return else (tm, R(data[:])),
                completion="tcgen05",
            )
            if early_return == "after_commit":
                mk.give(launch, 0, owns=R(data[:]))
        with txl.if_((warp == 2) & (lane == 0)), txl.then_(), mk.task("reuse"):
            if take_before_wait:
                mk.take(launch, 0, owns=W(data[:]))
            mk.take(done, 0, at=(0, 0), owns=tm if early_return else (tm, W(data[:])))
            if early_return and not take_before_wait:
                mk.take(launch, 0, owns=W(data[:]))
            txl.ptx.fence.proxy.async_.shared__cta()
            txl.ptx.st.shared.u32(data.ptr_to([0]), txl.uint32(9))
            mk.give(launch, 0, owns=(tm, W(data[:])))
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func


@pytest.mark.parametrize("early_return", [None, "before_commit", "after_commit"])
def test_operand_take_observes_the_actual_completion_boundary(early_return):
    report = check(_case(early_return))
    if early_return:
        error(report, r"asynchronous read .*give releases an access not ordered before it")
    else:
        clean(report)


def test_a_commit_without_its_acquire_does_not_order_a_take():
    error(
        check(_case("after_commit", take_before_wait=True)),
        r"(take precedes observed asynchronous completion|without happening after|live shares)",
    )
