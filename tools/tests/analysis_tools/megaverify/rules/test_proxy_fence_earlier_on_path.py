"""The named barrier does not order warp 1's second fence before warp 2's async-proxy read, but the first fence orders the
generic writes before that read (PTX 9.7.9.26.2): keeping only each lane's latest fence is wrong."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    W,
    check,
    clean,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megaverify as mk


def _case(first_fence):
    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((32,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32, align=128)
        hand = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((hand, 1))
        launch = mk.link()
        handed = mk.link(mk.contracts.Mbarrier, hand)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("producer", 0):
                mk.take(launch, 0, owns=W(data[:]))
                txl.ptx.st.shared.s32(data.ptr_to([0]), txl.int32(1))
                mk.give(handed, 0, at=(0,), owns=W(data[:]))
        with txl.if_(warp == 1), txl.then_():
            with mk.task("consumer", 0):
                with txl.if_(lane == 0), txl.then_():
                    mk.take(handed, 0, at=(0, 0), owns=W(data[:]))
                    txl.ptx.st.shared.s32(data.ptr_to([1]), txl.int32(2))
                    if first_fence:
                        txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.bar.arrive(txl.uint32(1), txl.uint32(64))
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.fence.proxy.async_.shared__cta()
        with txl.if_(warp == 2), txl.then_():
            with mk.task("consumer", 0):
                with txl.if_(lane == 0), txl.then_():
                    mk.take(launch, 2, owns=W(out[:]))
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                        out.ptr_to([0]), data.ptr_to([0]), txl.uint32(128)
                    )
                    txl.ptx.cp.async_.bulk.commit_group()
                    txl.ptx.cp.async_.bulk.wait_group(0)

    return kernel.func, dict(out=np.zeros(32, np.int32))


@pytest.mark.parametrize("first_fence", [True, False])
def test_an_earlier_fence_of_the_taking_lane_orders_its_writes(first_fence):
    report = check(*_case(first_fence))
    if first_fence:
        clean(report)
    else:
        error(report, r"cross-proxy handoff without a proxy fence after the take")
