"""The giver wrote the buffer through the generic proxy, so an async-proxy read after the take needs a proxy fence
(PTX 9.7.9.26.2). Warp 2 joined warp 1's take with a piece warp 1 did not take, and warp 3 joined after it: warp 3 is
a taker of that piece too, not of warp 1's pieces only, so its own fence bridges its read."""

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


def _case(fence):
    @cuda_kernel(warps=4, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((96,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((64,), txl.i32, align=128)
        bar = txl.MBarrier(pool, 1)
        epoch = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1), (epoch, 3))
        launch = mk.link()
        handed = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp == 0), txl.then_():
                with mk.task("source", 0):
                    mk.take(launch, 0, owns=W(data[:]))
                    txl.ptx.st.shared.s32(data.ptr_to([0]), txl.int32(1))
                    txl.ptx.st.shared.s32(data.ptr_to([32]), txl.int32(2))
                    mk.give(handed, 0, at=(0,), owns=W(data[:]))
            with txl.if_(warp >= 1), txl.then_():
                lo = txl.Select(warp == 1, txl.int32(0), txl.int32(32))
                # A release of each warp after the CTA barrier: no other warp knows what follows it.
                epoch.arrive(0)
                with mk.task("sink", 0):
                    mk.take(handed, 0, at=(0, 0), owns=W(data[lo : lo + 32]))
                    if fence:
                        txl.ptx.fence.proxy.async_.shared__cta()
                    else:
                        with txl.if_(warp != 3), txl.then_():
                            txl.ptx.fence.proxy.async_.shared__cta()
                    at = (warp - 1) * txl.int32(32)
                    mk.take(launch, warp, owns=W(out[at : at + 32]))
                    txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                        out.ptr_to([at]), data.ptr_to([lo]), txl.uint32(128)
                    )
                    txl.ptx.cp.async_.bulk.commit_group()
                    txl.ptx.cp.async_.bulk.wait_group(0)

    return kernel.func, dict(out=np.zeros(96, np.int32))


@pytest.mark.parametrize("fence", [True, False])
def test_a_late_joiner_takes_the_pieces_an_earlier_joiner_added(fence):
    report = check(*_case(fence))
    if fence:
        clean(report)
    else:
        error(report, r"cross-proxy handoff without a proxy fence after the take")
