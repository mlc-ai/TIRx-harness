import numpy as np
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


def _case(*, missing_return=False, missing_wait=False):
    @cuda_kernel(warps=4, grid=1, arch="sm_100a")
    def kernel(source: txl.Tensor((4,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((4,), txl.u32, align=16)
        full, empty = txl.MBarrier(pool, 1), txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((full, 1), (empty, 2))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, full)
        free = mk.link(mk.contracts.Mbarrier, empty)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("initialize", 0):
                mk.take(launch, 0, owns=(R(source[:]), W(stage[:])))
                mk.give(ready, 0, at=(0, 0), owns=(), completion="target", tx=16)
                txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                    stage.ptr_to([0]), source.ptr_to([0]), txl.uint32(16), full.ptr_to([0])
                )
                mk.give(ready, 0, at=(0, 0), owns=(W(stage[:]), R(source[:])), completion="target")
            with mk.task("reuse", 0):
                if missing_wait:
                    mk.take(launch, 0, owns=W(stage[:]))
                else:
                    mk.take(free, 0, at=(0, 0), owns=W(stage[:]))
                txl.ptx["fence.proxy.async.shared::cta"]()
                txl.ptx.st.shared.u32(stage.ptr_to([0]), txl.uint32(7))
                mk.give(launch, 0, owns=W(stage[:]))
        with txl.if_(((warp == 1) | (warp == 2)) & (lane == 0)), txl.then_():
            with mk.task("reader", warp):
                mk.take(ready, 0, at=(0, 0), owns=R(stage[:]))
                value = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(value, stage.ptr_to([warp]))
                txl.ptx["fence.proxy.async.shared::cta"]()
                with txl.if_((warp != 2) | (not missing_return)), txl.then_():
                    mk.give(free, 0, at=(0, 0), owns=R(stage[:]))
                if missing_return:
                    with txl.if_(warp == 2), txl.then_():
                        mk.give(free, 0, at=(0, 0), owns=())

    return kernel.func, dict(source=np.arange(4, dtype=np.uint32))


@pytest.mark.parametrize("workers", [1, 2])
def test_retained_async_reader_rejoin_keeps_real_acquire(workers):
    clean(check(*_case(), workers=workers))


@pytest.mark.parametrize("change", ["missing_wait", "missing_return"])
def test_retained_reader_rejoin_still_requires_actual_returns_and_acquire(change):
    error(
        check(*_case(**{change: True})),
        r"(W needs every share|live shares|without a give|still|permission|not returned)",
    )
