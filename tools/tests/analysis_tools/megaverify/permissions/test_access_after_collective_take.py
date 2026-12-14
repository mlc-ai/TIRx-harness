import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk

APPEND = mk.permission.APPEND


def collective_take(kind, late_take):
    @cuda_kernel(warps=2, grid=1)
    def kernel(out: txl.Tensor((64,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        tid = warp * 32 + lane
        launch = mk.link()
        owns = kind(out[:])
        if not late_take:
            with txl.if_(tid == 0), txl.then_(), mk.task("scatter", 0):
                mk.take(launch, 0, owns=owns)
        txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
        if late_take:
            with txl.if_(tid == 0), txl.then_(), mk.task("scatter", 0):
                mk.take(launch, 0, owns=owns)
        with mk.task("scatter", 0):
            txl.ptx.st.global_.s32(out.ptr_to([tid]), tid)
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(64))
            with txl.if_(tid == 0), txl.then_():
                mk.give(launch, 0, owns=owns)

    return kernel.func, {"out": np.zeros(64, np.int32)}


@pytest.mark.parametrize("kind", [W, APPEND])
def test_take_before_the_join_orders_every_access(kind):
    clean(check(*collective_take(kind, late_take=False)))


@pytest.mark.parametrize("kind", [W, APPEND])
def test_take_after_the_join_does_not_order_other_lanes(kind):
    error(check(*collective_take(kind, late_take=True)), "no permission covers")
