import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    check,
    clean,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megaverify as mk


def case(*, give_twice=False):
    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(x: txl.Tensor((64,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 32))
        launcher = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        owns = (R(x[lane : lane + 1]), R(x[(lane ^ 1) : (lane ^ 1) + 1]))
        given = (*owns, R(x[lane : lane + 1])) if give_twice else owns
        with txl.if_(warp == 0), txl.then_():
            with mk.task("produce", 0):
                mk.take(launcher, 0, owns=owns)
                value = txl.local_scalar(txl.u32)
                txl.ptx.ld.global_.u32(value, x.ptr_to([lane]))
                mk.give(full, 0, at=(0, 0), owns=given)
        with txl.if_(warp == 1), txl.then_():
            with mk.task("consume", 0):
                mk.take(full, 0, at=(0, 0), owns=owns)
                mk.give(launcher, 1, owns=owns)

    return kernel.func, {"x": np.zeros(64, np.uint32)}


def test_regions_named_by_different_lanes_at_different_entries_are_one_claim():
    clean(check(*case()))


def test_a_lane_cannot_give_more_shares_than_it_took():
    error(check(*case(give_twice=True)), r"(no usable covering|gives .* twice|not cover)")
