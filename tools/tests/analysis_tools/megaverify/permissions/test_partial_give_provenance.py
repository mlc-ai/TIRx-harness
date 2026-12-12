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


def case(bad=False, warps=4, two_takes=False):
    @cuda_kernel(warps=warps, grid=1)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((warps * 64,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        rest = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, warps * 32), (rest, warps * 32))
        launch = mk.link()
        out = mk.link(mk.contracts.Mbarrier, bar)
        tail = mk.link(mk.contracts.Mbarrier, rest)
        tid = txl.thread_id()
        with mk.task("partial_give_then_write", 0):
            if two_takes:
                mk.take(launch, 0, owns=W(data[: warps * 16]))
                mk.take(launch, 1, owns=W(data[warps * 16 :]))
            else:
                mk.take(launch, 0, owns=W(data[:]))
            mk.give(out, 0, owns=W(data[: warps * 32]))
            txl.ptx.st.shared.s32(data.ptr_to([tid if bad else warps * 32 + tid]), txl.int32(9))
            mk.give(tail, 0, owns=W(data[warps * 32 :]))

    return kernel.func


@pytest.mark.parametrize("two_takes", [False, True])
def test_retained_fragment_records_each_actual_collective_take(two_takes):
    clean(check(case(two_takes=two_takes)))


@pytest.mark.parametrize("two_takes", [False, True])
def test_released_fragment_stays_unavailable(two_takes):
    error(check(case(bad=True, two_takes=two_takes)), r"access after give")
