"""A target completion releases the asynchronous operation's accesses, not a thread's: also one of an earlier Task, whose
bytes came back through the launch (C3)."""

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
    read,
    write,
)
from tirx_harness import megaverify as mk


def _copy_after_a_write(*, word, through_launch):
    """Warp 0 writes `data[word]`, then copies `x` into `data[0:8]` and gives all of `data` with the copy's completion,
    in the same Task or (``through_launch``) after a return to the launch; warp 1 reads `data[word]`."""

    @cuda_kernel(warps=2, grid=1)
    def kernel(x: txl.Tensor((8,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((64,), txl.i32, align=16)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)

        def copy():
            mk.take(launch, 0, owns=R(x[:]))
            txl.ptx.fence.proxy.async_()
            txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                data.ptr_to([0]), x.ptr_to([0]), txl.uint32(32), bar.ptr_to([0])
            )
            mk.give(full, 0, at=(0, 0), owns=(W(data[:]), R(x[:])), completion="target")

        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("write", 0):
                mk.take(launch, 1, owns=W(data[:]))
                write(data, word)
                if through_launch:
                    mk.give(launch, 1, owns=W(data[:]))
                else:
                    copy()
            if through_launch:
                with mk.task("copy", 0):
                    mk.take(launch, 2, owns=W(data[:]))
                    copy()
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("arm", 0):
                mk.give(full, 0, at=(0, 0), owns=(), completion="target", tx=32)
            with mk.task("read", 0):
                mk.take(full, 0, at=(0, 0), owns=(W(data[:]), R(x[:])))
                read(data, word)

    return kernel.func, {"x": np.zeros(8, np.int32)}


@pytest.mark.parametrize("through_launch", [False, True])
def test_a_write_the_copy_overwrites_is_clean(through_launch):
    clean(check(*_copy_after_a_write(word=0, through_launch=through_launch)))


@pytest.mark.parametrize("through_launch", [False, True])
def test_a_write_beside_the_copy_is_not_released_by_its_completion(through_launch):
    error(
        check(*_copy_after_a_write(word=40, through_launch=through_launch)),
        r"the give of .* does not happen after .*\[160, 164\)",
    )
