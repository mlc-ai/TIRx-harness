from contextlib import nullcontext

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


def case(*, wait=0, readers=1, marked=True):
    @cuda_kernel(warps=readers + 1, grid=1, arch="sm_100a")
    def kernel(source: txl.Tensor((128,), txl.i32), out: txl.Tensor((32 * readers,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        buf = pool.alloc((128,), txl.i32, align=16)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 32))
        launch = mk.link() if marked else None
        ready = mk.link(mk.contracts.Mbarrier, bar) if marked else None
        with txl.if_(warp == 0), txl.then_():
            with mk.task("copy", 0) if marked else nullcontext():
                if marked:
                    mk.take(launch, 0, owns=(R(source[lane * 4 : lane * 4 + 4]), W(buf[:])))
                txl.ptx["cp.async.cg.shared.global"](
                    buf.ptr_to([lane * 4]), source.ptr_to([lane * 4]), 16, 16
                )
                txl.ptx.cp.async_.commit_group()
                if wait is not None:
                    txl.ptx.cp.async_.wait_group(wait)
                txl.cuda.warp_sync()
                if marked:
                    mk.give(ready, 0, at=(0, 0), owns=W(buf[:]))
                    mk.give(launch, 0, owns=R(source[lane * 4 : lane * 4 + 4]))
                else:
                    bar.arrive(0)
        with txl.if_(warp > 0), txl.then_():
            with mk.task("read_copy", warp) if marked else nullcontext():
                if marked:
                    mk.take(ready, 0, at=(0, 0), owns=R(buf[:]))
                else:
                    bar.wait(0, 0)
                value = txl.local_scalar(txl.i32)
                txl.ptx.ld.shared.s32(value, buf.ptr_to([lane * 4]))
                txl.cuda.warp_sync()
                if marked:
                    mk.give(launch, warp, owns=R(buf[:]))
            index = (warp - 1) * 32 + lane
            with mk.task("store", index) if marked else nullcontext():
                if marked:
                    mk.take(launch, 0, owns=W(out[index : index + 1]))
                txl.ptx.st.global_.s32(out.ptr_to([index]), value)
                if marked:
                    mk.give(launch, 0, owns=W(out[index : index + 1]))

    return kernel.func, {
        "source": np.arange(128, dtype=np.int32),
        "out": np.zeros(32 * readers, dtype=np.int32),
    }


@pytest.mark.parametrize("readers", [1, 2])
@pytest.mark.parametrize("workers", [1, 2])
def test_observed_completion_orders_every_read_loan(readers, workers):
    clean(check(*case(readers=readers), workers=workers))


@pytest.mark.parametrize("readers", [1, 2])
@pytest.mark.parametrize("wait", [None, 1])
@pytest.mark.parametrize("workers", [1, 2])
def test_thread_barrier_cannot_complete_pending_copy(readers, wait, workers):
    error(
        check(*case(readers=readers, wait=wait), workers=workers),
        r"does not happen after the asynchronous write .* by cp.async work",
    )
