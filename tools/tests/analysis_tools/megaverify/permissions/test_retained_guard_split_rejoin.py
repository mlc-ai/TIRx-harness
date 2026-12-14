import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    aligned_copy,
    check,
    clean,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megaverify as mk
from tirx_harness.numsim.cases import TensorMap


def split_rejoin(*, missing_join=False):
    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(tm: txl.Ptr(txl.TensorMap), data: txl.Tensor((32,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        target = pool.alloc((32,), txl.u32, align=128)
        ready = txl.MBarrier(pool, 1)
        handed = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((ready, 1), (handed, 1))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, ready)
        joined = mk.link(mk.contracts.Mbarrier, handed)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            whole = R((tm, (0, 32), (0, 1)))
            pieces = (R((tm, (0, 16), (0, 1))), R((tm, (16, 32), (0, 1))))
            with mk.task("actual_read", 0):
                mk.take(launch, 0, owns=(whole, W(target[:])))
                mk.give(full, 0, at=(0, 0), completion="target", tx=128, owns=())
                txl.ptx[
                    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                ](
                    target.ptr_to([0]),
                    txl.address_of(tm),
                    txl.int32(0),
                    txl.int32(0),
                    ready.ptr_to([0]),
                )
                mk.give(full, 0, at=(0, 0), completion="target", owns=(whole, W(target[:])))
            with mk.task("actual_read_landed", 0):
                mk.take(full, 0, at=(0, 0), owns=(whole, W(target[:])))
                mk.give(launch, 0, owns=(whole, W(target[:])))
            with txl.serial(8, unroll=False) as turn:
                with mk.task("split_same_read", turn):
                    mk.take(launch, 0, owns=pieces)
                    mk.give(launch, 0, owns=pieces)
                with mk.task("join_same_read", turn):
                    mk.take(launch, 0, owns=whole)
                    mk.give(launch, 0, owns=whole)
            with mk.task("hand_over_read", 0):
                mk.take(launch, 0, owns=whole)
                mk.give(joined, 0, at=(0,), owns=whole)
        with txl.if_((warp == 1) & (lane == 0)), txl.then_(), mk.task("actual_write_after_join", 0):
            if missing_join:
                mk.take(launch, 0, owns=W(data[:]))
            else:
                mk.take(joined, 0, at=(0, 0), owns=W(data[:]))
            txl.ptx.st.global_.u32(data.ptr_to([0]), txl.uint32(7))
            mk.give(launch, 0, owns=W(data[:]))

    data = aligned_copy(np.arange(32, dtype=np.uint32))
    tm = TensorMap(
        base=data,
        dtype="uint32",
        global_shape=(32, 1),
        global_strides=(128,),
        box_shape=(32, 1),
        element_strides=(1, 1),
        swizzle=None,
        fill_mode="none",
    ).numpy()
    return kernel.func, dict(tm=tm, data=data)


@pytest.mark.parametrize("workers", [1, 2])
def test_repeated_read_split_rejoin_preserves_completion(workers):
    fn, inputs = split_rejoin()
    clean(check(fn, inputs, workers=workers))


@pytest.mark.parametrize("workers", [1, 2])
def test_repeated_read_split_rejoin_still_needs_cross_warp_join(workers):
    error(check(*split_rejoin(missing_join=True), workers=workers), r"returned by other threads")
