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


def _tail(*, start=8, missing_row=False):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel(tm: txl.Ptr(txl.TensorMap)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((8, 32), txl.u32, align=128)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("tail_load", 0):
                source = R((tm, (0, 32), (start + int(missing_row), start + 8)))
                mk.take(launch, 0, owns=(source, W(stage[:])))
                mk.give(ready, 0, at=(0, 0), owns=(), completion="target", tx=1024)
                txl.ptx[
                    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                ](
                    stage.ptr_to([0, 0]),
                    txl.address_of(tm),
                    txl.int32(0),
                    txl.int32(start),
                    bar.ptr_to([0]),
                )
                mk.give(ready, 0, at=(0, 0), owns=(W(stage[:]), source), completion="target")
        with txl.if_(warp == 1), txl.then_():
            with mk.task("consume", 0):
                mk.take(ready, 0, at=(0, 0), owns=R(stage[:]))
                value = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(value, stage.ptr_to([0, lane]))
                txl.cuda.warp_sync()
                mk.give(launch, 0, owns=R(stage[:]))

    from tests.analysis_tools.megaverify.support import aligned_copy
    from tirx_harness.numsim.cases import TensorMap

    data = aligned_copy(np.arange(320, dtype=np.uint32).reshape(10, 32))
    tm = TensorMap(
        base=data,
        dtype="uint32",
        global_shape=(32, 10),
        global_strides=(128,),
        box_shape=(32, 8),
        element_strides=(1, 1),
        swizzle=None,
        fill_mode="none",
    ).numpy()
    return kernel.func, dict(tm=tm)


@pytest.mark.parametrize("start", [8, 16, -2])
def test_zero_filled_tensor_map_box_owns_only_valid_backing(start):
    clean(check(*_tail(start=start)))


def test_tail_clipping_does_not_authorize_missing_valid_row():
    error(check(*_tail(missing_row=True)), r"(no permission|no declared permission|reaches bytes)")
