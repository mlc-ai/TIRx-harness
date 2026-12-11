"""A writer's proxy fence after a warp synchronization still bridges its write: the fence follows the write in the
writer's program order and precedes the barrier, so it lies on the handoff path (checker-design §4).
"""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def _case(fence):
    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(out_map: txl.Ptr(txl.TensorMap)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((32, 4), txl.u32, align=128)
        pool.commit()
        launch = mk.link()
        destination = W((out_map, (0, 4), (0, 32)))
        with mk.task("store", 0):
            mk.take(launch, 0, owns=W(stage[:, :]))
            with txl.if_(warp == 1), txl.then_():
                txl.ptx.st.shared.v4.u32(
                    stage.ptr_to([lane, 0]),
                    txl.uint32(1),
                    txl.uint32(2),
                    txl.uint32(3),
                    txl.uint32(4),
                )
                if fence == "before_sync":
                    txl.ptx.fence.proxy.async_.shared__cta()
                txl.cuda.warp_sync()
                if fence == "after_sync":
                    txl.ptx.fence.proxy.async_.shared__cta()
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
            if fence == "after_barrier":
                with txl.if_(warp == 1), txl.then_():
                    txl.ptx.fence.proxy.async_.shared__cta()
            with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                mk.take(launch, 1, owns=destination)
                txl.ptx["cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"](
                    txl.address_of(out_map), txl.int32(0), txl.int32(0), stage.ptr_to([0, 0])
                )
                txl.ptx.cp.async_.bulk.commit_group()
                txl.ptx.cp.async_.bulk.wait_group(0)
                mk.give(launch, 1, owns=destination)
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
            mk.give(launch, 0, owns=W(stage[:, :]))

    from tests.analysis_tools.megaverify.support import aligned_copy
    from tirx_harness.numsim.cases import TensorMap

    out = aligned_copy(np.zeros((32, 4), np.uint32))
    tm = TensorMap(
        base=out,
        dtype="uint32",
        global_shape=(4, 32),
        global_strides=(16,),
        box_shape=(4, 32),
        element_strides=(1, 1),
        swizzle=None,
        fill_mode="none",
    ).numpy()
    return kernel.func, dict(out_map=tm)


@pytest.mark.parametrize("fence", ["before_sync", "after_sync"])
def test_writer_fence_before_the_handoff_is_clean(fence):
    clean(check(*_case(fence)))


@pytest.mark.parametrize("fence", [None, "after_barrier"])
def test_no_writer_fence_before_the_handoff_is_rejected(fence):
    error(check(*_case(fence)), r"proxy fence")
