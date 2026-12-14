"""checker-design §3.7: a give to the launch releases at once, so every access precedes every participant."""

import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def _kernel(split, sync):
    @cuda_kernel(warps=1, grid=1)
    def kernel():
        lane = txl.lane_id()
        pool = txl.smem_pool()
        total = pool.alloc((1,), txl.f32)
        pool.commit()
        launch = mk.link()
        value = txl.local_scalar(txl.f32)

        def write():
            with txl.if_(lane == 0), txl.then_():
                txl.ptx.st.shared.f32(total.ptr_to([0]), txl.float32(1.0))
            if sync:
                txl.cuda.warp_sync()

        def read():
            txl.ptx.ld.shared.f32(value, total.ptr_to([0]))
            txl.cuda.warp_sync()

        if split:
            with mk.task("stats", 0):
                mk.take(launch, 0, owns=W(total[:]))
                write()
                mk.give(launch, 0, owns=W(total[:]))
            with mk.task("normalize", 0):
                mk.take(launch, 1, owns=W(total[:]))
                read()
                mk.give(launch, 1, owns=W(total[:]))
        else:
            with mk.task("both", 0):
                mk.take(launch, 0, owns=W(total[:]))
                write()
                read()
                mk.give(launch, 0, owns=W(total[:]))

    return kernel.func


@pytest.mark.parametrize("split", [False, True], ids=["one Tile", "across a launcher handoff"])
def test_a_warp_synchronized_write_and_read_are_clean(split):
    clean(check(_kernel(split, sync=True), {}))


def test_an_unsynchronized_read_in_the_same_tile_races():
    error(check(_kernel(split=False, sync=False), {}), r"unordered write/read")


def test_a_launcher_handoff_does_not_order_one_lanes_write_before_another_lanes_take():
    error(
        check(_kernel(split=True, sync=False), {}), r"give releases an access not ordered before it"
    )
