import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    check,
    clean,
    cuda_kernel,
    error,
    read,
    write,
)
from tirx_harness import megaverify as mk


def _rendezvous(*, read_early=False):
    @cuda_kernel(warps=2, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32, align=16)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        bar.init(64)
        txl.cuda.cta_sync()
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar)
        mine = W(data[lane : lane + 1])
        with mk.task("publish", (warp, lane)):
            with txl.if_(warp == 0), txl.then_():
                mk.take(launch, 0, owns=mine)
                write(data, lane)
            if read_early:
                with txl.if_(warp == 1), txl.then_():
                    read(data, lane)
            mk.give(
                ready,
                0,
                at=(0, 0),
                completion="thread",
                owns=W(data[lane : lane + txl.if_then_else(warp == 0, 1, 0)]),
            )
        # The rendezvous's take opens the next Task (a give and its take belong to different Tile occurrences).
        with mk.task("read", (warp, lane)):
            mk.take(
                ready, 0, at=(0, 0), owns=W(data[lane : lane + txl.if_then_else(warp == 1, 1, 0)])
            )
            with txl.if_(warp == 1), txl.then_():
                read(data, lane)

    return kernel.func


def test_rendezvous_orders_the_writers_before_the_readers():
    clean(check(_rendezvous(), workers=2))


def test_a_read_before_the_rendezvous_is_a_race():
    error(check(_rendezvous(read_early=True), workers=2), r"unordered|no permission|does not hold")


def _armed_target(*, fault=None):
    """FlashInfer MTP vertical's bar_bc."""
    from tests.analysis_tools.megaverify.support import aligned_copy

    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(source: txl.Tensor((32,), txl.i32), output: txl.Tensor((32,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32, align=128)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        bar.init(64)
        txl.cuda.cta_sync()
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar)

        def copy():
            txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                data.ptr_to([0]), source.ptr_to([0]), txl.uint32(128), bar.ptr_to([0])
            )

        def consume():
            value = txl.local_scalar(txl.i32)
            txl.ptx.ld.shared.s32(value, data.ptr_to([lane]))
            txl.ptx.st.global_.s32(output.ptr_to([lane]), value)

        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("load", 0):
                mk.take(launch, 0, owns=(W(data[:]), R(source[:])))
                copy()
                mk.arm(ready, 0, at=(0,), tx=128)
                mk.give(
                    ready,
                    0,
                    at=(0,),
                    completion="target",
                    arrival_count=32,
                    owns=(W(data[:]), R(source[:])) if fault != "short_payload" else W(data[:16]),
                )
        with txl.if_(warp == 1), txl.then_():
            # The consumers' own arrivals in a Task of their own (a give and its take belong to different Tile
            # occurrences).
            with mk.task("use_arrive", lane):
                mk.give(ready, 0, at=(0,), owns=())
            with mk.task("use", lane):
                mk.take(launch, lane, owns=W(output[lane : lane + 1]))
                mk.take(ready, 0, at=(0, 0), owns=R(data[lane : lane + 1]))
                consume()

    inputs = {
        "source": aligned_copy(np.arange(32, dtype=np.int32)),
        "output": np.full(32, -1, np.int32),
    }
    return kernel.func, inputs


def test_armed_target_give_publishes_the_copy():
    func, inputs = _armed_target()
    clean(check(func, inputs, workers=2))


def test_armed_target_give_of_part_of_the_copy_is_an_error():
    func, inputs = _armed_target(fault="short_payload")
    error(check(func, inputs, workers=2), r"needs every share|no permission")
