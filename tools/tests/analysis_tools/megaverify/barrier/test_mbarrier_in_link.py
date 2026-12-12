"""M-link: inside a Task every mbarrier operation is a give or take of a link; the Residual is not restricted."""

import numpy as np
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


def handoff(how):
    """Warp 0 writes a shared word, warp 1 reads it after an mbarrier generation: as a link between two Tasks, as raw
    arrive and wait inside one Task, as the contract's calls without the link, or as raw calls in the Residual."""

    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((1,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        slot = pool.alloc((1,), txl.u32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar)
        contract = mk.contracts.Mbarrier(bar)

        def write():
            txl.ptx.st.shared.u32(slot.ptr_to([0]), txl.uint32(7))

        def read():
            v = txl.local_scalar(txl.u32)
            txl.ptx.ld.shared.u32(v, slot.ptr_to([0]))
            txl.ptx.st.global_.u32(out.ptr_to([0]), v)

        if how == "residual":
            with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                write()
                bar.arrive(0)
            with txl.if_((warp == 1) & (lane == 0)), txl.then_():
                bar.wait(0, 0)
                read()
            return
        if how == "link":
            with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                with mk.task("produce", 0):
                    mk.take(launch, 0, owns=W(slot[:]))
                    write()
                    mk.give(ready, 0, at=(0, 0), owns=W(slot[:]))
            with txl.if_((warp == 1) & (lane == 0)), txl.then_():
                with mk.task("consume", 0):
                    mk.take(ready, 0, at=(0, 0), owns=W(slot[:]))
                    mk.take(launch, 1, owns=W(out[:]))
                    read()
                    mk.give(launch, 2, owns=(W(slot[:]), W(out[:])))
            return
        with txl.if_(lane == 0), txl.then_():
            with mk.task("both", 0):
                mk.take(launch, 0, owns=(W(slot[:]), W(out[:])))
                with txl.if_(warp == 0), txl.then_():
                    write()
                    if how == "raw":
                        bar.arrive(0)
                    else:
                        contract._give(0, at=(0, 0), completion="thread")
                with txl.if_(warp == 1), txl.then_():
                    if how == "raw":
                        bar.wait(0, 0)
                    else:
                        contract._take(0, at=(0, 0))
                    read()
        txl.cuda.cta_sync()

    return kernel.func, {"out": np.zeros(1, np.uint32)}


def test_a_handoff_between_tasks_is_a_link():
    clean(check(*handoff("link")))


@pytest.mark.parametrize("how", ["raw", "contract"])
def test_an_mbarrier_operation_inside_a_task_outside_a_link_is_rejected(how):
    error(
        check(*handoff(how)),
        r"mbarrier\.arrive by warp 0 in Task \"both\" .*outside any link operation.*\(M-link\)",
    )


def test_the_residual_may_use_mbarriers():
    clean(check(*handoff("residual")))


def test_expect_tx_inside_a_task_outside_a_link_is_rejected():
    @cuda_kernel(warps=1, grid=1, arch="sm_100a")
    def kernel():
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with mk.task("arm", 0):
                txl.ptx.mbarrier.expect_tx.shared.b64(bar.ptr_to([0]), txl.uint32(0))

    error(check(kernel.func), r"mbarrier\.expect_tx by warp 0 in Task \"arm\".*\(M-link\)")


def test_a_raw_mbarrier_outside_the_task_does_not_order_its_threads():
    """The Task's warps leave it, synchronize through a raw mbarrier in the Residual and come back: the Task instance
    takes no order from that wait, so its write and read race."""

    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((1,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        slot = pool.alloc((1,), txl.u32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        with txl.if_(lane == 0), txl.then_():
            with mk.task("both", 0):
                mk.take(launch, 0, owns=(W(slot[:]), W(out[:])))
                with txl.if_(warp == 0), txl.then_():
                    txl.ptx.st.shared.u32(slot.ptr_to([0]), txl.uint32(7))
            with txl.if_(warp == 0), txl.then_():
                bar.arrive(0)
            with txl.if_(warp == 1), txl.then_():
                bar.wait(0, 0)
            with mk.task("both", 0):
                with txl.if_(warp == 1), txl.then_():
                    v = txl.local_scalar(txl.u32)
                    txl.ptx.ld.shared.u32(v, slot.ptr_to([0]))
                    txl.ptx.st.global_.u32(out.ptr_to([0]), v)
        txl.cuda.cta_sync()

    error(
        check(kernel.func, {"out": np.zeros(1, np.uint32)}),
        r"unordered write/read on shared.*Task \"both\"",
    )


def test_a_link_in_side_tasks_does_not_order_another_instance():
    """Warps 0 and 1 share Task "big", which holds `slot`; warp 0 writes it and gives an owns=() link from a side Task,
    warp 1 takes it in another side Task, both come back and warp 1 reads: "big" takes no order from its threads'
    link operations in other instances, so the bytes must travel with the handoff."""

    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((1,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        slot = pool.alloc((1,), txl.u32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        signal = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(lane == 0), txl.then_():
            with mk.task("big", 0):
                mk.take(launch, 0, owns=(W(slot[:]), W(out[:])))
                with txl.if_(warp == 0), txl.then_():
                    txl.ptx.st.shared.u32(slot.ptr_to([0]), txl.uint32(7))
            with txl.if_(warp == 0), txl.then_():
                with mk.task("side_give", 0):
                    mk.give(signal, 0, at=(0,), owns=())
            with txl.if_(warp == 1), txl.then_():
                with mk.task("side_take", 0):
                    mk.take(signal, 0, at=(0, 0), owns=())
            with mk.task("big", 0):
                with txl.if_(warp == 1), txl.then_():
                    v = txl.local_scalar(txl.u32)
                    txl.ptx.ld.shared.u32(v, slot.ptr_to([0]))
                    txl.ptx.st.global_.u32(out.ptr_to([0]), v)
        txl.cuda.cta_sync()

    error(
        check(kernel.func, {"out": np.zeros(1, np.uint32)}),
        r"unordered write/read on shared.*Task \"big\"",
    )
