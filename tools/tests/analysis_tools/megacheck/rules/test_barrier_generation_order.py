"""Impl contract M-gen: the program, not one schedule, fixes each barrier generation.

A hardware barrier counts arrivals and does not check who arrives: the negative
cases also have schedules in which another arrival completes the generation first.
"""

import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megacheck.support import (
    R,
    W,
    check,
    clean,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megacheck as mk


def named_case(*, intruder=False):
    """intruder: warp 1 can pass barrier 1 with warp 2 before warp 0 wrote S."""

    @cuda_kernel(warps=4, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((1,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        s = pool.alloc((1,), txl.u32)
        pool.commit()
        launcher = mk.link()
        named = mk.link(mk.contracts.NamedBarrier, count=64)
        with txl.if_(warp == 0), txl.then_():
            with mk.task("write", 0):
                with txl.if_(lane == 0), txl.then_():
                    mk.take(launcher, 0, owns=W(s[:]))
                    txl.ptx.st.shared.u32(s.ptr_to([0]), txl.uint32(7))
                mk.give(named, 0, at=(1,), owns=W(s[:]))
        if intruder:
            with txl.if_(warp == 2), txl.then_():
                txl.ptx.bar.arrive(txl.uint32(1), txl.uint32(64))
            with txl.if_(warp == 3), txl.then_():
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
        with txl.if_(warp == 1), txl.then_():
            with mk.task("read", 0):
                mk.take(named, 0, at=(1,), owns=R(s[:]))
                with txl.if_(lane == 0), txl.then_():
                    mk.take(launcher, 1, owns=W(out[:]))
                    value = txl.local_scalar(txl.u32)
                    txl.ptx.ld.shared.u32(value, s.ptr_to([0]))
                    txl.ptx.st.global_.u32(out.ptr_to([0]), value)
                    mk.give(launcher, 1, owns=W(out[:]))

    return kernel.func, {"out": np.zeros(1, np.uint32)}


def lap_case(*, consumer_frees):
    """Without ``consumer_frees`` the producers are ordered, but warp 0 is not
    ordered after warp 2 consumed generation 0, so it can lap the consumer."""

    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((2,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        slots = pool.alloc((2,), txl.u32)
        bar = txl.MBarrier(pool, 1)
        step = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1), (step, 1))
        launcher = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        nxt = mk.link(mk.contracts.Mbarrier, step)
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp == 1), txl.then_():
                with mk.task("produce", 0):
                    slot = W(slots[0:1])
                    mk.take(launcher, 0, owns=slot)
                    txl.ptx.st.shared.u32(slots.ptr_to([0]), txl.uint32(1))
                    mk.give(full, 0, at=(0, 0), owns=slot)
                    if not consumer_frees:
                        mk.give(nxt, 0, at=(0, 0), owns=())
            with txl.if_(warp == 0), txl.then_():
                with mk.task("produce", 1):
                    slot = W(slots[1:2])
                    mk.take(launcher, 1, owns=slot)
                    mk.take(nxt, 0, at=(0, 0), owns=())
                    txl.ptx.st.shared.u32(slots.ptr_to([1]), txl.uint32(2))
                    mk.give(full, 1, at=(0, 1), owns=slot)
            with txl.if_(warp == 2), txl.then_():
                for item in range(2):
                    with mk.task("consume", item):
                        owns = (R(slots[item : item + 1]), W(out[item : item + 1]))
                        mk.take(full, item, at=(0, item), owns=owns[0])
                        mk.take(launcher, 2 + item, owns=owns[1])
                        value = txl.local_scalar(txl.u32)
                        txl.ptx.ld.shared.u32(value, slots.ptr_to([item]))
                        txl.ptx.st.global_.u32(out.ptr_to([item]), value)
                        mk.give(launcher, 4, owns=owns)
                        if consumer_frees and item == 0:
                            mk.give(nxt, 0, at=(0, 0), owns=())

    return kernel.func, {"out": np.zeros(2, np.uint32)}


def test_named_barrier_with_fixed_participants_is_clean():
    clean(check(*named_case()))


def test_named_barrier_impl_shared_with_raw_arrivals_is_rejected():
    error(
        check(*named_case(intruder=True)), r"is not ordered after every contribution to generation"
    )


def test_mbarrier_generation_after_its_consumption_is_clean():
    clean(check(*lap_case(consumer_frees=True)))


def test_mbarrier_producer_may_not_lap_its_consumer():
    error(check(*lap_case(consumer_frees=False)), r"joins generation 1.*consumed generation 0")


def expect_tx_case(*, waits):
    """Warp 0 completes generation 0 of ``bar`` and then signals warp 1, which arms generation 1 with a raw
    ``mbarrier.expect_tx``; with ``waits`` it first waits for generation 0 of ``bar``."""

    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        signal = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1), (signal, 1))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            bar.arrive(0)
            signal.arrive(0)
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            signal.wait(0, 0)
            if waits:
                bar.wait(0, 0)
            txl.ptx.mbarrier.expect_tx.shared.b64(bar.ptr_to([0]), txl.uint32(0))

    return kernel.func, {}


def test_expect_tx_after_the_wait_for_the_previous_generation_is_clean():
    clean(check(*expect_tx_case(waits=True)))


def test_expect_tx_joins_generation_order():
    error(
        check(*expect_tx_case(waits=False)),
        r"mbarrier.expect_tx on mbarrier .* joins generation 1 before any wait",
    )
