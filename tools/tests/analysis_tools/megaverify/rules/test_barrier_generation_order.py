"""Impl contract M-gen: the program, not one schedule, fixes each barrier generation.

A hardware barrier counts arrivals and does not check who arrives: the negative
cases also have schedules in which another arrival completes the generation first.
"""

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
    lane0,
    read,
)
from tirx_harness import megaverify as mk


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


def overtaken_case(*, answers):
    """Warp 0 gives round 0, waits for it and gives round 1; warp 1 waits for round 0. Warp 0 is slow before round 1
    here: a slow warp 1 finds round 1 complete, whose parity is the other one, and waits for ever. With ``answers``
    warp 0 first waits for warp 1's answer."""

    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        round_bar = txl.MBarrier(pool, 1)
        answer_bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((round_bar, 1), (answer_bar, 1))
        rounds = mk.link(mk.contracts.Mbarrier, round_bar)
        answer = mk.link(mk.contracts.Mbarrier, answer_bar)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("give", 0):
                mk.give(rounds, 0, at=(0, 0), owns=())
            with mk.task("give", 1):
                mk.take(rounds, 0, at=(0, 0), owns=())
                if answers:
                    mk.take(answer, 0, at=(0, 0), owns=())
                spin = txl.local_scalar("int32", init=0)
                with txl.serial(256, unroll=False):
                    txl.assign(spin, spin + 1)
                mk.give(rounds, 1, at=(0, 1), owns=())
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("wait", 0):
                mk.take(rounds, 0, at=(0, 0), owns=())
                if answers:
                    mk.give(answer, 0, at=(0, 0), owns=())

    return kernel.func, {}


def overtaken_initial_phase_case(*, answers):
    """Warp 1 waits for the phase complete at the start (a ring's free slot) while warp 0 arrives on generation 0,
    after warp 1's answer with ``answers``."""

    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        free = txl.MBarrier(pool, 1)
        answer = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((free, 1), (answer, 1))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            if answers:
                answer.wait(0, 0)
            spin = txl.local_scalar("int32", init=0)
            with txl.serial(256, unroll=False):
                txl.assign(spin, spin + 1)
            free.arrive(0)
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            free.wait(0, 1)
            answer.arrive(0)

    return kernel.func, {}


@pytest.mark.parametrize("case", [overtaken_case, overtaken_initial_phase_case])
def test_a_round_after_every_wait_for_the_one_before_is_clean(case):
    clean(check(*case(answers=True)))


@pytest.mark.parametrize("case", [overtaken_case, overtaken_initial_phase_case])
def test_a_round_may_not_overtake_a_wait_for_the_one_before(case):
    error(check(*case(answers=False)), r"no contribution to it happens after that wait.*\(M-gen\)")


def armed_case(*, answers):
    """Warp 1 waits for round 0, arms round 1 with a standalone expect_tx and copies into `data`; warp 0's arrive
    completes round 1, after which warp 2 reads `data`. With a slow warp 1 the arrive completes round 1 before the
    expect_tx: warp 1 misses round 0, and warp 2 reads before the copy. With ``answers`` the arrive waits for the
    expect_tx."""

    @cuda_kernel(warps=3, grid=1)
    def kernel(x: txl.Tensor((8,), txl.i32)):
        pool = txl.smem_pool()
        data = pool.alloc((8,), txl.i32, align=16)
        round_bar = txl.MBarrier(pool, 1)
        armed_bar = txl.MBarrier(pool, 1)
        seen_bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((round_bar, 1), (armed_bar, 1), (seen_bar, 1))
        launcher = mk.link()
        rounds = mk.link(mk.contracts.Mbarrier, round_bar)
        armed = mk.link(mk.contracts.Mbarrier, armed_bar)
        seen = mk.link(mk.contracts.Mbarrier, seen_bar)
        owns = (W(data[:]), R(x[:]))
        with lane0(0):
            with mk.task("give", 0):
                mk.give(rounds, 0, at=(0, 0), owns=())
            with mk.task("give", 1):
                mk.take(rounds, 0, at=(0, 0), owns=())
                mk.take(seen, 0, at=(0, 0), owns=())
                if answers:
                    mk.take(armed, 0, at=(0, 0), owns=())
                spin = txl.local_scalar("int32", init=0)
                with txl.serial(2000, unroll=False):
                    txl.assign(spin, spin + 1)
                mk.give(rounds, 1, at=(0, 1), owns=())
        with lane0(1), mk.task("copy", 0):
            mk.take(rounds, 0, at=(0, 0), owns=())
            mk.take(launcher, 0, owns=owns)
            mk.arm(rounds, 1, at=(0, 1), tx=32)
            if answers:
                mk.give(armed, 0, at=(0, 0), owns=())
            txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                data.ptr_to([0]), x.ptr_to([0]), txl.uint32(32), round_bar.ptr_to([0])
            )
            mk.give(rounds, 1, at=(0, 1), owns=owns, completion="target")
        with lane0(2), mk.task("read", 0):
            mk.take(rounds, 0, at=(0, 0), owns=())
            mk.give(seen, 0, at=(0, 0), owns=())
            mk.take(rounds, 1, at=(0, 1), owns=owns)
            read(data, 0)

    return kernel.func, {"x": np.zeros(8, np.int32)}


def test_a_round_whose_arrive_follows_its_expect_tx_is_clean():
    clean(check(*armed_case(answers=True)))


def test_a_round_may_not_complete_before_its_expect_tx():
    error(check(*armed_case(answers=False)), r"before the expect_tx of warp 1.*\(M-gen\)")
