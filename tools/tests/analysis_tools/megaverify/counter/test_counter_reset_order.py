"""C-reset-order: a Counter reset and every give and successful take of its word are ordered by real synchronization."""

import re

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.counter.test_counter_init_words import _counter_case
from tests.analysis_tools.megaverify.support import cuda_kernel, init_barriers
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check
from tirx_harness.megaverify.permission import R, W


def _start_reset(*, ordered):
    """``ordered`` hands the word from the reset to CTAs 1 and 2 through a second Counter, so their give and take
    hold a share of a later epoch."""

    @cuda_kernel(warps=2, grid=3, arch="sm_100a")
    def kernel(counter: txl.Tensor((1,), txl.u32), terminal: txl.Tensor((1,), txl.u32)):
        cta, warp, lane = txl.cta_id(), txl.warp_id(), txl.lane_id()
        launch = mk.link()
        ready = mk.link(mk.contracts.Counter, counter)
        started = mk.link(mk.contracts.Counter, terminal)
        mk.give(started, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_((cta == 0) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("start_reset", 0):
                mk.take(launch, 0, owns=W(counter[:]))
                mk.init(ready, at=0)
                if ordered:
                    mk.give(started, 0, at=(0, 1), owns=W(counter[:]))
        with txl.if_((cta == 1) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("give", 0):
                if ordered:
                    mk.take(started, 0, at=(0, 1), owns=R(counter[:]))
                mk.give(ready, 0, at=(0, 1), owns=())
        with txl.if_((cta == 2) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("take", 0):
                if ordered:
                    mk.take(started, 0, at=(0, 1), owns=R(counter[:]))
                mk.take(ready, 0, at=(0, 1), owns=())

    return kernel.func, dict(counter=np.full(1, 5, np.uint32), terminal=np.zeros(1, np.uint32))


def _reuse_after_end_reset(*, ordered):
    """CTA 0 gives the word; thread 0 of CTA 1 takes and resets it; thread 32 then counts on the word again and
    resets it. ``ordered``: a rendezvous orders thread 32 after thread 0's reset."""

    @cuda_kernel(warps=2, grid=2, arch="sm_100a")
    def kernel(counter: txl.Tensor((1,), txl.u32)):
        cta, tid = txl.cta_id(), txl.thread_id()
        ready = mk.link(mk.contracts.Counter, counter)
        joined = mk.link(mk.contracts.NamedBarrier, count=64, rendezvous=True)
        with txl.if_((cta == 0) & (tid == 0)), txl.then_():
            with mk.task("give", 0):
                mk.give(ready, 0, at=(0, 1), owns=())
        with txl.if_(cta == 1), txl.then_():
            with txl.if_(tid == 0), txl.then_():
                with mk.task("first", 0):
                    mk.take(ready, 0, at=(0, 1), owns=())
                    mk.init(ready, at=0)
            if ordered:
                # The rendezvous's take in an occurrence of its own (a give and its take belong to different Tile
                # occurrences).
                with mk.task("join", tid):
                    mk.give(joined, 0, at=(1,), owns=())
                with mk.task("join_after", tid):
                    mk.take(joined, 0, at=(1,), owns=())
            else:
                with txl.serial(256):
                    txl.cuda.warp_sync()
            with txl.if_(tid == 32), txl.then_():
                with mk.task("second", 0):
                    mk.give(ready, 1, at=(0, 1), owns=())
                with mk.task("second_reset", 0):
                    mk.take(ready, 1, at=(0, 1), owns=())
                    mk.init(ready, at=0)

    return kernel.func, dict(counter=np.zeros(1, np.uint32))


def _two_reset_stores(*, joined):
    """Thread 0 of CTA 1 takes the word's last write; threads 0 and 32 each store the reset. ``joined``: a
    rendezvous orders thread 32 after thread 0's take."""

    @cuda_kernel(warps=2, grid=2, arch="sm_100a")
    def kernel(counter: txl.Tensor((1,), txl.u32)):
        cta, tid = txl.cta_id(), txl.thread_id()
        ready = mk.link(mk.contracts.Counter, counter)
        join = mk.link(mk.contracts.NamedBarrier, count=64, rendezvous=True)
        with txl.if_((cta == 0) & (tid == 0)), txl.then_():
            with mk.task("give", 0):
                mk.give(ready, 0, at=(0, 1), owns=())
        with txl.if_(cta == 1), txl.then_():
            with txl.if_(tid == 0), txl.then_():
                with mk.task("take", 0):
                    mk.take(ready, 0, at=(0, 1), owns=())
            if joined:
                # The rendezvous's take in an occurrence of its own (a give and its take belong to different Tile
                # occurrences).
                with mk.task("join", tid):
                    mk.give(join, 0, at=(1,), owns=())
                with mk.task("join_after", tid):
                    mk.take(join, 0, at=(1,), owns=())
            else:
                # Thread 32 runs after the give and the take: the order, not the schedule, is missing.
                with txl.serial(256):
                    txl.cuda.warp_sync()
            with txl.if_((tid == 0) | (tid == 32)), txl.then_():
                with mk.task("reset", 0):
                    mk.init(ready, at=0)

    return kernel.func, dict(counter=np.zeros(1, np.uint32))


def _relay_through_a_counter(*, relay_tid):
    """Thread 0 of CTA 1 takes the word's last write; thread ``relay_tid`` then gives a second Counter, whose take
    orders thread 32 after that give; thread 32 resets both words. Only a give of the taking thread carries its
    take: thread 1's follows it in its warp's instruction stream, not in its own program."""

    @cuda_kernel(warps=2, grid=2, arch="sm_100a")
    def kernel(counter: txl.Tensor((1,), txl.u32), signal: txl.Tensor((1,), txl.u32)):
        cta, tid = txl.cta_id(), txl.thread_id()
        ready = mk.link(mk.contracts.Counter, counter)
        relay = mk.link(mk.contracts.Counter, signal)
        with txl.if_((cta == 0) & (tid == 0)), txl.then_():
            with mk.task("give", 0):
                mk.give(ready, 0, at=(0, 1), owns=())
        with txl.if_(cta == 1), txl.then_():
            with txl.if_(tid == 0), txl.then_():
                with mk.task("take", 0):
                    mk.take(ready, 0, at=(0, 1), owns=())
            with txl.if_(tid == relay_tid), txl.then_():
                with mk.task("relay", 0):
                    mk.give(relay, 0, at=(0, 1), owns=())
            with txl.if_(tid == 32), txl.then_():
                with txl.serial(256):
                    txl.cuda.warp_sync()
                with mk.task("reset", 0):
                    mk.take(relay, 0, at=(0, 1), owns=())
                    mk.init(relay, at=0)
                    mk.init(ready, at=0)

    return kernel.func, dict(counter=np.zeros(1, np.uint32), signal=np.zeros(1, np.uint32))


def _start_reset_before_the_give(*, joined):
    """Thread 0 resets the word and gives it; thread 32 takes that give, after the reset in every schedule only if
    ``joined``: a fast thread 32 polls the word before the reset."""

    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(counter: txl.Tensor((1,), txl.u32)):
        tid = txl.thread_id()
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        ready = mk.link(mk.contracts.Counter, counter)
        started = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(tid == 0), txl.then_():
            with mk.task("give", 0):
                mk.take(launch, 0, owns=W(counter[:]))
                mk.init(ready, at=0)
                mk.give(started, 0, at=(0, 0), owns=())
                mk.give(ready, 0, at=(0, 1), owns=())
                mk.give(launch, 0, owns=W(counter[:]))
        with txl.if_(tid == 32), txl.then_():
            with mk.task("take", 0):
                if joined:
                    mk.take(started, 0, at=(0, 0), owns=())
                # Both polls come after the reset here: the order, not the schedule, is missing.
                spin = txl.local_scalar("int32", init=0)
                with txl.serial(256, unroll=False):
                    txl.assign(spin, spin + 1)
                mk.take(ready, 0, at=(0, 1), owns=())

    return kernel.func, dict(counter=np.full(1, 5, np.uint32))


# Which consequence of the unordered reset is reported first depends on the order the clusters run in: without
# the join the reset store holds no permission at all; without the ordering CTA 2's take can be satisfied by the
# word's launch value before the reset and any give.
CASES = [
    ("end_reset_after_join", lambda: _counter_case(), None),
    (
        "end_reset_without_join",
        lambda: _counter_case(missing_join=True),
        r"C-reset-order|Counter reset .* no permission covers it",
    ),
    ("start_reset_then_join", lambda: _start_reset(ordered=True), None),
    (
        "start_reset_without_join",
        lambda: _start_reset(ordered=False),
        r"C-reset-order|no give of this handoff reached the take \(C-count\)",
    ),
]


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("label,build,diagnostic", CASES, ids=[x[0] for x in CASES])
def test_counter_reset_order(label, build, diagnostic, workers):
    func, inputs = build()
    report = check(func, inputs, num_sm=3, max_workers=workers).to_dict()
    if diagnostic is None:
        assert report["verdict"] == "clean" and not report["errors"] and not report["incomplete"], (
            report
        )
    else:
        assert report["verdict"] == "error" and report["errors"], report
        assert re.search(diagnostic, "\n".join(report["errors"])), report["errors"]


# Orders between a reset and the word's other events that the Counter itself or one handoff provides, and the same
# kernels without them.
CHAIN_CASES = [
    ("reuse_after_join", lambda: _reuse_after_end_reset(ordered=True), None),
    (
        "reuse_without_join",
        lambda: _reuse_after_end_reset(ordered=False),
        r"C-reset-order: the give to .* by warp 3 lane 0",
    ),
    ("second_store_after_join", lambda: _two_reset_stores(joined=True), None),
    ("relay_by_the_taker", lambda: _relay_through_a_counter(relay_tid=0), None),
    (
        "relay_by_another_lane",
        lambda: _relay_through_a_counter(relay_tid=1),
        r"C-reset-order: the reset of .* follows no take",
    ),
    ("take_after_join", lambda: _start_reset_before_the_give(joined=True), None),
    (
        "take_without_join",
        lambda: _start_reset_before_the_give(joined=False),
        r"C-reset-order: the take of .* by warp 1 lane 0",
    ),
    (
        "second_store_without_join",
        lambda: _two_reset_stores(joined=False),
        r"C-reset-order: the reset of .* follows no take",
    ),
]


@pytest.mark.parametrize("label,build,diagnostic", CHAIN_CASES, ids=[x[0] for x in CHAIN_CASES])
def test_counter_reset_order_chains(label, build, diagnostic):
    test_counter_reset_order(label, build, diagnostic, 2)
