"""A W take collects every live share: those given to its handoff and those the taking instance holds itself.

Warp 0 writes a buffer and gives W; readers A (warp 1) and B (warp 2) each take a read share. A returns its share to
warp 0 on `a_done`, B on `empty`; warp 0 keeps A's share and takes W on `empty` to rewrite the buffer. The shares
the taker holds come from its own earlier takes, so the verdict is the same in every delivery order.
"""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.rules.test_delivery_order import (
    ORDERS,
    assert_clean,
    assert_error,
)
from tests.analysis_tools.megaverify.support import R, W, cuda_kernel, init_barriers
from tirx_harness import megaverify as mk

C1 = r"no permission covers|access before take|does not allow"


@pytest.fixture(params=ORDERS)
def order(request, monkeypatch):
    monkeypatch.setenv("MK_EFFECT_PERMUTE", request.param)
    return request.param


def _kernel(
    *,
    third_reader=False,
    give_held_away=False,
    b_returns=True,
    write_early=False,
    join=True,
    write_after_give=False,
    retake=False,
):
    @cuda_kernel(warps=4 if third_reader else 3, grid=1, arch="sm_100a")
    def kernel(output: txl.Tensor((32,), txl.u32)):
        lane, warp = txl.lane_id(), txl.warp_id()
        pool = txl.smem_pool()
        full = txl.MBarrier(pool, 1)
        a_done = txl.MBarrier(pool, 1)
        empty = txl.MBarrier(pool, 1)
        c_done = txl.MBarrier(pool, 1)
        data = pool.alloc((32,), txl.u32)
        pool.commit()
        init_barriers((full, 32), (a_done, 32), (empty, 32), (c_done, 32))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, full)
        a_link = mk.link(mk.contracts.Mbarrier, a_done)
        e_link = mk.link(mk.contracts.Mbarrier, empty)
        c_link = mk.link(mk.contracts.Mbarrier, c_done)
        with txl.if_(warp == 0), txl.then_():
            with mk.task("writer", 0):
                mk.take(launch, 0, owns=W(data[:32]))
                txl.ptx.st.shared.u32(data.ptr_to([lane]), txl.uint32(1))
                mk.give(ready, 0, at=(0,), owns=W(data[:32]))
                mk.take(a_link, 0, at=(0, 0), owns=R(data[:32]))
                # Each lane reads its neighbour's word under A's share; the rewrite below must follow it.
                value = txl.local_scalar(txl.u32)
                txl.ptx.ld.shared.u32(value, data.ptr_to([(lane + 1) % 32]))
                if give_held_away:
                    txl.cuda.warp_sync()
                    mk.give(launch, 0, owns=R(data[:32]))
                if write_early:
                    txl.ptx.st.shared.u32(data.ptr_to([lane]), txl.uint32(2))
                mk.take(e_link, 0, at=(0, 0), owns=W(data[:32]))
                if join:
                    txl.cuda.warp_sync()
                txl.ptx.st.shared.u32(data.ptr_to([lane]), value + txl.uint32(3))
                txl.cuda.warp_sync()
                mk.give(launch, 0, owns=W(data[:32]))
                if write_after_give:
                    txl.ptx.st.shared.u32(data.ptr_to([lane]), txl.uint32(4))
                if retake:
                    # The same lanes take the buffer back and read their neighbour's word: the rewrite left with the
                    # give, so the instance keeps no record of it.
                    mk.take(launch, 1, owns=R(data[:32]))
                    again = txl.local_scalar(txl.u32)
                    txl.ptx.ld.shared.u32(again, data.ptr_to([(lane + 1) % 32]))
                    txl.cuda.warp_sync()
                    mk.give(launch, 1, owns=R(data[:32]))
        readers = ((1, a_link, True), (2, e_link, b_returns)) + (
            ((3, c_link, True),) if third_reader else ()
        )
        for reader, link, returns in readers:
            with txl.if_(warp == reader), txl.then_():
                with mk.task("read", reader):
                    if returns:
                        mk.take(ready, 0, at=(0, 0), owns=R(data[:32]))
                        value = txl.local_scalar(txl.u32)
                        txl.ptx.ld.shared.u32(value, data.ptr_to([lane]))
                        mk.give(link, 0, at=(0,), owns=R(data[:32]))
                    else:
                        mk.give(link, 0, at=(0,), owns=())

    return kernel.func, {"output": np.zeros(32, np.uint32)}


def test_take_collects_the_share_it_holds(order):
    assert_clean(*_kernel())


def test_a_share_held_elsewhere_is_still_missing(order):
    # Reader C returns its share on a barrier the writer never waits on.
    assert_error(*_kernel(third_reader=True), r"needs every share")


def test_a_share_the_taker_gave_away_is_missing(order):
    assert_error(*_kernel(give_held_away=True), r"needs every share")


def test_a_take_given_no_share_does_not_upgrade(order):
    # B reads nothing and only signals `empty`: every live share is A's, held by the taker, and none comes through.
    assert_error(*_kernel(b_returns=False), r"needs every share")


def test_a_write_before_the_take_is_rejected(order):
    assert_error(*_kernel(write_early=True), C1)


def test_the_takers_own_reads_still_need_an_order(order):
    # Lane i read lane i + 1's word; without the warp join the rewrite races it inside the instance (C2).
    assert_error(*_kernel(join=False), r"race|not ordered|unordered")


def test_the_collected_share_leaves_with_the_give(order):
    # After the W take the instance holds one share; giving it leaves nothing to write under.
    assert_error(*_kernel(write_after_give=True), C1)


def test_records_leave_with_the_collected_share(order):
    # The rewrite answers to the collected share and leaves with its give; the retaken read is not raced against it.
    assert_clean(*_kernel(retake=True))


def _two_lanes_collect(*, joined, write_first=False):
    """Warps 1 and 2 of one instance: warp 1 takes the share of a task that read `data`, warp 2 takes W with the other
    share, after warp 1's take only if ``joined`` (a CTA barrier). ``write_first``: warp 1's take comes late."""

    @cuda_kernel(warps=4, grid=1, arch="sm_100a", check_ir=False)
    def kernel(data: txl.Tensor((32,), txl.u32)):
        lane, warp = txl.lane_id(), txl.warp_id()
        pool = txl.smem_pool()
        bars = [txl.MBarrier(pool, 1) for _ in range(2)]
        pool.commit()
        init_barriers((bars[0], 1), (bars[1], 1))
        launch = mk.link()
        links = [mk.link(mk.contracts.Mbarrier, bar) for bar in bars]
        for reader, link in ((0, links[0]), (3, links[1])):
            with txl.if_((warp == reader) & (lane == 0)), txl.then_():
                with mk.task("read", reader):
                    mk.take(launch, 0, owns=R(data[:]))
                    value = txl.local_scalar(txl.u32)
                    txl.ptx.ld.global_.u32(value, data.ptr_to([0]))
                    mk.give(link, 0, at=(0, 0), owns=R(data[:]))
        with txl.if_((warp == 1) | (warp == 2)), txl.then_():
            with mk.task("write", 0):
                late = 1 if write_first else 2
                with txl.if_(warp == late), txl.then_():
                    spin = txl.local_scalar("int32", init=0)
                    with txl.serial(256, unroll=False):
                        txl.assign(spin, spin + 1)
                with txl.if_((warp == 1) & (lane == 0)), txl.then_():
                    mk.take(links[0], 0, at=(0, 0), owns=R(data[:]))
                if joined:
                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
                with txl.if_((warp == 2) & (lane == 0)), txl.then_():
                    mk.take(links[1], 0, at=(0, 0), owns=W(data[:]))
                    txl.ptx.st.global_.u32(data.ptr_to([0]), txl.uint32(1))

    return kernel.func, {"data": np.zeros(32, np.uint32)}


def test_a_share_another_lane_took_before_the_w_take_is_collected(order):
    assert_clean(*_two_lanes_collect(joined=True))


@pytest.mark.parametrize("write_first", [False, True])
def test_a_share_another_lane_took_unordered_with_the_w_take_is_missing(write_first, order):
    # The read of the task that gave warp 1 its share races warp 2's write.
    assert_error(
        *_two_lanes_collect(joined=False, write_first=write_first),
        r"needs every share|cannot be supplied by the Launcher",
    )


def test_a_share_another_lane_gave_to_a_link_is_missing(order):
    """Warp 1 gives the share it took to a reader, on a barrier that completes only later; warp 2 of the same instance
    then takes W with the other share. The reader's read races the write."""

    @cuda_kernel(warps=4, grid=1, arch="sm_100a", check_ir=False)
    def kernel(data: txl.Tensor((32,), txl.u32)):
        lane, warp = txl.lane_id(), txl.warp_id()
        pool = txl.smem_pool()
        bars = [txl.MBarrier(pool, 1) for _ in range(3)]
        pool.commit()
        init_barriers((bars[0], 1), (bars[1], 1), (bars[2], 2))
        launch = mk.link()
        links = [mk.link(mk.contracts.Mbarrier, bar) for bar in bars]
        for holder in (0, 3):
            with txl.if_((warp == holder) & (lane == 0)), txl.then_():
                with mk.task("hold", holder):
                    mk.take(launch, 0, owns=R(data[:]))
                    mk.give(links[min(holder, 1)], 0, at=(0, 0), owns=R(data[:]))
        with txl.if_((warp == 1) | (warp == 2)), txl.then_():
            with mk.task("write", 0):
                with txl.if_((warp == 1) & (lane == 0)), txl.then_():
                    mk.take(links[0], 0, at=(0, 0), owns=R(data[:]))
                    mk.give(links[2], 0, at=(0, 0), owns=R(data[:]))
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
                with txl.if_((warp == 2) & (lane == 0)), txl.then_():
                    mk.take(links[1], 0, at=(0, 0), owns=W(data[:]))
                    txl.ptx.st.global_.u32(data.ptr_to([0]), txl.uint32(1))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            spin = txl.local_scalar("int32", init=0)
            with txl.serial(1024, unroll=False):
                txl.assign(spin, spin + 1)
            with mk.task("signal", 0):
                mk.give(links[2], 0, at=(0, 0), owns=())
            with mk.task("read", 0):
                mk.take(links[2], 0, at=(0, 0), owns=R(data[:]))
                value = txl.local_scalar(txl.u32)
                txl.ptx.ld.global_.u32(value, data.ptr_to([0]))

    assert_error(kernel.func, {"data": np.zeros(32, np.uint32)}, r"needs every share")
