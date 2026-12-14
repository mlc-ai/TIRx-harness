"""Class 1: the verdict is the same in every causal linearization of the effects (tools/docs/megaverify/effect-contract.md sections 7-8).

Each case is checked in twelve delivery orders (the `order` fixture) and must have its expected verdict in each.
"""

import json
import re

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    check,
    cluster_rank,
    cuda_kernel,
    init_barriers,
    lane0,
    read,
    write,
)
from tirx_harness import megaverify as mk

TCGEN_UNFENCED = r"accepted: W-tcgen"
# C1: an access the hold's take does not precede: no hold yet (delivered first) or one it is not ordered after.
C1_ORDER = r"no permission covers|access before take"

# The four fixed choices of effect_replay.rs and eight random seeds: on main and four earlier versions of the
# class-1 work these twelve caught every order-dependent failure of the scenarios that twenty (sixteen seeds) did.
ORDERS = (
    "identity",
    "reverse",
    "runahead",
    "roundrobin",
    *tuple(f"random:{seed}" for seed in range(1, 9)),
)


@pytest.fixture(params=ORDERS)
def order(request, monkeypatch):
    """The effect delivery order the case is checked in."""
    monkeypatch.setenv("MK_EFFECT_PERMUTE", request.param)
    return request.param


def assert_clean(func, inputs, warning=None, **options):
    """Clean, with a warning matching `warning` (or none at all)."""
    report = check(func, inputs, **options).to_dict()
    assert report["verdict"] == "clean", report["errors"] or report["incomplete"]
    warnings = report["warnings"]
    assert any(re.search(warning, w) for w in warnings) if warning else not warnings, warnings


def assert_error(func, inputs, pattern, **options):
    report = check(func, inputs, **options).to_dict()
    assert report["verdict"] == "error" and re.search(pattern, json.dumps(report["errors"])), report


# ---- Step 1: input and identity ----


def _lagging_launcher_giver(rounds=18):
    """Warp 0 gives the Launcher key ``rounds`` times in one instance; warp 1 joins round 0's give after observing
    its write, and no later round."""

    @cuda_kernel(warps=2, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        pool.commit()
        launch = mk.link()
        with mk.task("t", 0):
            with txl.serial(rounds) as r:
                with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                    mk.take(launch, 0, owns=W(data[0:1]))
                    write(data, 0, 1)
                with txl.if_((warp == 0) & (r == 0)), txl.then_():
                    txl.ptx.bar.arrive(txl.uint32(1), txl.uint32(64))
                with txl.if_((warp == 1) & (r == 0)), txl.then_():
                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
                with txl.if_(((warp == 0) | (r == 0)) & (lane == 0)), txl.then_():
                    mk.give(launch, 0, owns=W(data[0:1]))

    return kernel.func, {}


def test_lagging_launcher_giver_joins_its_round_in_every_order(order):
    """G4/L6: the late give joins round 0 however many rounds were given before it is delivered."""
    assert_clean(*_lagging_launcher_giver())


def _joint_return_of_different_bytes():
    """Warps 0 and 1 jointly take W(data[0:2]) and write one element each; after a barrier each returns with one
    give marker, warp 0 all of the bytes and warp 1 data[1:2]."""

    @cuda_kernel(warps=2, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((2,), txl.i32)
        pool.commit()
        launch = mk.link()
        with mk.task("t", 0):
            with txl.if_(lane == 0), txl.then_():
                mk.take(launch, 0, owns=W(data[0:2]))
                write(data, warp, 1)
            txl.cuda.cta_sync()
            with txl.if_(lane == 0), txl.then_():
                mk.give(launch, 1, owns=W(data[warp:2]))

    return kernel.func, {}


def test_joint_return_of_different_bytes_in_every_order(order):
    """L4: the two gives are one event (instance, marker, round) whichever bytes each names and whichever is
    delivered first."""
    assert_clean(*_joint_return_of_different_bytes())


def _joint_retake_after_a_lone_return(joint_write, delay_warp):
    """Warps 0 and 1 write `data` (jointly, or warp 0 alone) and return it; warp 0 alone retakes R, reads, and returns
    it; then warps 0 and 1 jointly retake R (warp ``delay_warp`` after a delay) and read."""

    @cuda_kernel(warps=2, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((2,), txl.i32)
        pool.commit()
        launch = mk.link()
        with txl.if_(warp < (2 if joint_write else 1)), txl.then_():
            with mk.task("w", 0):
                with txl.if_(lane == 0), txl.then_():
                    mk.take(launch, 0, owns=W(data[0:2]))
                    write(data, warp, 1)
                if joint_write:
                    txl.cuda.cta_sync()
                with txl.if_(lane == 0), txl.then_():
                    mk.give(launch, 1, owns=W(data[0:2]))
        txl.cuda.cta_sync()
        with txl.if_((lane == 0) & (warp == 0)), txl.then_():
            with mk.task("r1", 0):
                mk.take(launch, 2, owns=R(data[0:2]))
                read(data, 0)
                mk.give(launch, 3, owns=R(data[0:2]))
        txl.cuda.cta_sync()
        with mk.task("r2", 0):
            with txl.if_(lane == 0), txl.then_():
                spin = txl.local_scalar("int32", init=0)
                with txl.if_(warp == delay_warp), txl.then_():
                    with txl.serial(256, unroll=False):
                        txl.assign(spin, spin + 1)
                mk.take(launch, 4, owns=R(data[0:2]))
                read(data, warp)

    return kernel.func, {}


@pytest.mark.parametrize("delay_warp", [0, 1])
def test_joint_retake_consumes_the_same_returns_in_every_order(delay_warp, order):
    """L1: warp 1's own return is the W return the R mode consumed (a voucher), and warp 0's lone R return is
    consumed by the joint take, whichever warp's take is delivered first."""
    assert_clean(*_joint_retake_after_a_lone_return(True, delay_warp))


@pytest.mark.parametrize("delay_warp", [0, 1])
def test_joint_retake_without_a_return_of_its_own_in_every_order(delay_warp, order):
    """L1: warp 1 never returned the bytes."""
    assert_error(
        *_joint_retake_after_a_lone_return(False, delay_warp),
        r"reuses bytes other threads returned|cannot be supplied by the Launcher",
    )


def _task_reentered_after_arrive(delay=64, wait=True):
    """Warp 0 writes `data` in Task "stage" item 0, leaves it and arrives on named barrier 1; warp 1 enters the same
    item later, syncs on it (unless not `wait`) and writes `data`. Warp 1's entry may be delivered before warp 0
    leaves, or after (E1)."""

    @cuda_kernel(warps=2, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1,), txl.i32)
        pool.commit()
        launch = mk.link()
        with txl.if_(warp == 0), txl.then_():
            with mk.task("stage", 0):
                with txl.if_(lane == 0), txl.then_():
                    mk.take(launch, 0, owns=W(data[:]))
                    txl.ptx.st.shared.s32(data.ptr_to([0]), txl.int32(7))
            if wait:
                txl.ptx.bar.arrive(txl.uint32(1), txl.uint32(64))
        with txl.if_(warp == 1), txl.then_():
            with txl.serial(delay):
                txl.cuda.warp_sync()
            with mk.task("stage", 0):
                if wait:
                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.st.shared.s32(data.ptr_to([0]), txl.int32(8))
                    mk.give(launch, 1, owns=W(data[:]))

    return kernel.func, {}


def test_task_reentered_after_an_arrive_in_every_order(order):
    """E1: the arrive reaches the item although nobody was inside it when it was delivered."""
    assert_clean(*_task_reentered_after_arrive())


def test_task_reentered_without_a_wait_in_every_order(order):
    assert_error(
        *_task_reentered_after_arrive(wait=False),
        r"unordered write/write|no permission covers it|does not hold it|access before take",
    )


def _pieces_returned_by_their_writers(swap):
    """Every lane of warps 0-3 of one instance takes, writes and returns its own element of `data` at one marker (one
    return event, the pieces named per lane); with `swap`, warps 0 and 1 return each other's elements, without
    synchronizing."""

    @cuda_kernel(warps=4, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((128,), txl.i32)
        pool.commit()
        launch = mk.link()
        mine = warp * 32 + lane
        given = mine
        if swap:
            given = txl.Select(warp < 2, (1 - warp) * 32 + lane, mine)
        with mk.task("pieces", 0):
            mk.take(launch, 0, owns=W(data[mine : mine + 1]))
            txl.ptx.st.shared.s32(data.ptr_to([mine]), txl.int32(1))
            mk.give(launch, 1, owns=W(data[given : given + 1]))

    return kernel.func, {}


def test_pieces_returned_by_their_writers_in_every_order(order):
    """Each giver answers for the piece it names: another warp's write of another piece of the same return event is
    not checked against it (before: an error when a later giver's piece was checked against the first giver)."""
    assert_clean(*_pieces_returned_by_their_writers(False))


def test_piece_returned_by_another_warp_in_every_order(order):
    assert_error(
        *_pieces_returned_by_their_writers(True),
        r"give releases an access not ordered before it|does not hold it|being given elsewhere|does not happen after|no permission covers it|G1",
    )


def _readers_ahead_and_behind(early_read, lag=64):
    """Warp 0 writes `data[r]` and gives it on stage r of `full` (r = 0, 1). Warps 1 and 2, one instance, each take
    R(data[r]) at one marker (handoff 0) in round r and read it; warp 2 starts after a delay, so warp 1 may take
    round 1 before warp 2 takes round 0. With `early_read`, warp 2 also reads data[1] in round 0, before its take of
    it: an error whichever round of the take record warp 2's round-0 take is delivered next to (I4)."""

    @cuda_kernel(warps=3, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((2,), txl.i32)
        full = txl.MBarrier(pool, 2)
        pool.commit()
        init_barriers((full, 1))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, full)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("p", 0):
                with txl.serial(2) as r:
                    mk.take(launch, 0, owns=W(data[r : r + 1]))
                    txl.ptx.st.shared.s32(data.ptr_to([r]), txl.int32(7))
                    mk.give(ready, 0, at=(r,), owns=W(data[r : r + 1]))
        with txl.if_((warp >= 1) & (lane == 0)), txl.then_():
            with mk.task("c", 0):
                spin = txl.local_scalar("int32", init=0)
                with txl.if_(warp == 2), txl.then_():
                    with txl.serial(lag, unroll=False):
                        txl.assign(spin, spin + 1)
                with txl.serial(2) as r:
                    mk.take(ready, 0, at=(r, 0), owns=R(data[r : r + 1]))
                    read(data, r)
                    if early_read:
                        with txl.if_((warp == 2) & (r == 0)), txl.then_():
                            read(data, 1)

    return kernel.func, {}


def test_readers_take_their_own_round_in_every_order(order):
    """I4: a lane's take joins the take of its own round (the take's wait: barrier and generation)."""
    assert_clean(*_readers_ahead_and_behind(False))


def test_read_before_the_take_of_its_round_in_every_order(order):
    assert_error(*_readers_ahead_and_behind(True), r"before|no permission covers it")


def _store_in_flight_through_a_joint_return(wait, half=False, loader=0):
    """Warps 0 and 4 (the same TMEM lane quarter), Task "pair" item 0, jointly take a TMEM block from the Launcher;
    warp 4 stores it (and waits for the store if `wait`); after a barrier of the two, both return it at one marker
    (`half`: warp 0 names only the first 16 columns) and jointly retake it; warp `loader` loads it after another
    barrier. Without the wait the store is in flight through the return (I5: carried by whichever lane's retake is
    delivered first)."""

    @cuda_kernel(warps=5, grid=1, arch="sm_100a")
    def kernel():
        warp = txl.warp_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        pool.commit()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        launcher = mk.link()
        block = W((address, 0, 32, 0, 32))

        def pair_sync():
            txl.ptx.tcgen05.fence__before_thread_sync()
            txl.ptx.barrier.sync(txl.uint32(7), txl.uint32(64))
            txl.ptx.tcgen05.fence__after_thread_sync()

        with txl.if_((warp == 0) | (warp == 4)), txl.then_(), mk.task("pair", 0):
            mk.take(launcher, 0, owns=block)
            with txl.if_(warp == 4), txl.then_():
                txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                    base, *(txl.uint32(7) for _ in range(32))
                )
                if wait:
                    txl.ptx["tcgen05.wait::st.sync.aligned"]()
            pair_sync()
            if half:
                # Warp 0 names only the first 16 columns: warp 4 alone carries the store of the others.
                mk.give(launcher, 1, owns=W((address, 0, 32, 0, txl.Select(warp == 0, 16, 32))))
            else:
                mk.give(launcher, 1, owns=block)
            mk.take(launcher, 2, owns=block)
            with txl.if_(warp == loader), txl.then_():
                values = txl.alloc_local((32,), txl.u32)
                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                    *(values[i] for i in range(32)), base
                )
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                if loader == 4:
                    txl.ptx["tcgen05.wait::st.sync.aligned"]()
            pair_sync()
            mk.give(launcher, 3, owns=block)
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func, {}


def test_store_waited_before_a_joint_return_in_every_order(order):
    assert_clean(*_store_in_flight_through_a_joint_return(True))


def test_store_in_flight_loaded_by_its_own_warp_in_every_order(order):
    """Work carried through a joint return and retake keeps its issuing warp: warp 4's load is pipelined after its
    own store in flight."""
    assert_clean(*_store_in_flight_through_a_joint_return(False, loader=4))


def test_retake_of_bytes_another_lane_returned_in_every_order(order):
    """Warp 0 names only half of the block in the joint return, then retakes all of it: the other half was returned
    by warp 4 alone (L1), whichever lane of the return event was delivered first."""
    assert_error(
        *_store_in_flight_through_a_joint_return(True, half=True),
        r"cannot be supplied by the Launcher|reuses bytes other threads returned",
    )


def test_store_in_flight_through_a_joint_return_in_every_order(order):
    """The store in flight through the return races warp 0's load."""
    assert_error(*_store_in_flight_through_a_joint_return(False), r"unordered|not ordered|before")


def _received_and_returned_jointly(fencer):
    """Warp 0 stores a TMEM block, waits, fences and gives it on `full`. Warps 4 and 8 (the same TMEM lane quarter),
    Task "receive" item 0, take it together; warp `fencer` alone executes tcgen05.fence::after_thread_sync; both
    return it at one marker. Warp 8 retakes it and loads: it owes the fence unless it fenced (W-tcgen), whichever
    giver of the return was delivered first (L5)."""

    @cuda_kernel(warps=9, grid=1, arch="sm_100a")
    def kernel():
        warp = txl.warp_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        bars = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bars, 32))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        launcher = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bars)
        block = W((address, 0, 32, 0, 32))
        with txl.if_(warp == 0), txl.then_(), mk.task("store"):
            mk.take(launcher, 0, owns=block)
            txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                base, *(txl.uint32(7) for _ in range(32))
            )
            txl.ptx["tcgen05.wait::st.sync.aligned"]()
            txl.ptx.tcgen05.fence__before_thread_sync()
            mk.give(full, 0, at=(0, 0), owns=block)
        with txl.if_((warp == 4) | (warp == 8)), txl.then_():
            with mk.task("receive", 0):
                mk.take(full, 0, at=(0, 0), owns=block)
                with txl.if_(warp == fencer), txl.then_():
                    txl.ptx.tcgen05.fence__after_thread_sync()
                mk.give(launcher, 1, owns=block)
        with txl.if_(warp == 8), txl.then_(), mk.task("load"):
            mk.take(launcher, 1, owns=block)
            values = txl.alloc_local((32,), txl.u32)
            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](*(values[i] for i in range(32)), base)
            txl.ptx["tcgen05.wait::ld.sync.aligned"]()
            mk.give(launcher, 1, owns=block)
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func, {}


def test_retake_owes_the_fence_its_own_lanes_skipped_in_every_order(order):
    """L5: each giver of a return event owes for its own lanes (W-tcgen when warp 8 did not fence)."""
    assert_clean(*_received_and_returned_jointly(4), warning=TCGEN_UNFENCED)


def test_retake_after_its_own_fence_in_every_order(order):
    assert_clean(*_received_and_returned_jointly(8))


# ---- Step 2: intra ----


def test_root_take_after_other_lanes_accesses_in_every_order(order):
    """A5 (C1): a root take authorizes the accesses ordered after it; other lanes' writes not ordered after the
    elected lane's root take have no permission, delivered before the take or after it (as
    test_take_after_the_join_does_not_order_other_lanes)."""
    from tests.analysis_tools.megaverify.permissions.test_access_after_collective_take import (
        collective_take,
    )

    assert_error(*collective_take(W, late_take=True), C1_ORDER)


def test_two_warps_returning_the_instance_share_in_every_order(order):
    """Two warps of one instance each take and return its one Launcher share, neither after the other: an error
    whichever is delivered first."""
    from tests.analysis_tools.megaverify.permissions.test_interleaved_read_shares import (
        INPUTS,
        SAME_SHARE,
        _readers,
    )

    # The other warp's return released the instance's share: some orders read under no hold at all.
    assert_error(
        _readers(delay_warp=None),
        dict(INPUTS),
        SAME_SHARE + r"|does not happen after the read|no permission covers it",
    )


def _two_link_shares_returned_by_their_takers():
    """Warps 2 and 3 each take R(data) from the Launcher and give it into their own Mbarrier link; warps 0 and 1 of
    one consumer instance each take one of the links' shares, read and return it to the Launcher."""

    @cuda_kernel(warps=4, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        b0 = txl.MBarrier(pool, 1)
        b1 = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((b0, 1), (b1, 1))
        launch = mk.link()
        l0 = mk.link(mk.contracts.Mbarrier, b0)
        l1 = mk.link(mk.contracts.Mbarrier, b1)
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp == 2), txl.then_():
                with mk.task("p0", 0):
                    mk.take(launch, 0, owns=R(data[:]))
                    mk.give(l0, 0, at=(0, 0), owns=R(data[:]))
            with txl.if_(warp == 3), txl.then_():
                with mk.task("p1", 0):
                    mk.take(launch, 1, owns=R(data[:]))
                    mk.give(l1, 0, at=(0, 0), owns=R(data[:]))
            with txl.if_(warp < 2), txl.then_():
                with mk.task("c", 0):
                    with txl.if_(warp == 0), txl.then_():
                        mk.take(l0, 0, at=(0, 0), owns=R(data[:]))
                        read(data, 0)
                        mk.give(launch, 2, owns=R(data[:]))
                    with txl.if_(warp == 1), txl.then_():
                        mk.take(l1, 0, at=(0, 0), owns=R(data[:]))
                        read(data, 1)
                        mk.give(launch, 3, owns=R(data[:]))

    return kernel.func, {}


def test_duplicate_shares_returned_by_their_takers_in_every_order(order):
    """G1/G2: each warp's give hands over the share it took and answers for the accesses that share authorized,
    whichever take and give are delivered first."""
    assert_clean(*_two_link_shares_returned_by_their_takers())


LOAD = "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster"


def _multicast_reread_by_its_giver(read_before_give, delay=256):
    """CTA 1's lane 0, one instance, takes `stage` of both CTAs, multicasts into it and gives it (target) on each
    CTA's `full`; then takes its own copy back (R), reads it and returns it. CTA 0 arms its `full` after a delay, so
    the handoff often closes after CTA 1's read (G2/A3: the read follows the give, under the later share). With
    `read_before_give`, CTA 1 also reads the stage between its copy and its give (not covered by a target give)."""

    @cuda_kernel(warps=1, grid=2, arch="sm_100a", cluster=[2])
    def kernel(tm: txl.Ptr(txl.TensorMap)):
        rank, lane = cluster_rank([2]), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((32, 32), txl.u32, align=1024)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar, scope="cluster")
        bar.init(1)
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()
        txl.ptx.barrier.cluster.arrive.relaxed()
        txl.ptx.barrier.cluster.wait()
        source = R((tm, (0, 32), (0, 32)))
        both = W(stage[:, :], ctas=(0, 2))
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(rank == 0), txl.then_():
                spin = txl.local_scalar("int32", init=0)
                with txl.serial(delay, unroll=False):
                    txl.assign(spin, spin + 1)
                with mk.task("arm", 0, scope="cluster"):
                    mk.give(full, 0, at=(0, 0), completion="target", tx=4096, owns=())
                with mk.task("use", 0, scope="cluster"):
                    mk.take(full, 0, at=(0, 0), owns=R(stage[:, :]))
                    value = txl.local_scalar(txl.u32)
                    txl.ptx.ld.shared.u32(value, stage.ptr_to([0, 0]))
            with txl.if_(rank == 1), txl.then_(), mk.task("load", 0, scope="cluster"):
                mk.take(launch, 0, owns=(both, source))
                destination = txl.local_scalar(txl.u64)
                txl.ptx.cvta.to.shared__cluster.u64(destination, stage.ptr_to([0, 0]))
                txl.ptx[LOAD](
                    txl.cast(destination, "uint32"),
                    txl.address_of(tm),
                    txl.int32(0),
                    txl.int32(0),
                    bar.ptr_to([0]),
                    txl.uint16(3),
                )
                if read_before_give:
                    early = txl.local_scalar(txl.u32)
                    txl.ptx.ld.shared.u32(early, stage.ptr_to([0, 0]))
                mk.give(full, 0, at=(0, 0), completion="target", tx=4096, owns=both)
                mk.take(full, 0, at=(0, 0), owns=R(stage[:, :]))
                value = txl.local_scalar(txl.u32)
                txl.ptx.ld.shared.u32(value, stage.ptr_to([0, 0]))
                mk.give(launch, 1, owns=R(stage[:, :]))
        txl.cuda.cta_sync()
        txl.ptx.barrier.cluster.arrive()
        txl.ptx.barrier.cluster.wait()

    from tests.analysis_tools.megaverify.support import aligned_copy
    from tirx_harness.numsim.cases import TensorMap

    data = aligned_copy(np.arange(1024, dtype=np.uint32).reshape(32, 32))
    tm = TensorMap(
        base=data,
        dtype="uint32",
        global_shape=(32, 32),
        global_strides=(128,),
        box_shape=(32, 32),
        element_strides=(1, 1),
        swizzle=None,
        fill_mode="none",
    ).numpy()
    return kernel.func, dict(tm=tm)


def test_a_reread_by_its_giver_is_an_error_in_every_order(order):
    """gemm's original CLC response: the giver takes back the share it gave (decomposition.md §1.3)."""
    assert_error(
        *_multicast_reread_by_its_giver(False),
        r"a give and its take belong to different Tile occurrences",
        num_sm=2,
    )


def test_read_before_a_target_give_in_every_order(order):
    assert_error(
        *_multicast_reread_by_its_giver(True), r"does not happen after the read|unordered", num_sm=2
    )


def _strong_pair_then_weak_write(early_reader=False):
    """In one instance (warp 0 takes W(data) and all warps join): warp 1 reads data[0] with ld.relaxed.gpu and warp 2
    writes it with st.relaxed.gpu, concurrently (morally strong, no race); warp 0 then writes it weakly after warp 2
    only, not after warp 1's read: a race whichever of the strong pair is delivered first (A4, S1: a write replaces
    only what it orders). With `early_reader`, warp 1 reads before a barrier with warp 2 (the strong write replaces an
    ordered read, which warp 0's write, after warp 2's, follows too): clean."""

    @cuda_kernel(warps=3, grid=1)
    def kernel(data: txl.Tensor((32,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        launch = mk.link()
        first = lane == 0
        with mk.task("t", 0):
            with txl.if_((warp == 0) & first), txl.then_():
                mk.take(launch, 0, owns=W(data[0:1]))
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(96))
            value = txl.local_scalar(txl.u32)
            with txl.if_((warp == 1) & first), txl.then_():
                txl.ptx.ld.relaxed.gpu.global_.u32(value, data.ptr_to([0]))
            if early_reader:
                with txl.if_(warp >= 1), txl.then_():
                    txl.ptx.bar.sync(txl.uint32(3), txl.uint32(64))
            with txl.if_((warp == 2) & first), txl.then_():
                txl.ptx.st.relaxed.gpu.global_.u32(data.ptr_to([0]), txl.uint32(5))
            with txl.if_(warp != 1), txl.then_():
                txl.ptx.bar.sync(txl.uint32(2), txl.uint32(64))
            with txl.if_((warp == 0) & first), txl.then_():
                txl.ptx.st.global_.u32(data.ptr_to([0]), txl.uint32(7))
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(96))
            with txl.if_((warp == 0) & first), txl.then_():
                mk.give(launch, 1, owns=W(data[0:1]))

    return kernel.func, {"data": np.zeros(32, np.uint32)}


def test_write_after_one_of_a_strong_pair_in_every_order(order):
    assert_error(*_strong_pair_then_weak_write(), r"unordered (read/write|write/read)")


def test_write_after_an_ordered_strong_pair_in_every_order(order):
    assert_clean(*_strong_pair_then_weak_write(early_reader=True))


def _two_warps_on_received_tmem(fencers):
    """Warp 0 stores TMEM rows, waits, fences and gives them on `full`; warps 4 and 8 (the same lane quarter) of one
    instance take them, each warp in `fencers` executes tcgen05.fence::after_thread_sync, and each loads the rows
    (no order between the two warps). The warp that did not fence owes the fence (W-tcgen) whichever load is
    delivered first (T7, S2: the requirement is met per lane, not by the first access)."""

    @cuda_kernel(warps=9, grid=1, arch="sm_100a")
    def kernel():
        warp = txl.warp_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        bars = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bars, 32))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        launcher = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bars)
        block = W((address, 0, 32, 0, 32))
        with txl.if_(warp == 0), txl.then_(), mk.task("store"):
            mk.take(launcher, 0, owns=block)
            txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                base, *(txl.uint32(7) for _ in range(32))
            )
            txl.ptx["tcgen05.wait::st.sync.aligned"]()
            txl.ptx.tcgen05.fence__before_thread_sync()
            mk.give(full, 0, at=(0, 0), owns=block)
        with txl.if_((warp == 4) | (warp == 8)), txl.then_():
            with mk.task("receive", 0):
                mk.take(full, 0, at=(0, 0), owns=R((address, 0, 32, 0, 32)))
                for fencer in fencers:
                    with txl.if_(warp == fencer), txl.then_():
                        txl.ptx.tcgen05.fence__after_thread_sync()
                values = txl.alloc_local((32,), txl.u32)
                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                    *(values[i] for i in range(32)), base
                )
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func, {}


def test_tmem_fence_owed_per_lane_in_every_order(order):
    assert_clean(*_two_warps_on_received_tmem((4,)), warning=TCGEN_UNFENCED)


def test_tmem_fenced_by_both_warps_in_every_order(order):
    assert_clean(*_two_warps_on_received_tmem((4, 8)))


def _read_shares_of_different_requirements(reader_takes_tagged, reader_fences):
    """Warp 2 writes `data`, returns it, and retakes R(data) twice from the Launcher: it gives the first share into l0
    unfenced (the handoff requires a proxy fence) and the second into l1 after a proxy fence. Warps 0 and 1 of one
    instance take one link's share each; warp 1 reads `data` through the async proxy, and warp 0 takes its share
    after a delay (warp 1's read is often delivered before warp 0's take)."""

    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((32,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32, align=128)
        b0 = txl.MBarrier(pool, 1)
        b1 = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((b0, 1), (b1, 1))
        launch = mk.link()
        l0 = mk.link(mk.contracts.Mbarrier, b0)
        l1 = mk.link(mk.contracts.Mbarrier, b1)
        tagged, fenced = (l0, l1)
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp == 2), txl.then_():
                with mk.task("w", 0):
                    mk.take(launch, 0, owns=W(data[:]))
                    txl.ptx.st.shared.s32(data.ptr_to([0]), txl.int32(1))
                    mk.give(launch, 2, owns=W(data[:]))
                with mk.task("p0", 0):
                    mk.take(launch, 3, owns=R(data[:]))
                    mk.give(l0, 0, at=(0, 0), owns=R(data[:]))
                with mk.task("p1", 0):
                    mk.take(launch, 4, owns=R(data[:]))
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(l1, 0, at=(0, 0), owns=R(data[:]))
            with txl.if_(warp < 2), txl.then_():
                with mk.task("c", 0):
                    with txl.if_(warp == 0), txl.then_():
                        spin = txl.local_scalar("int32", init=0)
                        with txl.serial(256, unroll=False):
                            txl.assign(spin, spin + 1)
                        mk.take(
                            fenced if reader_takes_tagged else tagged, 0, at=(0, 0), owns=R(data[:])
                        )
                    with txl.if_(warp == 1), txl.then_():
                        mk.take(launch, 1, owns=W(out[:]))
                        mk.take(
                            tagged if reader_takes_tagged else fenced, 0, at=(0, 0), owns=R(data[:])
                        )
                        if reader_fences:
                            txl.ptx.fence.proxy.async_.shared__cta()
                        txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                            out.ptr_to([0]), data.ptr_to([0]), txl.uint32(128)
                        )
                        txl.ptx.cp.async_.bulk.commit_group()
                        txl.ptx.cp.async_.bulk.wait_group(0)

    return kernel.func, dict(out=np.zeros(32, np.int32))


def test_read_share_requirement_of_the_readers_take_in_every_order(order):
    """I6: the reader owes the requirement of the take it made (l1's handoff, fenced by the giver), not of another
    lane's concurrent take of the same bytes, whichever take was delivered last."""
    assert_clean(*_read_shares_of_different_requirements(False, False))


@pytest.mark.parametrize("reader_fences", [False, True])
def test_read_share_requirement_owed_by_its_taker_in_every_order(reader_fences, order):
    """I6: the reader of the unfenced handoff needs its own proxy fence after the take."""
    func, inputs = _read_shares_of_different_requirements(True, reader_fences)
    if reader_fences:
        assert_clean(func, inputs)
    else:
        assert_error(func, inputs, r"cross-proxy handoff without a proxy fence after the take")


def _read_under_two_shares_beside_a_return(after_return, lag=256):
    """Warps 0 and 1 of one instance: warp 0 takes R(data) from l0, warp 1 from l1, and both meet at a barrier (each
    is after both takes); warp 0 returns its share to the Launcher, and warp 1, after a delay, reads `data`: the read
    is under both shares (G2: each hold that authorizes an access answers for it), so warp 0's return does not
    follow it, whether the read is delivered before or after the return. With `after_return`, warp 1 reads after a
    second barrier that follows the return: clean."""

    @cuda_kernel(warps=4, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        b0 = txl.MBarrier(pool, 1)
        b1 = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((b0, 1), (b1, 1))
        launch = mk.link()
        l0 = mk.link(mk.contracts.Mbarrier, b0)
        l1 = mk.link(mk.contracts.Mbarrier, b1)
        with txl.if_((warp >= 2) & (lane == 0)), txl.then_():
            with txl.if_(warp == 2), txl.then_(), mk.task("p0", 0):
                mk.take(launch, 0, owns=R(data[:]))
                mk.give(l0, 0, at=(0, 0), owns=R(data[:]))
            with txl.if_(warp == 3), txl.then_(), mk.task("p1", 0):
                mk.take(launch, 1, owns=R(data[:]))
                mk.give(l1, 0, at=(0, 0), owns=R(data[:]))
        with txl.if_(warp < 2), txl.then_(), mk.task("c", 0):
            with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                mk.take(l0, 0, at=(0, 0), owns=R(data[:]))
            with txl.if_((warp == 1) & (lane == 0)), txl.then_():
                mk.take(l1, 0, at=(0, 0), owns=R(data[:]))
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
            with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                mk.give(launch, 2, owns=R(data[:]))
            if after_return:
                txl.ptx.bar.sync(txl.uint32(2), txl.uint32(64))
            with txl.if_((warp == 1) & (lane == 0)), txl.then_():
                spin = txl.local_scalar("int32", init=0)
                with txl.serial(lag, unroll=False):
                    txl.assign(spin, spin + 1)
                read(data, 1)
                mk.give(launch, 3, owns=R(data[:]))

    return kernel.func, {}


def test_read_under_a_share_returned_beside_it_in_every_order(order):
    assert_error(
        *_read_under_two_shares_beside_a_return(False),
        r"does not happen after the read|under the share",
    )


def test_read_after_the_return_of_one_share_in_every_order(order):
    assert_clean(*_read_under_two_shares_beside_a_return(True))


# ---- Step 2b: further shares of a take in one return event ----


def _append_shares_per_warp(shares, final_read=True, give_copies=1):
    """mega_moe's `epilogue_cd`: warp 2 hands `rows` and `sf` (W) to one instance of warps 0 and 1 over `full`; each
    lane takes its warp's rows and `shares` APPEND shares of `sf` (a share per warp). Each warp returns its rows and
    one `sf` share at one marker, and its own `store` instance retakes them, writes its words and hands `sf` to the
    reader over `done`, whose R take needs every share."""
    from tirx_harness.megaverify.permission import APPEND

    @cuda_kernel(warps=3, grid=1, check_ir=False)
    def kernel(rows: txl.Tensor((64,), txl.u32), sf: txl.Tensor((64,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        done_bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1), (done_bar, 2))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        done = mk.link(mk.contracts.Mbarrier, done_bar)
        with txl.if_(warp == 2), txl.then_():
            with mk.task("producer", 0), txl.if_(lane == 0), txl.then_():
                mk.take(launch, 9, owns=(W(rows[:]), W(sf[:])))
                mk.give(full, 0, at=(0, 0), owns=(W(rows[:]), W(sf[:])))
        with txl.if_(warp < 2), txl.then_():
            mine = W(rows[warp * 32 : warp * 32 + 32])
            with mk.task("cd", 0):
                mk.take(full, 0, at=(0, 0), owns=(mine,) + (APPEND(sf[:]),) * shares)
                mk.give(launch, 1, owns=(mine,) + (APPEND(sf[:]),) * give_copies)
            with mk.task("store", warp):
                mk.take(launch, 1, owns=(mine, APPEND(sf[:])))
                txl.ptx.st.global_.u32(rows.ptr_to([warp * 32 + lane]), txl.uint32(3))
                txl.ptx.st.global_.u32(sf.ptr_to([warp * 32 + lane]), txl.uint32(3))
                txl.cuda.warp_sync()
                mk.give(launch, 2, owns=(mine,))
                if final_read:
                    with txl.if_(lane == 0), txl.then_():
                        mk.give(done, 0, at=(0, 0), owns=(APPEND(sf[:]),))
                else:
                    mk.give(launch, 2, owns=(APPEND(sf[:]),))
        if final_read:
            with txl.if_(warp == 2), txl.then_():
                with mk.task("reader", 0), txl.if_(lane == 0), txl.then_():
                    mk.take(done, 0, at=(0, 0), owns=(R(sf[:]),))
                    txl.ptx.ld.global_.u32(txl.local_scalar("uint32"), sf.ptr_to([0]))

    return kernel.func, {"rows": np.zeros(64, np.uint32), "sf": np.zeros(64, np.uint32)}


def test_each_warp_returns_a_further_share_of_the_take_in_every_order(order):
    """G1/L4: the second warp's naming of bytes the event released already returns the take's other share (a take's
    repeated entries are distinct shares, as a link give's further namings), whichever warp is delivered first."""
    assert_clean(*_append_shares_per_warp(2))


def test_repeated_entries_of_a_return_are_shares_in_every_order(order):
    """G1: each lane names both shares in the return; the first giver returns both (as the Launcher counts them), the
    other joins (cudnn gdn2's double read shares)."""
    assert_clean(*_append_shares_per_warp(2, give_copies=2))


def test_a_share_no_warp_returned_stays_held_in_every_order(order):
    """Three shares, two returned: the instance keeps one, and the reader's R take needs every share."""
    assert_error(*_append_shares_per_warp(3), r"R needs every share")


def test_one_share_returned_jointly_and_retaken_by_each_warp_in_every_order(order):
    """L1: the second warp joins the return of the one share after the first warp's retake turned it into a voucher
    (a return part split by the join), and vouches as it would before that retake."""
    assert_clean(*_append_shares_per_warp(1, final_read=False))


def _retake_at_one_wait():
    """mega_moe's dispatch: warp 1 takes a read share of `data` twice behind the same wait (two tokens of one ring block
    behind one word value) and returns each before the next take."""

    @cuda_kernel(warps=2, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp == 0), txl.then_(), mk.task("p", 0):
                mk.take(launch, 0, owns=W(data[:]))
                write(data, 0, 1)
                mk.give(full, 0, at=(0, 0), owns=R(data[:]))
            with txl.if_(warp == 1), txl.then_(), mk.task("c", 0):
                with txl.serial(2):
                    mk.take(full, 0, at=(0, 0), owns=R(data[:]))
                    read(data, 0)
                    mk.give(launch, 1, owns=R(data[:]))

    return kernel.func, {}


def test_a_lane_takes_again_behind_the_same_wait_in_every_order(order):
    """I4: a lane's second take with the same wait is a take of its own (its position among its takes there), not a
    join of its first, already returned."""
    assert_clean(*_retake_at_one_wait())


def _joint_retake_at_one_wait():
    """Warps 1 and 2 of one instance take `data` behind the same wait: warp 1 twice, warp 2 once. The first takes are
    one take, returned on `ret` by both; warp 1 returns its second to the launch. Delivered as warp 1's two takes
    before warp 2's, warp 2 joined warp 1's second take (its record replaced the first)."""

    @cuda_kernel(warps=3, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        back = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1), (back, 2))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        ret = mk.link(mk.contracts.Mbarrier, back)
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp == 0), txl.then_(), mk.task("p", 0):
                mk.take(launch, 0, owns=W(data[:]))
                write(data, 0, 1)
                mk.give(full, 0, at=(0, 0), owns=R(data[:]))
                mk.take(ret, 0, at=(0, 0), owns=R(data[:]))
                mk.give(launch, 1, owns=R(data[:]))
            with txl.if_(warp > 0), txl.then_(), mk.task("c", 0):
                with txl.serial(txl.if_then_else(warp == 1, 2, 1)) as i:
                    mk.take(full, 0, at=(0, 0), owns=R(data[:]))
                    read(data, 0)
                    with txl.if_(i == 0), txl.then_():
                        mk.give(ret, 0, at=(0, 0), owns=R(data[:]))
                    with txl.if_(i == 1), txl.then_():
                        mk.give(launch, 2, owns=R(data[:]))

    return kernel.func, {}


def _one_return_two_take_events():
    """C3: `data` is a non-root R run; warps 1 and 2 each read it and return it; warp 2's `keep` absorbs its own return
    (a voucher of warp 2) and hands its share to `done`. Then one instance takes `data` from the launch in two events,
    warp 1's (absorbing its return) and warp 2's (minting from its voucher), and hands its share to `done`; W from
    `done` needs every share. Warp 2's event first used to skip warp 1's return, which then stayed in the Launcher."""

    @cuda_kernel(warps=3, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        dbar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1), (dbar, 3))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        done = mk.link(mk.contracts.Mbarrier, dbar)
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp == 0), txl.then_():
                with mk.task("p", 0):
                    mk.take(launch, 0, owns=W(data[0:1]))
                    write(data, 0, 1)
                    mk.give(full, 0, at=(0, 0), owns=R(data[0:1]))
            with txl.if_(warp > 0), txl.then_():
                with mk.task("first", warp):
                    mk.take(full, 0, at=(0, 0), owns=R(data[0:1]))
                    read(data, 0)
                    mk.give(launch, 1, owns=R(data[0:1]))
            with txl.if_(warp == 2), txl.then_():
                with mk.task("keep", 0):
                    mk.take(launch, 1, owns=R(data[0:1]))
                    read(data, 0)
                    mk.give(done, 0, at=(0, 0), owns=R(data[0:1]))
        with mk.task("both", 0):
            with txl.if_((warp == 1) & (lane == 0)), txl.then_():
                mk.take(launch, 1, owns=R(data[0:1]))
            with txl.if_((warp == 2) & (lane == 0)), txl.then_():
                mk.take(launch, 1, owns=R(data[0:1]))
            with txl.if_((warp > 0) & (lane == 0)), txl.then_():
                read(data, 0)
                mk.give(done, 0, at=(0, 0), owns=R(data[0:1]))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("w", 0):
                mk.take(done, 0, at=(0, 0), owns=W(data[0:1]))
                write(data, 0, 2)

    return kernel.func, {}


def test_one_return_and_two_take_events_of_one_instance_in_every_order(order):
    """C3: the instance holds max(c, min(K, A)) shares of the byte whichever of its take events is delivered first."""
    assert_clean(*_one_return_two_take_events())


def _late_return_of_an_unsettled_take():
    """L4: warps 0 and 1 of one instance take their halves of `buf` from a handoff whose bulk copy warp 2 claims
    after issuing it, and return them to the launch at one site: one return event, each releasing bytes the other did
    not name. The take settles when the claim is delivered, which may come after both returns."""
    from tests.analysis_tools.megaverify.support import aligned_copy

    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel(src: txl.Tensor((32,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        buf = pool.alloc((32,), txl.u32, align=128)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp == 2), txl.then_(), mk.task("load", 0):
                mk.take(launch, 0, owns=(W(buf[:]), R(src[:])))
                mk.give(full, 0, at=(0, 0), owns=(), completion="target", tx=128)
                txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                    buf.ptr_to([0]), src.ptr_to([0]), txl.uint32(128), bar.ptr_to([0])
                )
                mk.give(full, 0, at=(0, 0), owns=(W(buf[:]), R(src[:])), completion="target")
            with txl.if_(warp < 2), txl.then_(), mk.task("halves", 0):
                half = R(buf[warp * 16 : warp * 16 + 16])
                mk.take(full, 0, at=(0, 0), owns=half)
                read(buf, warp * 16)
                mk.give(launch, 1, owns=half)

    return kernel.func, {"src": aligned_copy(np.arange(32, dtype=np.uint32))}


def test_a_later_return_participant_of_an_unsettled_take_in_every_order(order):
    """L4: a later participant's newly released bytes reach the Launcher when the take holding them settles, as the
    first participant's do."""
    assert_clean(*_late_return_of_an_unsettled_take())


def test_each_lane_joins_its_kth_take_behind_one_wait_in_every_order(order):
    """design §3.3: a lane's k-th take behind one wait joins the k-th take there that it is not in, whichever lane is
    delivered first."""
    assert_clean(*_joint_retake_at_one_wait())


def _append_shares_of_two_links(word, warp1_returns):
    """Warp 2 takes two APPEND shares of `sf` and gives one on each of `l0` and `l1`; warps 0 and 1 of one instance
    each take their link's share (two shares of the same bytes) and write their own word; warp 0 returns its share,
    warp 1 only if `warp1_returns` (after a lag). Warp 3's own instance writes `sf[word]` under a share of its own."""
    from tirx_harness.megaverify.permission import APPEND

    @cuda_kernel(warps=4, grid=1, check_ir=False)
    def kernel(sf: txl.Tensor((8,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        b0 = txl.MBarrier(pool, 1)
        b1 = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((b0, 1), (b1, 1))
        launch = mk.link()
        l0 = mk.link(mk.contracts.Mbarrier, b0)
        l1 = mk.link(mk.contracts.Mbarrier, b1)
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp == 2), txl.then_(), mk.task("p", 0):
                mk.take(launch, 0, owns=(APPEND(sf[:]), APPEND(sf[:])))
                mk.give(l0, 0, at=(0, 0), owns=APPEND(sf[:]))
                mk.give(l1, 0, at=(0, 0), owns=APPEND(sf[:]))
            with txl.if_(warp < 2), txl.then_(), mk.task("x", 0):
                with txl.if_(warp == 0), txl.then_():
                    mk.take(l0, 0, at=(0, 0), owns=APPEND(sf[:]))
                    txl.ptx.st.global_.u32(sf.ptr_to([0]), txl.uint32(1))
                    mk.give(launch, 2, owns=APPEND(sf[:]))
                with txl.if_(warp == 1), txl.then_():
                    mk.take(l1, 0, at=(0, 0), owns=APPEND(sf[:]))
                    txl.ptx.st.global_.u32(sf.ptr_to([1]), txl.uint32(1))
                    spin = txl.local_scalar("int32", init=0)
                    with txl.serial(256, unroll=False):
                        txl.assign(spin, spin + 1)
                    if warp1_returns:
                        mk.give(launch, 3, owns=APPEND(sf[:]))
            with txl.if_(warp == 3), txl.then_(), mk.task("y", 0):
                mk.take(launch, 4, owns=APPEND(sf[:]))
                txl.ptx.st.global_.u32(sf.ptr_to([word]), txl.uint32(2))
                mk.give(launch, 5, owns=APPEND(sf[:]))

    return kernel.func, {"sf": np.zeros(8, np.uint32)}


def test_append_writes_go_with_their_own_share_in_every_order(order):
    """A4/G2: warp 0's return carries only the writes under its share; warp 1's write, under the other share, is not
    warp 0's to answer for (at 0598c171: error in reverse)."""
    assert_clean(*_append_shares_of_two_links(7, False))


@pytest.mark.parametrize("warp1_returns", [False, True])
def test_append_writes_of_another_tile_overlap_in_every_order(warp1_returns, order):
    assert_error(*_append_shares_of_two_links(1, warp1_returns), r"overlapping APPEND writes")


# ---- Step 2c: G1 at the closure; each retake's proxy requirement from its own returns ----


def _give_before_a_root_take(taken=64, after=None):
    """Warp 1 writes and returns its half of `out`, which the instance holds by thread 0's root take of the first
    `taken` elements; nothing orders the take before warp 1's return (the launch's initial bytes need no order from
    the take). `after`: what warp 1's lane 0 does after its return: "write" its element again, or "retake" its half
    and write it."""

    @cuda_kernel(warps=2, grid=1)
    def kernel(out: txl.Tensor((64,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        tid = warp * 32 + lane
        launch = mk.link()
        txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
        with mk.task("scatter", 0):
            with txl.if_(tid == 0), txl.then_():
                mk.take(launch, 0, owns=W(out[0:taken]))
            txl.ptx.st.global_.s32(out.ptr_to([tid]), tid)
            txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                mk.give(launch, 1, owns=W(out[warp * 32 : warp * 32 + 32]))
            if after is not None:
                with txl.if_(tid == 32), txl.then_():
                    if after == "retake":
                        mk.take(launch, 2, owns=W(out[32:64]))
                    txl.ptx.st.global_.s32(out.ptr_to([tid]), tid + 1)
                    if after == "retake":
                        mk.give(launch, 3, owns=W(out[32:64]))

    return kernel.func, {"out": np.zeros(64, np.int32)}


def test_give_before_a_concurrent_root_take_in_every_order(order):
    """A5 (C1): the writes not ordered after thread 0's root take have no permission, whichever was delivered first."""
    assert_error(*_give_before_a_root_take(), C1_ORDER)


def test_give_no_root_take_covers_in_every_order(order):
    assert_error(*_give_before_a_root_take(taken=32), r"G1|" + C1_ORDER)


def test_write_after_a_give_before_the_root_take_in_every_order(order):
    assert_error(*_give_before_a_root_take(after="write"), r"not ordered before|" + C1_ORDER)


def test_retake_after_a_give_before_the_root_take_in_every_order(order):
    """A5 (C1): as give_before_a_concurrent_root_take, the writes before any retake have no permission."""
    assert_error(*_give_before_a_root_take(after="retake"), C1_ORDER)


def _prefenced_retakes(fencers):
    """Warps 0 and 1 jointly write `data` (generic stores) and return it; each warp in `fencers` executes
    fence.proxy.async after the return. In one instance each warp retakes R(data) at its own marker (two takes of the
    same bytes) and bulk-copies its half to `out` (async-proxy reads)."""

    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel(out: txl.Tensor((8,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((8,), txl.i32, align=16)
        pool.commit()
        launch = mk.link()
        with mk.task("w", 0):
            with txl.if_(lane == 0), txl.then_():
                mk.take(launch, 0, owns=W(data[:]))
                txl.ptx.st.shared.v4.b32(
                    data.ptr_to([warp * 4]),
                    txl.uint32(1),
                    txl.uint32(2),
                    txl.uint32(3),
                    txl.uint32(4),
                )
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
            with txl.if_(lane == 0), txl.then_():
                mk.give(launch, 1, owns=W(data[:]))
        with txl.if_(lane == 0), txl.then_():
            for fencer in fencers:
                with txl.if_(warp == fencer), txl.then_():
                    txl.ptx["fence.proxy.async.shared::cta"]()
            with mk.task("c", 0):
                with txl.if_(warp == 0), txl.then_():
                    mk.take(launch, 1, owns=(R(data[:]), W(out[0:4])))
                with txl.if_(warp == 1), txl.then_():
                    mk.take(launch, 2, owns=(R(data[:]), W(out[4:8])))
                txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                    out.ptr_to([warp * 4]), data.ptr_to([warp * 4]), txl.uint32(16)
                )
                txl.ptx.cp.async_.bulk.commit_group()
                txl.ptx.cp.async_.bulk.wait_group(0)

    return kernel.func, {"out": np.zeros(8, np.int32)}


def test_retakes_each_bridged_by_its_own_fence_in_every_order(order):
    assert_clean(*_prefenced_retakes((0, 1)))


def test_retake_not_bridged_by_its_own_lanes_in_every_order(order):
    assert_error(*_prefenced_retakes((1,)), r"cross-proxy handoff")


# ---- Step 4: asynchronous completion, Counter words, barrier storage, Tensor Memory lifetime ----


def _counter_word_read_in_tile():
    """A Tile reads a Counter word outside the Counter protocol while another thread gives on it (C-excl)."""

    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(counter: txl.Tensor((1,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        ready = mk.link(mk.contracts.Counter, counter)
        launch = mk.link()
        mk.give(ready, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp == 0), txl.then_():
                with mk.task("give", 0):
                    mk.give(ready, 0, at=(0, 1), owns=())
            with txl.if_(warp == 1), txl.then_():
                with mk.task("peek", 0):
                    mk.take(launch, 0, owns=R(counter[0:1]))
                    value = txl.local_scalar(txl.u32)
                    txl.ptx.ld.global_.u32(value, counter.ptr_to([0]))
                    mk.give(launch, 0, owns=R(counter[0:1]))

    return kernel.func, dict(counter=np.zeros(1, np.uint32))


def test_counter_word_outside_protocol_in_every_order(order):
    func, inputs = _counter_word_read_in_tile()
    assert_error(func, inputs, r"accesses a Counter word outside its protocol \(C-excl\)")


def _late_generation_waiter(laps):
    """Warp 2 waits generation 0 of X, then arrives on Z (generation 1); warp 1's consumption of Z's generation 0
    reaches it only through X's generation 0. Warps 1 and 3 run X and Y through ``laps`` generations meanwhile, and
    nothing makes X's generation 1 wait for warp 2."""

    @cuda_kernel(warps=4, grid=1)
    def kernel():
        pool = txl.smem_pool()
        x = txl.MBarrier(pool, 1)
        y = txl.MBarrier(pool, 1)
        z = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((x, 1), (y, 1), (z, 1))
        with lane0(0):
            z.arrive(0)
        with lane0(1):
            z.wait(0, 0)
            for g in range(laps):
                if g > 0:
                    y.wait(0, (g - 1) % 2)
                x.arrive(0)
        with lane0(3):
            for g in range(laps):
                x.wait(0, g % 2)
                y.arrive(0)
        with lane0(2):
            x.wait(0, 0)
            z.arrive(0)

    return kernel.func, {}


def test_generation_kept_for_a_late_waiter_in_every_order(order):
    """GEN-3: a wait of generation 0 delivered late still merges generation 0's release."""
    assert_clean(*_late_generation_waiter(laps=1))


def test_generations_overtake_a_late_waiter_in_every_order(order):
    """Warp 2's wait for generation 0 can come after a later one completes: it finds the parity of that one and can
    wait for ever."""
    assert_error(*_late_generation_waiter(laps=20), r"misses its phase \(M-gen\)")


def _tmem_handoff(extra_fences, extra_waits):
    """Warp 0 stores TMEM rows, waits, (without ``extra_waits``) fences before_thread_sync, and lane 0 gives them;
    the generation closes with warp 3's give, which follows warp 0's give only. Warp 0 then fences or waits again in
    later epochs, concurrent with the closure."""

    def alloc(address):
        txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
            address.ptr_to([0]), txl.uint32(32)
        )

    @cuda_kernel(warps=5, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        full_bar = txl.MBarrier(pool, 1)
        go = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((full_bar, 2), (go, 1))
        with txl.if_(warp == 0), txl.then_():
            alloc(address)
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        launcher = mk.link()
        full = mk.link(mk.contracts.Mbarrier, full_bar)
        signal = mk.link(mk.contracts.Mbarrier, go)
        rows = W((address, 0, 32, 0, 32))
        with txl.if_(warp == 0), txl.then_(), mk.task("store"):
            mk.take(launcher, 0, owns=rows)
            txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                base, *(txl.uint32(7) for _ in range(32))
            )
            txl.ptx["tcgen05.wait::st.sync.aligned"]()
            if not extra_waits:
                txl.ptx.tcgen05.fence__before_thread_sync()
            txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                mk.give(full, 0, at=(0, 0), owns=rows)
                mk.give(signal, 0, at=(0,), owns=())
            for _ in range(extra_fences):
                txl.cuda.warp_sync()
                txl.ptx.tcgen05.fence__before_thread_sync()
            for _ in range(extra_waits):
                txl.cuda.warp_sync()
                txl.ptx["tcgen05.wait::st.sync.aligned"]()
        with txl.if_(warp == 3), txl.then_(), mk.task("other"):
            with txl.if_(lane == 0), txl.then_():
                mk.take(signal, 0, at=(0, 0), owns=())
                mk.give(full, 0, at=(0, 0), owns=())
        with txl.if_(warp == 4), txl.then_(), mk.task("load"):
            mk.take(full, 0, at=(0, 0), owns=rows)
            txl.ptx.tcgen05.fence__after_thread_sync()
            values = txl.alloc_local((32,), txl.u32)
            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](*(values[i] for i in range(32)), base)
            txl.ptx["tcgen05.wait::ld.sync.aligned"]()
            txl.ptx.tcgen05.fence__before_thread_sync()
            mk.give(launcher, 1, owns=rows)
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx.tcgen05.fence__after_thread_sync()
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func, {}


def test_tcgen_fence_before_the_give_in_every_order(order):
    """G6: the store's before_thread_sync export is found at the closure whatever later exports were delivered."""
    assert_clean(*_tmem_handoff(5, 0))


def test_tcgen_wait_before_the_give_in_every_order(order):
    """G8: the store's wait::st before the give is found at the closure whatever later waits were delivered: the
    missing fence is a warning (W-tcgen), not a missing wait."""
    assert_clean(*_tmem_handoff(0, 66), warning=TCGEN_UNFENCED)


def _two_commits():
    """Warp 1 copies into columns 0:8 and commits to X, then copies into 8:16 and commits to Y. Warp 2 waits X only
    and loads columns 8:16: a race with the second copy. In the Residual: inside a Task the commits would be gives
    (M-link)."""

    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1024,), txl.u32, align=1024)
        address = pool.alloc((1,), txl.i32)
        x, y = txl.TCGen05Bar(pool, 1), txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((x, 1), (y, 1))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        with txl.if_(warp > 0), txl.then_():
            with txl.if_((warp == 1) & (lane == 0)), txl.then_():
                with txl.serial(1024) as i:
                    txl.ptx.st.shared.u32(data.ptr_to([i]), txl.uint32(0))
                txl.ptx.fence.proxy.async_.shared__cta()
                descriptor = txl.SmemDescriptor()
                descriptor.init(data.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx["tcgen05.cp.cta_group::1.128x256b"](base, descriptor.desc)
                x.arrive(0)
                txl.ptx["tcgen05.cp.cta_group::1.128x256b"](base + txl.uint32(8), descriptor.desc)
                y.arrive(0)
            with txl.if_(warp == 2), txl.then_():
                x.wait(0, 0)
                txl.ptx.tcgen05.fence__after_thread_sync()
                values = txl.alloc_local((8,), txl.u32)
                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x8.b32"](
                    *(values[i] for i in range(8)), base + txl.uint32(8)
                )
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                y.wait(0, 0)
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx.tcgen05.fence__after_thread_sync()
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func, {}


def test_commit_completion_orders_what_it_covered_in_every_order(order):
    """I1: a commit's completion orders the work it covered at its issue, not what later commits covered."""
    assert_error(*_two_commits(), r"unordered (write/read|read/write) on tmem")


def test_multicast_landing_completes_its_own_generation_in_every_order(order):
    """EFF-3: each landing of a multicast payload is handled before its own generation closes."""
    from tests.analysis_tools.megaverify.asynchronous.test_multicast_merged_handoff import case

    assert_clean(*case(False), num_sm=2)


def _two_deallocations():
    """Warp 0 allocates A and B, stores into both, and deallocates A after waiting for its stores; warp 1 deallocates
    B ordered after the stores' issue, not after their completion."""

    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        address = pool.alloc((2,), txl.u32)
        issued = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((issued, 1))
        with txl.if_(warp == 0), txl.then_():
            for i in range(2):
                txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                    address.ptr_to([i]), txl.uint32(32)
                )
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
        txl.cuda.cta_sync()
        a, b = txl.local_scalar("uint32"), txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(a, address.ptr_to([0]))
        txl.ptx.ld.shared.u32(b, address.ptr_to([1]))
        with txl.if_(warp == 0), txl.then_():
            for column in (a, b):
                txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                    column, *(txl.uint32(7) for _ in range(32))
                )
            with txl.if_(lane == 0), txl.then_():
                issued.arrive(0)
            txl.ptx["tcgen05.wait::st.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](a, txl.uint32(32))
        with txl.if_(warp == 1), txl.then_():
            issued.wait(0, 0)
            txl.ptx.tcgen05.fence__after_thread_sync()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](b, txl.uint32(32))

    return kernel.func, {}


def test_second_deallocation_of_a_cta_is_checked_in_every_order(order):
    """LIFE-4(ii): a clean deallocation keeps the CTA's work; warp 1's deallocation did not observe it."""
    assert_error(
        *_two_deallocations(), r"Tensor Memory lifetime: CTA 0 deallocates Tensor Memory in warp 1"
    )


def _carried_store_waited_by_its_warp():
    """Warp 0 stores TMEM rows and gives them with the store in flight. In Task "pair", warp 0 waits for its stores and
    signals warp 4, which took the rows and loads them after the signal: the wait completes the carried store
    whether it is delivered before warp 4's take or after."""

    @cuda_kernel(warps=5, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        rows = W((address, 0, 32, 0, 32))
        with txl.if_(warp == 0), txl.then_():
            with mk.task("store", 0):
                mk.take(launch, 0, owns=rows)
                txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                    base, *(txl.uint32(7) for _ in range(32))
                )
                with txl.if_(lane == 0), txl.then_():
                    mk.give(full, 0, at=(0, 0), owns=rows)
        with txl.if_((warp == 0) | (warp == 4)), txl.then_():
            with mk.task("pair", 0):
                with txl.if_(warp == 0), txl.then_():
                    txl.ptx["tcgen05.wait::st.sync.aligned"]()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    txl.ptx.bar.arrive(txl.uint32(1), txl.uint32(64))
                with txl.if_(warp == 4), txl.then_():
                    mk.take(full, 0, at=(0, 0), owns=rows)
                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    values = txl.alloc_local((32,), txl.u32)
                    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                        *(values[i] for i in range(32)), base
                    )
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    with txl.if_(lane == 0), txl.then_():
                        mk.give(launch, 1, owns=rows)
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx.tcgen05.fence__after_thread_sync()
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func, {}


def test_carried_work_completed_in_program_order_in_every_order(order):
    """I3/Y4: carried tcgen05 work takes its program position in the taking instance, so the issuing warp's wait
    after it covers it, delivered before the take or after (and M-life sees the wait in every instance)."""
    assert_clean(*_carried_store_waited_by_its_warp())


def _second_copy_lands_first(big=4096):
    """One lane copies `source[0:big]` to X, then `source[big:]` to Y, and gives each half (target); Y's handoff
    also carries `data`, written and given by the same warp. Warps 1 and 2 take Y's handoff; warp 1 fences and
    signals warp 2, which reads `data` through the async proxy. Y's target give binds only once the copy to X
    landed too (I2), so the take may settle after warp 2's read."""

    @cuda_kernel(warps=3, grid=1)
    def kernel(source: txl.Tensor((big + 4,), txl.i32), out: txl.Tensor((32,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32, align=128)
        copy = pool.alloc((big + 4,), txl.i32, align=16)
        bx = txl.MBarrier(pool, 1)
        by = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bx, 1), (by, 2))
        launch = mk.link()
        fx = mk.link(mk.contracts.Mbarrier, bx)
        fy = mk.link(mk.contracts.Mbarrier, by)
        first, second = (
            (W(copy[0:big]), R(source[0:big])),
            (W(copy[big : big + 4]), R(source[big : big + 4])),
        )
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("produce", 0):
                mk.take(launch, 0, owns=(W(data[:]), *first, *second))
                txl.ptx.st.shared.s32(data.ptr_to([0]), txl.int32(1))
                mk.give(fy, 0, at=(0, 0), owns=W(data[:]))
                for at, n, bar in ((0, big, bx), (big, 4, by)):
                    txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                        copy.ptr_to([at]), source.ptr_to([at]), txl.uint32(4 * n), bar.ptr_to([0])
                    )
                mk.give(fy, 0, at=(0, 0), completion="target", owns=second)
                mk.give(fx, 0, at=(0, 0), completion="target", owns=first)
        with txl.if_((warp == 1) | (warp == 2)), txl.then_():
            # Each arm in a Task of its own (a give and its take belong to different Tile occurrences).
            with txl.if_((warp == 1) & (lane == 0)), txl.then_():
                with mk.task("consume_arrive", 0):
                    mk.give(fy, 0, at=(0, 0), owns=(), completion="target", tx=16)
            with mk.task("consume", 0):
                with txl.if_(lane == 0), txl.then_():
                    mk.take(fy, 0, at=(0, 0), owns=(W(data[:]), *second))
                with txl.if_(warp == 1), txl.then_():
                    with txl.if_(lane == 0), txl.then_():
                        txl.ptx.fence.proxy.async_.shared__cta()
                    txl.ptx.bar.arrive(txl.uint32(1), txl.uint32(64))
                with txl.if_(warp == 2), txl.then_():
                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
                    with txl.if_(lane == 0), txl.then_():
                        mk.take(launch, 2, owns=W(out[:]))
                        txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                            out.ptr_to([0]), data.ptr_to([0]), txl.uint32(128)
                        )
                        txl.ptx.cp.async_.bulk.commit_group()
                        txl.ptx.cp.async_.bulk.wait_group(0)
                        mk.give(launch, 3, owns=(W(data[:]), W(out[:]), *second))
            with txl.if_((warp == 2) & (lane == 0)), txl.then_():
                with mk.task("consume_arrive", 1):
                    mk.give(fx, 0, at=(0, 0), owns=(), completion="target", tx=4 * big)
                with mk.task("consume_tail", 0):
                    mk.take(fx, 0, at=(0, 0), owns=first)
                    mk.give(launch, 4, owns=first)

    return kernel.func, dict(source=np.arange(big + 4, dtype=np.int32), out=np.zeros(32, np.int32))


def test_target_give_waiting_for_earlier_payloads_in_every_order(order):
    """I2: whether Y's take finds its handoff released depends on when the copy to X lands; the settle makes the
    same checks either way."""
    assert_clean(*_second_copy_lands_first())


def _launch_value_take_beside_give(delay=64):
    """Warp 1 takes a Counter word's launch state (its launch value satisfies the wait); warp 0 gives the next
    handoff later, unordered with that take, so the take reads the launch value (C-launch)."""

    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(counter: txl.Tensor((1,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        ready = mk.link(mk.contracts.Counter, counter)
        mk.give(ready, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_(warp == 0), txl.then_():
            with txl.serial(delay):
                txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                with mk.task("next", 0):
                    mk.give(ready, 0, at=(0, 1), owns=())
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("first", 0):
                mk.take(ready, -1, at=(0, 0), owns=())

    return kernel.func, dict(counter=np.zeros(1, np.uint32))


def test_launch_value_take_beside_a_give_in_every_order(order):
    """C2: the take read the launch value, coherence-before the give; no give happens before it."""
    assert_clean(*_launch_value_take_beside_give())


def _start_reset_beside_launch_value_take(delay=64):
    """Warp 1 takes a Counter word's launch state; warp 0 resets the word later, unordered with that take
    (C-reset-order: the take of the segment the reset ends does not happen before it)."""

    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(counter: txl.Tensor((1,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        launch = mk.link()
        ready = mk.link(mk.contracts.Counter, counter)
        mk.give(ready, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_(warp == 0), txl.then_():
            with txl.serial(delay):
                txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                with mk.task("reset", 0):
                    mk.take(launch, 0, owns=W(counter[:]))
                    mk.init(ready, at=0)
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("first", 0):
                mk.take(ready, -1, at=(0, 0), owns=())

    return kernel.func, dict(counter=np.zeros(1, np.uint32))


def test_reset_beside_a_launch_value_take_in_every_order(order):
    """C4/N7: the reset begins the word's first counting segment; the take of the launch value is unordered with it."""
    assert_error(*_start_reset_beside_launch_value_take(), r"C-reset-order")


def _store_beside_barrier_init(delay=64):
    """Warp 1 stores to the 8 bytes of `bar`; warp 0 initializes `bar` later, unordered with the store (MEM-1)."""

    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        with txl.if_(warp == 0), txl.then_():
            with txl.serial(delay):
                txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                bar.init(1)
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            txl.ptx.st.shared.u64(bar.ptr_to([0]), txl.uint64(0))

    return kernel.func, {}


def test_store_beside_barrier_init_in_every_order(order):
    """MEM-1: an ordinary access to a barrier's storage not ordered before its initialization."""
    assert_error(*_store_beside_barrier_init(), r"storage of the mbarrier .* \(M-excl\)")


def _resets_from_two_ctas():
    """CTAs 0 and 1, of different clusters, each reset one Counter word in the same round: plain stores of one
    word from two partitions (contract section 11, item 5)."""

    @cuda_kernel(warps=1, grid=2, arch="sm_100a")
    def kernel(counter: txl.Tensor((1,), txl.u32)):
        cta, lane = txl.cta_id(), txl.lane_id()
        launch = mk.link()
        ready = mk.link(mk.contracts.Counter, counter)
        mk.give(ready, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_(lane == 0), txl.then_():
            with mk.task("reset", cta):
                mk.take(launch, cta, owns=W(counter[:]))
                mk.init(ready, at=0)

    return kernel.func, dict(counter=np.zeros(1, np.uint32))


@pytest.mark.parametrize("order", ("parallel", *ORDERS))
def test_resets_of_one_word_from_two_partitions(order, monkeypatch):
    """Each reset needs W on the word: two of them unordered are two live W shares, an error in every order,
    also when the two partitions are delivered concurrently."""
    if order != "parallel":
        monkeypatch.setenv("MK_EFFECT_PERMUTE", order)
    func, inputs = _resets_from_two_ctas()
    report = check(func, inputs, num_sm=2, workers=2).to_dict()
    assert report["verdict"] == "error" and re.search(
        r"cannot be supplied by the Launcher", json.dumps(report["errors"])
    ), report["errors"]


# ---- EFF-1: an error after an incomplete does not count; checking goes on after an incomplete ----


def _second_init_fence(delay=64):
    """In each CTA of a cluster of 2, warp 1 initializes `target`; after a CTA barrier warp 0 initializes it again
    and fences; a cluster barrier publishes it. Then warp 0 arrives on the peer's `target` while warp 1 fences its own
    earlier initialization (SYN-3)."""

    @cuda_kernel(warps=2, grid=2, arch="sm_100a", cluster=[2], preferred_cluster=[2])
    def kernel():
        rank = cluster_rank([2])
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        target = txl.MBarrier(pool, 1)
        pool.commit()
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            target.init(1)
        txl.cuda.cta_sync()
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            target.init(1)
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cluster_sync()
        with txl.if_(warp == 1), txl.then_():
            with txl.serial(delay):
                txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                txl.ptx.fence.mbarrier_init.release.cluster()
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            remote = txl.local_scalar(txl.u32)
            txl.ptx.mapa.shared__cluster.u32(
                remote,
                txl.cuda.cvta_generic_to_shared(target.ptr_to([0])),
                txl.cast(1 - rank, "uint32"),
            )
            txl.ptx.mbarrier.arrive.release.cluster.shared__cluster.b64(remote)
        txl.cuda.cluster_sync()

    return kernel.func, {}


def test_init_fence_published_by_any_fence_in_every_order(order):
    """SYN-3: the remote arrive observes warp 0's fence; warp 1's later fence of the same barrier does not hide it."""
    assert_clean(*_second_init_fence(), num_sm=2)


def _store_beside_dealloc(delay=64):
    """After a CTA barrier, warp 0 stores into Tensor Memory while warp 1 deallocates it, unordered (M-life)."""

    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel():
        warp = txl.warp_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        pool.commit()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        txl.ptx.tcgen05.fence__after_thread_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                base, *(txl.uint32(7) for _ in range(32))
            )
            txl.ptx["tcgen05.wait::st.sync.aligned"]()
        with txl.if_(warp == 1), txl.then_():
            with txl.serial(delay):
                txl.cuda.warp_sync()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func, {}


def test_work_beside_a_deallocation_in_every_order(order):
    """M-life pairwise: work and a deallocation of its CTA that neither happens before the other."""
    assert_error(*_store_beside_dealloc(), r"Tensor Memory lifetime")


def test_earlier_fence_on_the_path_in_every_order(order):
    """S3: warp 1 fences, arrives, and fences again unsynchronized; the fence warp 2 knows of orders the writes
    before its async-proxy read, whichever of warp 1's fences was delivered last."""
    from tests.analysis_tools.megaverify.rules.test_proxy_fence_earlier_on_path import _case

    assert_clean(*_case(True))


def test_only_a_later_fence_on_the_path_in_every_order(order):
    from tests.analysis_tools.megaverify.rules.test_proxy_fence_earlier_on_path import _case

    assert_error(*_case(False), r"cross-proxy handoff without a proxy fence after the take")


def _fence_by_an_observer(second_fence):
    """Warp 1 takes `data` (written by warp 0, another instance) from warp 0's handoff and arrives on named barrier 1;
    warp 3, of the same instance, syncs on it, fences the async proxy, arrives on named barrier 2, and
    (``second_fence``) fences again, unsynchronized; warp 2 syncs on barrier 2 and reads `data` through the async proxy.
    Warp 3's first fence is on warp 2's path (S3: not replaced by a later fence warp 2 does not know of)."""

    @cuda_kernel(warps=4, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((32,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32, align=128)
        hand = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((hand, 1))
        launch = mk.link()
        handed = mk.link(mk.contracts.Mbarrier, hand)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("producer", 0):
                mk.take(launch, 0, owns=W(data[:]))
                txl.ptx.st.shared.s32(data.ptr_to([0]), txl.int32(1))
                mk.give(handed, 0, at=(0,), owns=W(data[:]))
        with txl.if_(warp >= 1), txl.then_():
            with mk.task("consumer", 0):
                with txl.if_(warp == 1), txl.then_():
                    with txl.if_(lane == 0), txl.then_():
                        mk.take(handed, 0, at=(0, 0), owns=W(data[:]))
                    txl.ptx.bar.arrive(txl.uint32(1), txl.uint32(64))
                with txl.if_(warp == 3), txl.then_():
                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
                    with txl.if_(lane == 0), txl.then_():
                        txl.ptx.fence.proxy.async_.shared__cta()
                    txl.ptx.bar.arrive(txl.uint32(2), txl.uint32(64))
                    if second_fence:
                        with txl.if_(lane == 0), txl.then_():
                            txl.ptx.fence.proxy.async_.shared__cta()
                with txl.if_(warp == 2), txl.then_():
                    with txl.if_(lane == 0), txl.then_():
                        mk.take(launch, 2, owns=W(out[:]))
                    txl.ptx.bar.sync(txl.uint32(2), txl.uint32(64))
                    with txl.if_(lane == 0), txl.then_():
                        txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                            out.ptr_to([0]), data.ptr_to([0]), txl.uint32(128)
                        )
                        txl.ptx.cp.async_.bulk.commit_group()
                        txl.ptx.cp.async_.bulk.wait_group(0)

    return kernel.func, dict(out=np.zeros(32, np.int32))


@pytest.mark.parametrize("second_fence", [False, True])
def test_fence_by_an_observer_on_the_path_in_every_order(second_fence, order):
    assert_clean(*_fence_by_an_observer(second_fence))


# ---- Fixes of ae8212c8 (G7, I5, G9, X3, A4, I2): scenarios whose verdict depended on the delivery order ----


def _halves_of_a_warp_swap_items(delay=256):
    """Warp 0's halves are in different items of Task "t": lanes 0-15 in item 0 (X), lanes 16-31 in item 1, then
    swapped. In X, lanes 0-15 load rows 0-15 of columns 0:16 (A), wait, fence before_thread_sync, and lane 0 gives A
    on `full`; warp 3 gives `full`'s second arrival after a delay, closing the handoff. Lanes 16-31 then enter X and
    load rows 16-31 of columns 16:32, so their load (by the same warp's ld actor of X) is often delivered before the
    closure. Warp 4 takes A and stores into it."""

    @cuda_kernel(warps=5, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        full_bar = txl.MBarrier(pool, 1)
        go = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((full_bar, 2), (go, 1))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        launcher = mk.link()
        full = mk.link(mk.contracts.Mbarrier, full_bar)
        signal = mk.link(mk.contracts.Mbarrier, go)
        a = W((address, 0, 16, 0, 16))
        half = lane // 16
        with txl.if_(warp == 0), txl.then_():
            values = txl.alloc_local((16,), txl.u32)
            with mk.task("t", half):
                with txl.if_(lane % 16 == 0), txl.then_():
                    mk.take(
                        launcher,
                        0,
                        owns=(
                            W((address, half * 16, half * 16 + 16, 0, 16)),
                            W((address, 16 - half * 16, 32 - half * 16, 16, 32)),
                        ),
                    )
                txl.cuda.warp_sync()
                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x16.b32"](
                    *(values[i] for i in range(16)), base
                )
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                txl.ptx.tcgen05.fence__before_thread_sync()
                txl.cuda.warp_sync()
                with txl.if_(lane == 0), txl.then_():
                    mk.give(full, 0, at=(0, 0), owns=a)
                    mk.give(signal, 0, at=(0,), owns=())
                with txl.if_(lane == 16), txl.then_():
                    mk.give(launcher, 1, owns=W((address, 16, 32, 0, 16)))
            with mk.task("t", 1 - half):
                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x16.b32"](
                    *(values[i] for i in range(16)), base + txl.uint32(16)
                )
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                txl.ptx.tcgen05.fence__before_thread_sync()
                txl.cuda.warp_sync()
                with txl.if_(lane % 16 == 0), txl.then_():
                    mk.give(launcher, 2, owns=W((address, half * 16, half * 16 + 16, 16, 32)))
        with txl.if_((warp == 3) & (lane == 0)), txl.then_(), mk.task("close"):
            mk.take(signal, 0, at=(0, 0), owns=())
            spin = txl.local_scalar("int32", init=0)
            with txl.serial(delay, unroll=False):
                txl.assign(spin, spin + 1)
            mk.give(full, 0, at=(0, 0), owns=())
        with txl.if_(warp == 4), txl.then_(), mk.task("use"):
            mk.take(full, 0, at=(0, 0), owns=a)
            txl.ptx.tcgen05.fence__after_thread_sync()
            txl.ptx["tcgen05.st.sync.aligned.16x256b.x2.b32"](
                base, *(txl.uint32(7) for _ in range(8))
            )
            txl.ptx["tcgen05.wait::st.sync.aligned"]()
            txl.ptx.tcgen05.fence__before_thread_sync()
            txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                mk.give(launcher, 3, owns=a)
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx.tcgen05.fence__after_thread_sync()
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func, {}


def test_fence_owed_by_the_lanes_of_the_operation_in_every_order(order):
    """G7: A's give asks lanes 0-15 (the issuers of A's load in X) for the fence, not lanes 16-31, whose later load
    in X may be delivered before the handoff closes (before: W-tcgen in those orders)."""
    assert_clean(*_halves_of_a_warp_swap_items())


TMA_2D = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"


def _acquire_beside_the_give(ordered, delay=256):
    """Warp 0 writes a TensorMap descriptor into `workspace`, releases it and gives it on `handoff`. In Task "mid",
    lane 1 of warp 1 takes it, and after bar.warp.sync acquires it (fence.proxy.tensormap::generic.acquire) after a delay, and lane
    0 gives it on `passed` (after bar.warp.sync with lane 1 if `ordered`, else concurrently with the acquire). In Task
    "use", lane 1 takes it from `passed` and issues a TMA with it, with no acquire of its own there."""
    from tvm_tirx.ir import PrimType, PtrType

    def prelude(params):
        descriptor = txl.stack_alloca("tensormap", 1)
        txl.cu_tensor_map_encode_tiled(
            descriptor, "float32", 2, params["expert"].data, 4, 8, 16, 4, 8, 1, 1, 0, 0, 2, 0
        )
        return descriptor

    @cuda_kernel(warps=2, grid=1, host_prelude=prelude, check_ir=False)
    def kernel(expert: txl.Tensor((32,), txl.f32), workspace: txl.Tensor((128,), txl.u8), *, host):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((32,), txl.f32, align=128)
        published, passed_bar, loaded = (txl.MBarrier(pool, 1) for _ in range(3))
        pool.commit()
        init_barriers((published, 1), (passed_bar, 1), (loaded, 1))
        launch = mk.link()
        handoff = mk.link(mk.contracts.Mbarrier, published)
        passed = mk.link(mk.contracts.Mbarrier, passed_bar)
        ready = mk.link(mk.contracts.Mbarrier, loaded)
        image = txl.decl_tensor(
            (128,),
            txl.u8,
            data=txl.reinterpret(txl.address_of(host), ty=PtrType(PrimType("uint8"), "global")),
        )
        descriptor = R(workspace[0:64])
        with txl.if_((warp == 0) & (lane == 0)), txl.then_(), mk.task("encode", 0):
            mk.take(launch, 0, owns=(R(image[0:64]), W(workspace[0:64])))
            for i in range(8):
                word = txl.local_scalar(txl.u64)
                txl.ptx.ld.global_.u64(
                    word,
                    txl.reinterpret(
                        txl.reinterpret(txl.address_of(host), ty="uint64") + txl.uint64(i * 8),
                        ty="handle",
                    ),
                )
                txl.ptx.st.global_.u64(workspace.ptr_to([i * 8]), word)
            txl.ptx["fence.proxy.tensormap::generic.release.gpu"]()
            mk.give(handoff, 0, at=(0, 0), owns=W(workspace[0:64]))
            mk.give(launch, 0, owns=R(image[0:64]))
        with txl.if_(warp == 1), txl.then_():
            with mk.task("mid", 0):
                with txl.if_(lane == 1), txl.then_():
                    mk.take(handoff, 0, at=(0, 0), owns=descriptor)
                txl.cuda.warp_sync()
                with txl.if_(lane == 1), txl.then_():
                    spin = txl.local_scalar("int32", init=0)
                    with txl.serial(delay, unroll=False):
                        txl.assign(spin, spin + 1)
                    txl.ptx["fence.proxy.tensormap::generic.acquire.gpu"](workspace.ptr_to([0]))
                if ordered:
                    txl.cuda.warp_sync()
                with txl.if_(lane == 0), txl.then_():
                    mk.give(passed, 0, at=(0, 0), owns=descriptor)
            with txl.if_(lane == 1), txl.then_():
                with mk.task("use", 0):
                    mk.take(passed, 0, at=(0, 0), owns=descriptor)
                    mk.take(launch, 1, owns=(R(workspace[64:128]), W(stage[:]), R(expert[:])))
                    mk.give(ready, 0, at=(0, 0), owns=(), completion="target", tx=128)
                    txl.ptx[TMA_2D](
                        stage.ptr_to([0]),
                        workspace.ptr_to([0]),
                        txl.int32(0),
                        txl.int32(0),
                        loaded.ptr_to([0]),
                    )
                    mk.give(
                        ready,
                        0,
                        at=(0, 0),
                        owns=(W(stage[:]), R(workspace[:]), R(expert[:])),
                        completion="target",
                    )
                with mk.task("store", 0):
                    mk.take(ready, 0, at=(0, 0), owns=(R(stage[:]), R(workspace[:]), R(expert[:])))
                    value = txl.local_scalar(txl.f32)
                    txl.ptx.ld.shared.f32(value, stage.ptr_to([0]))
                    mk.give(launch, 2, owns=(R(stage[:]), R(workspace[:]), R(expert[:])))

    from tests.analysis_tools.megaverify.support import aligned_copy

    return kernel.func, dict(
        expert=aligned_copy(np.arange(32, dtype=np.float32)),
        workspace=aligned_copy(np.zeros(128, np.uint8)),
    )


def test_acquire_ordered_before_the_give_in_every_order(order):
    assert_clean(*_acquire_beside_the_give(True))


def test_acquire_concurrent_with_the_give_in_every_order(order):
    """G9: lane 1's acquire in "mid" does not happen before lane 0's give, so it is not passed on with the descriptor:
    lane 1's TMA in "use" has no acquire after its take there, whichever was delivered first."""
    assert_error(*_acquire_beside_the_give(False), r"tensormap::generic\.acquire")


def _mma_after_another_lanes_mma(delay=256):
    """Lane 0 of warp 0 issues MMA e_old into `dold` in Task "old" and gives `dold` on `carry` with e_old in flight.
    In Task "mma" (lanes 0 and 1 of warp 0, lane 0 of warp 1): lane 0 issues MMA e_new into D, gives done0 and meets lane 1 at a `__syncwarp`;
    lane 1, after that `__syncwarp`, issues e3 accumulating into D; warp 1 takes `dold` from `carry` and
    returns it to the Launcher: its take carries e_old into the instance as lane 0's work, delivered before e_new,
    between e_new and e3, or after."""

    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        rhs1, rhs2, rhs3 = (pool.alloc((1024,), txl.u32, align=1024) for _ in range(3))
        address = pool.alloc((1,), txl.u32)
        done0_bar, done1_bar, old_bar = (txl.TCGen05Bar(pool, 1) for _ in range(3))
        carry_bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((done0_bar, 1), (done1_bar, 1), (old_bar, 1), (carry_bar, 1))
        launcher = mk.link()
        done0 = mk.link(mk.contracts.Mbarrier, done0_bar)
        done1 = mk.link(mk.contracts.Mbarrier, done1_bar)
        old_done = mk.link(mk.contracts.Mbarrier, old_bar)
        carry = mk.link(mk.contracts.Mbarrier, carry_bar)
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(64)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        descs = []
        for rhs in (rhs1, rhs2, rhs3):
            desc = txl.SmemDescriptor()
            desc.init(rhs.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
            descs.append(desc)
        b1, b2, b3 = descs
        a1, d, dold, a2, a0 = (
            (address, 0, 8),
            (address, 16, 32),
            (address, 32, 48),
            (address, 48, 56),
            (address, 56, 64),
        )

        def mma(column, a_column, desc, accumulate):
            txl.ptx["tcgen05.mma.cta_group::1.kind::f16"](
                base + txl.uint32(column),
                base + txl.uint32(a_column),
                desc.desc,
                txl.uint32(0x08040010),
                *(txl.uint32(0) for _ in range(4)),
                txl.ptx.pred(accumulate),
            )

        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("initialize"):
                mk.take(launcher, 0, owns=(W(rhs1[:]), W(rhs2[:]), W(rhs3[:])))
                with txl.serial(1024) as i:
                    for rhs in (rhs1, rhs2, rhs3):
                        txl.ptx.st.shared.u32(rhs.ptr_to([i]), txl.uint32(0))
                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(launcher, 0, owns=(W(rhs1[:]), W(rhs2[:]), W(rhs3[:])))
            with mk.task("old"):
                mk.take(launcher, 1, owns=(R(rhs3[:]), R(a0), W(dold)))
                mma(32, 56, b3, False)
                mk.give(carry, 0, at=(0, 0), owns=(R(a0), W(dold)))
                mk.give(old_done, 0, at=(0, 0), owns=R(rhs3[:]), completion="tcgen05")
        with (
            txl.if_(((warp == 0) & (lane < 2)) | ((warp == 1) & (lane == 0))),
            txl.then_(),
            mk.task("mma"),
        ):
            with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                mk.take(launcher, 2, owns=(R(rhs1[:]), R(rhs2[:]), R(a1), R(a2), W(d)))
                mma(16, 0, b1, False)
                mk.give(done0, 0, at=(0, 0), owns=(R(rhs1[:]), R(a1)), completion="tcgen05")
            with txl.if_(warp == 0), txl.then_():
                txl.ptx["bar.warp.sync"](txl.uint32(0b11))
            with txl.if_((warp == 0) & (lane == 1)), txl.then_():
                spin = txl.local_scalar("int32", init=0)
                with txl.serial(delay, unroll=False):
                    txl.assign(spin, spin + 1)
                mma(16, 48, b2, True)
                mk.give(done1, 0, at=(0, 0), owns=(R(rhs2[:]), R(a2), W(d)), completion="tcgen05")
            with txl.if_(warp == 1), txl.then_():
                mk.take(carry, 0, at=(0, 0), owns=(R(a0), W(dold)))
                mk.give(launcher, 4, owns=(R(a0), W(dold)))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_(), mk.task("finish"):
            mk.take(old_done, 0, at=(0, 0), owns=R(rhs3[:]))
            mk.take(done1, 0, at=(0, 0), owns=(R(rhs2[:]), R(a2), W(d)))
            mk.take(done0, 0, at=(0, 0), owns=(R(rhs1[:]), R(a1)))
            mk.give(launcher, 3, owns=(R(rhs1[:]), R(rhs2[:]), R(rhs3[:]), R(a1), R(a2), W(d)))
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(64))

    return kernel.func, {}


def test_mma_pipelined_after_the_issue_its_lane_knows_in_every_order(order):
    """X3: lane 1's MMA is pipelined after lane 0's MMA into D, which lane 1 knows of, whether or not warp 1's take,
    which carries lane 0's earlier MMA into the instance and which lane 1 does not know of, was delivered between them
    (before: lane 0's issues were the carried one's, unknown to lane 1, and e3 raced e_new on D)."""
    assert_clean(*_mma_after_another_lanes_mma())


def _append_shares_per_warpgroup():
    """mega_moe's shared-expert `epilogue_cd`: warps 0-3 form two warpgroups (0-1, 2-3). The instance's Launcher take
    (each lane names its group's rows and one APPEND share of `sf` per group) is joined by every warp. Each warp
    returns its group's rows and one `sf` share at one marker, its group's `store` instance retakes them, writes its
    words and hands `sf` to the reader, whose R take needs every share."""
    from tirx_harness.megaverify.permission import APPEND

    @cuda_kernel(warps=5, grid=1, check_ir=False)
    def kernel(rows: txl.Tensor((64,), txl.u32), sf: txl.Tensor((64,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        done_bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((done_bar, 2))
        launch = mk.link()
        done = mk.link(mk.contracts.Mbarrier, done_bar)
        with txl.if_(warp < 4), txl.then_():
            group = warp // 2
            mine = W(rows[group * 32 : group * 32 + 32])
            with mk.task("cd", 0):
                mk.take(launch, 0, owns=(mine, APPEND(sf[:]), APPEND(sf[:])))
                mk.give(launch, 1, owns=(mine, APPEND(sf[:])))
            with mk.task("store", group):
                mk.take(launch, 1, owns=(mine, APPEND(sf[:])))
                with txl.if_(warp % 2 == 0), txl.then_():
                    txl.ptx.st.global_.u32(rows.ptr_to([group * 32 + lane]), txl.uint32(3))
                    txl.ptx.st.global_.u32(sf.ptr_to([group * 32 + lane]), txl.uint32(3))
                txl.ptx.bar.sync(txl.uint32(1) + group, txl.uint32(64))
                mk.give(launch, 2, owns=(mine,))
                with txl.if_(txl.And(warp % 2 == 0, lane == 0)), txl.then_():
                    mk.give(done, 0, at=(0, 0), owns=(APPEND(sf[:]),))
        with txl.if_(warp == 4), txl.then_():
            with mk.task("reader", 0), txl.if_(lane == 0), txl.then_():
                mk.take(done, 0, at=(0, 0), owns=(R(sf[:]),))
                txl.ptx.ld.global_.u32(txl.local_scalar("uint32"), sf.ptr_to([0]))

    return kernel.func, {"rows": np.zeros(64, np.uint32), "sf": np.zeros(64, np.uint32)}


def test_each_warpgroup_returns_its_share_of_a_joint_retake_in_every_order(order):
    """Each warpgroup returns one share of the joint Launcher retake, whichever warp of which group is delivered
    first: a later warp naming bytes the event released returns the share its lanes still hold (they took part in
    the take), else joins that return (mega_moe rank1-sm2-token97-shared1)."""
    assert_clean(*_append_shares_per_warpgroup())


def _arming_arrive_then_copy_give():
    """flash attention backward's dS exchange: warp 1 writes `mine` and `send`; after a named barrier warp 0's lane 0
    arms `full` with its own arrive (a thread give of `mine`), copies `send` into `recv` and gives the copy (a target
    give of `recv` and `send`). The copy may complete, and warp 2 take `full`, before the target give's marker is
    delivered; the arrive orders warp 1's writes before the handoff either way."""

    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        mine = pool.alloc((32,), txl.u32, align=128)
        send = pool.alloc((32,), txl.u32, align=128)
        recv = pool.alloc((32,), txl.u32, align=128)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(warp < 2), txl.then_(), mk.task("exchange", 0):
            mk.take(launch, 0, owns=(W(mine[:]), W(send[:]), W(recv[:])))
            with txl.if_(warp == 1), txl.then_():
                txl.ptx.st.shared.u32(mine.ptr_to([lane]), txl.cast(lane, "uint32"))
                txl.ptx.st.shared.u32(send.ptr_to([lane]), txl.cast(lane, "uint32"))
            txl.ptx.fence.proxy.async_.shared__cta()
            txl.ptx.bar.sync(txl.uint32(1), 64)
            with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                mk.give(full, 0, at=(0,), owns=W(mine[:]), completion="target", tx=128)
                txl.ptx["cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes"](
                    txl.cuda.cvta_generic_to_shared(recv.ptr_to([0])),
                    send.ptr_to([0]),
                    txl.uint32(128),
                    txl.cuda.cvta_generic_to_shared(bar.ptr_to([0])),
                )
                mk.give(full, 0, at=(0,), owns=(W(recv[:]), W(send[:])), completion="target")
        with txl.if_((warp == 2) & (lane == 0)), txl.then_(), mk.task("consume", 0):
            mk.take(full, 0, at=(0, 0), owns=(R(mine[:]), R(recv[:]), R(send[:])))
            value = txl.local_scalar(txl.u32)
            txl.ptx.ld.shared.u32(value, recv.ptr_to([0]))
            mk.give(launch, 1, owns=(R(mine[:]), R(recv[:]), R(send[:])))

    return kernel.func, {}


def test_an_arming_arrive_releases_for_the_copy_give_in_every_order(order):
    """Every arrival of a handoff is a giver of its bytes: the copy's target give, its marker delivered after the
    handoff released the arming give, still has the arrive's snapshot."""
    assert_clean(*_arming_arrive_then_copy_give())


def _joint_give_of_both_halves(lag=256, only_one_gives=False):
    """kda forward's chain_state: warps 0 and 1 of one instance each take their half of `buf` from the launch and
    write it; each warp's lane 0 then gives all of `buf` (one of `full`'s two arrivals), ordered after its own warp's
    half only. Warp 1 lags, so warp 0's give can be delivered before warp 1's take. With `only_one_gives`, warp 1
    never gives: its half is not released by the handoff."""

    @cuda_kernel(warps=3, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        buf = pool.alloc((64,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1 if only_one_gives else 2))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(warp < 2), txl.then_(), mk.task("halves", 0):
            with txl.if_(warp == 1), txl.then_():
                spin = txl.local_scalar("int32", init=0)
                with txl.serial(lag, unroll=False):
                    txl.assign(spin, spin + 1)
            mk.take(launch, 0, owns=W(buf[warp * 32 + lane : warp * 32 + lane + 1]))
            txl.ptx.st.shared.s32(buf.ptr_to([warp * 32 + lane]), txl.int32(1))
            txl.cuda.warp_sync()
            with txl.if_((lane == 0) & ((warp == 0) | txl.bool(not only_one_gives))), txl.then_():
                mk.give(full, 0, at=(0,), owns=W(buf[:]))
        with txl.if_((warp == 2) & (lane == 0)), txl.then_(), mk.task("consume", 0):
            mk.take(full, 0, at=(0, 0), owns=W(buf[:]))
            read(buf, 0)
            mk.give(launch, 1, owns=W(buf[:]))

    return kernel.func, {}


def test_a_joint_give_of_both_halves_in_every_order(order):
    """G1 of a joint give is judged at its handoff's release: each participant names the instance's bytes, held by
    the takes it is ordered after, whichever participant is delivered first."""
    assert_clean(*_joint_give_of_both_halves())


def test_a_half_no_participant_releases_is_g1_in_every_order(order):
    """A participant naming bytes the instance holds only through a take no participant of the give follows does not
    release them."""
    assert_error(
        *_joint_give_of_both_halves(only_one_gives=True),
        r"G1|not held|does not hold|unordered|not ordered|does not happen|no permission covers",
    )


def _late_repeated_entry(takes_twice=True, gives_twice=True):
    """`data` is a non-root R run returned by warp 0 once and warp 1 twice. One instance takes it from the launch in
    one event by both warps, warp 1 naming it twice (`takes_twice`), and both give it back in one return event, warp 1
    naming it twice (`gives_twice`); warp 1 lags before each, so warp 0's take and give can be delivered before its
    own. Warp 1 then recovers W, after warp 0's read: the instance synchronizes its two takes."""

    @cuda_kernel(warps=3, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp == 2), txl.then_(), mk.task("p", 0):
                mk.take(launch, 0, owns=W(data[0:1]))
                write(data, 0, 1)
                mk.give(full, 0, at=(0, 0), owns=R(data[0:1]))
            with txl.if_(warp == 0), txl.then_(), mk.task("a", 0):
                mk.take(full, 0, at=(0, 0), owns=R(data[0:1]))
                read(data, 0)
                mk.give(launch, 1, owns=R(data[0:1]))
            with txl.if_(warp == 1), txl.then_(), mk.task("b", 0):
                mk.take(full, 0, at=(0, 0), owns=(R(data[0:1]), R(data[0:1])))
                read(data, 0)
                mk.give(launch, 1, owns=(R(data[0:1]), R(data[0:1])))
        with txl.if_(warp < 2), txl.then_(), mk.task("i", 0):
            taken = txl.if_then_else(warp == 1, 1 if takes_twice else 0, 0)
            given = txl.if_then_else(warp == 1, 1 if gives_twice else 0, 0)
            with txl.if_(lane == 0), txl.then_():
                with txl.if_(warp == 1), txl.then_():
                    _spin(512)
                mk.take(launch, 1, owns=(R(data[0:1]), R(data[0:taken])))
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
            with txl.if_(lane == 0), txl.then_():
                with txl.if_(warp == 1), txl.then_():
                    _spin(512)
                mk.give(launch, 2, owns=(R(data[0:1]), R(data[0:given])))
        with txl.if_((warp == 1) & (lane == 0)), txl.then_(), mk.task("w", 0):
            mk.take(launch, 2, owns=W(data[0:1]))
            write(data, 0, 2)

    return kernel.func, {}


@pytest.mark.parametrize("twice", [True, False])
def test_a_late_participants_repeated_entry_in_every_order(twice, order):
    """A later participant's repeated entry of a joint take is a share of its own, and its repeated entry of the return
    returns it, whichever participant is delivered first (as many shares as it names, as few as one)."""
    assert_clean(*_late_repeated_entry(takes_twice=twice, gives_twice=twice))


def test_returning_a_share_more_often_than_taken_is_g1_in_every_order(order):
    """Warp 1 takes the bytes once (the take's one share, with warp 0) but returns them twice: G1 whichever of the two
    is delivered first."""
    assert_error(*_late_repeated_entry(takes_twice=False, gives_twice=True), r"G1")


# ---- Adversarial minimal cases ----


def _spin(cycles):
    spin = txl.local_scalar("int32", init=0)
    with txl.serial(cycles, unroll=False):
        txl.assign(spin, spin + 1)


def _nested_returns(first, sync_between):
    """Warps 0 and 1 jointly return R(data) (A = {0, 1}), then warp 1 alone (B = {1}). Warp ``first`` takes it back
    first, the other warp after (after a CTA barrier when ``sync_between``, else after a spin); each gives its share
    into one Mbarrier link, whose taker takes W: every share must be given to it. Warp 1 may take A or B back; warp 0
    only A."""

    @cuda_kernel(warps=2, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((2,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 2))
        launch = mk.link()
        link = mk.link(mk.contracts.Mbarrier, bar)
        with mk.task("w", 0):
            with txl.if_(lane == 0), txl.then_():
                mk.take(launch, 0, owns=W(data[0:2]))
                write(data, warp, 1)
            txl.cuda.cta_sync()
            with txl.if_(lane == 0), txl.then_():
                mk.give(launch, 1, owns=W(data[0:2]))
        txl.cuda.cta_sync()
        with mk.task("x", 0):
            with txl.if_(lane == 0), txl.then_():
                mk.take(launch, 2, owns=R(data[0:2]))
                read(data, warp)
            txl.cuda.cta_sync()
            with txl.if_(lane == 0), txl.then_():
                mk.give(launch, 3, owns=R(data[0:2]))
        txl.cuda.cta_sync()
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("y", 0):
                mk.take(launch, 4, owns=R(data[0:2]))
                read(data, 1)
                mk.give(launch, 5, owns=R(data[0:2]))
        txl.cuda.cta_sync()
        for turn in (first, 1 - first):
            with txl.if_((warp == turn) & (lane == 0)), txl.then_():
                if turn != first and not sync_between:
                    _spin(256)
                with mk.task("t", turn):
                    mk.take(launch, 6, owns=R(data[0:2]))
                    read(data, turn)
                    mk.give(link, 0, at=(0, 0), owns=R(data[0:2]))
            if sync_between:
                txl.cuda.cta_sync()
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("z", 0):
                mk.take(link, 0, at=(0, 0), owns=W(data[0:2]))
                write(data, 0, 2)

    return kernel.func, {}


@pytest.mark.parametrize("first", [0, 1])
@pytest.mark.parametrize("sync_between", [True, False])
def test_nested_returns_taken_back_in_every_order(first, sync_between, order):
    assert_clean(*_nested_returns(first, sync_between))


def _joint_link_take(kind, given="W"):
    """Warp 2 takes data (`given`), and gives it on an Mbarrier link; warps 0 and 1, one instance, both take it
    (`kind`)."""

    @cuda_kernel(warps=3, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        link = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_((warp == 2) & (lane == 0)), txl.then_():
            with mk.task("p", 0):
                piece = (W if given == "W" else R)(data[0:1])
                mk.take(launch, 0, owns=piece)
                if given == "W":
                    write(data, 0, 1)
                mk.give(link, 0, at=(0,), owns=piece)
        with txl.if_((warp < 2) & (lane == 0)), txl.then_():
            with mk.task("c", 0):
                mk.take(link, 0, at=(0, 0), owns=(W if kind == "W" else R)(data[0:1]))
                with txl.if_(warp == 0), txl.then_():
                    read(data, 0)

    return kernel.func, {}


@pytest.mark.parametrize("kind", ["W", "R"])
@pytest.mark.parametrize("given", ["W", "R"])
def test_joint_link_take_in_every_order(kind, given, order):
    assert_clean(*_joint_link_take(kind, given))


def _joint_w_take_of_two_shares(returned):
    """Warps 0 and 1, each its own instance, take R(data) from the root, read and give it on one Mbarrier link (two
    arrivals); then warps 0 and 1, one instance, both take W(data) from it: the first participant consumes both
    shares, the second joins its handle."""

    @cuda_kernel(warps=2, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 2))
        launch = mk.link()
        link = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(lane == 0), txl.then_():
            with mk.task("r", warp):
                mk.take(launch, 0, owns=R(data[0:1]))
                read(data, 0)
                mk.give(link, 0, at=(0,), owns=R(data[0:1]))
        with mk.task("w", 0):
            with txl.if_(lane == 0), txl.then_():
                mk.take(link, 0, at=(0, 0), owns=W(data[0:1]))
                with txl.if_(warp == 0), txl.then_():
                    write(data, 0, 2)
            if returned:
                txl.ptx.barrier.sync(txl.uint32(1), txl.uint32(64))
                with txl.if_(lane == 0), txl.then_():
                    mk.give(launch, 1, owns=W(data[0:1]))

    return kernel.func, {}


@pytest.mark.parametrize("returned", [False, True])
def test_joint_w_take_of_two_shares_in_every_order(returned, order):
    assert_clean(*_joint_w_take_of_two_shares(returned))


def _returns_absorbed_by_a_later_participant():
    """Warps 0 and 1, each its own instance, take R(data) from the root and return it; then both, one instance, take
    it back (warp 0 after a delay before its return, so its first return may reach the Launcher after warp 1's
    retake) and return it; then both take W. Each participant absorbs its own return, the later one too."""

    @cuda_kernel(warps=2, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1,), txl.i32)
        pool.commit()
        launch = mk.link()
        with txl.if_(lane == 0), txl.then_():
            with mk.task("r", warp):
                mk.take(launch, 0, owns=R(data[0:1]))
                read(data, 0)
                mk.give(launch, 1, owns=R(data[0:1]))
        with mk.task("both", 0):
            with txl.if_(lane == 0), txl.then_():
                mk.take(launch, 2, owns=R(data[0:1]))
                read(data, 0)
            txl.ptx.barrier.sync(txl.uint32(1), txl.uint32(64))
            with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                _spin(256)
            with txl.if_(lane == 0), txl.then_():
                mk.give(launch, 3, owns=R(data[0:1]))
        with mk.task("w", 0):
            with txl.if_(lane == 0), txl.then_():
                mk.take(launch, 4, owns=W(data[0:1]))
                with txl.if_(warp == 1), txl.then_():
                    write(data, 0, 2)

    return kernel.func, {}


def test_returns_absorbed_by_a_later_participant_in_every_order(order):
    assert_clean(*_returns_absorbed_by_a_later_participant())


def _one_return_through_a_joint_take(*, synced, returns_late=None):
    """Warp 0 reads `data` under R and returns it; then warps 0 and 1, one instance, take R and return it; then warp 1
    takes W. Warp 1 is after the read only if the instance synchronizes the two (``synced``): its own return is not
    warp 0's. ``returns_late``: that warp is late in the joint Task."""

    @cuda_kernel(warps=2, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1,), txl.i32)
        pool.commit()
        launch = mk.link()
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("read", 0):
                mk.take(launch, 0, owns=R(data[0:1]))
                read(data, 0)
                mk.give(launch, 1, owns=R(data[0:1]))
        with mk.task("both", 0):
            if returns_late is not None:
                with txl.if_((warp == returns_late) & (lane == 0)), txl.then_():
                    _spin(256)
            with txl.if_(lane == 0), txl.then_():
                mk.take(launch, 2, owns=R(data[0:1]))
            if synced:
                txl.ptx.barrier.sync(txl.uint32(1), txl.uint32(64))
            with txl.if_(lane == 0), txl.then_():
                mk.give(launch, 3, owns=R(data[0:1]))
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("write", 0):
                _spin(512)
                mk.take(launch, 4, owns=W(data[0:1]))
                write(data, 0, 2)

    return kernel.func, {}


def test_a_return_through_a_synchronized_joint_take_in_every_order(order):
    assert_clean(*_one_return_through_a_joint_take(synced=True))


@pytest.mark.parametrize("returns_late", [0, 1])
def test_a_return_through_a_joint_take_is_not_its_other_lanes_in_every_order(returns_late, order):
    assert_error(
        *_one_return_through_a_joint_take(synced=False, returns_late=returns_late),
        r"does not happen after its take|cannot be supplied by the Launcher",
    )


def test_retake_of_bytes_another_lane_returned_loaded_by_the_storer_in_every_order(order):
    """As test_retake_of_bytes_another_lane_returned_in_every_order, warp 4 (which stored) loading."""
    assert_error(
        *_store_in_flight_through_a_joint_return(True, half=True, loader=4),
        r"cannot be supplied by the Launcher|reuses bytes other threads returned",
    )


def _half_return_pair(alloc_fences=True, item=(0, 0), dealloc_fence=True):
    """fuzz5 seed 21, shrunk: warps 0 and 4, one instance, take a TMEM block; warp 4 stores and waits; after a pair
    barrier both return it, warp 0 naming only its first 16 columns; both retake all of it (warp 0 reuses columns
    warp 4 alone returned: an error); warp 4 loads."""

    @cuda_kernel(warps=5, grid=1, arch="sm_100a")
    def kernel():
        warp, _lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        pool.commit()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        if alloc_fences:
            txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        if alloc_fences:
            txl.ptx.tcgen05.fence__after_thread_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        launcher = mk.link()
        block = W((address, 0, 32, 0, 32))

        def pair_sync():
            txl.ptx.tcgen05.fence__before_thread_sync()
            txl.ptx.barrier.sync(txl.uint32(1), txl.uint32(64))
            txl.ptx.tcgen05.fence__after_thread_sync()

        with txl.if_((warp == 0) | (warp == 4)), txl.then_():
            with mk.task("pair", item):
                mk.take(launcher, 0, owns=block)
                with txl.if_(warp == 4), txl.then_():
                    txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                        base, *(txl.uint32(0) for _ in range(32))
                    )
                    txl.ptx["tcgen05.wait::st.sync.aligned"]()
                pair_sync()
                mk.give(launcher, 1, owns=W((address, 0, 32, 0, txl.Select(warp == 0, 16, 32))))
                mk.take(launcher, 2, owns=block)
                with txl.if_(warp == 4), txl.then_():
                    values = txl.alloc_local((32,), txl.u32)
                    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                        *(values[i] for i in range(32)), base
                    )
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    txl.ptx["tcgen05.wait::st.sync.aligned"]()
                pair_sync()
                mk.give(launcher, 3, owns=block)
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            if dealloc_fence:
                txl.ptx.tcgen05.fence__after_thread_sync()
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func, {}


@pytest.mark.parametrize("alloc_fences", [True, False])
@pytest.mark.parametrize("item", [(0, 0), 0])
@pytest.mark.parametrize("dealloc_fence", [True, False])
def test_half_return_pair_in_every_order(alloc_fences, item, dealloc_fence, order):
    assert_error(
        *_half_return_pair(alloc_fences, item, dealloc_fence),
        r"cannot be supplied by the Launcher|reuses bytes other threads returned",
    )


def _reshare_with_late_payload(keep=False):
    """`_reshare` with fewer readers in the second round, where the second handoff also carries a bulk copy whose
    issuing lane claims it only after the copy: the reader's take may be delivered before that give, and is then
    settled when the handoff finalizes. The two returned R shares are one batch in every delivery order."""
    from tests.analysis_tools.megaverify.support import aligned_copy

    @cuda_kernel(warps=5, grid=1, arch="sm_100a")
    def kernel(src: txl.Tensor((32,), txl.u32)):
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        extra = pool.alloc((32,), txl.u32, align=128)
        bar0 = txl.MBarrier(pool, 1)
        bar1 = txl.MBarrier(pool, 1)
        bar2 = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar0, 1), (bar1, 2 if keep else 3), (bar2, 1))
        launcher = mk.link()
        h0 = mk.link(mk.contracts.Mbarrier, bar0)
        h1 = mk.link(mk.contracts.Mbarrier, bar1)
        h2 = mk.link(mk.contracts.Mbarrier, bar2)
        with lane0(0):
            with mk.task("produce"):
                mk.take(launcher, 0, owns=W(data[0:32]))
                write(data, 0)
                mk.give(h0, 0, owns=W(data[0:32]))
        for reader in (1, 2):
            with lane0(reader):
                with mk.task("first-readers", reader):
                    mk.take(h0, 0, owns=R(data[0:32]))
                    read(data, 0)
                    if not (keep and reader == 2):
                        mk.give(h1, 0, owns=R(data[0:32]))
        with lane0(4):
            with mk.task("load"):
                mk.take(launcher, 1, owns=(W(extra[:]), R(src[:])))
                mk.give(h1, 0, owns=(), completion="target", tx=128)
                txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                    extra.ptr_to([0]), src.ptr_to([0]), txl.uint32(128), bar1.ptr_to([0])
                )
                mk.give(h1, 0, owns=(W(extra[:]), R(src[:])), completion="target")
        with lane0(3):
            with mk.task("second-reader"):
                mk.take(h1, 0, owns=(R(data[0:32]), W(extra[:]), R(src[:])))
                read(data, 0)
                mk.give(h2, 0, owns=(R(data[0:32]), W(extra[:]), R(src[:])))
        with lane0(0):
            with mk.task("rewrite"):
                mk.take(h2, 0, owns=(W(data[0:32]), W(extra[:]), R(src[:])))
                write(data, 0, 2)
                mk.give(launcher, 2, owns=(W(data[0:32]), W(extra[:]), R(src[:])))

    return kernel.func, {"src": aligned_copy(np.arange(32, dtype=np.uint32))}


@pytest.mark.parametrize("keep", [False, True])
def test_w_r_r_w_with_a_late_payload_in_the_batch_in_every_order(keep, order):
    """§3.3: the batch the second round's take consumes is every give of the handoff, whether the take is delivered
    before the copy's claim or after it."""
    if keep:
        assert_error(
            *_reshare_with_late_payload(keep=keep),
            r"2 live R shares of which 1 are given to it \(1 held by Tiles",
        )
    else:
        assert_clean(*_reshare_with_late_payload(keep=keep))


def test_an_arrival_from_another_instance_releases_in_every_order(order):
    """The handoff's release follows every arrival: a lane's accesses before it left count, whichever instance's give
    is delivered first."""
    from tests.analysis_tools.megaverify.rules.test_handoff_givers import (
        _arrival_from_another_instance,
    )

    assert_clean(*_arrival_from_another_instance())


def test_a_rendezvous_of_a_joint_share_in_one_instance_in_every_order(order):
    from tests.analysis_tools.megaverify.rules.test_handoff_givers import (
        _rendezvous_give_of_a_joint_share,
    )

    assert_error(
        *_rendezvous_give_of_a_joint_share(),
        r"a give and its take belong to different Tile occurrences",
    )


def test_a_part_of_a_share_another_lane_is_giving_returns_in_every_order(order):
    from tests.analysis_tools.megaverify.rules.test_handoff_givers import _joint_give_after_returns

    assert_clean(*_joint_give_after_returns())


def test_a_returned_part_not_taken_back_is_g1_in_every_order(order):
    from tests.analysis_tools.megaverify.rules.test_handoff_givers import _joint_give_after_returns

    assert_error(*_joint_give_after_returns(retake=False), r"G1")


def test_a_retake_behind_a_deferred_return_in_every_order(order):
    from tests.analysis_tools.megaverify.rules.test_handoff_givers import (
        _retake_after_a_return_behind_a_late_give,
    )

    assert_clean(*_retake_after_a_return_behind_a_late_give())


def test_another_threads_return_behind_an_unsettled_take_in_every_order(order):
    from tests.analysis_tools.megaverify.rules.test_handoff_givers import (
        _retake_after_a_return_behind_a_late_give,
    )

    report = check(*_retake_after_a_return_behind_a_late_give(thief=True)).to_dict()
    assert report["verdict"] == "error", report


def test_completions_of_one_generation_in_every_order(order):
    from tests.analysis_tools.megaverify.asynchronous.test_completions_of_one_generation import (
        _two_copies_one_generation,
    )

    assert_clean(*_two_copies_one_generation())


def test_a_reader_that_does_not_wait_races_the_copies_in_every_order(order):
    from tests.analysis_tools.megaverify.asynchronous.test_completions_of_one_generation import (
        _two_copies_one_generation,
    )

    assert_error(*_two_copies_one_generation(waits=False), r"unordered")


def test_a_ring_in_one_instance_in_every_order(order):
    from tests.analysis_tools.megaverify.rules.test_handoff_givers import _ring_in_one_instance

    assert_error(
        *_ring_in_one_instance(), r"a give and its take belong to different Tile occurrences"
    )


def test_a_joint_stage_taken_by_its_loader_in_every_order(order):
    from tests.analysis_tools.megaverify.rules.test_handoff_givers import (
        _joint_stage_given_by_its_loader,
    )

    assert_error(
        *_joint_stage_given_by_its_loader(),
        r"a give and its take belong to different Tile occurrences",
    )


def test_a_read_before_the_take_of_a_joint_stage_races_in_every_order(order):
    from tests.analysis_tools.megaverify.rules.test_handoff_givers import (
        _joint_stage_given_by_its_loader,
    )

    # Delivered after warp 2's give, the read finds no share left (C1); before it, it races the copy.
    assert_error(
        *_joint_stage_given_by_its_loader(early_read=True),
        r"unordered|not ordered|after give|no permission covers",
    )


def test_a_relayed_copy_in_every_order(order):
    from tests.analysis_tools.megaverify.rules.test_handoff_givers import (
        _relay_through_another_instance,
    )

    assert_clean(*_relay_through_another_instance())


@pytest.mark.parametrize("ordered", [True, False])
def test_a_give_of_another_lanes_share_in_every_order(ordered, order):
    from tests.analysis_tools.megaverify.rules.test_handoff_givers import (
        _give_of_another_lanes_share,
    )

    if ordered:
        assert_clean(*_give_of_another_lanes_share(ordered=True))
    else:
        # Delivered before warp 0's take the give finds nothing to give (G1), after its write the write no share (C1).
        assert_error(
            *_give_of_another_lanes_share(), r"does not happen after|G1|no permission covers"
        )


def _link_give_of_a_retake_behind_a_deferred_return():
    """As `_retake_after_a_return_behind_a_late_give`, but warp 1's next item gives the retaken bytes on a link, and
    warp 0 takes them from it after its copy's give. The retake waits for warp 1's return, which waits for warp 0's
    give: the link give, delivered before that, waits for the retake to settle."""

    @cuda_kernel(warps=2, grid=1)
    def kernel(source: txl.Tensor((8,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((8,), txl.i32, align=16)
        bar = txl.MBarrier(pool, 1)
        used = txl.MBarrier(pool, 1)
        done = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1), (used, 1), (done, 1))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        seen = mk.link(mk.contracts.Mbarrier, used)
        out = mk.link(mk.contracts.Mbarrier, done)
        both = (W(data[:]), R(source[:]))
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp == 0), txl.then_():
                with mk.task("produce", 0):
                    mk.take(launch, 0, owns=both)
                    txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                        data.ptr_to([0]), source.ptr_to([0]), txl.uint32(32), bar.ptr_to([0])
                    )
                    mk.take(seen, 0, at=(0, 0), owns=())
                    mk.give(full, 0, at=(0, 0), owns=both, completion="target")
                with mk.task("consume", 0):
                    mk.take(out, 0, at=(0, 0), owns=both)
                    read(data, 0)
                    mk.give(launch, 3, owns=both)
            with txl.if_(warp == 1), txl.then_():
                with mk.task("use_arrive", 0):
                    mk.give(full, 0, at=(0, 0), owns=(), completion="target", tx=32)
                with mk.task("use", 0):
                    mk.take(full, 0, at=(0, 0), owns=both)
                    read(data, 0)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(seen, 0, at=(0,), owns=())
                    mk.give(launch, 1, owns=both)
                with mk.task("use", 1):
                    mk.take(launch, 1, owns=both)
                    write(data, 0, 4)
                    mk.give(out, 0, at=(0,), owns=both)

    return kernel.func, dict(source=np.arange(8, dtype=np.int32))


def test_a_link_give_of_a_retake_behind_a_deferred_return_in_every_order(order):
    """A give waiting for its instance's take to settle is retried when that take settles, also when it is a
    Launcher take that waited for a deferred return (`resume_takes`)."""
    assert_clean(*_link_give_of_a_retake_behind_a_deferred_return())


def _cluster_tile_gives_per_cta():
    """A cluster-scope Tile gives on a CTA-scope link: in each CTA of a 2-CTA cluster warps 0 and 1 write their half
    of the CTA's `slot` and give it on the CTA's own `full`; warp 2 takes both halves and reads them. Each CTA's
    handoff is its own (flex attention's statistics): a give joins only its own CTA's occurrence."""

    @cuda_kernel(warps=3, grid=2, arch="sm_100a", cluster=[2])
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        slot = pool.alloc((64,), txl.u32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        bar.init(64)
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()
        txl.ptx.barrier.cluster.arrive.relaxed()
        txl.ptx.barrier.cluster.wait()
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(warp < 2), txl.then_(), mk.task("produce", 0, scope="cluster"):
            half = W(slot[32 * warp : 32 * warp + 32])
            mk.take(launch, warp, owns=half)
            txl.ptx.st.shared.u32(slot.ptr_to([32 * warp + lane]), txl.uint32(1))
            mk.give(full, 0, at=(0,), completion="thread", owns=half)
        with txl.if_(warp == 2), txl.then_(), mk.task("consume", 0, scope="cluster"):
            mk.take(full, 0, at=(0, 0), owns=W(slot[0:64]))
            value = txl.local_scalar(txl.u32)
            txl.ptx.ld.shared.u32(value, slot.ptr_to([lane]))
            txl.ptx.ld.shared.u32(value, slot.ptr_to([32 + lane]))
            txl.cuda.warp_sync()
            mk.give(launch, 2, owns=W(slot[0:64]))
        txl.cuda.cta_sync()
        txl.ptx.barrier.cluster.arrive()
        txl.ptx.barrier.cluster.wait()

    return kernel.func, {}


def test_cluster_tile_gives_join_their_own_ctas_handoff_in_every_order(order):
    assert_clean(*_cluster_tile_gives_per_cta(), num_sm=2)


def _retake_while_a_further_naming_give_waits():
    """Warps 0 and 1 (Task "c" item 0) take R(source) from the Launcher each round, take the round's copy from warp
    2 on `full` and give R(source) and their half of the copy on `out` to warp 3: two records of one give site
    naming R(source), the second a further naming. Warp 2 gives `full` only after `seen`, so c's take of `full`
    settles late and `out`'s give waits for it, while c's next round retakes R(source) from the Launcher."""

    @cuda_kernel(warps=4, grid=1)
    def kernel(source: txl.Tensor((8,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = [pool.alloc((8,), txl.i32, align=16) for _ in range(2)]
        bar = [txl.MBarrier(pool, 1) for _ in range(2)]
        used = [txl.MBarrier(pool, 1) for _ in range(2)]
        done = [txl.MBarrier(pool, 1) for _ in range(2)]
        pool.commit()
        init_barriers(*((b, 1) for b in bar), *((b, 1) for b in used), *((b, 2) for b in done))
        launch = mk.link()
        full = [mk.link(mk.contracts.Mbarrier, b) for b in bar]
        seen = [mk.link(mk.contracts.Mbarrier, b) for b in used]
        out = [mk.link(mk.contracts.Mbarrier, b) for b in done]
        rows = R(source[:])
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp == 2), txl.then_():
                for r in range(2):
                    with mk.task("arm", r):
                        mk.give(full[r], 0, at=(0,), owns=(), completion="target", tx=32)
                    with mk.task("produce", r):
                        mk.take(launch, r, owns=(W(data[r][:]), rows))
                        txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                            data[r].ptr_to([0]),
                            source.ptr_to([0]),
                            txl.uint32(32),
                            bar[r].ptr_to([0]),
                        )
                        mk.take(seen[r], 0, at=(0, 0), owns=())
                        mk.give(full[r], 0, at=(0,), owns=W(data[r][:]), completion="target")
            with txl.if_(warp < 2), txl.then_():
                for r in range(2):
                    with mk.task("c", 0):
                        mk.take(launch, 10 + r, owns=rows)
                        mk.take(full[r], 0, at=(0, 0), owns=W(data[r][:]))
                        read(data[r], 0)
                        with txl.if_(warp == 0), txl.then_():
                            txl.ptx.fence.proxy.async_.shared__cta()
                            mk.give(seen[r], 0, at=(0,), owns=())
                        half = W(data[r][4 * warp : 4 * warp + 4])
                        mk.give(out[r], 0, at=(0,), owns=(rows, half), completion="thread")
            with txl.if_(warp == 3), txl.then_():
                for r in range(2):
                    with mk.task("sink", r):
                        mk.take(out[r], 0, at=(0, 0), owns=(rows, W(data[r][:])))
                        read(data[r], 0)

    return kernel.func, dict(source=np.arange(8, dtype=np.int32))


def test_a_retake_while_a_further_naming_give_waits_in_every_order(order):
    """The next round's Launcher take mints a share after the waiting give: that give's further naming does not
    release it (`held_after`), so the next round's give has its share in every order."""
    assert_clean(*_retake_while_a_further_naming_give_waits())


def _tcgen_debt_behind_a_deferred_return():
    """As `_link_give_of_a_retake_behind_a_deferred_return`, with a Tensor Memory block: warp 0 gives it on `full`
    with the copy; warp 1 takes both (no tcgen05.fence::after_thread_sync) and returns them to the Launcher, and its
    next item retakes the block. The retake waits for warp 1's return, which waits for warp 0's give of `full`, and
    inherits the tcgen05 fence warp 1 owes for it."""

    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(source: txl.Tensor((8,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((8,), txl.i32, align=16)
        address = pool.alloc((1,), txl.u32)
        bar = txl.MBarrier(pool, 1)
        used = txl.MBarrier(pool, 1)
        pool.commit()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        init_barriers((bar, 1), (used, 1))
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        seen = mk.link(mk.contracts.Mbarrier, used)
        block = W((address, 32, 64, 0, 32))
        both = (W(data[:]), R(source[:]), block)
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp == 0), txl.then_():
                with mk.task("produce", 0):
                    mk.take(launch, 0, owns=both)
                    txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                        data.ptr_to([0]), source.ptr_to([0]), txl.uint32(32), bar.ptr_to([0])
                    )
                    mk.take(seen, 0, at=(0, 0), owns=())
                    mk.give(full, 0, at=(0, 0), owns=both, completion="target")
            with txl.if_(warp == 1), txl.then_():
                with mk.task("use_arrive", 0):
                    mk.give(full, 0, at=(0, 0), owns=(), completion="target", tx=32)
                with mk.task("use", 0):
                    mk.take(full, 0, at=(0, 0), owns=both)
                    read(data, 0)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(seen, 0, at=(0,), owns=())
                    mk.give(launch, 1, owns=both)
                with mk.task("use", 1):
                    mk.take(launch, 1, owns=block)
                    mk.give(launch, 2, owns=block)
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func, dict(source=np.arange(8, dtype=np.int32))


def test_a_tcgen_debt_behind_a_deferred_return_in_every_order(order):
    """A Launcher take that waited for a deferred return inherits the tcgen05 fence its lanes owe for it, as an
    immediate retake does (`resume_takes`)."""
    assert_clean(*_tcgen_debt_behind_a_deferred_return())


def _retake_by_a_lane_that_gives_later():
    """Warps 0 and 1 (Task "c" item 0) jointly take R(rows) and W(data) from the Launcher, one share each. Warp 0 gives
    R(rows) and its half of `data` on `out`; warp 1, which has not given yet, takes R(rows) from the Launcher again and
    then gives R(rows) and its half: its retake precedes its own give, so the give releases it. Warp 2 takes both,
    returns them to the Launcher and takes W(rows), which needs every share returned."""

    @cuda_kernel(warps=3, grid=1)
    def kernel(rows_in: txl.Tensor((8,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((8,), txl.i32)
        done = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((done, 2))
        launch = mk.link()
        out = mk.link(mk.contracts.Mbarrier, done)
        rows = R(rows_in[:])
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp < 2), txl.then_(), mk.task("c", 0):
                mk.take(launch, 0, owns=(rows, W(data[:])))
                with txl.if_(warp == 1), txl.then_():
                    mk.take(launch, 1, owns=rows)
                mk.give(
                    out,
                    0,
                    at=(0,),
                    owns=(rows, W(data[4 * warp : 4 * warp + 4])),
                    completion="thread",
                )
            with txl.if_(warp == 2), txl.then_():
                with mk.task("sink", 0):
                    mk.take(out, 0, at=(0, 0), owns=(rows, W(data[:])))
                    read(data, 0)
                    mk.give(launch, 2, owns=(rows, W(data[:])))
                with mk.task("sink", 1):
                    mk.take(launch, 3, owns=W(rows_in[:]))

    return kernel.func, dict(rows_in=np.arange(8, dtype=np.int32))


def test_a_retake_by_a_lane_that_gives_later_in_every_order(order):
    """A share minted while another lane's give of the instance's share is unplaced stays held only if the taking
    lanes gave into it already (`giving_root_shares` per lane): warp 1's retake is released by its own give."""
    assert_clean(*_retake_by_a_lane_that_gives_later())


def _link_give_of_a_share_another_lane_retakes(ordered):
    """Warp 0 reads `x` in Task "a" and returns it. Warps 0 and 1 jointly take R(x) in Task "b", and warp 1 gives it
    on a link, from which warp 3 takes W and writes. Unless ``ordered``, nothing orders warp 1's give after warp 0."""

    @cuda_kernel(warps=4, grid=1)
    def kernel(x: txl.Tensor((32,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        done = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((done, 1))
        launch = mk.link()
        out = mk.link(mk.contracts.Mbarrier, done)
        with lane0(0), mk.task("a"):
            mk.take(launch, 0, owns=R(x[:]))
            value = txl.local_scalar(txl.i32)
            txl.ptx.ld.global_.s32(value, x.ptr_to([0]))
            mk.give(launch, 0, owns=R(x[:]))
        with txl.if_(warp < 2), txl.then_(), mk.task("b"):
            with lane0(0):
                _spin(50)
            with txl.if_(lane == 0), txl.then_():
                mk.take(launch, 1, owns=R(x[:]))
            if ordered:
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
            with lane0(1):
                mk.give(out, 0, at=(0, 0), owns=R(x[:]))
        with lane0(3):
            _spin(3000)
            with mk.task("c"):
                mk.take(out, 0, at=(0, 0), owns=W(x[:]))
                txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(1))

    return kernel.func, dict(x=np.zeros(32, np.int32))


@pytest.mark.parametrize("ordered", [True, False])
def test_a_link_give_of_a_share_another_lane_retakes_in_every_order(ordered, order):
    """C3: warp 1's give releases the instance's one share, warp 0's take of it included, also when the give is
    delivered and released before that take (`link_gives`)."""
    if ordered:
        assert_clean(*_link_give_of_a_share_another_lane_retakes(ordered))
    else:
        assert_error(
            *_link_give_of_a_share_another_lane_retakes(ordered),
            r"does not happen after its take by warp 0|W needs every share|cannot be supplied by the Launcher",
        )


def _link_give_of_bytes_another_lane_takes_too(ordered, stop):
    """Task "b": warp 1 takes R(x[0:16]) and gives it on a link; warp 0 takes R(x[0:stop]) at a marker of its own and
    reads. Warp 3 takes W(x[0:16]) from the link and writes. Warp 1's give follows warp 0's read with ``ordered``."""

    @cuda_kernel(warps=4, grid=1)
    def kernel(x: txl.Tensor((32,), txl.i32)):
        warp = txl.warp_id()
        pool = txl.smem_pool()
        done = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((done, 1))
        launch = mk.link()
        out = mk.link(mk.contracts.Mbarrier, done)
        with txl.if_(warp < 2), txl.then_(), mk.task("b"):
            with lane0(1):
                mk.take(launch, 1, owns=R(x[0:16]))
            with lane0(0):
                mk.take(launch, 2, owns=R(x[0:stop]))
                value = txl.local_scalar(txl.i32)
                txl.ptx.ld.global_.s32(value, x.ptr_to([0]))
            if ordered:
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
            with lane0(1):
                mk.give(out, 0, at=(0, 0), owns=R(x[0:16]))
        with lane0(3), mk.task("c"):
            mk.take(out, 0, at=(0, 0), owns=W(x[0:16]))
            txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(1))

    return kernel.func, dict(x=np.zeros(32, np.int32))


@pytest.mark.parametrize("stop", [8, 16, 32])
@pytest.mark.parametrize("ordered", [True, False])
def test_a_link_give_of_bytes_another_lane_takes_too_in_every_order(ordered, stop, order):
    """C4: the bytes warp 0's take shares with warp 1's are one share, also when its take names more or fewer bytes."""
    if ordered:
        assert_clean(*_link_give_of_bytes_another_lane_takes_too(ordered, stop))
    else:
        assert_error(
            *_link_give_of_bytes_another_lane_takes_too(ordered, stop),
            r"does not happen after (its take|the read of .*) by warp 0|W needs every share|cannot be supplied by the Launcher|no permission covers",
        )


def _grid_sync_exchange(sync):
    """Warp 1 of each CTA writes its CTA's word; after `grid.sync`, warp 0 of the other CTA of its cluster updates it."""
    grid = 4

    @cuda_kernel(warps=2, grid=grid, cluster=(2,), cooperative=True)
    def kernel(buf: txl.Tensor((grid,), txl.u32)):
        cta = txl.cta_id()
        with txl.if_(txl.And(txl.warp_id() == 1, txl.lane_id() == 0)), txl.then_():
            txl.ptx.st.global_.u32(buf.ptr_to([cta]), txl.cast(cta + 1, "uint32"))
        if sync:
            txl.cuda.grid_sync()
        with txl.if_(txl.And(txl.warp_id() == 0, txl.lane_id() == 0)), txl.then_():
            value = txl.local_scalar("uint32")
            txl.ptx.ld.global_.u32(value, buf.ptr_to([cta ^ 1]))
            txl.ptx.st.global_.u32(buf.ptr_to([cta ^ 1]), value + txl.uint32(1))

    return kernel.func, {"buf": np.zeros(grid, np.uint32)}


def test_grid_sync_orders_the_exchange_in_every_order(order):
    """A warp's resume from a `grid.sync` generation follows its close, and the close every warp's arrival."""
    assert_clean(*_grid_sync_exchange(True), workers=2, num_sm=4)


def test_exchange_without_grid_sync_races_in_every_order(order):
    assert_error(*_grid_sync_exchange(False), r"unordered", workers=2, num_sm=4)
