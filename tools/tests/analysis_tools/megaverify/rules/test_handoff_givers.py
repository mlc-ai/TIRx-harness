"""Who gives a handoff's bytes: every arrival of the handoff precedes its release, also one from another instance, and
the records of one give site release each byte once however the lanes' piece lists differ."""

import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    check,
    clean,
    cuda_kernel,
    error,
    init_barriers,
    read,
    write,
)
from tirx_harness import megaverify as mk


def _arrival_from_another_instance(arrives=True, writes_after=False):
    """Warps 0 and 1 jointly take `buf` in Task "a"; warp 1 writes it and leaves; warp 0 gives it on `full`. Warp 1
    arrives on `full` from Task "b" (one of its two arrivals), so its write precedes the release. With `arrives` false
    the barrier has one arrival and warp 1's write is ordered before nothing; with `writes_after` warp 1 comes back to
    Task "a" after its arrival and writes again."""

    @cuda_kernel(warps=3, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        buf = pool.alloc((32,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 2 if arrives else 1))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp < 2), txl.then_(), mk.task("a", 0):
                mk.take(launch, 0, owns=W(buf[:]))
                with txl.if_(warp == 1), txl.then_():
                    write(buf, 0, 1)
                with txl.if_(warp == 0), txl.then_():
                    spin = txl.local_scalar("int32", init=0)
                    with txl.serial(256, unroll=False):
                        txl.assign(spin, spin + 1)
                    mk.give(full, 0, at=(0,), owns=W(buf[:]))
            if arrives:
                with txl.if_(warp == 1), txl.then_(), mk.task("b", 0):
                    mk.give(full, 0, at=(0,), owns=())
            if writes_after:
                with txl.if_(warp == 1), txl.then_(), mk.task("a", 0):
                    write(buf, 1, 3)
            with txl.if_(warp == 2), txl.then_(), mk.task("c", 0):
                mk.take(full, 0, at=(0, 0), owns=W(buf[:]))
                write(buf, 0, 2)
                mk.give(launch, 1, owns=W(buf[:]))

    return kernel.func, {}


def test_an_arrival_from_another_instance_releases_what_its_lane_did_here():
    clean(check(*_arrival_from_another_instance()))


def test_a_lane_that_does_not_arrive_releases_nothing():
    error(
        check(*_arrival_from_another_instance(arrives=False)),
        r"give releases an access not ordered before it",
    )


def test_a_write_after_the_lanes_arrival_is_not_released():
    error(
        check(*_arrival_from_another_instance(writes_after=True)),
        r"after the give|access after give|not ordered before",
    )


def _rendezvous_give_of_a_joint_share(second_site=False):
    """All 64 threads of one instance take `x` jointly and each its own word of `y`, then give both at one rendezvous
    give site: each warp's record names `x` and different words of `y`. With `second_site`, warp 1 gives `x` again
    at another site."""

    @cuda_kernel(warps=2, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        tid = warp * 32 + lane
        pool = txl.smem_pool()
        x = pool.alloc((64,), txl.i32)
        y = pool.alloc((64,), txl.i32)
        pool.commit()
        launch = mk.link()
        joint = mk.link(mk.contracts.NamedBarrier, count=64, rendezvous=True)
        with mk.task("t", 0):
            mk.take(launch, 0, owns=(W(x[:]), W(y[tid : tid + 1])))
            write(x, tid, 1)
            write(y, tid, 1)
            mk.give(joint, 0, at=(1,), owns=(W(x[:]), W(y[tid : tid + 1])))
            if second_site:
                with txl.if_(warp == 1), txl.then_():
                    mk.give(joint, 0, at=(1,), owns=W(x[:]))
            mk.take(joint, 0, at=(1,), owns=(W(x[:]), W(y[:])))
            mk.give(launch, 1, owns=(W(x[:]), W(y[:])))

    return kernel.func, {}


def test_a_rendezvous_give_site_of_a_joint_share_is_taken_by_its_own_instance():
    # Every participant gives and takes the share in one instance (decomposition.md §1.3).
    error(
        check(*_rendezvous_give_of_a_joint_share()),
        r"a give and its take belong to different Tile occurrences",
    )


def test_a_second_rendezvous_give_site_of_the_same_share_is_g1():
    error(
        check(*_rendezvous_give_of_a_joint_share(second_site=True)),
        r"G1|does not hold|gives .* twice|not held",
    )


def _joint_give_after_returns(retake=True):
    """Warps 0 and 1 take `buf` jointly; each returns its half to the launch and takes it back, then both give all of
    `buf` on `full` (one give, each naming the whole). Until a lane joins that give, the share the other lane is giving
    is still its own to return. Without `retake`, warp 0 does not take its half back: the give lacks it (G1)."""

    @cuda_kernel(warps=3, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        buf = pool.alloc((32,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 2))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp < 2), txl.then_(), mk.task("a", 0):
                half = W(buf[warp * 16 : warp * 16 + 16])
                mk.take(launch, 0, owns=W(buf[:]))
                write(buf, warp * 16, 1)
                mk.give(launch, 1 + warp, owns=half)
                if retake:
                    mk.take(launch, 1 + warp, owns=half)
                    write(buf, warp * 16 + 1, 2)
                else:
                    with txl.if_(warp == 1), txl.then_():
                        mk.take(launch, 1 + warp, owns=half)
                        write(buf, warp * 16 + 1, 2)
                mk.give(full, 0, at=(0,), owns=W(buf[:]))
            with txl.if_(warp == 2), txl.then_(), mk.task("c", 0):
                mk.take(full, 0, at=(0, 0), owns=W(buf[:]))
                write(buf, 0, 3)
                mk.give(launch, 9, owns=W(buf[:]))

    return kernel.func, {}


def test_a_lane_returns_its_part_of_a_share_another_lane_is_giving():
    clean(check(*_joint_give_after_returns()))


def test_a_returned_part_not_taken_back_is_missing_from_the_give():
    error(check(*_joint_give_after_returns(retake=False)), r"G1")


def _retake_after_a_return_behind_a_late_give(thief=False):
    """Warp 1 takes `data` and `source` when warp 0's copy completes, returns both to the launch, and takes them back in
    its next item. Warp 0 reaches its give marker only after warp 1 used the data (`seen`), so warp 1's take settles
    late and its return reaches the Launcher then, before or after its next item's take is delivered. With `thief`,
    warp 0 takes the `data` warp 1 returned instead (L1)."""

    @cuda_kernel(warps=2, grid=1)
    def kernel(source: txl.Tensor((8,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((8,), txl.i32, align=16)
        bar = txl.MBarrier(pool, 1)
        used = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1), (used, 1))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        seen = mk.link(mk.contracts.Mbarrier, used)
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
                if thief:
                    with mk.task("steal", 0):
                        mk.take(launch, 1, owns=W(data[:]))
                        write(data, 0, 5)
                        mk.give(launch, 3, owns=W(data[:]))
            with txl.if_(warp == 1), txl.then_():
                # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                # belong to different Tile occurrences).
                with mk.task("use_arrive", 0):
                    mk.give(full, 0, at=(0, 0), owns=(), completion="target", tx=32)
                with mk.task("use", 0):
                    mk.take(full, 0, at=(0, 0), owns=both)
                    read(data, 0)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(seen, 0, at=(0,), owns=())
                    mk.give(launch, 1, owns=both)
                if not thief:
                    with mk.task("use", 1):
                        mk.take(launch, 1, owns=both)
                        write(data, 0, 4)
                        mk.give(launch, 2, owns=both)

    return kernel.func, dict(source=np.arange(8, dtype=np.int32))


def test_a_retake_waits_for_its_own_return_behind_an_unsettled_take():
    clean(check(*_retake_after_a_return_behind_a_late_give()))


def test_bytes_another_thread_returned_behind_an_unsettled_take_are_not_its_to_take():
    error(
        check(*_retake_after_a_return_behind_a_late_give(thief=True)),
        r"reuses bytes other threads returned|cannot be supplied by the Launcher",
    )


def _ring_in_one_instance(rounds=3):
    """flex attention's stage ring inside one Task: warp 0 copies into `buf` and gives it on `full` (the copy's
    completion), warp 1 takes it, reads it and gives it back on `empty`; `rounds` times. Warp 1's give back may be
    delivered before its take settles (the copy's completion comes later): it gives from its own take, not from the
    share warp 0 is giving."""

    @cuda_kernel(warps=2, grid=1)
    def kernel(source: txl.Tensor((8,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        buf = pool.alloc((8,), txl.i32, align=16)
        bar = txl.MBarrier(pool, 1)
        free = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1), (free, 1))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        empty = mk.link(mk.contracts.Mbarrier, free)
        with txl.if_(lane == 0), txl.then_(), mk.task("t", 0):
            with txl.if_(warp == 0), txl.then_():
                mk.take(launch, 0, owns=(W(buf[:]), R(source[:])))
                for r in range(rounds):
                    if r > 0:
                        mk.take(empty, r - 1, at=(0, (r - 1) % 2), owns=W(buf[:]))
                    txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                        buf.ptr_to([0]), source.ptr_to([0]), txl.uint32(32), bar.ptr_to([0])
                    )
                    mk.give(full, r, at=(0, r % 2), owns=W(buf[:]), completion="target")
                mk.take(empty, rounds - 1, at=(0, (rounds - 1) % 2), owns=W(buf[:]))
                mk.give(launch, 1, owns=(W(buf[:]), R(source[:])))
            with txl.if_(warp == 1), txl.then_():
                _value = txl.local_scalar(txl.i32)
                for r in range(rounds):
                    mk.give(full, r, at=(0, r % 2), owns=(), completion="target", tx=32)
                    mk.take(full, r, at=(0, r % 2), owns=W(buf[:]))
                    read(buf, 0)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(empty, r, at=(0,), owns=W(buf[:]))

    return kernel.func, dict(source=np.arange(8, dtype=np.int32))


def test_a_ring_in_one_instance_is_an_error():
    error(
        check(*_ring_in_one_instance()), r"a give and its take belong to different Tile occurrences"
    )


def _joint_stage_given_by_its_loader(early_read=False):
    """flex attention backward's stage: warps 0-2 take `buf` jointly; warp 0 arms `full`, warp 2 copies into `buf` and
    gives it there without an arrival (the copy completes the barrier), warp 1 takes it and reads it. Warp 1's take may
    be delivered before warp 2's give: its read follows that take and is not part of the share warp 2 gives. With
    `early_read` warp 1 reads before its take, while the copy may still be writing."""

    @cuda_kernel(warps=3, grid=1)
    def kernel(source: txl.Tensor((8,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        buf = pool.alloc((8,), txl.i32, align=16)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        both = (W(buf[:]), R(source[:]))
        with txl.if_(lane == 0), txl.then_(), mk.task("t", 0):
            mk.take(launch, 0, owns=both)
            with txl.if_(warp == 0), txl.then_():
                mk.give(full, 0, at=(0, 0), owns=(), completion="target", tx=32)
            with txl.if_(warp == 2), txl.then_():
                txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                    buf.ptr_to([0]), source.ptr_to([0]), txl.uint32(32), bar.ptr_to([0])
                )
                mk.give(full, 0, at=(0, 0), owns=both, completion="target")
            with txl.if_(warp == 1), txl.then_():
                if early_read:
                    read(buf, 0)
                mk.take(full, 0, at=(0, 0), owns=both)
                read(buf, 0)
                mk.give(launch, 1, owns=both)

    return kernel.func, dict(source=np.arange(8, dtype=np.int32))


def test_a_joint_stage_taken_by_its_loader_is_an_error():
    error(
        check(*_joint_stage_given_by_its_loader()),
        r"a give and its take belong to different Tile occurrences",
    )


def test_a_read_before_the_take_races_the_copy():
    error(
        check(*_joint_stage_given_by_its_loader(early_read=True)),
        r"unordered|not ordered|after give|no permission covers",
    )


def _relay_through_another_instance():
    """flash attention backward's dS exchange in one CTA: warp 0 copies into `buf` and gives it on `full` (the copy's
    completion); warp 1, in another Task, takes it and passes it on `relay` to warp 2, in warp 0's Task, which reads
    it. Warp 2's take and read may be delivered before warp 0's give: the copy's record leaves the Task with that
    give, and warp 2's read follows it through warp 1."""

    @cuda_kernel(warps=3, grid=1)
    def kernel(source: txl.Tensor((8,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        buf = pool.alloc((8,), txl.i32, align=16)
        bar = txl.MBarrier(pool, 1)
        passed = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1), (passed, 1))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        relay = mk.link(mk.contracts.Mbarrier, passed)
        both = (W(buf[:]), R(source[:]))
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp != 1), txl.then_(), mk.task("a", 0):
                with txl.if_(warp == 0), txl.then_():
                    mk.take(launch, 0, owns=both)
                    txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                        buf.ptr_to([0]), source.ptr_to([0]), txl.uint32(32), bar.ptr_to([0])
                    )
                    mk.give(full, 0, at=(0, 0), owns=both, completion="target")
                with txl.if_(warp == 2), txl.then_():
                    mk.take(relay, 0, at=(0, 0), owns=both)
                    read(buf, 0)
                    mk.give(launch, 1, owns=both)
            with txl.if_(warp == 1), txl.then_():
                # The arm in an occurrence of its own (a give and its take belong to different Tile occurrences).
                with mk.task("b_arrive", 0):
                    mk.give(full, 0, at=(0, 0), owns=(), completion="target", tx=32)
                with mk.task("b", 0):
                    mk.take(full, 0, at=(0, 0), owns=both)
                    mk.give(relay, 0, at=(0,), owns=both)

    return kernel.func, dict(source=np.arange(8, dtype=np.int32))


def test_a_relayed_copy_is_ordered_before_the_reader():
    clean(check(*_relay_through_another_instance()))


def _give_of_another_lanes_share(ordered=False):
    """Warp 0 takes `buf` alone and writes it; warp 1, in the same Task, gives `buf` on `full` (warp 2 takes it). Warp 1
    took no part in warp 0's take: unless `ordered` (warp 0 signals warp 1 on named barrier 1 after its write) the give does
    not follow the take (C1), whichever share is chosen first."""

    @cuda_kernel(warps=3, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        buf = pool.alloc((32,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(warp < 2), txl.then_(), mk.task("t", 0):
            with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                mk.take(launch, 0, owns=W(buf[:]))
                write(buf, 0, 1)
            if ordered:
                with txl.if_(warp == 0), txl.then_():
                    txl.ptx.bar.arrive(txl.uint32(1), txl.uint32(64))
                with txl.if_(warp == 1), txl.then_():
                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
            with txl.if_((warp == 1) & (lane == 0)), txl.then_():
                mk.give(full, 0, at=(0,), owns=W(buf[:]))
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp == 2), txl.then_(), mk.task("c", 0):
                mk.take(full, 0, at=(0, 0), owns=W(buf[:]))
                write(buf, 0, 2)
                mk.give(launch, 1, owns=W(buf[:]))

    return kernel.func, {}


def test_a_lane_ordered_after_the_take_gives_the_share():
    clean(check(*_give_of_another_lanes_share(ordered=True)))


def test_a_give_of_a_share_the_lane_does_not_follow_is_c1():
    error(check(*_give_of_another_lanes_share()), r"does not happen after|G1|no permission covers")
