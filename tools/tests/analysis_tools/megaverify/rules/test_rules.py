"""The counterexamples of tools/docs/megaverify/checker-design.md §6, one kernel per rule, each with its positive control."""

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
    write,
)
from tirx_harness import megaverify as mk


def _give_ab_take(take_c):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((96,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launcher = mk.link()
        h = mk.link(mk.contracts.Mbarrier, bar)
        with lane0(0):
            with mk.task("producer"):
                mk.take(launcher, 0, owns=data[0:64])
                write(data, 0)
                write(data, 32)
                mk.give(h, 0, owns=data[0:64])
        with lane0(1):
            with mk.task("consumer"):
                mk.take(h, 0, owns=data[0:96] if take_c else data[0:64])
                write(data, 0, 2)

    return kernel.func


def test_take_of_ab_from_a_give_of_ab_is_clean():
    """§6.1 positive control: take exactly what the give covered (§3.3)."""
    clean(check(_give_ab_take(take_c=False)))


def test_take_of_abc_from_a_give_of_ab_is_rejected():
    """§6.1: give covers AB, take asks ABC; the wait returns but C has no input in H (§3.3)."""
    error(
        check(_give_ab_take(take_c=True)),
        r"which hold neither a released input nor a current-epoch share voucher",
    )


def _three_readers(third):
    """H's arrival count is exactly the number of givers into H, so the physical wait always returns."""
    givers_into_h = 3 if third == "H" else 2

    @cuda_kernel(warps=4, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        bar_h = txl.MBarrier(pool, 1)
        bar_j = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar_h, givers_into_h), (bar_j, 1))
        launcher = mk.link()
        h = mk.link(mk.contracts.Mbarrier, bar_h)
        j = mk.link(mk.contracts.Mbarrier, bar_j)
        for reader in (1, 2, 3):
            with lane0(reader):
                with mk.task("reader", reader):
                    mk.take(launcher, reader, owns=R(data[0:32]))
                    read(data, reader)
                    if reader < 3 or third == "H":
                        mk.give(h, 0, owns=R(data[0:32]))
                    elif third == "J":
                        mk.give(j, 0, owns=R(data[0:32]))
        with lane0(0):
            with mk.task("writer"):
                mk.take(h, 0, owns=W(data[0:32]))
                write(data, 0)

    return kernel.func


def test_w_needs_the_r_share_a_reader_kept():
    """§6.2: two of three R shares returned to H, the third still held; take W from H is rejected (§3.3)."""
    error(
        check(_three_readers("keep")),
        r"3 live R shares of which 2 are given to it \(1 held by Tiles",
    )


def test_w_needs_the_r_share_given_into_another_handoff():
    """§6.2: two of three R shares in H, the third in J; take W from H alone is rejected (§3.3)."""
    error(
        check(_three_readers("J")),
        r"3 live R shares of which 2 are given to it \(.*1 given to other links\)",
    )


def test_w_from_all_three_r_shares_is_clean():
    """§6.3: all three R shares returned to H and covered by the acquire; take W is accepted (§3.3)."""
    clean(check(_three_readers("H")))


def _reshare(two_readers_in_second_round, keep=False):
    second = (2, 3) if two_readers_in_second_round else (3,)

    @cuda_kernel(warps=4, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        bar0 = txl.MBarrier(pool, 1)
        bar1 = txl.MBarrier(pool, 1)
        bar2 = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar0, 1), (bar1, 1 if keep else 2), (bar2, len(second)))
        launcher = mk.link()
        h0 = mk.link(mk.contracts.Mbarrier, bar0)
        h1 = mk.link(mk.contracts.Mbarrier, bar1)
        h2 = mk.link(mk.contracts.Mbarrier, bar2)
        with lane0(0):
            with mk.task("produce"):
                mk.take(launcher, 0, owns=data[0:32])
                write(data, 0)
                mk.give(h0, 0, owns=data[0:32])
        for reader in (1, 2):
            with lane0(reader):
                with mk.task("first-readers", reader):
                    mk.take(h0, 0, owns=R(data[0:32]))
                    read(data, 0)
                    if not (keep and reader == 2):
                        mk.give(h1, 0, owns=R(data[0:32]))
        for reader in second:
            with lane0(reader):
                with mk.task("second-readers", reader):
                    mk.take(h1, 0, owns=R(data[0:32]))
                    read(data, 0)
                    mk.give(h2, 0, owns=R(data[0:32]))
        with lane0(0):
            with mk.task("rewrite"):
                mk.take(h2, 0, owns=data[0:32])
                write(data, 0, 2)

    return kernel.func


def test_w_r_r_w_with_fewer_readers_in_the_second_round_is_clean():
    """§6.3: two R shares are returned and re-shared as one R, then recovered as W (§3.3)."""
    clean(check(_reshare(two_readers_in_second_round=False)))


def test_w_r_r_w_with_a_first_reader_keeping_its_share_is_rejected():
    """§3.3: the second round's take consumes the returned shares only; W still needs the one a first reader kept."""
    error(
        check(_reshare(two_readers_in_second_round=False, keep=True)),
        r"2 live R shares of which 1 are given to it \(1 held by Tiles",
    )


def test_w_r_r_w_with_the_same_readers_in_the_second_round_is_clean():
    """§6.3: two R shares re-shared as two R shares, then recovered as W (§3.3)."""
    clean(check(_reshare(two_readers_in_second_round=True)))


def _give_twice(twice):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 2 if twice else 1))
        launcher = mk.link()
        h = mk.link(mk.contracts.Mbarrier, bar)
        with lane0(0):
            with mk.task("producer"):
                mk.take(launcher, 0, owns=data[0:32])
                write(data, 0)
                mk.give(h, 0, owns=data[0:32])
                if twice:
                    mk.give(h, 0, owns=data[0:32])
        with lane0(1):
            with mk.task("consumer"):
                mk.take(h, 0, owns=data[0:32])
                write(data, 0, 2)

    return kernel.func


def test_one_give_of_a_held_region_is_clean():
    """§6.4 positive control: the region is given once."""
    clean(check(_give_twice(twice=False)))


def test_the_same_thread_giving_a_region_twice_is_rejected():
    """§6.4: one thread gives the region it holds twice; the second give has no handle (§3.2)."""
    error(check(_give_twice(twice=True)), r"give has no usable covering permission segment")


def _two_takers(second_mode):
    @cuda_kernel(warps=3, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launcher = mk.link()
        h = mk.link(mk.contracts.Mbarrier, bar)
        with lane0(0):
            with mk.task("producer"):
                mk.take(launcher, 0, owns=data[0:32])
                write(data, 0)
                mk.give(h, 0, owns=data[0:32])
        for taker in (1, 2):
            with lane0(taker):
                with mk.task("taker", taker):
                    if taker == 1:
                        mk.take(h, 0, owns=W(data[0:32]))
                        write(data, 1)
                    elif second_mode is not None:
                        mk.take(h, 0, owns=second_mode(data[0:32]))
                        read(data, 2)

    return kernel.func


def test_one_w_take_from_one_give_is_clean():
    """§6.4 positive control: the single W input is consumed once."""
    clean(check(_two_takers(None)))


def test_two_w_takes_from_one_give_are_rejected():
    """§6.4: one W input in H is consumed twice as W; W cannot be issued twice (§3.3)."""
    error(
        check(_two_takers(W)),
        r"take of v\[0:32\] \(W\) from its link: .*1 live W shares of which 0 are given to it",
    )


def test_an_r_take_after_a_w_take_consumed_the_input_is_rejected():
    """§6.4: H's single W input was consumed by a take W; a later take R from H has no R claim (§2.3, §3.3)."""
    error(
        check(_two_takers(R)),
        r"take of v\[0:32\] \(R\) from its link: .*1 live W shares of which 0 are given to it",
    )


def _late_reader(from_old_handoff):
    """The late take follows warp 2's R take from h2 (the new epoch is R-shared) in program order, so a stale R
    from h0 would be compatible with every live segment; only the epoch rule (§3.3) can reject it."""

    @cuda_kernel(warps=3, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        bar0 = txl.MBarrier(pool, 1)
        bar1 = txl.MBarrier(pool, 1)
        bar2 = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar0, 1), (bar1, 1), (bar2, 1))
        launcher = mk.link()
        h0 = mk.link(mk.contracts.Mbarrier, bar0)
        h1 = mk.link(mk.contracts.Mbarrier, bar1)
        h2 = mk.link(mk.contracts.Mbarrier, bar2)
        with lane0(0):
            with mk.task("produce"):
                mk.take(launcher, 0, owns=data[0:32])
                write(data, 0)
                mk.give(h0, 0, owns=data[0:32])
        with lane0(1):
            with mk.task("read"):
                mk.take(h0, 0, owns=R(data[0:32]))
                read(data, 0)
                mk.give(h1, 0, owns=R(data[0:32]))
        with lane0(2):
            with mk.task("rewrite"):
                mk.take(h1, 0, owns=W(data[0:32]))
                write(data, 0, 2)
                mk.give(h2, 0, owns=data[0:32])
            with mk.task("new-read"):
                mk.take(h2, 0, owns=R(data[0:32]))
                read(data, 0)
            with mk.task("late-read"):
                mk.take(h0 if from_old_handoff else h2, 0, owns=R(data[0:32]))
                read(data, 0)

    return kernel.func


def test_an_r_take_from_the_new_handoff_after_w_is_clean():
    """§6.5 positive control: after W is recovered and re-shared, a further R comes from the new handoff (§3.3)."""
    clean(check(_late_reader(from_old_handoff=False)))


def test_an_r_take_from_the_old_handoff_after_w_is_recovered_is_rejected():
    """§6.5: recovering W closes the epoch; a late R take from the old H is rejected, not rebound (§3.3)."""
    error(
        check(_late_reader(from_old_handoff=True)),
        r"no given share or voucher in it in Task \"late-read\"",
    )


def _other_lane_writes(synchronize):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launcher = mk.link()
        h = mk.link(mk.contracts.Mbarrier, bar)
        lane = txl.lane_id()
        with txl.if_(txl.warp_id() == 0), txl.then_():
            with mk.task("producer"):
                mk.take(launcher, 0, owns=data[0:32])
                with txl.if_(lane < 2), txl.then_():
                    write(data, lane)
                if synchronize:
                    txl.cuda.warp_sync()
                with txl.if_(lane == 0), txl.then_():
                    mk.give(h, 0, owns=data[0:32])
        with lane0(1):
            with mk.task("consumer"):
                mk.take(h, 0, owns=data[0:32])
                write(data, 1, 2)

    return kernel.func


def test_a_lane_write_ordered_before_the_give_is_clean():
    """§6.6 positive control: lane 1's write hb lane 0's give via warp sync (§3.2)."""
    clean(check(_other_lane_writes(synchronize=True)))


def test_a_lane_write_the_release_does_not_cover_is_rejected():
    """§6.6: lane 1 writes, lane 0 gives and releases with no ordering; the write escapes the release (§3.2)."""
    error(
        check(_other_lane_writes(synchronize=False)),
        r"does not happen after the write of .* by warp 0 lane 1: give releases an access not ordered before it",
    )


def _bulk_read_then_give(wait):
    """Without ``wait`` the bulk copy still reads the shared source when lane 0 gives it with thread completion."""

    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel(out: txl.Tensor((32,), txl.i32)):
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launcher = mk.link()
        h = mk.link(mk.contracts.Mbarrier, bar)
        with lane0(0):
            with mk.task("producer"):
                mk.take(launcher, 0, owns=(W(data[0:32]), W(out[0:32])))
                for i in range(32):
                    write(data, i)
                txl.ptx["fence.proxy.async.shared::cta"]()
                txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                    out.ptr_to([0]), data.ptr_to([0]), txl.uint32(32 * 4)
                )
                txl.ptx.cp.async_.bulk.commit_group()
                if wait:
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                mk.give(h, 0, owns=data[0:32])
                txl.ptx.cp.async_.bulk.wait_group(0)
        with lane0(1):
            with mk.task("consumer"):
                mk.take(h, 0, owns=data[0:32])
                write(data, 0, 2)

    return kernel.func, {"out": np.zeros(32, dtype=np.int32)}


def test_a_give_after_the_bulk_read_completed_is_clean():
    """§6.6 positive control: the async read of the source completes before the give (§3.2)."""
    clean(check(*_bulk_read_then_give(wait=True)))


def test_thread_handoff_does_not_acquire_a_later_full_wait():
    error(
        check(*_bulk_read_then_give(wait=False)),
        r"give of v\[0:32\] in Task \"producer\" .* does not happen after the asynchronous read of",
    )


def _bulk_read_carried_through_the_launch(
    wait_before_write, *, merged=False, wait_in_producer=False
):
    """Unless ``merged`` or ``wait_in_producer``, lane 0 gives data to the launch with its bulk copy's read in
    flight."""

    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(out: txl.Tensor((32,), txl.i32)):
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        pool.commit()
        launcher = mk.link()
        with lane0(0):
            with mk.task("copy", 0):
                mk.take(launcher, 0, owns=(W(data[0:32]), W(out[0:32])))
                for i in range(32):
                    write(data, i)
                txl.ptx["fence.proxy.async.shared::cta"]()
                txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                    out.ptr_to([0]), data.ptr_to([0]), txl.uint32(32 * 4)
                )
                txl.ptx.cp.async_.bulk.commit_group()
                if wait_in_producer:
                    txl.ptx.cp.async_.bulk.wait_group(0)
                if not merged:
                    mk.give(launcher, 0, owns=(W(data[0:32]), W(out[0:32])))
            with mk.task("copy", 0 if merged else 1):
                if not merged:
                    mk.take(launcher, 0, owns=W(data[0:32]))
                if wait_before_write:
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                write(data, 0, 2)
                mk.give(launcher, 0, owns=W(data[0:32]))
            txl.ptx.cp.async_.bulk.wait_group(0)

    return kernel.func, {"out": np.zeros(32, dtype=np.int32)}


@pytest.mark.parametrize("wait_before_write", [True, False])
def test_launcher_take_rejects_pending_work_even_if_the_next_tile_waits(wait_before_write):
    error(
        check(*_bulk_read_carried_through_the_launch(wait_before_write)),
        r"give of .* in Task \"copy\" item \[0\] .* does not happen after the asynchronous (read|write) of",
    )


@pytest.mark.parametrize("merged,wait_in_producer", [(True, False), (False, True)])
def test_bulk_store_can_keep_one_tile_or_wait_in_its_producer(merged, wait_in_producer):
    clean(
        check(
            *_bulk_read_carried_through_the_launch(
                True, merged=merged, wait_in_producer=wait_in_producer
            )
        )
    )


def test_merging_tiles_does_not_hide_the_missing_bulk_read_wait():
    error(
        check(*_bulk_read_carried_through_the_launch(False, merged=True)),
        r"unordered (read/write|write/read)|give to Launcher precedes observed asynchronous completion",
    )


def _bare_arrive(bare):
    @cuda_kernel(warps=3, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((64,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 2))
        launcher = mk.link()
        h = mk.link(mk.contracts.Mbarrier, bar)
        with lane0(0):
            with mk.task("give-a"):
                mk.take(launcher, 0, owns=data[0:32])
                write(data, 0)
                mk.give(h, 0, owns=data[0:32])
        with lane0(1):
            with mk.task("hold-b"):
                mk.take(launcher, 1, owns=data[32:64])
                write(data, 32)
                if bare:
                    bar.arrive(0)
                else:
                    mk.give(h, 0, owns=data[32:64])
        with lane0(2):
            with mk.task("take-ab"):
                mk.take(h, 0, owns=data[0:64])
                write(data, 0, 2)
                write(data, 32, 2)

    return kernel.func


def test_two_gives_satisfying_the_count_hand_over_both_regions():
    """§6.7 positive control: both arrivals come from gives; take AB is accepted (§3.3)."""
    clean(check(_bare_arrive(bare=False)))


def test_a_bare_arrive_satisfying_the_count_is_rejected():
    """§6.7: a bare arrive completing the count is rejected where it executes: inside a Tile, synchronization is a
    give or a take (M-link), so the arrive cannot stand in for the give of B."""
    error(
        check(_bare_arrive(bare=True)),
        r"mbarrier.arrive by warp .* outside any link operation.*\(M-link\)",
    )


def _two_views(second_mode):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        backing = pool.alloc((32,), txl.i32)
        pool.commit()
        words = txl.decl_tensor((32,), txl.u32, data=backing.data, scope="shared")
        halves = txl.decl_tensor((64,), txl.u16, data=backing.data, scope="shared")
        launcher = mk.link()
        with lane0(0):
            with mk.task("words"):
                mk.take(launcher, 0, owns=R(words[0:32]))
                value = txl.local_scalar(txl.u32)
                txl.ptx.ld.shared.u32(value, words.ptr_to([0]))
        with lane0(1):
            with mk.task("halves"):
                mk.take(launcher, 1, owns=second_mode(halves[0:64]))
                if second_mode is W:
                    txl.ptx.st.shared.u16(halves.ptr_to([0]), txl.uint16(2))
                else:
                    value = txl.local_scalar(txl.u16)
                    txl.ptx.ld.shared.u16(value, halves.ptr_to([0]))

    return kernel.func


def test_r_through_two_views_of_one_storage_is_clean():
    """§6.8 positive control: R and R through different views of the same bytes are compatible (§2.1)."""
    clean(check(_two_views(R)))


def test_w_through_one_view_while_r_is_held_through_another_is_rejected():
    """§6.8: W via the u16 view while R is held via the u32 view of the same bytes (§2.1 physical units)."""
    error(
        check(_two_views(W)),
        r"Launcher take of v_\d+\[0:64\] \(W\) cannot be supplied by the Launcher: bytes .* are R "
        r"\(1 live shares: 1 held by Tiles \[Task \"words\"",
    )


def _cooperative_read(sync_before_give, read_after_give):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launcher = mk.link()
        h = mk.link(mk.contracts.Mbarrier, bar)
        lane = txl.lane_id()
        with txl.if_(txl.warp_id() == 0), txl.then_():
            with mk.task("readers"):
                mk.take(launcher, 0, owns=data[0:32])
                with txl.if_(lane < 2), txl.then_():
                    read(data, 0)
                if sync_before_give:
                    txl.cuda.warp_sync()
                with txl.if_(lane == 1), txl.then_():
                    mk.give(h, 0, owns=data[0:32])
                if read_after_give:
                    txl.cuda.warp_sync()
                    with txl.if_(lane == 0), txl.then_():
                        read(data, 0)
        with lane0(1):
            with mk.task("writer"):
                mk.take(h, 0, owns=data[0:32])
                write(data, 0, 2)

    return kernel.func


def test_cooperative_read_then_sync_then_give_is_clean():
    """§6.10 positive: a warp sync orders lane 0's read before lane 1's give (§3.2)."""
    clean(check(_cooperative_read(sync_before_give=True, read_after_give=False)))


def test_cooperative_read_then_give_without_sync_is_a_tile_race():
    """§6.10: lane 0's read is unordered with lane 1's give; Tile-local race (§3.2)."""
    error(
        check(_cooperative_read(sync_before_give=False, read_after_give=False)),
        r"does not happen after the read of .* by warp 0 lane 0: give releases an access not ordered before it",
    )


def test_a_read_ordered_after_another_lanes_give_is_use_after_give():
    """§6.10: lane 1's give hb lane 0's read: use-after-give (§3.1), the read finds no permission left."""
    error(
        check(_cooperative_read(sync_before_give=True, read_after_give=True)),
        r"read of .* by warp 0 lane 0 in Task \"readers\" .*: no permission covers it",
    )


def _exit_holding(give):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launcher = mk.link()
        h = mk.link(mk.contracts.Mbarrier, bar)
        with lane0(0):
            with mk.task("keeper"):
                mk.take(launcher, 0, owns=data[0:32])
                write(data, 0)
                if give:
                    mk.give(h, 0, owns=data[0:32])
        txl.cuda.cta_sync()
        with lane0(1):
            with mk.task("later"):
                if give:
                    mk.take(h, 0, owns=data[0:32])
                else:
                    mk.take(launcher, 1, owns=data[0:32])
                write(data, 0, 2)

    return kernel.func


def test_a_region_given_before_tile_exit_can_be_taken_again():
    """§6.12 positive control: the keeper gives before exit; the later take W from H is accepted."""
    clean(check(_exit_holding(give=True)))


def test_a_region_still_held_at_tile_exit_cannot_be_taken_as_w():
    """§6.12: Tile exit is not a give; the held share stays in N, so a later take W is rejected (§3.4)."""
    error(
        check(_exit_holding(give=False)),
        r"Launcher take of v\[0:32\] \(W\) cannot be supplied by the Launcher: .*1 held by Tiles \[Task \"keeper\"",
    )


def _split_take(second):
    @cuda_kernel(warps=3, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((96,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launcher = mk.link()
        h = mk.link(mk.contracts.Mbarrier, bar)
        with lane0(0):
            with mk.task("producer"):
                mk.take(launcher, 0, owns=data[0:96])
                write(data, 0)
                write(data, 64)
                mk.give(h, 0, owns=data[0:96])
        with lane0(1):
            with mk.task("take-ab"):
                mk.take(h, 0, owns=data[0:64])
                write(data, 0, 2)
        with lane0(2):
            with mk.task("take-second"):
                lo, hi = second
                mk.take(h, 0, owns=data[lo:hi])
                write(data, lo, 2)

    return kernel.func


def test_give_abc_take_ab_then_take_c_is_clean():
    """§6.13: one H input split by two takes; AB and C are each consumed once, N unchanged (§2.1 splitting)."""
    clean(check(_split_take((64, 96))))


def test_give_abc_take_ab_then_take_ab_again_is_rejected():
    """§6.13 negative control: after AB is consumed, a second take of AB from H has no input (§2.3, §6.4)."""
    error(
        check(_split_take((0, 64))),
        r"1 live W shares of which 0 are given to it.* in Task \"take-second\"",
    )


def _one_instance_two_warps(sync):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        pool.commit()
        launcher = mk.link()
        with mk.task("shared"):
            mk.take(launcher, 0, owns=data[0:32])
            with txl.if_(txl.lane_id() == 0), txl.then_():
                write(data, txl.warp_id())
            if sync:
                txl.cuda.cta_sync()
            mk.give(launcher, 0, owns=data[0:32])
        with lane0(0):
            with mk.task("next"):
                mk.take(launcher, 0, owns=data[0:32])
                write(data, 0, 2)
                mk.give(launcher, 0, owns=data[0:32])

    return kernel.func


def test_every_thread_gives_after_the_barrier_and_a_late_participant_is_not_an_error():
    """§6.14: the occurrence gives once; a thread whose part comes after the next take consumed it joins the give."""
    clean(check(_one_instance_two_warps(sync=True)))


def test_threads_of_one_instance_giving_without_a_barrier_loses_permission_immediately():
    """§6.16: without a join, one warp can give first; the later writer then uses a permission the occurrence has
    already relinquished. The give to the launch is diagnosed at the first participant that does not follow every
    access (§3.2), or at that later use."""
    error(
        check(_one_instance_two_warps(sync=False)),
        r"give of v\[0:32\] in Task \"shared\" .* does not happen after the write of .*: "
        r"give releases an access not ordered before it",
    )


def _counted_give_by_two_warps():
    @cuda_kernel(warps=3, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 2))
        launcher = mk.link()
        h = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(txl.And(txl.warp_id() < 2, txl.lane_id() == 0)), txl.then_():
            with mk.task("writers"):
                mk.take(launcher, 0, owns=data[0:32])
                write(data, txl.warp_id())
                mk.give(h, 0, owns=data[0:32])
        with lane0(2):
            with mk.task("reader"):
                mk.take(h, 0, owns=data[0:32])
                read(data, 0)
                read(data, 1)

    return kernel.func


def test_threads_of_one_instance_giving_to_a_counted_barrier_is_clean():
    """§6.16 counterpart: a counted give releases when its count completes, which joins both warps' arrives;
    each warp's write precedes its own arrive (§3.2)."""
    clean(check(_counted_give_by_two_warps()))


def _cross_proxy(fence):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel(out: txl.Tensor((32,), txl.i32)):
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launcher = mk.link()
        h = mk.link(mk.contracts.Mbarrier, bar)
        with lane0(0):
            with mk.task("producer"):
                mk.take(launcher, 0, owns=data)
                for i in range(32):
                    write(data, i)
                if fence == "giver":
                    txl.ptx["fence.proxy.async.shared::cta"]()
                mk.give(h, 0, owns=data)
        with lane0(1):
            with mk.task("consumer"):
                mk.take(h, 0, owns=data)
                mk.take(launcher, 1, owns=W(out))
                if fence == "taker":
                    txl.ptx["fence.proxy.async.shared::cta"]()
                txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                    out.ptr_to([0]), data.ptr_to([0]), txl.uint32(32 * 4)
                )
                txl.ptx.cp.async_.bulk.commit_group()
                txl.ptx.cp.async_.bulk.wait_group(0)

    return kernel.func, {"out": np.zeros(32, dtype=np.int32)}


@pytest.mark.parametrize("side", ["giver", "taker"])
def test_a_proxy_fence_on_either_side_of_the_handoff_is_clean(side):
    """§4 positive control: the fence after the giver's writes, or after the taker's take."""
    clean(check(*_cross_proxy(side)))


def test_a_cross_proxy_handoff_without_a_fence_is_rejected():
    """§4: generic writes released by the give, async reads after the take, no proxy fence on the path."""
    error(check(*_cross_proxy(None)), r"cross-proxy handoff without a proxy fence")
