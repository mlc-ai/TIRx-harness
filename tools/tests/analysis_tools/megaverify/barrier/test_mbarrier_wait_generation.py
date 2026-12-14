"""M-gen for waits: a parity wait names the current or the preceding phase, so a wait for generation g may pass on
the completion of g - 2 while g - 1 is pending unless it is ordered after g - 1's completion. It acquires the
generation it consumes in every schedule (msa_prefill_multishape union_no_staging_wait: the original's two
warpgroups staging one buffer on one parity bit). A link's take of generation g is of no other one, so it must be
ordered after g - 1's completion (M-pos)."""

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


def _alternating_writers(repair):
    """Warps 0 and 1 stage items 0, 1, 2, 3 in turn into one buffer: item s waits `free` for the store of item s - 1
    (parity (s + 1) & 1), writes and arrives on `staged`; warp 2 waits `staged`, reads and arrives on `free`. With
    `repair` a writer first waits for the previous item's staging, so `free`'s parity names one phase; without it,
    warp 0's item 2 may pass on generation 0 of `free` while generation 1 is pending: a race with item 1."""

    @cuda_kernel(warps=3, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1,), txl.i32)
        staged, free = txl.MBarrier(pool, 1), txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((staged, 1), (free, 1))
        with txl.if_(lane == 0), txl.then_():
            for item in range(4):
                writer = item % 2
                with txl.if_(warp == writer), txl.then_():
                    if item >= 2:
                        # The engine runs items 2 and 3 late, each after the previous item's read: the schedule
                        # it executes shows no race, another schedule has one.
                        spin = txl.local_scalar("int32", init=0)
                        with txl.serial(4096 * (item - 1), unroll=False):
                            txl.assign(spin, spin + 1)
                    if repair and item > 0:
                        staged.wait(0, (item + 1) & 1)
                    free.wait(0, (item + 1) & 1)
                    txl.ptx.st.shared.s32(data.ptr_to([0]), txl.int32(item))
                    staged.arrive(0)
                with txl.if_(warp == 2), txl.then_():
                    staged.wait(0, item & 1)
                    value = txl.local_scalar(txl.i32)
                    txl.ptx.ld.shared.s32(value, data.ptr_to([0]))
                    free.arrive(0)

    return kernel.func


def test_a_writer_ordered_after_the_previous_phase_is_clean():
    clean(check(_alternating_writers(True)))


def test_a_parity_wait_that_may_pass_on_the_pending_phase_orders_nothing_new():
    error(check(_alternating_writers(False)), r"unordered|not ordered")


def _commit_then_release(observe, other_lane=0):
    """Warp 2 commits `free` (generation 0) and then `other`, waits generation 0 of `free`, writes and arrives on
    `free` (generation 1). Warp 1 comes late and waits generation 1 of `free`, then reads. With `observe` it first
    waits `other`: warp 2's later commit completed, so its earlier commit did (a thread's commits complete in its
    program order) and the parity names generation 1 alone; without it the wait may pass while generation 0 is
    pending (fp8_mqa_logits' math warpgroups alternate the stages one MMA warp commits). A commit tracks its own
    thread's operations only: `other` committed by another lane of warp 2 orders nothing about `free`."""

    @cuda_kernel(warps=3, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1,), txl.i32)
        free, other = txl.MBarrier(pool, 1), txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((free, 1), (other, 1))
        commit = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
        with txl.if_((warp == 2) & (lane == 0)), txl.then_():
            txl.ptx[commit](txl.cuda.cvta_generic_to_shared(txl.address_of(free.buf[0])))
        txl.cuda.cta_sync()
        with txl.if_((warp == 2) & (lane == other_lane)), txl.then_():
            txl.ptx[commit](txl.cuda.cvta_generic_to_shared(txl.address_of(other.buf[0])))
        with txl.if_((warp == 2) & (lane == 0)), txl.then_():
            free.wait(0, 0)
            txl.ptx.st.shared.s32(data.ptr_to([0]), txl.int32(1))
            free.arrive(0)
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            spin = txl.local_scalar("int32", init=0)
            with txl.serial(16384, unroll=False):
                txl.assign(spin, spin + 1)
            if observe:
                other.wait(0, 0)
            free.wait(0, 1)
            value = txl.local_scalar(txl.i32)
            txl.ptx.ld.shared.s32(value, data.ptr_to([0]))

    return kernel.func


def test_a_wait_after_a_later_commit_of_the_same_thread_names_one_phase():
    clean(check(_commit_then_release(True)))


def test_a_wait_after_no_commit_of_the_pending_phase_orders_nothing_new():
    error(check(_commit_then_release(False)), r"unordered|not ordered")


def test_a_later_commit_of_another_lane_orders_nothing_new():
    error(check(_commit_then_release(True, other_lane=1)), r"unordered|not ordered")


def skipped_round_case(*, waits):
    """Warp 0 gives round 0, waits for it, writes the data and gives round 1; warp 1 takes the data from round 1. With
    ``waits`` it first takes round 0: without it, a fast warp 1's wait passes on the phase complete at the start,
    before the write."""

    @cuda_kernel(warps=2, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1,), txl.i32)
        round_bar, answer_bar = txl.MBarrier(pool, 1), txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((round_bar, 1), (answer_bar, 1))
        launch = mk.link()
        rounds = mk.link(mk.contracts.Mbarrier, round_bar)
        answer = mk.link(mk.contracts.Mbarrier, answer_bar)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("give", 0):
                mk.give(rounds, 0, at=(0, 0), owns=())
            with mk.task("give", 1):
                mk.take(rounds, 0, at=(0, 0), owns=())
                mk.take(answer, 0, at=(0, 0), owns=())
                mk.take(launch, 0, owns=W(data[:]))
                write(data, 0)
                mk.give(rounds, 1, at=(0, 1), owns=W(data[:]))
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("read", 0):
                if waits:
                    mk.take(rounds, 0, at=(0, 0), owns=())
                mk.give(answer, 0, at=(0, 0), owns=())
                # The engine runs the next wait late, after round 1.
                spin = txl.local_scalar("int32", init=0)
                with txl.serial(4096, unroll=False):
                    txl.assign(spin, spin + 1)
                mk.take(rounds, 1, at=(0, 1), owns=R(data[:]))
                read(data, 0)

    return kernel.func, {}


def test_a_take_after_the_previous_round_is_clean():
    clean(check(*skipped_round_case(waits=True)))


def test_a_take_that_skips_the_previous_round_is_rejected():
    error(check(*skipped_round_case(waits=False)), r"\(M-pos\)")
