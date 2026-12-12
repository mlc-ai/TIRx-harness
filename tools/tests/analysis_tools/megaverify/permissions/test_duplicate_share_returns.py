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
    read,
    write,
)
from tirx_harness import megaverify as mk


def case(separate_take=False, duplicate_give=True):
    @cuda_kernel(warps=1, grid=1)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((1,), txl.i32)
        pool.commit()
        launch = mk.link()
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with mk.task("producer", 0):
                mk.take(launch, 0, owns=W(data[:]))
                write(data, 0)
                mk.give(launch, 0, owns=W(data[:]))
            with mk.task("readers", 0):
                if separate_take:
                    mk.take(launch, 0, owns=R(data[:]))
                    mk.take(launch, 0, owns=R(data[:]))
                else:
                    mk.take(launch, 0, owns=(R(data[:]), R(data[:])))
                read(data, 0)
                if duplicate_give:
                    mk.give(launch, 0, owns=(R(data[:]), R(data[:])))
                else:
                    mk.give(launch, 0, owns=R(data[:]))
            with mk.task("reuse", 0):
                mk.take(launch, 0, owns=W(data[:]))
                write(data, 0, 2)
                mk.give(launch, 0, owns=W(data[:]))

    return kernel.func


def test_explicit_read_shares_return_in_one_physical_give():
    clean(check(case(False, True)))


def test_returning_only_one_read_share_does_not_allow_a_writer():
    error(check(case(False, False)), r"(live shares|without.*release)")


def test_repeated_identical_takes_do_not_mint_an_extra_read_share():
    clean(check(case(True, False)))
    error(check(case(True, True)), r"(Held|cover|give|released)")


def distinct_reader_case(returns=2):
    @cuda_kernel(warps=3, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1,), txl.i32)
        full = txl.MBarrier(pool, 1)
        relay = txl.MBarrier(pool, 1)
        empty = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((full, 1), (relay, 1), (empty, 1))
        launch = mk.link()
        bfull = mk.link(mk.contracts.Mbarrier, full)
        brelay = mk.link(mk.contracts.Mbarrier, relay)
        bempty = mk.link(mk.contracts.Mbarrier, empty)
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(warp == 2), txl.then_():
                with mk.task("fill", 0):
                    mk.take(launch, 0, owns=W(data[:]))
                    write(data, 0)
                    mk.give(bfull, 0, at=(0, 0), owns=W(data[:]))
                with mk.task("reuse", 1):
                    mk.take(bempty, 0, at=(0, 0), owns=W(data[:]))
                    write(data, 0, 2)
                    mk.give(launch, 1, owns=W(data[:]))
            with txl.if_(warp == 0), txl.then_():
                with mk.task("join_readers", 0):
                    mk.take(bfull, 0, at=(0, 0), owns=R(data[:]))
                    read(data, 0)
                    mk.take(brelay, 0, at=(0, 0), owns=R(data[:]))
                    mk.give(bempty, 0, at=(0, 0), owns=tuple(R(data[:]) for _ in range(returns)))
            with txl.if_(warp == 1), txl.then_():
                with mk.task("other_reader", 0):
                    mk.take(bfull, 0, at=(0, 0), owns=R(data[:]))
                    read(data, 0)
                    mk.give(brelay, 0, at=(0, 0), owns=R(data[:]))

    return kernel.func


def test_two_acquired_read_shares_rejoin_through_one_counted_give():
    clean(check(distinct_reader_case(2)))


@pytest.mark.parametrize("returns", [1, 3])
def test_counted_give_preserves_read_share_multiplicity(returns):
    error(check(distinct_reader_case(returns)), r"(live shares|Held|cover|give|released)")
