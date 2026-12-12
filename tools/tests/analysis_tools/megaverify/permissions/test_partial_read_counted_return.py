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
)
from tirx_harness import megaverify as mk


def case(*, omit_prior=False, omit_arrival=False, rows=4):
    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((rows * 32,), txl.u16)
        first = txl.MBarrier(pool, 1)
        second = txl.MBarrier(pool, 1)
        done = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((first, 1), (second, 1), (done, 32))
        launch = mk.link()
        ready_a = mk.link(mk.contracts.Mbarrier, first)
        ready_b = mk.link(mk.contracts.Mbarrier, second)
        returned = mk.link(mk.contracts.Mbarrier, done)
        warp, lane = txl.warp_id(), txl.lane_id()
        with txl.if_(txl.And(warp == 0, lane == 0)), txl.then_():
            with mk.task("initialize", 0):
                mk.take(launch, 0, owns=W(data[:]))
                for i in range(rows * 32):
                    txl.ptx.st.shared.b16(data.ptr_to([i]), txl.uint16(1))
                mk.give(launch, 0, owns=W(data[:]))
            with mk.task("two_actual_publications", 0):
                mk.take(launch, 0, owns=(R(data[:]), R(data[:])))
                mk.give(ready_a, 0, owns=R(data[:]))
                mk.give(ready_b, 0, owns=R(data[:]))
            with mk.task("reclaim_both_readers", 0):
                mk.take(returned, 0, owns=W(data[:]))
                for i in range(rows * 32):
                    txl.ptx.st.shared.b16(data.ptr_to([i]), txl.uint16(2))
                mk.give(launch, 1, owns=W(data[:]))
        with txl.if_(warp == 1), txl.then_():
            prior = R(data[lane * rows : (lane + 1) * rows])
            column = tuple(R(data[row * 32 + lane : row * 32 + lane + 1]) for row in range(rows))
            with mk.task("read_gate_prefix", warp):
                mk.take(ready_a, 0, owns=prior)
                mk.give(launch, lane, owns=prior)
            with mk.task("drain_qk_gradients", warp):
                mk.take(ready_b, 0, owns=column)
                for row in range(rows):
                    value = txl.local_scalar(txl.u16)
                    txl.ptx.ld.shared.b16(value, data.ptr_to([row * 32 + lane]))
                mk.give(launch, lane, owns=column)
            with mk.task("finalize_scalar_gradients", warp):
                mk.take(launch, lane, owns=(*column, prior))
                for row in range(rows):
                    value = txl.local_scalar(txl.u16)
                    txl.ptx.ld.shared.b16(value, data.ptr_to([row * 32 + lane]))
                with txl.if_(txl.Or(lane != 31, txl.bool(not omit_arrival))), txl.then_():
                    if omit_prior:
                        with txl.if_(lane == 31):
                            with txl.then_():
                                mk.give(returned, 0, owns=column)
                            with txl.else_():
                                mk.give(returned, 0, owns=(*column, prior))
                    else:
                        mk.give(returned, 0, owns=(*column, prior))

    return kernel.func


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("rows", [1])
def test_two_partitions_counted_return(workers, rows):
    report = check(case(rows=rows), workers=workers)
    clean(report)


@pytest.mark.parametrize("rows", [1, 4])
def test_full_arrivals_do_not_replace_missing_share(rows):
    error(
        check(case(omit_prior=True, rows=rows), workers=2),
        r"(?i)(live share|outstanding|Held|return|input|already given)",
    )


@pytest.mark.parametrize("rows", [1, 4])
def test_missing_real_arrival_rejected(rows):
    error(
        check(case(omit_arrival=True, rows=rows), workers=2),
        r"(?i)(deadlock|31.*32|incomplete.*generation)",
    )
