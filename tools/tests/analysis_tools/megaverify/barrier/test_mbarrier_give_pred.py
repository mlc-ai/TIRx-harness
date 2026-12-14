import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    W,
    check,
    clean,
    cuda_kernel,
    error,
    init_barriers,
    write,
)
from tirx_harness import megaverify as mk


def _ring(*, fault=None, rounds=3):
    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(output: txl.Tensor((rounds * 32,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32, align=128)
        full = txl.MBarrier(pool, 1)
        free = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((full, 1), (free, 32))
        launcher = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, full, wait_hint="none")
        empty = mk.link(mk.contracts.Mbarrier, free, wait_hint="none")
        mk.give(empty, -1, at=(0, 1), completion="init", owns=W(data[:]))
        with txl.serial(0, rounds, unroll=False) as r:
            with txl.if_(warp == 0), txl.then_():
                with mk.task("produce", r):
                    mk.take(empty, r - 1, at=(0, txl.bitwise_xor(r & 1, 1)), owns=W(data[:]))
                    with txl.if_(lane == 0), txl.then_():
                        write(data, 0, 7)
                    if fault == "unreleased_lane":
                        with txl.if_(lane == 1), txl.then_():
                            write(data, 1, 7)
                    mk.give(ready, r, at=(0,), owns=W(data[:]), pred=lane == 0)
                    # A predicated give no lane makes is absent: no arrival, nothing given.
                    mk.give(
                        ready,
                        r,
                        at=(0,),
                        owns=(),
                        pred=txl.And(lane == 0, r == rounds) if fault != "phantom" else lane < 32,
                    )
            with txl.if_(warp == 1), txl.then_():
                with mk.task("consume", r):
                    mk.take(launcher, r, owns=W(output[r * 32 : r * 32 + 32]))
                    mk.take(ready, r, at=(0, r & 1), owns=W(data[:]))
                    value = txl.local_scalar(txl.i32)
                    txl.ptx.ld.shared.s32(value, data.ptr_to([lane]))
                    txl.ptx.st.global_.s32(output.ptr_to([r * 32 + lane]), value)
                    mk.give(empty, r, at=(0,), owns=W(data[:]))

    return kernel.func, {"output": np.zeros(rounds * 32, np.int32)}


def test_predicated_give_releases_its_lane():
    func, inputs = _ring()
    clean(check(func, inputs))


def test_a_lane_that_does_not_arrive_releases_nothing():
    func, inputs = _ring(fault="unreleased_lane")
    error(check(func, inputs), r"")


def test_a_true_predicate_is_a_give_that_must_arrive():
    # Every lane's predicate holds: 32 extra arrivals land on a count-1 barrier's later generations.
    func, inputs = _ring(fault="phantom")
    report = check(func, inputs)
    assert report.verdict != "clean", report.to_dict()


@pytest.mark.parametrize("completion", ["target", "init"])
def test_pred_rejected_outside_thread_and_commit(completion):
    with pytest.raises(ValueError, match="pred="):

        @cuda_kernel(warps=1, grid=1, arch="sm_100a")
        def kernel():
            pool = txl.smem_pool()
            bar = txl.MBarrier(pool, 1)
            pool.commit()
            edge = mk.link(mk.contracts.Mbarrier, bar)
            with mk.task("t", 0):
                mk.give(edge, 0, owns=(), completion=completion, pred=txl.lane_id() == 0)
