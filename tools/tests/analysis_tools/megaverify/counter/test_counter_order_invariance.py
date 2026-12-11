import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.counter.test_counter_async_completion import (
    _case as _async_case,
)
from tests.analysis_tools.megaverify.support import W, aligned_copy, cuda_kernel, init_barriers
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check

REPEATS = 40


def _take_then_reset():
    @cuda_kernel(warps=1, grid=2, arch="sm_100a")
    def kernel(counter: txl.Tensor((1,), txl.u32)):
        cta, lane = txl.cta_id(), txl.lane_id()
        ready = mk.link(mk.contracts.Counter, counter)
        mk.give(ready, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(cta == 0), txl.then_():
                with mk.task("give", 0):
                    mk.give(ready, 0, at=(0, 1), owns=())
            with txl.if_(cta == 1), txl.then_():
                with mk.task("take", 0):
                    mk.take(ready, 0, at=(0, 1), owns=())
                with mk.task("reset", 0):
                    mk.init(ready, at=0)

    return kernel.func, dict(counter=np.zeros(1, np.uint32))


def _split_remainder(*, remainder_fence):
    """Each CTA is its own cluster, so CTA 1's take splits CTA 0's share in another cluster (checker-design §2.2)."""

    @cuda_kernel(warps=1, grid=3, arch="sm_100a")
    def kernel(payload: txl.Tensor((8,), txl.u32), counter: txl.Tensor((1,), txl.u32)):
        cta, lane = txl.cta_id(), txl.lane_id()
        smem = txl.smem_pool()
        loaded = smem.alloc((4,), txl.u32, align=128)
        barrier = txl.MBarrier(smem, 1)
        smem.commit()
        init_barriers((barrier, 1))
        launch = mk.link()
        ready = mk.link(mk.contracts.Counter, counter)
        landed = mk.link(mk.contracts.Mbarrier, barrier)
        mk.give(ready, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(cta == 0), txl.then_():
                with mk.task("writer", 0):
                    mk.take(launch, 0, owns=W(payload[:]))
                    for i in range(8):
                        txl.ptx.st.global_.u32(payload.ptr_to([i]), txl.uint32(i + 1))
                    mk.give(ready, 0, at=(0, 1), owns=W(payload[:]))
            for reader, lo in ((1, 0), (2, 4)):
                with txl.if_(cta == reader), txl.then_():
                    with mk.task(f"reader{reader}", 0):
                        mk.take(ready, 0, at=(0, 1), owns=W(payload[lo : lo + 4]))
                        mk.take(launch, 0, owns=W(loaded[:]))
                        # The fence must follow the take that imports the
                        # giver's generic-write frontier.
                        if reader == 1 or remainder_fence:
                            txl.ptx.fence.proxy.async_.global_()
                        txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                            loaded.ptr_to([0]),
                            payload.ptr_to([lo]),
                            txl.uint32(16),
                            barrier.ptr_to([0]),
                        )
                        held = (W(payload[lo : lo + 4]), W(loaded[:]))
                        mk.give(landed, 0, at=(0, 0), completion="target", tx=16, owns=held)
                    with mk.task(f"reader{reader}_landed", 0):
                        mk.take(landed, 0, at=(0, 0), owns=held)
                        mk.give(launch, 0, owns=held)

    return kernel.func, dict(
        payload=aligned_copy(np.zeros(8, np.uint32)), counter=np.zeros(1, np.uint32)
    )


def _task_residual_overlap():
    @cuda_kernel(warps=1, grid=2, arch="sm_100a")
    def kernel(payload: txl.Tensor((1,), txl.u32)):
        cta, lane = txl.cta_id(), txl.lane_id()
        launch = mk.link()
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(cta == 0), txl.then_():
                with mk.task("owner", 0):
                    mk.take(launch, 0, owns=W(payload[:]))
                    txl.ptx.st.global_.u32(payload.ptr_to([0]), txl.uint32(1))
                    mk.give(launch, 0, owns=W(payload[:]))
            with txl.if_(cta == 1), txl.then_():
                txl.ptx.st.global_.u32(payload.ptr_to([0]), txl.uint32(2))

    return kernel.func, dict(payload=np.zeros(1, np.uint32))


def _owner_access_races_release():
    """A sibling warp access unordered with a give is illegal on either side of the release."""

    @cuda_kernel(warps=2, grid=2, arch="sm_100a")
    def kernel(payload: txl.Tensor((1,), txl.u32), counter: txl.Tensor((1,), txl.u32)):
        cta, warp, lane = txl.cta_id(), txl.warp_id(), txl.lane_id()
        launch = mk.link()
        ready = mk.link(mk.contracts.Counter, counter)
        mk.give(ready, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_(cta == 0), txl.then_():
            with mk.task("owner", 0):
                mk.take(launch, 0, owns=W(payload[:]))
                with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                    mk.give(ready, 0, at=(0, 1), owns=W(payload[:]))
                with txl.if_((warp == 1) & (lane == 0)), txl.then_():
                    txl.ptx.st.global_.u32(payload.ptr_to([0]), txl.uint32(1))
        with txl.if_((cta == 1) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("consumer", 0):
                mk.take(ready, 0, at=(0, 1), owns=W(payload[:]))
                mk.give(launch, 0, owns=W(payload[:]))

    return kernel.func, dict(payload=np.zeros(1, np.uint32), counter=np.zeros(1, np.uint32))


def _counter_launch_declaration_is_not_hb():
    """A Counter init give declares the launch value, an event at launch start: CTA 0's
    declaration precedes CTA 1's independent first release add in every processing order."""

    @cuda_kernel(warps=1, grid=2, arch="sm_100a")
    def kernel(counter: txl.Tensor((1,), txl.u32)):
        cta, lane = txl.cta_id(), txl.lane_id()
        ready = mk.link(mk.contracts.Counter, counter)
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(cta == 0), txl.then_():
                mk.give(ready, -1, at=(0, 9), owns=(), completion="init")
            with txl.if_(cta == 1), txl.then_():
                with mk.task("producer", 0):
                    mk.give(ready, 0, at=(0, 10), owns=())
                with mk.task("consumer", 0):
                    mk.take(ready, 0, at=(0, 10), owns=())

    return kernel.func, dict(counter=np.full(1, 9, np.uint32))


def _poll_incomplete_and_runtime_error():
    """The advancing local loop keeps CTA 1 runnable until its budget is exhausted instead of parking as a deadlock."""

    @cuda_kernel(warps=1, grid=2, arch="sm_100a")
    def kernel(payload: txl.Tensor((1,), txl.u32)):
        cta, lane = txl.cta_id(), txl.lane_id()
        value = txl.local_scalar(txl.u32, init=txl.uint32(0))
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(cta == 0), txl.then_():
                loaded = txl.local_scalar(txl.u32)
                txl.ptx.ld.global_.u32(loaded, payload.ptr_to([cta + 1]))
            with txl.if_(cta == 1), txl.then_():
                with txl.while_(value < txl.uint32(100)):
                    txl.assign(value, value + txl.uint32(1))

    return kernel.func, dict(payload=np.zeros(1, np.uint32))


CASES = [
    ("async_completion_unobserved", lambda: _async_case("none"), "error"),
    ("async_completion_waited", lambda: _async_case("before"), "clean"),
    # A reset that observed the give's release is not concurrent with the give.
    ("take_then_reset", _take_then_reset, "clean"),
    # The remainder of a cross-cluster cut keeps the writer's unbridged generic writes.
    ("split_remainder_unfenced", lambda: _split_remainder(remainder_fence=False), "error"),
    ("split_remainder_fenced", lambda: _split_remainder(remainder_fence=True), "clean"),
    # Domain ownership is a launch-wide check-and-insert transaction.
    ("task_residual_overlap", _task_residual_overlap, "error"),
    # Remote-take drain timing cannot choose which side checks a late owner access.
    ("owner_access_races_release", _owner_access_races_release, "error"),
    ("counter_launch_declaration_not_hb", _counter_launch_declaration_is_not_hb, "clean"),
]


@pytest.mark.parametrize("workers", [1, 2, 8])
@pytest.mark.parametrize("label,build,verdict", CASES, ids=[c[0] for c in CASES])
def test_verdict_is_independent_of_processing_order(label, build, verdict, workers):
    func, inputs = build()
    verdicts = {
        check(func, inputs, num_sm=3, max_workers=workers).to_dict()["verdict"]
        for _ in range(REPEATS)
    }
    assert verdicts == {verdict}, verdicts


@pytest.mark.parametrize("workers", [1, 2, 8])
def test_incomplete_worker_does_not_hide_runtime_error(workers):
    func, inputs = _poll_incomplete_and_runtime_error()
    verdicts = {
        check(
            func,
            inputs,
            num_sm=2,
            max_workers=workers,
        ).to_dict()["verdict"]
        for _ in range(REPEATS)
    }
    assert verdicts == {"error"}, verdicts
