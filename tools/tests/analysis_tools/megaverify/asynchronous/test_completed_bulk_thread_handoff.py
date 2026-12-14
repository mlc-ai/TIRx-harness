"""The Named barrier waits for threads, not for TMA source-read completion. The
optional bulk.readwait is the only completion acquire in this path.
"""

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
)
from tirx_harness import megaverify as mk


def completed_bulk_case(
    *, with_read_wait=True, fence_before_reuse=True, ordinary_work=8, unrelated_joins=4
):
    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(out_map: txl.Ptr(txl.TensorMap)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((4, 4), txl.u32, align=128)
        ready = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((ready, 1))
        launch = mk.link()
        handoff = mk.link(mk.contracts.Mbarrier, ready)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("producer", 0):
                mk.take(launch, 0, owns=W(stage[:, :]))
                with txl.serial(4) as row:
                    txl.ptx.st.shared.v4.u32(
                        stage.ptr_to([row, 0]),
                        txl.uint32(1),
                        txl.uint32(2),
                        txl.uint32(3),
                        txl.uint32(4),
                    )
                txl.ptx.fence.proxy.async_.shared__cta()
                destination = W((out_map, (0, 4), (0, 4)))
                mk.take(launch, 1, owns=destination)
                txl.ptx["cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"](
                    txl.address_of(out_map), txl.int32(0), txl.int32(0), stage.ptr_to([0, 0])
                )
                txl.ptx.cp.async_.bulk.commit_group()
        txl.ptx.barrier.sync(txl.uint32(7), txl.uint32(64))
        with txl.serial(unrelated_joins) as _unrelated_round:
            txl.ptx.barrier.sync(txl.uint32(7), txl.uint32(64))
        accumulator = txl.local_scalar("uint32", init=txl.uint32(0))
        with txl.serial(ordinary_work) as step:
            txl.assign(accumulator, accumulator + txl.cast(step, "uint32"))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("producer", 0):
                if with_read_wait:
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                mk.give(handoff, 0, at=(0, 0), owns=W(stage[:, :]))
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("reuse", 1):
                mk.take(handoff, 0, at=(0, 0), owns=W(stage[:, :]))
                if fence_before_reuse:
                    txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.st.shared.u32(stage.ptr_to([0, 0]), accumulator + txl.uint32(9))
                mk.give(launch, 2, owns=W(stage[:, :]))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("producer", 0):
                txl.ptx.cp.async_.bulk.wait_group(0)
                mk.give(launch, 1, owns=W((out_map, (0, 4), (0, 4))))

    from tests.analysis_tools.megaverify.support import aligned_copy
    from tirx_harness.numsim.cases import TensorMap

    out = aligned_copy(np.zeros((4, 4), np.uint32))
    tm = TensorMap(
        base=out,
        dtype="uint32",
        global_shape=(4, 4),
        global_strides=(16,),
        box_shape=(4, 4),
        element_strides=(1, 1),
        swizzle=None,
        fill_mode="none",
    ).numpy()
    return kernel.func, dict(out_map=tm)


def completed_bulk_bridge_case(
    *,
    with_read_wait=True,
    fence_before_reuse=True,
    ordinary_work=8,
    unrelated_joins=4,
    wait_location="before",
    reuse_join=True,
):
    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(out_map: txl.Ptr(txl.TensorMap)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((4, 4), txl.u32, align=128)
        ready = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((ready, 1))
        launch = mk.link()
        handoff = mk.link(mk.contracts.Mbarrier, ready)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("producer", 0):
                mk.take(launch, 0, owns=W(stage[:, :]))
                with txl.serial(4) as row:
                    txl.ptx.st.shared.v4.u32(
                        stage.ptr_to([row, 0]),
                        txl.uint32(1),
                        txl.uint32(2),
                        txl.uint32(3),
                        txl.uint32(4),
                    )
                txl.ptx.fence.proxy.async_.shared__cta()
                destination = W((out_map, (0, 4), (0, 4)))
                mk.take(launch, 1, owns=destination)
                txl.ptx["cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"](
                    txl.address_of(out_map), txl.int32(0), txl.int32(0), stage.ptr_to([0, 0])
                )
                txl.ptx.cp.async_.bulk.commit_group()
        txl.ptx.barrier.sync(txl.uint32(7), txl.uint32(64))
        with txl.serial(unrelated_joins) as _unrelated_round:
            txl.ptx.barrier.sync(txl.uint32(7), txl.uint32(64))
        accumulator = txl.local_scalar("uint32", init=txl.uint32(0))
        with txl.serial(ordinary_work) as step:
            txl.assign(accumulator, accumulator + txl.cast(step, "uint32"))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("producer", 0):
                if with_read_wait and wait_location == "before":
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                mk.give(handoff, 0, at=(0, 0), owns=W(stage[:, :]))
                if with_read_wait and wait_location == "after":
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("reuse", 1):
                mk.take(handoff, 0, at=(0, 0), owns=W(stage[:, :]))
                if with_read_wait and wait_location == "peer":
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
        if reuse_join:
            txl.ptx.barrier.sync(txl.uint32(7), txl.uint32(64))
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("reuse", 1):
                if fence_before_reuse:
                    txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.st.shared.u32(stage.ptr_to([0, 0]), accumulator + txl.uint32(9))
                mk.give(launch, 2, owns=W(stage[:, :]))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("producer", 0):
                txl.ptx.cp.async_.bulk.wait_group(0)
                mk.give(launch, 1, owns=W((out_map, (0, 4), (0, 4))))

    from tests.analysis_tools.megaverify.support import aligned_copy
    from tirx_harness.numsim.cases import TensorMap

    out = aligned_copy(np.zeros((4, 4), np.uint32))
    tm = TensorMap(
        base=out,
        dtype="uint32",
        global_shape=(4, 4),
        global_strides=(16,),
        box_shape=(4, 4),
        element_strides=(1, 1),
        swizzle=None,
        fill_mode="none",
    ).numpy()
    return kernel.func, dict(out_map=tm)


@pytest.mark.parametrize("workers", [1, 2])
def test_completed_bulk_read_still_needs_its_real_wait(workers):
    error(
        check(*completed_bulk_case(with_read_wait=False), workers=workers),
        r"does not happen after the asynchronous read",
    )


@pytest.mark.parametrize("workers", [1, 2])
def test_actual_bulk_read_wait_allows_later_thread_handoff(workers):
    clean(check(*completed_bulk_case(with_read_wait=True), workers=workers))


@pytest.mark.parametrize("workers", [1, 2])
def test_a_named_join_after_take_cannot_repair_missing_completion(workers):
    error(
        check(*completed_bulk_bridge_case(wait_location="after", reuse_join=True), workers=workers),
        r"does not happen after the asynchronous read",
    )


@pytest.mark.parametrize("workers", [1, 2])
def test_wait_after_give_still_requires_the_actual_join(workers):
    error(
        check(
            *completed_bulk_bridge_case(wait_location="after", reuse_join=False), workers=workers
        ),
        r"does not happen after the asynchronous read",
    )


@pytest.mark.parametrize("workers", [1, 2])
def test_other_issuers_empty_wait_does_not_complete_this_read(workers):
    error(
        check(*completed_bulk_bridge_case(wait_location="peer", reuse_join=True), workers=workers),
        r"does not happen after the asynchronous read",
    )


@pytest.mark.parametrize("drain", [False, True])
def test_elected_taker_can_publish_completed_source_through_collective_join(drain):
    @cuda_kernel(warps=1, grid=1, arch="sm_100a")
    def kernel(payload: txl.Tensor((32,), txl.u32)):
        lane = txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((32,), txl.u32, align=128)
        pool.commit()
        launch = mk.link()
        joined = mk.link(mk.contracts.NamedBarrier, count=32, rendezvous=True)
        with txl.if_(lane == 0), txl.then_():
            with mk.task("store"):
                mk.take(launch, 0, owns=(W(stage[:]), W(payload[:])))
                with txl.serial(32) as i:
                    txl.ptx.st.shared.u32(stage.ptr_to([i]), txl.uint32(1))
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                    payload.ptr_to([0]), stage.ptr_to([0]), txl.uint32(128)
                )
                txl.ptx.cp.async_.bulk.commit_group()
                if drain:
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                mk.give(launch, 0, owns=W(stage[:]))
            with mk.task("reuse", 0):
                mk.take(launch, 1, owns=W(stage[:]))
        with mk.task("reuse", lane):
            # Lane 0 hands every lane its word through the join (its own rides through it).
            width = txl.if_then_else(lane == 0, 32, 0)
            mk.give(joined, 0, at=(0,), owns=W(stage[0:width]))
        # The join's take opens the next Task (a give and its take belong to different Tile occurrences).
        with mk.task("reuse_join", lane):
            piece = W(stage[lane : lane + 1])
            mk.take(joined, 0, at=(0,), owns=piece)
            txl.ptx.fence.proxy.async_.shared__cta()
            txl.ptx.st.shared.u32(stage.ptr_to([lane]), txl.uint32(2))
            mk.give(launch, 2, owns=piece)
        with txl.if_(lane == 0), txl.then_(), mk.task("store"):
            txl.ptx.cp.async_.bulk.wait_group(0)
            mk.give(launch, 3, owns=W(payload[:]))

    report = check(kernel.func, dict(payload=np.zeros(32, np.uint32)))
    if drain:
        clean(report)
    else:
        error(report, r"does not happen after the asynchronous read")
