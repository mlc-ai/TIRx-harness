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
)
from tirx_harness import megaverify as mk


def destination_case(
    *, with_full_wait=True, fence_before_read=True, source_read_wait=True, handoff_payload=True
):
    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(
        out_map: txl.Ptr(txl.TensorMap),
        out: txl.Tensor((4, 4), txl.u32),
        seen: txl.Tensor((1,), txl.u32),
    ):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((4, 4), txl.u32, align=128)
        ready = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((ready, 1))
        launch = mk.link()
        handoff = mk.link(mk.contracts.Mbarrier, ready)
        destination = W((out_map, (0, 4), (0, 4)))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("producer", 0):
                mk.take(launch, 0, owns=(W(stage[:, :]), destination))
                with txl.serial(4) as row:
                    txl.ptx.st.shared.v4.u32(
                        stage.ptr_to([row, 0]),
                        txl.uint32(1),
                        txl.uint32(2),
                        txl.uint32(3),
                        txl.uint32(4),
                    )
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx["cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"](
                    txl.address_of(out_map), txl.int32(0), txl.int32(0), stage.ptr_to([0, 0])
                )
                txl.ptx.cp.async_.bulk.commit_group()
                if source_read_wait:
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
        with txl.serial(4) as _unrelated_round:
            txl.ptx.barrier.sync(txl.uint32(7), txl.uint32(64))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("producer", 0):
                if with_full_wait:
                    txl.ptx.cp.async_.bulk.wait_group(0)
                if handoff_payload:
                    mk.give(handoff, 0, at=(0, 0), owns=destination)
                mk.give(launch, 0, owns=W(stage[:, :]))
        with txl.if_((warp == (1 if handoff_payload else 0)) & (lane == 0)), txl.then_():
            with mk.task(
                "consume_destination" if handoff_payload else "producer",
                1 if handoff_payload else 0,
            ):
                if handoff_payload:
                    mk.take(handoff, 0, at=(0, 0), owns=R(out[:, :]))
                if fence_before_read:
                    txl.ptx["fence.proxy.async.global"]()
                value = txl.local_scalar("uint32")
                txl.ptx.ld.global_.u32(value, out.ptr_to([0, 0]))
                mk.take(launch, 1, owns=W(seen[:]))
                txl.ptx.st.global_.u32(seen.ptr_to([0]), value)
                mk.give(launch, 1, owns=W(seen[:]))
                mk.give(launch, 2, owns=R(out[:, :]) if handoff_payload else destination)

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
    return kernel.func, dict(out_map=tm, out=out, seen=np.zeros(1, np.uint32))


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("handoff_payload", [False, True])
def test_read_wait_preserves_the_later_full_wait_payload(workers, handoff_payload):
    clean(check(*destination_case(handoff_payload=handoff_payload), workers=workers))


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("handoff_payload", [False, True])
def test_source_read_wait_does_not_observe_destination_writes(workers, handoff_payload):
    error(
        check(
            *destination_case(handoff_payload=handoff_payload, with_full_wait=False),
            workers=workers,
        ),
        r"does not happen after the asynchronous write"
        if handoff_payload
        else r"unordered write/read .* bulk-async destination write",
    )


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("with_full_wait", [False, True])
def test_full_wait_without_earlier_read_wait_keeps_its_original_contract(workers, with_full_wait):
    report = check(
        *destination_case(
            handoff_payload=False, source_read_wait=False, with_full_wait=with_full_wait
        ),
        workers=workers,
    )
    if with_full_wait:
        clean(report)
    else:
        error(
            report,
            r"(unordered write/read .* bulk-async destination write|does not happen after the asynchronous)",
        )
