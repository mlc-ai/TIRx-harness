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


def generic_read_publication(*, arm_read=False, fault=None):
    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(source: txl.Tensor((1,), txl.i32), copied: txl.Tensor((32,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((32,), txl.i32, align=128)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        ready = mk.link(mk.contracts.Mbarrier, bar)
        launch = mk.link()
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("generic_reader_and_copy_issuer", 0):
                mk.take(launch, 0, owns=(W(stage[:]), R(copied[:])))
                if fault != "late_take":
                    mk.take(launch, 1, owns=R(source[:]))
                value = txl.local_scalar(txl.i32)
                if fault not in ("late_take", "late_read"):
                    txl.ptx.ld.global_.s32(value, source.ptr_to([0]))
            if fault == "no_release":
                txl.ptx["mbarrier.expect_tx.relaxed.cta.shared::cta.b64"](
                    bar.ptr_to([0]), txl.uint32(128)
                )
                txl.ptx["mbarrier.arrive.relaxed.cta.shared::cta.b64"](
                    bar.ptr_to([0]), txl.uint32(1)
                )
            with mk.task("generic_reader_and_copy_issuer", 0):
                if fault == "no_arrival":
                    mk.arm(ready, 0, at=(0, 0), tx=128)
                elif fault != "no_release":
                    mk.give(
                        ready,
                        0,
                        at=(0, 0),
                        owns=R(source[:]) if arm_read else (),
                        completion="target",
                        tx=128,
                    )
                if fault == "late_take":
                    mk.take(launch, 1, owns=R(source[:]))
                if fault in ("late_take", "late_read"):
                    txl.ptx.ld.global_.s32(value, source.ptr_to([0]))
                txl.ptx["cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"](
                    stage.ptr_to([0]), copied.ptr_to([0]), txl.uint32(128), bar.ptr_to([0])
                )
                mk.give(
                    ready,
                    0,
                    at=(0, 0),
                    owns=(W(stage[:]), R(copied[:]))
                    if arm_read
                    else (W(stage[:]), R(copied[:]), R(source[:])),
                    completion="target",
                )
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("consumer_after_actual_completed_phase", 0):
                mk.take(ready, 0, at=(0, 0), owns=(W(stage[:]), R(copied[:]), R(source[:])))
                value = txl.local_scalar(txl.i32)
                txl.ptx.ld.shared.s32(value, stage.ptr_to([0]))
                txl.ptx.ld.global_.s32(value, source.ptr_to([0]))
                mk.give(launch, 2, owns=(W(stage[:]), R(copied[:]), R(source[:])))

    from tests.analysis_tools.megaverify.support import aligned_copy

    return kernel.func, dict(
        source=np.array([11], np.int32), copied=aligned_copy(np.arange(32, dtype=np.int32))
    )


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("arm_read", [False, True])
def test_target_phase_can_publish_generic_read_at_real_release(workers, arm_read):
    clean(check(*generic_read_publication(arm_read=arm_read), workers=workers))


@pytest.mark.parametrize("fault", ["no_release", "no_arrival", "late_take", "late_read"])
def test_target_completion_does_not_publish_unreleased_generic_read(fault):
    error(
        check(*generic_read_publication(fault=fault)),
        r"(pending target|release|completion|Residual/Scheduler|deadlock)",
    )
