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


def _fork(*, missing_return=False, wrong_phase=False):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel(source: txl.Tensor((4,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((4,), txl.i32, align=16)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("async_copy", 0):
                mk.take(launch, 0, owns=(R(source[:]), W(stage[:])))
                mk.give(ready, 0, at=(0, 0), owns=(), completion="target", tx=16)
                txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                    stage.ptr_to([0]), source.ptr_to([0]), txl.uint32(16), bar.ptr_to([0])
                )
                mk.give(ready, 0, at=(0, 0), owns=(W(stage[:]), R(source[:])), completion="target")
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("two_read_roles", 0):
                mk.take(ready, 0, at=(0, int(wrong_phase)), owns=(R(stage[:]), R(stage[:])))
                value = txl.local_scalar("int32")
                txl.ptx.ld.shared.s32(value, stage.ptr_to([0]))
                mk.give(launch, 0, owns=R(stage[:]))
                txl.ptx.ld.shared.s32(value, stage.ptr_to([3]))
                if not missing_return:
                    mk.give(launch, 0, owns=R(stage[:]))
            with mk.task("overwrite", 0):
                mk.take(launch, 0, owns=W(stage[:]))
                txl.ptx.st.shared.v4.b32(
                    stage.ptr_to([0]), txl.uint32(4), txl.uint32(3), txl.uint32(2), txl.uint32(1)
                )
                mk.give(launch, 0, owns=W(stage[:]))

    return kernel.func, dict(source=np.arange(4, dtype=np.int32))


def test_target_completion_is_carried_to_both_read_leases():
    clean(check(*_fork()))


def test_async_read_fork_still_needs_both_returns():
    error(check(*_fork(missing_return=True)), r"(live shares|not returned|unreturned)")


def test_async_read_fork_cannot_skip_target_completion_with_wrong_phase():
    error(check(*_fork(wrong_phase=True)), r"no give arrived on the generation its wait completed")


def _concurrent_input_reader(*, early_write):
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(source: txl.Tensor((4,), txl.i32)):
        pool = txl.smem_pool()
        stage = pool.alloc((4,), txl.i32, align=16)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with mk.task("copy"):
                mk.take(launch, 0, owns=(R(source[:]), W(stage[:])))
                mk.give(ready, 0, owns=(), completion="target", tx=16)
                txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                    stage.ptr_to([0]), source.ptr_to([0]), txl.uint32(16), bar.ptr_to([0])
                )
                mk.give(ready, 0, owns=(W(stage[:]), R(source[:])), completion="target")
            with mk.task("independent_reader"):
                mk.take(launch, 0, owns=R(source[:]))
                value = txl.local_scalar("int32")
                txl.ptx.ld.global_.s32(value, source.ptr_to([0]))
                mk.give(launch, 0, owns=R(source[:]))
            if not early_write:
                with mk.task("retire_copy"):
                    mk.take(ready, 0, owns=(W(stage[:]), R(source[:])))
                    mk.give(launch, 0, owns=(W(stage[:]), R(source[:])))
            with mk.task("overwrite"):
                mk.take(launch, 0, owns=W(source[:]))
                txl.ptx.st.global_.u32(source.ptr_to([0]), txl.uint32(0))
                mk.give(launch, 0, owns=W(source[:]))

    return kernel.func, dict(source=np.arange(4, dtype=np.int32))


@pytest.mark.parametrize("early_write", [False, True])
def test_independent_read_fork_does_not_release_the_async_readers_share(early_write):
    report = check(*_concurrent_input_reader(early_write=early_write))
    if early_write:
        error(report, r'source\[0:4\] \(W\) cannot be supplied .* held by Tiles \[Task "copy"')
    else:
        clean(report)
