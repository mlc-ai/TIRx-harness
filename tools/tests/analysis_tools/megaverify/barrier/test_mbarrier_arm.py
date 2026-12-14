import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, clean, cuda_kernel
from tirx_harness import megaverify as mk


@pytest.mark.parametrize("wait", [False, True])
def test_unused_arm_is_only_a_reservation(wait):
    @cuda_kernel(warps=1, grid=1)
    def kernel():
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        with txl.if_(txl.lane_id() == 0), txl.then_():
            bar.init(1)
            ready = mk.link(mk.contracts.Mbarrier, bar)
            with mk.task("unused-inactive-cta-arm", 0):
                mk.arm(ready, 0, at=(0, 0), tx=128)
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.warp_sync()
        if wait:
            with txl.if_(txl.lane_id() == 0), txl.then_():
                with mk.task("missing-producer", 0):
                    mk.take(ready, 0, at=(0, 0), owns=())

    report = check(kernel.func)
    if wait:
        assert report.verdict == "error", report.to_dict()
    else:
        clean(report)


def _separate_arm(*, rounds=1, fault=None, marked=True, prologue=False):
    @cuda_kernel(warps=4, grid=1)
    def kernel(source: txl.Tensor((8,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((8,), txl.i32, align=16)
        bar = txl.MBarrier(pool, 1)
        other = txl.MBarrier(pool, 1)
        free = txl.MBarrier(pool, 1)
        pool.commit()
        bar.init(1)
        other.init(1)
        free.init(1)
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar)
        wrong = mk.link(mk.contracts.Mbarrier, other)
        empty = mk.link(mk.contracts.Mbarrier, free)

        def arm(round_id):
            if fault != "missing_arm":
                count = 48 if fault == "wrong_bytes" else 32
                target = wrong if fault == "wrong_barrier" else ready
                if marked:
                    with mk.task("promise_copy_bytes", round_id):
                        mk.arm(target, round_id, at=(0, round_id % 2), tx=count)
                else:
                    txl.ptx.mbarrier.expect_tx.relaxed.cta.shared__cta.b64(
                        bar.ptr_to([0]), txl.uint32(count)
                    )

        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            if prologue:
                arm(0)
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()
        with txl.serial(0, rounds, unroll=False) as round_id:
            if not prologue:
                with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                    arm(round_id)
                txl.cuda.cta_sync()
            with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                if fault != "missing_arrival":
                    if marked:
                        with mk.task("arrive_copy_count", round_id):
                            mk.give(ready, round_id, at=(0, round_id % 2), owns=())
                    else:
                        bar.arrive(0)
            with txl.if_(((warp == 1) | (warp == 2)) & (lane == 0)), txl.then_():
                start = (warp - 1) * 4
                if marked:
                    with mk.task("copy_piece", (round_id, warp)):
                        mk.take(launch, warp, owns=R(source[start : start + 4]))
                        with txl.if_(round_id == 0):
                            with txl.then_():
                                mk.take(launch, warp, owns=W(data[start : start + 4]))
                            with txl.else_():
                                mk.take(
                                    empty,
                                    round_id - 1,
                                    at=(0, (round_id - 1) % 2),
                                    owns=W(data[start : start + 4]),
                                )
                        txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                            data.ptr_to([start]),
                            source.ptr_to([start]),
                            txl.uint32(16),
                            bar.ptr_to([0]),
                        )
                        if fault != "missing_payload":
                            mk.give(
                                ready,
                                round_id,
                                at=(0, round_id % 2),
                                owns=(W(data[start : start + 4]), R(source[start : start + 4])),
                                completion="target",
                            )
                        else:
                            mk.give(launch, warp, owns=W(data[start : start + 4]))
                            mk.give(launch, warp, owns=R(source[start : start + 4]))
                else:
                    with txl.if_(round_id == 0):
                        with txl.then_():
                            pass
                        with txl.else_():
                            free.wait(0, (round_id - 1) % 2)
                    txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                        data.ptr_to([start]),
                        source.ptr_to([start]),
                        txl.uint32(16),
                        bar.ptr_to([0]),
                    )
            with txl.if_((warp == 3) & (lane == 0)), txl.then_():
                value = txl.local_scalar(txl.i32)
                if marked:
                    with mk.task("consume_pieces", round_id):
                        mk.take(
                            ready,
                            round_id,
                            at=(0, round_id % 2),
                            owns=(W(data[:4]), W(data[4:]), R(source[:4]), R(source[4:])),
                        )
                        txl.ptx.ld.shared.s32(value, data.ptr_to([7]))
                        txl.ptx.fence.proxy.async_.shared__cta()
                        mk.give(
                            empty, round_id, at=(0, round_id % 2), owns=(W(data[:4]), W(data[4:]))
                        )
                        mk.give(launch, 0, owns=(R(source[:4]), R(source[4:])))
                else:
                    bar.wait(0, round_id % 2)
                    txl.ptx.ld.shared.s32(value, data.ptr_to([7]))
                    txl.ptx.fence.proxy.async_.shared__cta()
                    free.arrive(0)
            txl.cuda.cta_sync()

    return kernel.func, dict(source=np.arange(8, dtype=np.int32))


@pytest.mark.parametrize("prologue,rounds", [(True, 1), (False, 1), (False, 3)])
def test_separate_expect_count_and_target_payload(prologue, rounds):
    clean(check(*_separate_arm(rounds=rounds, prologue=prologue)))


@pytest.mark.parametrize(
    "fault", ["missing_arm", "wrong_bytes", "wrong_barrier", "missing_arrival", "missing_payload"]
)
def test_arm_cannot_replace_a_real_protocol_step(fault):
    report = check(*_separate_arm(fault=fault))
    assert report.verdict == "error", report.to_dict()


@pytest.mark.parametrize("prologue", [False, True])
def test_arm_marker_erasure_preserves_source_instructions(prologue):
    import tvm_ffi

    from tirx_harness.megaverify.lowering import lower

    marked, _ = _separate_arm(prologue=prologue)
    original, _ = _separate_arm(marked=False, prologue=prologue)
    assert tvm_ffi.structural_equal(lower(marked), original, map_free_vars=True)


@pytest.mark.parametrize("count", [None, True, -1, 2**32])
def test_arm_rejects_invalid_static_byte_counts(count):
    with pytest.raises(ValueError, match="byte count"):

        @cuda_kernel(warps=1, grid=1)
        def kernel():
            pool = txl.smem_pool()
            bar = txl.MBarrier(pool, 1)
            pool.commit()
            ready = mk.link(mk.contracts.Mbarrier, bar)
            with mk.task("arm", 0):
                mk.arm(ready, 0, tx=count)


def test_arm_requires_a_real_tile_and_device_boundary():
    for outside in [False, True]:
        with pytest.raises(ValueError, match="Mbarrier link|inside mk.task"):

            @cuda_kernel(warps=1, grid=1)
            def kernel():
                pool = txl.smem_pool()
                bar = txl.MBarrier(pool, 1)
                pool.commit()
                ready = mk.link(mk.contracts.Mbarrier, bar)
                if outside:
                    mk.arm(ready, 0, tx=16)
                else:
                    with mk.task("arm", 0):
                        mk.arm(mk.link(), 0, tx=16)
