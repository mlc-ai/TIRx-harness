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


def case(*, wrong_phase=False, source_return=None, shared_source=False, duplicate=None):
    @cuda_kernel(warps=2, grid=1)
    def kernel(source: txl.Tensor((128,), txl.i32), output: txl.Tensor((128,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        staging = pool.alloc((128,), txl.i32, align=16)
        full = txl.MBarrier(pool, 1)
        empty = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((full, 32), (empty, 32))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, full)
        free = mk.link(mk.contracts.Mbarrier, empty)
        mk.give(free, -1, at=(0, 1), owns=W(staging[:]), completion="init")
        src = 0 if shared_source else lane * 4
        read = R(source[src : src + 4])
        reads = (read, read) if duplicate else (read,)
        handed = (
            (W(staging[lane * 4 : lane * 4 + 4]),)
            if source_return
            else (
                (W(staging[lane * 4 : lane * 4 + 4]), read)
                if duplicate == "early"
                else (W(staging[lane * 4 : lane * 4 + 4]), *reads)
            )
        )
        with txl.serial(2) as epoch:
            with txl.if_(warp == 0), txl.then_():
                with mk.task("stage", epoch):
                    mk.take(
                        free,
                        epoch - 1,
                        at=(0, (epoch & 1) ^ 1),
                        owns=W(staging[lane * 4 : lane * 4 + 4]),
                    )
                    mk.take(launch, epoch, owns=reads)
                    txl.ptx["cp.async.cg.shared.global"](
                        staging.ptr_to([lane * 4]), source.ptr_to([src]), 16, 16
                    )
                    if source_return == "before" or duplicate == "early":
                        mk.give(launch, epoch, owns=read)
                    mk.give(ready, epoch, at=(0, epoch & 1), owns=handed, completion="cp_async")
                    if source_return == "after":
                        mk.give(launch, epoch, owns=read)
            with txl.if_(warp == 1), txl.then_():
                with mk.task("consume", epoch):
                    mk.take(ready, epoch, at=(0, (epoch & 1) ^ int(wrong_phase)), owns=handed)
                    if not source_return:
                        mk.give(launch, epoch, owns=handed[1:])
                    mk.take(launch, epoch, owns=W(output[lane * 4 : lane * 4 + 4]))
                    for i in range(4):
                        value = txl.local_scalar("int32")
                        txl.ptx.ld.shared.s32(value, staging.ptr_to([lane * 4 + i]))
                        txl.ptx.st.global_.s32(output.ptr_to([lane * 4 + i]), value)
                    txl.cuda.warp_sync()
                    mk.give(
                        free, epoch, at=(0, epoch & 1), owns=W(staging[lane * 4 : lane * 4 + 4])
                    )
                    mk.give(launch, epoch, owns=W(output[lane * 4 : lane * 4 + 4]))

    return kernel.func, dict(source=np.arange(128, dtype=np.int32), output=np.zeros(128, np.int32))


@pytest.mark.parametrize("shared_source", [False, True])
def test_copy_completion_releases_exact_fragments_across_reuse(shared_source):
    clean(check(*case(shared_source=shared_source)))


def test_identical_source_shares_complete_with_the_copy():
    clean(check(*case(duplicate="ride")))


def test_one_identical_source_share_cannot_return_before_the_copy_completes():
    error(
        check(*case(duplicate="early")),
        r"does not happen after the asynchronous read .* by cp.async work",
    )


@pytest.mark.parametrize("when", ["before", "after"])
def test_producer_cannot_return_a_source_its_copy_still_reads(when):
    error(
        check(*case(source_return=when)),
        r"does not happen after the asynchronous read .* by cp.async work",
    )


def test_copy_completion_needs_the_real_phase():
    error(
        check(*case(wrong_phase=True)),
        r"(?i)(live share|pending|release|phase|deadlock|without a give|no give arrived on the generation)",
    )


def test_copy_completion_marker_requires_the_actual_arrive(monkeypatch):
    from tirx_harness.megaverify.contracts import Mbarrier

    original = Mbarrier._give

    def give(self, id, *, at=None, completion, tx=None):
        if completion != "cp_async":
            return original(self, id, at=at, completion=completion, tx=tx)

    monkeypatch.setattr(Mbarrier, "_give", give)
    error(check(*case()), r"Mbarrier give .* executed no arrival")
