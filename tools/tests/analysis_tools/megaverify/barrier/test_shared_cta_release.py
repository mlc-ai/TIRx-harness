"""Mbarrier ``shared=True``: ``fence.release.sync_restrict::shared::cta.cluster`` and a relaxed cluster arrive
release only the giving CTA's shared memory (PTX 9.7.15.4)."""

import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    W,
    check,
    clean,
    cluster_rank,
    cuda_kernel,
    error,
)
from tirx_harness import megaverify as mk

BOTH = (0, 1)


def _pair_handoff(*, give_global=False):
    def kernel(x: txl.Tensor((1,), txl.i32)):
        cbx, _ = cluster_rank([2, 1])
        lane = txl.lane_id()
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        data = pool.alloc((32,), txl.i32)
        pool.commit()
        bar.init(2)
        with txl.if_(txl.cuda.thread_rank() == 0), txl.then_():
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx["barrier.cluster.arrive.relaxed.aligned"]()
        txl.ptx["barrier.cluster.wait.acquire.aligned"]()
        launcher = mk.link()
        handoff = mk.link(mk.contracts.Mbarrier, bar, remote=0, scope="cluster", shared=True)
        owns = (W(data), W(x)) if give_global else W(data)
        with mk.task("producer", cbx):
            with txl.if_(lane == 0), txl.then_():
                if give_global:
                    with txl.if_(cbx == 1), txl.then_():
                        mk.take(launcher, 0, owns=owns)
                        txl.ptx.st.shared.s32(data.ptr_to([0]), txl.int32(1))
                        txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(1))
                        mk.give(handoff, 0, owns=owns)
                    with txl.if_(cbx == 0), txl.then_():
                        mk.take(launcher, 0, owns=W(data))
                        txl.ptx.st.shared.s32(data.ptr_to([0]), txl.int32(1))
                        mk.give(handoff, 0, owns=W(data))
                else:
                    mk.take(launcher, 0, owns=W(data))
                    txl.ptx.st.shared.s32(data.ptr_to([0]), txl.int32(1))
                    mk.give(handoff, 0, owns=W(data))
        with txl.if_(cbx == 0), txl.then_():
            with mk.task("consumer", cbx):
                consumed = (W(data, ctas=BOTH), W(x)) if give_global else W(data, ctas=BOTH)
                mk.take(handoff, 0, owns=consumed)
        txl.ptx["barrier.cluster.arrive.release.aligned"]()
        txl.ptx["barrier.cluster.wait.acquire.aligned"]()

    func = cuda_kernel(
        warps=1, arch="sm_100a", grid=2, check_ir=False, cluster=[2, 1], preferred_cluster=[2, 1]
    )(kernel).func
    return func, {"x": np.zeros(1, dtype=np.int32)}


def test_shared_memory_handoff_is_clean():
    clean(check(*_pair_handoff(), workers=2))


def test_relaxed_arrive_without_the_fence_is_no_release(monkeypatch):
    monkeypatch.setattr(mk.contracts, "fence_release_shared_cta", lambda: None)
    error(
        check(*_pair_handoff(), workers=2),
        r"a relaxed arrival hands over memory other than Tensor Memory \(M-scope: no release\)",
    )


def test_global_memory_is_not_released_by_the_restricted_fence():
    error(
        check(*_pair_handoff(give_global=True), workers=2),
        r"after fence\.release\.sync_restrict::shared::cta\.cluster hands over memory other than the giving CTA's shared memory and Tensor Memory",
    )
