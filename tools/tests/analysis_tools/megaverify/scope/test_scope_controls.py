import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import cluster_rank, cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check_sequence
from tirx_harness.megaverify.permission import R, W


def case(*, fork, scope, fence, writer=True):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a", cluster=[2], preferred_cluster=[2])
    def kernel(x: txl.Tensor((1,), txl.i32), out: txl.Tensor((1,), txl.i32)):
        cta = cluster_rank([2])
        lane = txl.lane_id()
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        bar.init(1)
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cluster_sync()
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar, remote=1, scope=scope)
        with txl.if_((cta == 0) & (lane == 0)), txl.then_():
            with mk.task("actual_writer", 0):
                mk.take(launch, 0, owns=W(x[:]) if writer else R(x[:]))
                if writer:
                    txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(9))
                if fence == "gpu":
                    txl.cuda.thread_fence()
                if fence == "sys":
                    txl.ptx.fence.sc.sys()
                if fence == "cluster":
                    txl.ptx.fence.sc.cluster()
                if fence == "proxy":
                    txl.ptx.fence.proxy.async_()
                if fork and writer:
                    mk.give(launch, 0, owns=W(x[:]))
                    mk.take(launch, 0, owns=R(x[:]))
                mk.give(ready, 0, at=(0, 0), owns=R(x[:]) if fork or not writer else W(x[:]))
        with txl.if_((cta == 1) & (lane == 0)), txl.then_():
            with mk.task("actual_peer_reader", 0):
                mk.take(ready, 0, at=(0, 0), owns=R(x[:]) if fork or not writer else W(x[:]))
                value = txl.local_scalar("int32")
                txl.ptx.ld.global_.s32(value, x.ptr_to([0]))
                mk.take(launch, 0, owns=W(out[:]))
                txl.ptx.st.global_.s32(out.ptr_to([0]), value)

    return kernel.func, dict(
        x=np.zeros(1, np.int32) if writer else np.full(1, 9, np.int32), out=np.zeros(1, np.int32)
    )


@pytest.mark.parametrize("fence", [None, "gpu", "sys", "cluster", "proxy"])
@pytest.mark.parametrize("fork", [False, True])
@pytest.mark.parametrize("scope", ["cluster", "cta"])
def test_real_store_scope_survives_permission_conversion(fence, fork, scope):
    report = check_sequence(
        [case(fork=fork, scope=scope, fence=fence)], capture=("out",), max_workers=1, num_sm=2
    ).to_dict()
    if scope == "cluster":
        assert report["verdict"] == "clean", report
        value = report["outputs"]["out"]
        assert np.frombuffer(
            bytes.fromhex(value["data_hex"]), dtype=np.dtype(value["dtype"])
        ).tolist() == [9]
    else:
        # W-scope (user, 2026-11-21): a cross-CTA mbarrier handoff at .cta scope synchronizes, with a warning.
        assert report["verdict"] == "clean" and any(
            "accepted: W-scope" in x for x in report["warnings"]
        ), report


def test_pure_read_broadcast_without_pending_writer():
    report = check_sequence(
        [case(fork=True, scope="cluster", fence=None, writer=False)],
        capture=("out",),
        max_workers=1,
        num_sm=2,
    ).to_dict()
    assert report["verdict"] == "clean", report
    value = report["outputs"]["out"]
    assert np.frombuffer(
        bytes.fromhex(value["data_hex"]), dtype=np.dtype(value["dtype"])
    ).tolist() == [9]
