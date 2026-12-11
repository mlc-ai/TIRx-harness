import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import check, cluster_rank, cuda_kernel


def _exchange(*, mode="release"):
    @cuda_kernel(
        warps=1, grid=2, arch="sm_100a", check_ir=False, cluster=[2], preferred_cluster=[2]
    )
    def kernel(data: txl.Tensor((2,), txl.i32), out: txl.Tensor((2,), txl.i32)):
        rank = cluster_rank([2])
        lane = txl.lane_id()
        if mode == "before_write":
            txl.ptx.fence.acq_rel.cluster()
        with txl.if_(lane == 0), txl.then_():
            txl.ptx.st.global_.s32(data.ptr_to([rank]), txl.int32(7))
        if mode == "release":
            txl.ptx.fence.acq_rel.cluster()
        elif mode == "cta":
            txl.ptx.fence.acq_rel.cta()
        elif mode == "acquire":
            txl.ptx.fence.acquire.cluster()
        txl.ptx.barrier.cluster.arrive.relaxed()
        if mode == "after_arrive":
            txl.ptx.fence.acq_rel.cluster()
        txl.ptx.barrier.cluster.wait()
        with txl.if_(lane == 0), txl.then_():
            value = txl.local_scalar(txl.i32)
            txl.ptx.ld.global_.s32(value, data.ptr_to([1 - rank]))
            txl.ptx.st.global_.s32(out.ptr_to([rank]), value)

    return kernel.func, {"data": np.zeros(2, np.int32), "out": np.zeros(2, np.int32)}


@pytest.mark.parametrize("mode", ["missing", "cta", "acquire", "before_write", "after_arrive"])
def test_relaxed_arrive_cannot_publish_without_preceding_release(mode):
    report = check(*_exchange(mode=mode), workers=2).to_dict()
    assert report["verdict"] != "clean", report
    reasons = str(report["errors"] + report["incomplete"]).lower()
    assert any(word in reasons for word in ("race", "ordered", "happening", "synchronization")), (
        report
    )
