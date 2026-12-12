import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import cluster_rank, cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check_sequence
from tirx_harness.megaverify.permission import R, W


@pytest.mark.parametrize("scope", ["cta", "cluster"])
@pytest.mark.parametrize("index", [0, 1])
def test_record_all_real_generic_sources_survive_acquisition_merge(scope, index):
    @cuda_kernel(warps=1, grid=4, arch="sm_100a", cluster=[4], preferred_cluster=[4])
    def kernel(x: txl.Tensor((2,), txl.i32), out: txl.Tensor((1,), txl.i32)):
        cta = cluster_rank([4])
        lane = txl.lane_id()
        pool = txl.smem_pool()
        one = txl.MBarrier(pool, 1)
        pool.commit()
        one.init(2)
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cluster_sync()
        launch = mk.link()
        first = mk.link(mk.contracts.Mbarrier, one, remote=2, scope=scope)
        with txl.if_((cta == 0) & (lane == 0)), txl.then_():
            with mk.task("first_independent_writer", 0):
                mk.take(launch, 0, owns=W(x[:1]))
                txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(3))
                mk.give(first, 0, at=(0, 0), owns=W(x[:1]))

        with txl.if_((cta == 1) & (lane == 0)), txl.then_():
            with mk.task("second_independent_writer", 0):
                mk.take(launch, 1, owns=W(x[1:]))
                txl.ptx.st.global_.s32(x.ptr_to([1]), txl.int32(5))
                mk.give(first, 0, at=(0, 0), owns=W(x[1:]))
        with txl.if_((cta == 2) & (lane == 0)), txl.then_():
            with mk.task("merge_real_acquisitions", 0):
                mk.take(first, 0, at=(0, 0), owns=R(x[:]))
                value = txl.local_scalar(txl.i32)
                txl.ptx.ld.global_.s32(value, x.ptr_to([index]))
                mk.take(launch, 0, owns=W(out[:]))
                txl.ptx.st.global_.s32(out.ptr_to([0]), value)

    report = check_sequence(
        [(kernel.func, dict(x=np.zeros(2, np.int32), out=np.zeros(1, np.int32)))],
        capture=("out",),
        max_workers=1,
        num_sm=4,
    ).to_dict()
    print("MULTIPLE_SCOPE_REPRO", scope, index, report["verdict"], flush=True)
    # W-scope (user, 2026-11-21): a cross-CTA mbarrier handoff at .cta scope synchronizes, with a warning.
    assert report["verdict"] == "clean", report
    assert any("accepted: W-scope" in w for w in report["warnings"]) == (scope == "cta"), report
