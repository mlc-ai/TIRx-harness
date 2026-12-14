import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cluster_rank, cuda_kernel
from tirx_harness import megaverify as mk


def remote_handoff(*, wrong_storage=False):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a", cluster=[2, 1], preferred_cluster=[2, 1])
    def kernel(x: txl.Tensor((32,), txl.i32), out: txl.Tensor((32,), txl.i32)):
        rank, _ = cluster_rank([2, 1])
        lane = txl.lane_id()
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        other = txl.MBarrier(pool, 1)
        pool.commit()
        bar.init(32)
        other.init(32)
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cluster_sync()
        view = (other if wrong_storage else bar).remote_view(0)
        launch = mk.link()
        handoff = mk.link(mk.contracts.Mbarrier, bar, remote=view, scope="cluster")
        with txl.if_(rank == 1), txl.then_():
            with mk.task("write", lane):
                mk.take(launch, 0, owns=W(x[lane : lane + 1]))
                txl.ptx.st.global_.s32(x.ptr_to([lane]), lane + 7)
                mk.give(handoff, 0, owns=W(x[lane : lane + 1]))
        with txl.if_(rank == 0), txl.then_():
            with mk.task("read", lane):
                mk.take(handoff, 0, owns=W(x[lane : lane + 1]))
                mk.take(launch, 0, owns=W(out[lane : lane + 1]))
                value = txl.local_scalar(txl.i32)
                txl.ptx.ld.global_.s32(value, x.ptr_to([lane]))
                txl.ptx.st.global_.s32(out.ptr_to([lane]), value)
                mk.give(launch, 0, owns=(W(x[lane : lane + 1]), W(out[lane : lane + 1])))

    return kernel.func, dict(x=np.zeros(32, np.int32), out=np.zeros(32, np.int32))


def test_arrive_view_preserves_actual_remote_release_and_local_acquire():
    clean(check(*remote_handoff(), num_sm=2))


def test_arrive_view_cannot_redirect_the_declared_boundary_to_other_storage():
    report = check(*remote_handoff(wrong_storage=True), num_sm=2)
    assert report.verdict != "clean", report.to_dict()
    assert report.errors or report.incomplete, report.to_dict()
