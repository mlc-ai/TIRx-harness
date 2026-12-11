import pytest
import tvm_ffi

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import check, clean, cluster_rank, cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.lowering import lower


def remote_count(*, tma=True, count=1, marked=True, omit=False):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a", cluster=[2, 1], preferred_cluster=[2, 1])
    def kernel():
        rank, _ = cluster_rank([2, 1])
        lane = txl.lane_id()
        pool = txl.smem_pool()
        bar = (txl.TMABar if tma else txl.MBarrier)(pool, 1)
        pool.commit()
        bar.init(count)
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cluster_sync()
        ready = mk.link(mk.contracts.Mbarrier, bar, remote=0)
        with txl.if_((rank == 1) & (lane == 0)), txl.then_():
            if not omit:
                if marked:
                    with mk.task("remote_arrival", 0):
                        mk.give(ready, 0, owns=(), arrival_count=count)
                elif count == 1:
                    if tma:
                        bar.arrive(0, remote=0)
                    else:
                        # The explicit None is deliberate: that helper spelling
                        # must lower to the same executable IR.
                        bar.arrive(0, remote=0, count=None)
                else:
                    from tvm_tirx.backend.cuda.lang.pipeline import _map_addr_into_cta

                    txl.ptx.mbarrier.arrive.shared__cluster.b64(
                        _map_addr_into_cta(bar.ptr_to([0]), 0), txl.uint32(count)
                    )
        with txl.if_((rank == 0) & (lane == 0)), txl.then_():
            if marked:
                with mk.task("observe_remote_arrival", 0):
                    mk.take(ready, 0, owns=())
            else:
                bar.wait(0, 0)
        txl.cuda.cluster_sync()

    return kernel.func


@pytest.mark.parametrize("tma,count", [(False, 1), (True, 1), (False, 32), (True, 32)])
def test_remote_arrival_preserves_raw_helper_instructions(tma, count):
    assert tvm_ffi.structural_equal(
        lower(remote_count(tma=tma, count=count)),
        remote_count(tma=tma, count=count, marked=False),
        map_free_vars=True,
    )


@pytest.mark.parametrize("count", [1, 32])
def test_tma_barrier_ordinary_remote_arrival_completes_real_count(count):
    clean(check(remote_count(count=count), num_sm=2))


def test_missing_remote_arrival_cannot_complete_count():
    report = check(remote_count(omit=True), num_sm=2)
    assert report.verdict == "error", report.to_dict()
