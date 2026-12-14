"""The two gives name the same buffer, so their pieces have one label; their bytes differ (each CTA's own shared
memory), so releasing one give per instance and label would keep CTA 1's bytes from the taker."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    W,
    check,
    clean,
    cluster_rank,
    cuda_kernel,
    init_barriers,
)
from tirx_harness import megaverify as mk


def _case(both):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a", cluster=[2], preferred_cluster=[2])
    def kernel(out: txl.Tensor((1,), txl.i32)):
        rank = cluster_rank([2])
        lane = txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32, align=128)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 2))
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cluster_sync()
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar, remote=0, scope="cluster", shared=True)
        with mk.task("pair", 0, scope="cluster"):
            with txl.if_(lane == 0), txl.then_():
                mk.take(launch, rank, owns=W(data[:]))
                txl.ptx.st.shared.s32(data.ptr_to([0]), txl.int32(7))
                mk.give(full, 0, at=(0,), owns=W(data[:]))
        # The taker is another occurrence: a give and its take belong to different Tile occurrences.
        with mk.task("collect", 0, scope="cluster"):
            with txl.if_(lane == 0), txl.then_():
                with txl.if_(rank == 0), txl.then_():
                    mk.take(
                        full, 0, at=(0, 0), owns=W(data[:], ctas=(0, 2)) if both else W(data[:])
                    )
                    value = txl.local_scalar(txl.i32)
                    txl.ptx.ld.shared.s32(value, data.ptr_to([0]))
                    mk.take(launch, 2, owns=W(out[:]))
                    txl.ptx.st.global_.s32(out.ptr_to([0]), value)
        txl.cuda.cluster_sync()

    return kernel.func, dict(out=np.zeros(1, np.int32))


@pytest.mark.parametrize("both", [False, True])
def test_cluster_instance_gives_each_ctas_buffer(both):
    clean(check(*_case(both), num_sm=2))
