"""No Tiles, deliberately: initialization visibility is a physical protocol
obligation independent of payload ownership."""

import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import cluster_rank, cuda_kernel


def case(mode="relay"):
    assert mode in (
        "relay",
        "direct",
        "missing_fence",
        "missing_cluster_wait",
        "missing_local_wait",
        "release_after_signal",
    )

    @cuda_kernel(warps=2, grid=2, arch="sm_100a", cluster=[2], preferred_cluster=[2])
    def kernel(observed: txl.Tensor((2,), txl.u32)):
        rank = cluster_rank([2])
        lane, warp = txl.lane_id(), txl.warp_id()
        pool = txl.smem_pool()
        target = txl.MBarrier(pool, 1)
        local = txl.MBarrier(pool, 1)
        pool.commit()
        target.init(1)
        local.init(1)
        if mode != "missing_fence":
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()
        txl.ptx.barrier.cluster.arrive.relaxed()
        with txl.if_(warp == 0), txl.then_():
            if mode == "release_after_signal":
                with txl.if_(lane == 0), txl.then_():
                    local.arrive(0)
            if mode != "missing_cluster_wait":
                txl.ptx.barrier.cluster.wait()
            if mode != "release_after_signal":
                with txl.if_(lane == 0), txl.then_():
                    local.arrive(0)
        with txl.if_(warp == 1), txl.then_():
            if mode == "direct":
                txl.ptx.barrier.cluster.wait()
            if mode != "missing_local_wait":
                local.wait(0, 0)
            with txl.if_(lane == 0), txl.then_():
                remote = txl.local_scalar(txl.u32)
                txl.ptx.mapa.shared__cluster.u32(
                    remote,
                    txl.cuda.cvta_generic_to_shared(target.ptr_to([0])),
                    txl.cast(1 - rank, "uint32"),
                )
                txl.ptx.mbarrier.arrive.release.cluster.shared__cluster.b64(remote)
                txl.ptx.st.global_.u32(observed.ptr_to([rank]), txl.uint32(1))
            if mode != "direct":
                txl.ptx.barrier.cluster.wait()
        # The peer's arrive on `target` must land before this CTA exits.
        if mode != "missing_cluster_wait":
            txl.cuda.cluster_sync()

    return kernel.func, {"observed": np.zeros(2, np.uint32)}
