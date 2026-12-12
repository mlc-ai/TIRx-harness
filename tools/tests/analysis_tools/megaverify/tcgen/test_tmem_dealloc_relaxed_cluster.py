"""PTX 9.7.18.6.3: the tcgen05 fences compose with execution ordering instructions (barrier instructions among them) to
order tcgen05 operations across threads; a relaxed `barrier.cluster.arrive` drops only the release of memory accesses.
"""

import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import check, cuda_kernel


def case(fence, relaxed):
    @cuda_kernel(warps=2, grid=2, arch="sm_100a", cluster=[2], preferred_cluster=[2])
    def kernel():
        warp = txl.warp_id()
        pool = txl.smem_pool()
        addr = pool.alloc((1,), txl.i32)
        pool.commit()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                addr.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar("int32")
        txl.ptx.ld.shared.s32(base, addr.ptr_to([0]))
        with txl.if_(warp == 1), txl.then_():
            value = txl.local_scalar("uint32", init=0)
            address = txl.cast(base, "uint32")
            txl.ptx["tcgen05.st.sync.aligned.32x32b.x1.b32"](address, value)
            txl.ptx.tcgen05.wait__st.sync.aligned()
            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x1.b32"](value, address)
            txl.ptx.tcgen05.wait__ld.sync.aligned()
            if fence:
                txl.ptx.tcgen05.fence__before_thread_sync()
        if relaxed:
            txl.ptx.barrier.cluster.arrive.relaxed()
        else:
            txl.ptx.barrier.cluster.arrive()
        txl.ptx.barrier.cluster.wait()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(base, "uint32"), txl.uint32(32)
            )

    return kernel.func, {}


@pytest.mark.parametrize("relaxed", [True, False])
@pytest.mark.parametrize("fence", [True, False])
def test_relaxed_cluster_barrier_orders_fenced_tmem_work(fence, relaxed):
    report = check(*case(fence, relaxed)).to_dict()
    # W-tcgen (user, 2026-11-21): without the fence the cluster barrier still orders the work, with a warning.
    assert report["verdict"] == "clean", report
    assert any("accepted: W-tcgen" in w for w in report["warnings"]) != fence, report["warnings"]
