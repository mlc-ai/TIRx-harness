"""Lane 0's wait for a commit does not order lane 1 of its warp without a `__syncwarp`. In the Residual: inside a Task
the commit and the wait would be a link's (M-link)."""

import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import check, clean, cuda_kernel, error, init_barriers


def case(join):
    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        source = pool.alloc((1024,), txl.u32, align=1024)
        address = pool.alloc((1,), txl.i32)
        done = txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((done, 1))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar("int32")
        txl.ptx.ld.shared.s32(base, address.ptr_to([0]))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with txl.serial(1024) as i:
                txl.ptx.st.shared.u32(source.ptr_to([i]), txl.uint32(0))
            txl.ptx.fence.proxy.async_.shared__cta()
        txl.cuda.cta_sync()
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            desc = txl.SmemDescriptor()
            desc.init(source.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
            txl.ptx["tcgen05.cp.cta_group::1.128x256b"](txl.cast(base, "uint32"), desc.desc)
            txl.ptx["tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"](
                txl.cuda.cvta_generic_to_shared(txl.address_of(done.buf[0]))
            )
        with txl.if_(warp == 1), txl.then_():
            with txl.if_(lane == 0), txl.then_():
                done.wait(0, 0)
                txl.ptx.tcgen05.fence__before_thread_sync()
            if join:
                txl.cuda.warp_sync()
            with txl.if_(lane == 1), txl.then_():
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.st.shared.u32(source.ptr_to([0]), txl.uint32(7))
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx.tcgen05.fence__after_thread_sync()
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(base, "uint32"), txl.uint32(32)
            )

    return kernel.func


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("join", [True, False])
def test_partial_completion_acquire_needs_actual_peer_join(workers, join):
    report = check(case(join), workers=workers)
    if join:
        clean(report)
    else:
        error(report, r"(?i)unordered|proxy|asynchronous")
