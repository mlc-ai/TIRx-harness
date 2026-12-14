"""The writer's take owes both read shares' proxy requirements: the TCGEN read's requirement on the same bytes must
not replace the generic read's, whichever of the two gives the handoff records first (cudnn_sm100_kda_bprop_f16,
state_no_proxy_fence)."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    aligned_copy,
    check,
    clean,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megaverify as mk


def _case(*, generic_first, fence):
    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel(source: txl.Tensor((1024,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1024,), txl.u32, align=1024)
        address = pool.alloc((1,), txl.i32)
        full_bar, done_bar, loaded_bar = (
            txl.MBarrier(pool, 1),
            txl.TCGen05Bar(pool, 1),
            txl.MBarrier(pool, 1),
        )
        pool.commit()
        init_barriers((full_bar, 1), (done_bar, 2), (loaded_bar, 1))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, full_bar)
        done = mk.link(mk.contracts.Mbarrier, done_bar)
        loaded = mk.link(mk.contracts.Mbarrier, loaded_bar)
        tm = W((address, 0, 16))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_(), mk.task("initialize"):
            mk.take(launch, 0, owns=W(data[:]))
            with txl.serial(1024) as i:
                txl.ptx.st.shared.u32(data.ptr_to([i]), txl.uint32(0))
            txl.ptx.fence.proxy.async_.shared__cta()
            mk.give(full, 0, at=(0,), owns=W(data[:]))

        def generic_read():
            with mk.task("generic_read"):
                mk.take(full, 0, at=(0, 0), owns=R(data[:]))
                value = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(value, data.ptr_to([0]))
                if fence:
                    txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(done, 0, at=(0,), owns=R(data[:]))

        def tcgen_read():
            with mk.task("tcgen_read"):
                mk.take(full, 0, at=(0, 0), owns=R(data[:]))
                mk.take(launch, 0, owns=tm)
                descriptor = txl.SmemDescriptor()
                descriptor.init(data.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx["tcgen05.cp.cta_group::1.128x256b"](base, descriptor.desc)
                mk.give(done, 0, at=(0,), owns=(R(data[:]), tm), completion="tcgen05")

        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            for read in (generic_read, tcgen_read) if generic_first else (tcgen_read, generic_read):
                read()
        with txl.if_((warp == 2) & (lane == 0)), txl.then_(), mk.task("overwrite"):
            mk.take(done, 0, at=(0, 0), owns=(W(data[:]), tm))
            mk.take(launch, 0, owns=R(source[:]))
            mk.give(loaded, 0, at=(0,), completion="target", tx=4096, owns=())
            txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                data.ptr_to([0]), source.ptr_to([0]), txl.uint32(4096), loaded_bar.ptr_to([0])
            )
            mk.give(loaded, 0, at=(0,), completion="target", owns=(W(data[:]), R(source[:]), tm))
        with txl.if_((warp == 2) & (lane == 0)), txl.then_(), mk.task("overwrite_landed"):
            mk.take(loaded, 0, at=(0, 0), owns=(W(data[:]), R(source[:]), tm))
            mk.give(launch, 0, owns=(W(data[:]), R(source[:]), tm))
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func, {"source": aligned_copy(np.arange(1024, dtype=np.uint32))}


@pytest.mark.parametrize("generic_first", [True, False])
def test_generic_read_share_needs_fence_before_async_overwrite(generic_first):
    error(
        check(*_case(generic_first=generic_first, fence=False)),
        r"cross-proxy handoff without a proxy fence",
    )


@pytest.mark.parametrize("generic_first", [True, False])
def test_fenced_generic_read_share_allows_async_overwrite(generic_first):
    clean(check(*_case(generic_first=generic_first, fence=True)))
