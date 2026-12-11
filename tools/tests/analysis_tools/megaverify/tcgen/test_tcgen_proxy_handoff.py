import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    check,
    clean,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megaverify as mk


def kernel_case(wait=True, last=True, fence=False):
    @cuda_kernel(warps=4, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((1,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        source = pool.alloc((1024,), txl.u32, align=1024)
        source2 = pool.alloc((1024,), txl.u32, align=1024)
        addr = pool.alloc((1,), txl.i32)
        full = txl.MBarrier(pool, 1)
        done = txl.TCGen05Bar(pool, 1)
        later = txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((full, 1), (done, 1), (later, 1))
        launch = mk.link()
        fullb = mk.link(mk.contracts.Mbarrier, full)
        doneb = mk.link(mk.contracts.Mbarrier, done)
        laterb = mk.link(mk.contracts.Mbarrier, later)
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                addr.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.i32)
        txl.ptx.ld.shared.s32(base, addr.ptr_to([0]))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("prepare", 0):
                mk.take(launch, 0, owns=(W(source[:]), W(source2[:])))
                with txl.serial(1024) as i:
                    txl.ptx.st.shared.u32(source.ptr_to([i]), txl.uint32(0))
                    txl.ptx.st.shared.u32(source2.ptr_to([i]), txl.uint32(0))
                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(fullb, 0, at=(0, 0), owns=(W(source[:]), W(source2[:])))
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("terminal_read", 0):
                mk.take(fullb, 0, at=(0, 0), owns=(R(source[:]), R(source2[:])))
                mk.take(launch, 0, owns=W((addr, 0, 16)))
                d = txl.SmemDescriptor()
                d.init(source.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx["tcgen05.cp.cta_group::1.128x256b"](txl.cast(base, "uint32"), d.desc)
                mk.give(
                    doneb, 0, at=(0, 0), completion="tcgen05", owns=() if last else R(source[:])
                )
                d2 = txl.SmemDescriptor()
                d2.init(source2.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx["tcgen05.cp.cta_group::1.128x256b"](txl.cast(base + 8, "uint32"), d2.desc)
                mk.give(
                    laterb,
                    0,
                    at=(0, 0),
                    completion="tcgen05",
                    owns=(R(source2[:]), W((addr, 0, 16))) + ((R(source[:]),) if last else ()),
                )
        with txl.if_((warp == 3) & (lane == 0)), txl.then_():
            with mk.task("reuse_alias", 0):
                if wait:
                    mk.take(laterb if last else doneb, 0, at=(0, 0), owns=W(source[:]))
                else:
                    mk.take(launch, 0, owns=W(source[:]))
                mk.take(launch, 0, owns=W(out[:]))
                if fence:
                    txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.st.shared.u32(source.ptr_to([0]), txl.uint32(1))
                txl.ptx.st.global_.s32(out.ptr_to([0]), txl.int32(1))
                mk.give(launch, 0, owns=(W(source[:]), W(out[:])))
        txl.cuda.cta_sync()
        with txl.if_((warp == 2) & (lane == 0)), txl.then_():
            with mk.task("cleanup", 0):
                mk.take(laterb, 0, at=(0, 0), owns=(R(source2[:]), W((addr, 0, 16))))
                mk.give(launch, 0, owns=(R(source2[:]), W((addr, 0, 16))))
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(base, "uint32"), txl.uint32(32)
            )

    return kernel.func, {"out": np.zeros(1, np.int32)}


@pytest.mark.parametrize("last", [False, True])
def test_completed_tcgen_read_before_a_generic_overwrite_needs_no_fence(last):
    # User, 2026-11-23: a generic write after an async-proxy read needs no proxy fence; nothing is reported.
    clean(check(*kernel_case(last=last)))


@pytest.mark.parametrize("last", [False, True])
def test_completed_tcgen_read_with_proxy_bridge_allows_generic_overwrite(last):
    clean(check(*kernel_case(last=last, fence=True)))


def test_proxy_fence_does_not_replace_real_completion():
    error(
        check(*kernel_case(wait=False, fence=True)), r"(live share|in flight|unordered|not ordered)"
    )
