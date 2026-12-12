import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    check,
    cuda_kernel,
    init_barriers,
)
from tirx_harness import megaverify as mk


def case(fence=True, prior_wait=True):
    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        a = pool.alloc((1024,), txl.u32, align=1024)
        b = pool.alloc((1024,), txl.u32, align=1024)
        addr = pool.alloc((1,), txl.i32)
        full = txl.MBarrier(pool, 1)
        done = txl.TCGen05Bar(pool, 1)
        later = txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((full, 1), (done, 1), (later, 1))
        launch = mk.link()
        fb = mk.link(mk.contracts.Mbarrier, full)
        db = mk.link(mk.contracts.Mbarrier, done)
        lb = mk.link(mk.contracts.Mbarrier, later)
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                addr.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.i32)
        txl.ptx.ld.shared.s32(base, addr.ptr_to([0]))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("prepare", 0):
                mk.take(launch, 0, owns=(W(a[:]), W(b[:])))
                with txl.serial(1024) as i:
                    txl.ptx.st.shared.u32(a.ptr_to([i]), txl.uint32(0))
                    txl.ptx.st.shared.u32(b.ptr_to([i]), txl.uint32(0))
                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(fb, 0, at=(0, 0), owns=(W(a[:]), W(b[:])))
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("publish_compute", 0):
                mk.take(fb, 0, at=(0, 0), owns=(R(a[:]), R(b[:])))
                mk.take(launch, 0, owns=(W((addr, 0, 8)), W((addr, 8, 16))))
                d = txl.SmemDescriptor()
                d.init(a.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx["tcgen05.cp.cta_group::1.128x256b"](txl.cast(base, "uint32"), d.desc)
                mk.give(db, 0, at=(0, 0), completion="tcgen05", owns=(R(a[:]), W((addr, 0, 8))))
                e = txl.SmemDescriptor()
                e.init(b.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx["tcgen05.cp.cta_group::1.128x256b"](txl.cast(base + 8, "uint32"), e.desc)
                mk.give(lb, 0, at=(0, 0), completion="tcgen05", owns=(R(b[:]), W((addr, 8, 16))))
        with txl.if_((warp == 2) & (lane == 0)), txl.then_():
            with mk.task("reuse", 0):
                if prior_wait:
                    mk.take(lb, 0, at=(0, 0), owns=(R(b[:]), W((addr, 8, 16))))
                if fence:
                    txl.ptx.fence.proxy.async_.shared__cta()
                mk.take(db, 0, at=(0, 0), owns=(W(a[:]), W((addr, 0, 8))))
                txl.ptx.st.shared.u32(a.ptr_to([0]), txl.uint32(1))
                mk.give(launch, 0, owns=(W(a[:]), W((addr, 0, 8))))
                if not prior_wait:
                    mk.take(lb, 0, at=(0, 0), owns=(R(b[:]), W((addr, 8, 16))))
                mk.give(launch, 0, owns=(R(b[:]), W((addr, 8, 16))))
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(base, "uint32"), txl.uint32(32)
            )

    return kernel.func


def _no_proxy_finding(report):
    # User, 2026-11-23: the generic write after the tcgen05.cp read (async proxy) needs no proxy fence; nothing is
    # reported. (The kernel deallocates without observing the copies: its lifetime error is not this test's subject.)
    data = report.to_dict()
    assert not any("proxy" in w for w in data["warnings"]), data["warnings"]
    assert not any("proxy" in e for e in data["errors"]), data["errors"]


@pytest.mark.parametrize("workers", [1, 2])
def test_other_handoffs_completion_cannot_bridge_before_payload_take(workers):
    _no_proxy_finding(check(case(), workers=workers))


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("fence,prior_wait", [(False, True), (True, False)])
def test_early_fence_requires_prior_real_completion(fence, prior_wait, workers):
    _no_proxy_finding(check(case(fence, prior_wait), workers=workers))
