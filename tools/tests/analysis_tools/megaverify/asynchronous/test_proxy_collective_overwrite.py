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


def case(fence=True, join=True, first_index=0):
    @cuda_kernel(warps=4, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        source = pool.alloc((1024,), txl.u32, align=1024)
        addr = pool.alloc((1,), txl.i32)
        full = txl.MBarrier(pool, 1)
        done = txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((full, 1), (done, 1))
        launch = mk.link()
        fb = mk.link(mk.contracts.Mbarrier, full)
        db = mk.link(mk.contracts.Mbarrier, done)
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                addr.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.i32)
        txl.ptx.ld.shared.s32(base, addr.ptr_to([0]))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("prepare", 0):
                mk.take(launch, 0, owns=W(source[:]))
                with txl.serial(1024) as i:
                    txl.ptx.st.shared.u32(source.ptr_to([i]), txl.uint32(0))
                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(fb, 0, at=(0, 0), owns=W(source[:]))
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("mma_read", 0):
                mk.take(fb, 0, at=(0, 0), owns=R(source[:]))
                mk.take(launch, 0, owns=W((addr, 0, 8)))
                d = txl.SmemDescriptor()
                d.init(source.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx["tcgen05.cp.cta_group::1.128x256b"](txl.cast(base, "uint32"), d.desc)
                mk.give(
                    db, 0, at=(0, 0), completion="tcgen05", owns=(R(source[:]), W((addr, 0, 8)))
                )
        with mk.task("collective_inverse", 0):
            with txl.if_((warp == 2) & (lane == 0)), txl.then_():
                mk.take(db, 0, at=(0, 0), owns=(W(source[:]), W((addr, 0, 8))))
                if fence:
                    txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.st.shared.u32(source.ptr_to([first_index]), txl.uint32(1))
            if join:
                txl.cuda.cta_sync()
            with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                txl.ptx.st.shared.u32(source.ptr_to([0]), txl.uint32(2))
            txl.cuda.cta_sync()
            with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                mk.give(launch, 0, owns=(W(source[:]), W((addr, 0, 8))))
        # The lane that observed the copy fences before the deallocating warp syncs with it (M-life).
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(base, "uint32"), txl.uint32(32)
            )

    return kernel.func


def test_fenced_overwrite_orders_peer_after_real_cta_join():
    clean(check(case(True, True), workers=2))


def test_peer_overwrite_requires_a_real_join():
    error(
        check(case(True, False), workers=2),
        r"(proxy|access before take|no declared permission|no permission covers)",
    )


def test_peer_overwrite_after_the_copy_read_needs_no_fence():
    # User, 2026-11-23: a generic write after an async-proxy read (tcgen05.cp) needs no proxy fence.
    clean(check(case(False, True), workers=2))
