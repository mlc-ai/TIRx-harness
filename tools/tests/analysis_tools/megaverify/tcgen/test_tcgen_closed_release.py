import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel
from tirx_harness import megaverify as mk


def _prefetch_handoff(*, merged=False, wait_before_take=False, overwrite=False, wait=True):
    warps = 8 if overwrite else 4

    @cuda_kernel(warps=warps, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((warps * 32,), txl.i32)):
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.i32, align=4)
        warp, lane = txl.warp_id(), txl.lane_id()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                txl.address_of(address[0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar("int32")
        txl.ptx.ld.volatile.shared.s32(base, txl.address_of(address[0]))
        pointer = txl.cast(base + (((warp % 4) * 32) << 16), "uint32")
        launcher = mk.link()
        region = (address, (warp % 4) * 32, (warp % 4 + 1) * 32, 0, 32)
        with txl.if_(warp < 4), txl.then_():
            with mk.task("initialize", warp):
                mk.take(launcher, 0, owns=W(region))
                txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                    pointer, *(txl.uint32(7) for _ in range(32))
                )
                txl.ptx["tcgen05.wait::st.sync.aligned"]()
                mk.give(launcher, 0, owns=W(region))
            values = txl.alloc_local((32,), txl.u32)
            with mk.task("prefetch", warp):
                mk.take(launcher, 1, owns=W(region))
                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                    *(values[i] for i in range(32)), pointer
                )
                if not merged:
                    mk.give(launcher, 1, owns=W(region))
        if wait_before_take:
            with mk.task("prefetch", warp):
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
        if overwrite:
            txl.cuda.cta_sync()
        with mk.task("prefetch" if merged else "write_output", warp):
            if overwrite:
                with txl.if_(warp >= 4), txl.then_():
                    mk.take(launcher, 2, owns=W(region))
                    txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                        pointer, *(txl.uint32(8) for _ in range(32))
                    )
                    txl.ptx["tcgen05.wait::st.sync.aligned"]()
                    mk.give(launcher, 2, owns=W(region))
            else:
                if not merged:
                    mk.take(launcher, 1, owns=W(region))
                if wait and not wait_before_take:
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                mk.give(launcher, 1, owns=W(region))
            mk.take(launcher, 3, owns=W(out[warp * 32 + lane : warp * 32 + lane + 1]))
            txl.ptx.st.global_.s32(out.ptr_to([warp * 32 + lane]), txl.int32(1))
            txl.cuda.warp_sync()
            mk.give(launcher, 3, owns=W(out[warp * 32 + lane : warp * 32 + lane + 1]))
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(base, "uint32"), txl.uint32(32)
            )

    return kernel.func, {"out": np.zeros(warps * 32, np.int32)}


def test_take_after_real_tcgen_wait_is_clean():
    clean(check(*_prefetch_handoff(wait_before_take=True)))


def test_one_tile_can_keep_a_prefetch_until_its_real_wait():
    clean(check(*_prefetch_handoff(merged=True)))
