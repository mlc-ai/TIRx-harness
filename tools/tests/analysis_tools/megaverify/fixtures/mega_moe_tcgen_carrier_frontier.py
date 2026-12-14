"""The global word is never a TCGEN destination. This distinguishes the generic
read carrier from the TMEM write completed by the copy."""

import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import R, W


def case(
    *, acquire=True, late_take=False, wrong_phase=False, omit_commit=False, forward_launcher=False
):
    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel(payload: txl.Tensor((1,), txl.i32), out: txl.Tensor((1,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        source = pool.alloc((1024,), txl.u32, align=1024)
        address = pool.alloc((1,), txl.i32)
        first_bar = txl.MBarrier(pool, 1)
        done_bar = txl.TCGen05Bar(pool, 1)
        pool.commit()
        first_bar.init(1)
        done_bar.init(1)
        txl.ptx.fence.mbarrier_init.release.cluster()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.i32)
        txl.ptx.ld.shared.s32(base, address.ptr_to([0]))
        launch = mk.link()
        first = mk.link(mk.contracts.Mbarrier, first_bar)
        done = mk.link(mk.contracts.Mbarrier, done_bar)
        tm = W((address, 0, 8))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("publish_source_and_weight", 0):
                mk.take(launch, 0, owns=(W(payload[:]), W(source[:])))
                txl.ptx.st.global_.s32(payload.ptr_to([0]), txl.int32(17))
                with txl.serial(1024) as i:
                    txl.ptx.st.shared.u32(source.ptr_to([i]), txl.uint32(0))
                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(first, 0, at=(0, 0), owns=(R(payload[:]), R(source[:])))
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("relay_weight_with_accumulator", 0):
                if acquire and not late_take:
                    mk.take(first, 0, at=(0, 0), owns=(R(source[:]), R(payload[:])))
                else:
                    mk.take(first, 0, at=(0, 0), owns=R(source[:]))
                    if not late_take:
                        mk.take(launch, 0, owns=R(payload[:]))
                mk.take(launch, 0, owns=tm)
                descriptor = txl.SmemDescriptor()
                descriptor.init(source.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx["tcgen05.cp.cta_group::1.128x256b"](
                    txl.cast(base, "uint32"), descriptor.desc
                )
                if late_take:
                    mk.take(first, 0, at=(0, 0), owns=R(payload[:]))
                if not omit_commit:
                    mk.give(
                        done,
                        0,
                        at=(0, 0),
                        completion="tcgen05",
                        owns=(R(source[:]), R(payload[:]), tm),
                    )
                else:
                    mk.give(launch, 0, owns=(R(source[:]), R(payload[:]), tm))
        with txl.if_((warp == 2) & (lane == 0)), txl.then_():
            if forward_launcher:
                with mk.task("forward_weight_after_accumulator", 0):
                    mk.take(
                        done, 0, at=(0, int(wrong_phase)), owns=(R(source[:]), R(payload[:]), tm)
                    )
                    mk.give(launch, 0, owns=(R(source[:]), R(payload[:]), tm))
            with mk.task("consume_weight_after_accumulator", 0):
                if forward_launcher:
                    mk.take(launch, 0, owns=(R(source[:]), R(payload[:]), tm))
                else:
                    mk.take(
                        done, 0, at=(0, int(wrong_phase)), owns=(R(source[:]), R(payload[:]), tm)
                    )
                mk.take(launch, 0, owns=W(out[:]))
                value = txl.local_scalar(txl.i32)
                txl.ptx.ld.global_.s32(value, payload.ptr_to([0]))
                txl.ptx.st.global_.s32(out.ptr_to([0]), value)
                mk.give(launch, 0, owns=(R(source[:]), R(payload[:]), tm, W(out[:])))
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(base, "uint32"), txl.uint32(32)
            )

    return kernel.func, {"payload": np.zeros(1, np.int32), "out": np.zeros(1, np.int32)}
