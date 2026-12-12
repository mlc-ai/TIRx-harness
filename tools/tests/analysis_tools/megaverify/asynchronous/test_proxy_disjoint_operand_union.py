import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    W,
    check,
    clean,
    cuda_kernel,
    init_barriers,
)
from tirx_harness import megaverify as mk


def _case(write_word):
    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((1,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        arena = pool.alloc((3072,), txl.u32, align=1024)
        addr = pool.alloc((1,), txl.i32)
        done = txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((done, 1))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, done)
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                addr.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.i32)
        txl.ptx.ld.shared.s32(base, addr.ptr_to([0]))
        owned = (W(arena[:]), W((addr, 0, 16)))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("read_two_source_operands", 0):
                mk.take(launch, 0, owns=owned)
                with txl.serial(3072) as i:
                    txl.ptx.st.shared.u32(arena.ptr_to([i]), txl.uint32(0))
                txl.ptx.fence.proxy.async_.shared__cta()
                for index in range(2):
                    descriptor = txl.SmemDescriptor()
                    descriptor.init(arena.ptr_to([index * 2048]), ldo=1, sdo=8, swizzle=0)
                    txl.ptx["tcgen05.cp.cta_group::1.128x256b"](
                        txl.cast(base + index * 8, "uint32"), descriptor.desc
                    )
                mk.give(ready, 0, at=(0, 0), owns=owned, completion="tcgen05")
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("reuse_exact_arena_bytes", 0):
                mk.take(ready, 0, at=(0, 0), owns=owned)
                txl.ptx.st.shared.u32(arena.ptr_to([write_word]), txl.uint32(1))
                mk.give(launch, 0, owns=owned)
        # The lane that observed the copies fences before the deallocating warp syncs with it (M-life).
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(base, "uint32"), txl.uint32(32)
            )

    return kernel.func, {"out": np.zeros(1, np.int32)}


def test_generic_write_between_disjoint_operands_has_no_proxy_dependency():
    clean(check(*_case(1536)))


@pytest.mark.parametrize("word", [0, 2048])
def test_generic_write_to_either_actual_operand_needs_no_fence(word):
    # User, 2026-11-23: a generic write after an async-proxy read needs no proxy fence; nothing is reported.
    clean(check(*_case(word)))
