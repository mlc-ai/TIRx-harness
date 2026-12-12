from contextlib import nullcontext

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, cuda_kernel, init_barriers
from tirx_harness import megaverify as mk
from tirx_harness.numsim.checkers import _run_racecheck


def case(marked, before_fence, fragments=False):
    @cuda_kernel(warps=4, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((32,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        dv = pool.alloc((1024,), txl.u32, align=1024)
        addr = pool.alloc((1,), txl.i32)
        full = txl.MBarrier(pool, 1)
        done = txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((full, 1), (done, 1))
        launch = mk.link() if marked else None
        full_b = mk.link(mk.contracts.Mbarrier, full) if marked else None
        done_b = mk.link(mk.contracts.Mbarrier, done) if marked else None
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                addr.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.i32)
        txl.ptx.ld.shared.s32(base, addr.ptr_to([0]))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("prepare_dv", 0) if marked else nullcontext():
                if marked:
                    mk.take(launch, 0, owns=W(dv[:]))
                with txl.serial(1024) as i:
                    txl.ptx.st.shared.u32(dv.ptr_to([i]), txl.uint32(0))
                txl.ptx.fence.proxy.async_.shared__cta()
                if marked:
                    mk.give(full_b, 0, at=(0, 0), owns=W(dv[:]))
                else:
                    full.arrive(0)
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("read_dv", 0) if marked else nullcontext():
                if marked:
                    mk.take(full_b, 0, at=(0, 0), owns=R(dv[:]))
                    mk.take(launch, 0, owns=W((addr, 0, 8)))
                else:
                    full.wait(0, 0)
                descriptor = txl.SmemDescriptor()
                descriptor.init(dv.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx["tcgen05.cp.cta_group::1.128x256b"](
                    txl.cast(base, "uint32"), descriptor.desc
                )
                if marked:
                    mk.give(
                        done_b, 0, at=(0, 0), completion="tcgen05", owns=(R(dv[:]), W((addr, 0, 8)))
                    )
                else:
                    done.arrive(0)
        with txl.if_(warp == 0), txl.then_():
            returned = W(dv[lane * 32 : (lane + 1) * 32]) if fragments else W(dv[:])
            item = lane if fragments else 1
            with mk.task("acquire_next_writer", 1) if marked else nullcontext():
                if marked:
                    mk.take(done_b, 0, at=(0, 0), owns=(returned, W((addr, 0, 8))))
                    mk.give(launch, 1, owns=(returned, W((addr, 0, 8))))
                else:
                    done.wait(0, 0)
            with mk.task("independent_output_work", item) if marked else nullcontext():
                if marked:
                    mk.take(launch, 1, owns=W(out[lane : lane + 1]))
                if before_fence:
                    txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.st.global_.s32(out.ptr_to([lane]), txl.int32(0))
                if marked and not fragments:
                    # One instance per warp: its lanes' writes precede each lane's return.
                    txl.cuda.warp_sync()
                if marked:
                    mk.give(launch, 1, owns=W(out[lane : lane + 1]))
            with mk.task("rewrite_reclaimed_shared", item) if marked else nullcontext():
                if marked:
                    mk.take(launch, 1, owns=(returned, W(out[lane : lane + 1])))
                if fragments:
                    txl.ptx.st.shared.v4.b32(
                        dv.ptr_to([lane * 32]),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                    )
                else:
                    byte = (lane // 8) * 128 + (lane % 8) * 16
                    txl.ptx.stmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                        dv.ptr_to([byte // 4]),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                    )
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.st.global_.s32(out.ptr_to([lane]), txl.int32(1))
                if marked:
                    if not fragments:
                        txl.cuda.warp_sync()
                    mk.give(launch, 1, owns=(returned, W(out[lane : lane + 1])))
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(base, "uint32"), txl.uint32(32)
            )

    return kernel.func, {"out": np.zeros(32, np.int32)}


@pytest.mark.parametrize("fragments", [False, True])
@pytest.mark.parametrize("marked", [False, True])
@pytest.mark.parametrize("before_fence", [False, True])
@pytest.mark.parametrize("workers,quantum", [(1, 1), (2, 64)])
def test_acquired_completion_can_be_fenced_while_permission_is_returned(
    marked, before_fence, workers, quantum, fragments
):
    f, inputs = case(marked, before_fence, fragments)
    r = (
        check(f, inputs, workers=workers)
        if marked
        else _run_racecheck(f, inputs, max_workers=workers, native_loop_reschedule_quantum=quantum)
    ).to_dict()
    if marked and not before_fence:
        # User, 2026-11-23: the generic rewrite after the tcgen05.cp read (async proxy) needs no proxy fence.
        assert r["verdict"] == "clean" and not any("proxy" in w for w in r["warnings"]), r
        return
    assert r["verdict"] == ("clean" if before_fence else "error"), r
    if not before_fence:
        assert "proxy" in str(r).lower(), r
