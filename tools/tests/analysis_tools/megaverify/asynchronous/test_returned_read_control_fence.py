"""A post-return proxy fence must follow the real synchronization path."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, aligned_copy, cuda_kernel, init_barriers
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check


def case(
    fence=True, late_control=True, early=False, wrong_scope=False, one_lane=False, other_warp=False
):
    # late_control='after': the reuser takes the control handoff only after its copy. other_warp: a warp that never
    # read the stage fences and releases the control handoff.
    @cuda_kernel(warps=3 if other_warp else 2, grid=1, arch="sm_100a")
    def kernel(inp: txl.Tensor((32,), txl.u32), out: txl.Tensor((32,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((32,), txl.u32, align=128)
        empty = txl.MBarrier(pool, 1)
        control = txl.MBarrier(pool, 1)
        full = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((empty, 32), (control, 32), (full, 1))
        launch = mk.link()
        eb = mk.link(mk.contracts.Mbarrier, empty)
        cb = mk.link(mk.contracts.Mbarrier, control)
        fb = mk.link(mk.contracts.Mbarrier, full)
        joined = mk.link(mk.contracts.NamedBarrier, count=64, rendezvous=True)
        with txl.if_(warp == 0), txl.then_():
            with mk.task("initialize", 0):
                mk.take(launch, 0, owns=W(stage[lane : lane + 1]))
                txl.ptx.st.shared.u32(stage.ptr_to([lane]), txl.uint32(7))
                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(joined, 0, at=(1,), owns=W(stage[lane : lane + 1]))
            # Each join's give and take in different Tile occurrences.
            with mk.task("initialize_join", 0):
                mk.take(joined, 0, at=(1,), owns=())
        with txl.if_(warp == 1), txl.then_():
            with mk.task("read_arrive", 0):
                mk.give(joined, 0, at=(1,), owns=())
            with mk.task("read_then_return", 0):
                mk.take(joined, 0, at=(1,), owns=R(stage[lane : lane + 1]))
                if early:
                    txl.ptx.fence.proxy.async_.shared__cta()
                v = txl.local_scalar(txl.u32)
                txl.ptx.ld.shared.u32(v, stage.ptr_to([lane]))
                mk.give(eb, 0, at=(0, 0), owns=R(stage[lane : lane + 1]))
            with mk.task("store_out", lane):
                mk.take(launch, 1, owns=W(out[lane : lane + 1]))
                txl.ptx.st.global_.u32(out.ptr_to([lane]), v)
                mk.give(launch, 1, owns=W(out[lane : lane + 1]))
        with txl.if_(warp == (2 if other_warp else 1)), txl.then_():
            with mk.task("later_control", 0):
                if fence:
                    if wrong_scope:
                        txl.ptx.fence.proxy.async_.global_()
                    elif one_lane:
                        with txl.if_(lane == 0), txl.then_():
                            txl.ptx.fence.proxy.async_.shared__cta()
                    else:
                        txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(cb, 0, at=(0, 0), owns=())
        with txl.if_(warp == 0), txl.then_():
            with mk.task("reuse_after_later_acquire", 0):
                if late_control is True:
                    mk.take(cb, 0, at=(0, 0), owns=())
                mk.take(eb, 0, at=(0, 0), owns=W(stage[:]))
                mk.take(launch, 2, owns=R(inp[:]))
                with txl.if_(lane == 0), txl.then_():
                    mk.give(fb, 0, at=(0, 0), completion="target", tx=128, owns=())
                    txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                        stage.ptr_to([0]), inp.ptr_to([0]), txl.uint32(128), full.ptr_to([0])
                    )
                txl.cuda.warp_sync()
                mk.give(fb, 0, at=(0, 0), completion="target", owns=(W(stage[:]), R(inp[:])))
            with mk.task("reuse_done", 0):
                mk.take(fb, 0, at=(0, 0), owns=(W(stage[:]), R(inp[:])))
                if late_control == "after":
                    mk.take(cb, 0, at=(0, 0), owns=())
                mk.give(launch, 2, owns=(W(stage[:]), R(inp[:])))
        txl.cuda.cta_sync()

    return kernel.func, {
        "inp": aligned_copy(np.arange(32, dtype=np.uint32)),
        "out": np.zeros(32, np.uint32),
    }


@pytest.mark.parametrize(
    "options,clean",
    [
        ({}, True),
        ({"fence": False}, False),
        ({"late_control": False}, False),
        ({"fence": False, "early": True}, False),
        ({"wrong_scope": True}, False),
        ({"one_lane": True}, False),
        ({"late_control": "after"}, False),
        ({"other_warp": True}, False),
    ],
)
def test_returned_read_later_fence(options, clean):
    f, x = case(**options)
    r = check(f, x, max_workers=1).to_dict()
    if clean:
        assert r["verdict"] == "clean", r
    else:
        assert r["verdict"] == "error", r
        assert "proxy" in str(r.get("errors", [])), r
