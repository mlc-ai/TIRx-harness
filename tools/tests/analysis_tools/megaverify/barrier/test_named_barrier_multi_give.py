import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel
from tirx_harness import megaverify as mk


def two_holders(fault=None):
    @cuda_kernel(warps=2, grid=1)
    def kernel(out: txl.Tensor((64,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        a = pool.alloc((32,), txl.i32)
        b = pool.alloc((32,), txl.i32)
        pool.commit()
        launch = mk.link()
        joint = mk.link(mk.contracts.NamedBarrier, count=64, rendezvous=True)
        with txl.if_(warp == 0), txl.then_():
            with mk.task("write_a", 0):
                mk.take(launch, 0, owns=W(a[:]))
                txl.ptx.st.shared.s32(a.ptr_to([lane]), lane + 1)
            with mk.task("write_b", 0):
                mk.take(launch, 1, owns=W(b[:]))
                txl.ptx.st.shared.s32(b.ptr_to([lane]), lane + 2)
            with mk.task("write_a", 0):
                mk.give(joint, 0, at=(1,), owns=W(a[:]))
            with mk.task("write_b", 0):
                if fault != "missing_give":
                    mk.give(joint, 0, at=(1,), owns=W(b[:]))
            with mk.task("write_join", 0):
                mk.take(joint, 0, at=(1,), owns=())
                if fault == "write_after_give":
                    txl.ptx.st.shared.s32(b.ptr_to([lane]), -1)
        with txl.if_(warp == 1), txl.then_():
            # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
            # belong to different Tile occurrences).
            with mk.task("read_arrive", 0):
                mk.give(joint, 0, at=(1,), owns=())
            with mk.task("read", 0):
                mk.take(joint, 0, at=(1,), owns=(W(a[:]), W(b[:])))
                mk.take(launch, 2, owns=W(out[:]))
                value = txl.local_scalar(txl.i32)
                txl.ptx.ld.shared.s32(value, a.ptr_to([lane]))
                txl.ptx.st.global_.s32(out.ptr_to([lane]), value)
                txl.ptx.ld.shared.s32(value, b.ptr_to([lane]))
                txl.ptx.st.global_.s32(out.ptr_to([32 + lane]), value)
                txl.cuda.warp_sync()
                mk.give(launch, 0, owns=(W(a[:]), W(b[:]), W(out[:])))

    return kernel.func, {"out": np.zeros(64, np.int32)}


def test_gives_from_two_occurrences_publish_at_one_arrival():
    clean(check(*two_holders()))


@pytest.mark.parametrize("fault", ["missing_give", "write_after_give"])
def test_merged_gives_keep_their_obligations(fault):
    report = check(*two_holders(fault=fault))
    assert report.verdict == "error", report.to_dict()
