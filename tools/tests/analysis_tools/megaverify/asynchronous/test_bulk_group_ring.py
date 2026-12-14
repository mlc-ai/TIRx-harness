import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def ring(items, *, lag=2):
    @cuda_kernel(warps=1, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((16 * 8,), txl.u32)):
        lane = txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((3, 16), txl.u32, align=128)
        pool.commit()
        launch = mk.link()
        stored = mk.link(mk.contracts.BulkGroup)
        with txl.if_(lane == 0), txl.then_():
            for e in range(items):
                s = e % 3
                with mk.task("store_item", e):
                    mk.take(launch, e, owns=(W(stage[s, :]), W(out[e * 16 : (e + 1) * 16])))
                    for j in range(16):
                        txl.ptx.st.shared.u32(stage.ptr_to([s, j]), txl.uint32(e))
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                        out.ptr_to([e * 16]), stage.ptr_to([s, 0]), txl.uint32(64)
                    )
                    mk.give(stored, 0, owns=(R(stage[s, :]), W(out[e * 16 : (e + 1) * 16])))
                    if e >= lag:
                        mk.take(stored, 0, at=(2, "read"), owns=R(stage[(e - lag) % 3, :]))
                        mk.give(launch, 100 + e, owns=R(stage[(e - lag) % 3, :]))
            with mk.task("drain", 0):
                rest = tuple(R(stage[e % 3, :]) for e in range(max(0, items - lag), items))
                every = (*rest, W(out[0 : items * 16]))
                mk.take(stored, 0, at=(0,), owns=every)
                mk.give(launch, 999, owns=every)

    return kernel.func, {"out": np.zeros(128, np.uint32)}


@pytest.mark.parametrize("items", [2, 5])
def test_a_ring_of_commits_shares_one_group_handoff(items):
    clean(check(*ring(items)))


def test_a_read_wait_cannot_take_a_stage_its_group_still_reads():
    # wait_group.read 2 after item e's commit completes item e - 2, not item e - 1.
    error(check(*ring(5, lag=1)), r"BulkGroup take .* did not execute its wait")
