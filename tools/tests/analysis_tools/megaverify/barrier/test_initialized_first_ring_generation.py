import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel, init_barriers
from tirx_harness import megaverify as mk


def initialized_ring(*, join=True, omit_return=False):
    @cuda_kernel(warps=2, grid=1)
    def kernel(out: txl.Tensor((32,), txl.i32)):
        thread, warp, lane = txl.thread_id(), txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((64,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 32))
        launch = mk.link()
        ring = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(thread == 0), txl.then_():
            mk.give(ring, 0, at=(0,), owns=(), completion="init")
        initialized = mk.link(mk.contracts.NamedBarrier, count=64, rendezvous=True)
        with mk.task("initialize_cells", thread):
            own = W(data[thread : thread + 1])
            mk.take(launch, thread, owns=own)
            txl.ptx.st.shared.s32(data.ptr_to([thread]), thread)
            if join:
                mk.give(initialized, 0, at=(0,), owns=own)
            else:
                mk.give(launch, thread, owns=own)
        if join:
            # The join's take opens the next Task (a give and its take belong to different Tile occurrences).
            with mk.task("initialize_join", thread):
                updated = W(data[lane + 32 : lane + 32 + txl.if_then_else(warp == 0, 1, 0)])
                mk.take(initialized, 0, at=(0,), owns=updated)
                mk.give(launch, thread, owns=updated)
        with txl.if_(warp == 0), txl.then_():
            with txl.serial(3) as generation:
                cell = lane + 32
                own = W(data[cell : cell + 1])
                with mk.task("update_ring_cell", (generation, lane)):
                    mk.take(
                        ring,
                        0,
                        at=(0, (generation + 1) % 2),
                        owns=W(data[cell : cell + txl.if_then_else(generation == 0, 0, 1)]),
                    )
                    with txl.if_(generation == 0), txl.then_():
                        mk.take(launch, lane, owns=own)
                    value = txl.local_scalar(txl.i32)
                    txl.ptx.ld.shared.s32(value, data.ptr_to([cell]))
                    txl.ptx.st.shared.s32(data.ptr_to([cell]), value + 1)
                    with txl.if_(generation < 2), txl.then_():
                        width = (
                            txl.if_then_else((generation == 1) & (lane == 31), 0, 1)
                            if omit_return
                            else 1
                        )
                        mk.give(ring, 0, at=(0,), owns=W(data[cell : cell + width]))
                    with txl.if_(generation == 2), txl.then_():
                        mk.take(launch, lane, owns=W(out[lane : lane + 1]))
                        txl.ptx.st.global_.s32(out.ptr_to([lane]), value + 1)
                        mk.give(launch, lane, owns=(own, W(out[lane : lane + 1])))

    return kernel.func, {"out": np.zeros(32, np.int32)}


def test_first_generation_preserves_initialized_storage_history():
    clean(check(*initialized_ring()))


@pytest.mark.parametrize("options", [{"join": False}, {"omit_return": True}])
def test_first_or_later_generation_cannot_discard_a_writer(options):
    report = check(*initialized_ring(**options))
    assert report.verdict == "error", report.to_dict()
    text = str(report.errors)
    assert any(
        word in text
        for word in (
            "ordered",
            "NoVoucher",
            "unreturned",
            "live shares",
            "released",
            "W needs every share",
        )
    ), text
