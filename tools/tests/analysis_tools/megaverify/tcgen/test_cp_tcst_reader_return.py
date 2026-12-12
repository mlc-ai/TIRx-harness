from contextlib import nullcontext

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    W,
    aligned_copy,
    check,
    cuda_kernel,
    init_barriers,
)
from tirx_harness import megaverify as mk
from tirx_harness.numsim.checkers import _run_racecheck


def case(marked, join, fence=False, bulk=False):
    @cuda_kernel(warps=4, grid=1, arch="sm_100a")
    def kernel(inp: txl.Tensor((32,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        slot = pool.alloc((32,), txl.u32)
        addr = pool.alloc((1,), txl.i32)
        ready = txl.TMABar(pool, 1)
        free = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((ready, 1), (free, 1))
        launch = mk.link() if marked else None
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                addr.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar("int32")
        txl.ptx.ld.shared.s32(base, addr.ptr_to([0]))
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with txl.serial(4) as item:
                free.wait(0, (item + 1) % 2)
                if bulk:
                    ready.arrive(0, tx_count=128)
                    txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                        slot.ptr_to([0]), inp.ptr_to([0]), txl.uint32(128), ready.ptr_to([0])
                    )
                else:
                    for i in range(32):
                        txl.ptx.st.shared.u32(slot.ptr_to([i]), txl.cast(item, "uint32"))
                    ready.arrive(0)
        with txl.if_(warp == 0), txl.then_():
            with txl.serial(4) as item:
                ready.wait(0, item % 2)
                value = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(value, slot.ptr_to([lane]))
                with mk.task("stage_read_value", item) if marked else nullcontext():
                    if marked:
                        mk.take(launch, item, owns=W((addr, 0, 32, 0, 1)))
                    txl.ptx["tcgen05.st.sync.aligned.32x32b.x1.b32"](
                        txl.cast(base, "uint32"), value
                    )
                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    if marked:
                        mk.give(launch, item, owns=W((addr, 0, 32, 0, 1)))
                if fence:
                    txl.ptx.fence.proxy.async_.shared__cta()
                if join:
                    txl.cuda.warp_sync()
                with txl.if_(lane == 0), txl.then_():
                    free.arrive(0)
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(base, "uint32"), txl.uint32(32)
            )

    return kernel.func, {"inp": aligned_copy(np.arange(32, dtype=np.uint32))}


@pytest.mark.parametrize("marked", [False, True])
@pytest.mark.parametrize("workers,quantum", [(1, 1), (2, 64)])
@pytest.mark.parametrize(
    "bulk,join,fence,okay",
    [
        (False, False, False, False),
        (False, True, False, True),
        (True, True, False, False),
        (True, False, True, False),
        (True, True, True, True),
    ],
)
def test_cp_tcst_reader_return(marked, workers, quantum, bulk, join, fence, okay):
    f, x = case(marked, join, fence, bulk)
    r = (
        check(f, x, workers=workers)
        if marked
        else _run_racecheck(f, x, max_workers=workers, native_loop_reschedule_quantum=quantum)
    ).to_dict()
    assert r["verdict"] == ("clean" if okay else "error"), r
