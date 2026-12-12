from contextlib import nullcontext

import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.numsim.checkers import _run_racecheck


def case(marked, join):
    @cuda_kernel(warps=4, grid=1, arch="sm_100a")
    def kernel():
        warp, _lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        addr = pool.alloc((1,), txl.i32)
        pool.commit()
        launch = mk.link() if marked else None
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                addr.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar("int32")
        txl.ptx.ld.shared.s32(base, addr.ptr_to([0]))
        with txl.if_(warp == 1), txl.then_():
            txl.cuda.nano_sleep(1000)
        with mk.task("read_own_state", warp) if marked else nullcontext():
            if marked:
                mk.take(launch, warp, owns=W((addr, warp * 32, warp * 32 + 32, 0, 1)))
            value = txl.local_scalar("uint32", init=0)
            address = txl.cast(base + warp * 32 * 65536, "uint32")
            txl.ptx["tcgen05.st.sync.aligned.32x32b.x1.b32"](address, value)
            txl.ptx.tcgen05.wait__st.sync.aligned()
            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x1.b32"](value, address)
            txl.ptx.tcgen05.wait__ld.sync.aligned()
            if marked:
                mk.give(launch, warp, owns=W((addr, warp * 32, warp * 32 + 32, 0, 1)))
        # PTX 9.7.18.6.3: each thread orders its TMEM accesses before the join with tcgen05.fence::before_thread_sync.
        if join:
            txl.ptx.tcgen05.fence__before_thread_sync()
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(base, "uint32"), txl.uint32(32)
            )

    return kernel.func, {}


@pytest.mark.parametrize("marked", [False, True])
@pytest.mark.parametrize("join", [False, True])
@pytest.mark.parametrize("workers,quantum", [(1, 1), (2, 64)])
def test_cp_tmem_deallocation_join(marked, join, workers, quantum):
    f, x = case(marked, join)
    r = (
        check(f, x, workers=workers)
        if marked
        else _run_racecheck(f, x, max_workers=workers, native_loop_reschedule_quantum=quantum)
    ).to_dict()
    assert r["verdict"] == ("clean" if join else "error"), r
