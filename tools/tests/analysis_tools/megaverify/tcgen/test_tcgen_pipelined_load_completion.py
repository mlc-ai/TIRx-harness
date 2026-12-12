"""PTX 9.4 pairing 13: same-warp LD -> ST -> actual wait::st.

https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-pipelined-instructions
A store completion retires only the loads ordered before that actual store.
Register use and peer-warp waits confer no completion evidence.
"""

import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.fixtures.tcgen_access import (
    _tcgen_load_16x256x8 as ld,
)
from tests.analysis_tools.megaverify.fixtures.tcgen_access import (
    _tcgen_store_16x256x8 as st,
)
from tests.analysis_tools.megaverify.fixtures.tcgen_access import (
    _tcgen_wait_load as wait_ld,
)
from tests.analysis_tools.megaverify.fixtures.tcgen_access import (
    _tcgen_wait_store as wait_st,
)
from tests.analysis_tools.megaverify.support import (
    W,
    check,
    clean,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megaverify as mk


def case(
    wait=True, explicit_load_wait=False, store=True, load_after_store=False, consumer_wait=False
):
    @cuda_kernel(warps=8, grid=1, arch="sm_100a")
    def kernel():
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.i32, align=4)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        warp = txl.warp_id()
        launch = mk.link()
        done = mk.link(mk.contracts.Mbarrier, bar)
        init_barriers((bar, 128))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(64)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar("int32")
        txl.ptx.ld.volatile.shared.s32(base, address.ptr_to([0]))
        row = (warp % 4) * 32
        with txl.if_(warp < 4), txl.then_():
            with mk.task("initialize", warp):
                mk.take(launch, 0, owns=W((address, row, row + 32, 0, 64)))
                for sub in range(2):
                    st(base + ((row + sub * 16) << 16), [txl.float32(1) for _ in range(32)])
                wait_st()
                mk.give(launch, 0, owns=W((address, row, row + 32, 0, 64)))
            with mk.task("same_warp_rescale", 0):
                mk.take(launch, 1, owns=W((address, row, row + 32, 0, 64)))
                for sub in range(2):
                    p = base + ((row + sub * 16) << 16)
                    if load_after_store and store:
                        st(p, [txl.float32(2) for _ in range(32)])
                    values = ld(p)
                    if store and not load_after_store:
                        st(p, [values[i] * txl.float32(2) for i in range(32)])
                if wait:
                    wait_st()
                if explicit_load_wait:
                    wait_ld()
                txl.ptx.tcgen05.fence__before_thread_sync()
                mk.give(done, 0, at=(0, 0), owns=W((address, row, row + 32, 0, 64)))
        with txl.if_(warp >= 4), txl.then_():
            with mk.task("overwrite_other_warps", 0):
                if consumer_wait:
                    wait_st()
                mk.take(done, 0, at=(0, 0), owns=W((address, 0, 64)))
                txl.ptx.tcgen05.fence__after_thread_sync()
                for sub in range(2):
                    st(base + ((row + sub * 16) << 16), [txl.float32(3) for _ in range(32)])
                wait_st()
                mk.give(launch, 2, owns=W((address, row, row + 32, 0, 64)))
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(base, "uint32"), txl.uint32(64)
            )

    return kernel.func


@pytest.mark.parametrize("workers", [1, 2])
def test_load_wait_retires_its_pipelined_loads(workers):
    # tcgen05.wait::st completes stores only: the loads need their own wait::ld (PTX 9.7.18.6.4.5).
    clean(check(case(explicit_load_wait=True), workers=workers))


@pytest.mark.parametrize("fault", ["no_store", "no_wait", "load_after_store", "peer_wait"])
def test_unrelated_or_missing_store_completion_cannot_retire_loads(fault):
    report = check(
        case(
            wait=fault not in ("no_wait", "peer_wait"),
            store=fault != "no_store",
            load_after_store=fault == "load_after_store",
            consumer_wait=fault == "peer_wait",
        ),
        workers=2,
    )
    error(report, r"unordered (read|write)/write on tmem")
