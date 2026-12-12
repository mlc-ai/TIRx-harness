"""W-tcgen inside one Task (user, 2026-11-22): the warning holds on every path that orders tcgen05 accesses, the
accesses of one Task instance included. A missing ``tcgen05.wait::st`` stays an error."""

import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel, error, warning
from tests.analysis_tools.megaverify.tcgen.test_tcgen_unfenced_warnings import (
    _alloc,
    _base,
    _dealloc,
    _load,
    _store,
)
from tirx_harness import megaverify as mk

UNFENCED = r"accepted: W-tcgen"


def _in_one_task(
    *, wait_st=True, before_st=True, after_ld=True, wait_ld=True, before_ld=True, after_st=True
):
    """As ``_round_trip``, but warp 0's stores and warp 4's loads are one Task instance: the handoffs are named-barrier
    arrive/sync pairs inside it (an mbarrier inside a Task is a link's, M-link)."""

    @cuda_kernel(warps=5, grid=1, arch="sm_100a")
    def kernel():
        warp, _lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        pool.commit()
        with txl.if_(warp == 0), txl.then_():
            _alloc(address)
        txl.cuda.cta_sync()
        base = _base(address)
        launcher = mk.link()
        rows = W((address, 0, 32, 0, 32))
        with txl.if_(warp == 0), txl.then_(), mk.task("pair"):
            mk.take(launcher, 0, owns=rows)
            _store(base)
            if wait_st:
                txl.ptx["tcgen05.wait::st.sync.aligned"]()
            if before_st:
                txl.ptx.tcgen05.fence__before_thread_sync()
            txl.ptx.bar.arrive(txl.uint32(1), txl.uint32(64))
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(64))
            if after_st:
                txl.ptx.tcgen05.fence__after_thread_sync()
            _store(base)
            txl.ptx["tcgen05.wait::st.sync.aligned"]()
            mk.give(launcher, 1, owns=rows)
        with txl.if_(warp == 4), txl.then_(), mk.task("pair"):
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
            if after_ld:
                txl.ptx.tcgen05.fence__after_thread_sync()
            _load(base)
            if wait_ld:
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
            if before_ld:
                txl.ptx.tcgen05.fence__before_thread_sync()
            txl.ptx.bar.arrive(txl.uint32(2), txl.uint32(64))
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            _dealloc(base)

    return kernel.func


def test_in_task_every_fence_and_wait_is_clean():
    report = check(_in_one_task())
    clean(report)
    assert not report.warnings, report.warnings


@pytest.mark.parametrize("dropped", ["before_st", "after_ld", "before_ld", "after_st"])
def test_in_task_missing_fence_is_a_warning(dropped):
    warning(check(_in_one_task(**{dropped: False})), UNFENCED)


@pytest.mark.parametrize("dropped", ["wait_st", "wait_ld"])
def test_in_task_missing_wait_is_an_error(dropped):
    # User, 2026-11-23: a missing wait::st, and a missing wait::ld before the TMEM reaches another thread, are errors.
    error(check(_in_one_task(**{dropped: False})), r"unordered")
