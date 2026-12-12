"""W-tcgen (user, 2026-11-21/23): a Tensor Memory handoff through a real thread synchronization that lacks
``tcgen05.fence::before_thread_sync`` / ``fence::after_thread_sync`` is a warning, not an error. A missing
``tcgen05.wait::st`` is an error; a missing ``tcgen05.wait::ld`` is an error when the TMEM side follows, another thread
is reached through synchronization, or the TMEM is deallocated, and nothing when the same thread only uses the
registers or follows with a pipelined ld -> st (user, 2026-11-23). Without the synchronization it stays an error; so
does a warp whose other lanes reach the elected lane without ``bar.warp.sync``.
"""

import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    W,
    check,
    clean,
    cuda_kernel,
    error,
    init_barriers,
    warning,
)
from tirx_harness import megaverify as mk

UNFENCED = r"accepted: W-tcgen"


def _alloc(address):
    txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
        address.ptr_to([0]), txl.uint32(32)
    )


def _base(address):
    base = txl.local_scalar(txl.u32)
    txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
    return base


def _dealloc(base):
    txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
    txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))


def _store(base):
    txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](base, *(txl.uint32(7) for _ in range(32)))


def _load(base):
    values = txl.alloc_local((32,), txl.u32)
    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](*(values[i] for i in range(32)), base)


def _elected(how):
    """The elected lane: ``txl.cuda.elect_sync()``, or (``"raw"``) the PTX instruction's predicate kept in a local, as
    the cuDNN ports' ``_elected``."""
    if how == "raw":
        lane = txl.local_scalar("uint32")
        pred = txl.local_scalar("uint32")
        txl.ptx.elect_sync(lane, pred, txl.uint32(0xFFFFFFFF))
        return pred == txl.uint32(1)
    return txl.cuda.elect_sync() != txl.uint32(0)


def _round_trip(
    *,
    wait_st=True,
    before_st=True,
    after_ld=True,
    wait_ld=True,
    before_ld=True,
    after_st=True,
    synchronized=True,
    warp_sync=True,
    final_fence=True,
    elect=False,
    one_task=False,
):
    """Warp 0 stores rows 0:32 and hands them to warp 4 (``full``); warp 4 loads them and hands them back
    (``back``); warp 0 stores again, then the CTA deallocates. Each flag drops one fence or wait."""

    @cuda_kernel(warps=5, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        full_bar = txl.MBarrier(pool, 1)
        back_bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((full_bar, 1), (back_bar, 1))
        with txl.if_(warp == 0), txl.then_():
            _alloc(address)
        txl.cuda.cta_sync()
        base = _base(address)
        launcher = mk.link()
        full = mk.link(mk.contracts.Mbarrier, full_bar)
        back = mk.link(mk.contracts.Mbarrier, back_bar)
        rows = W((address, 0, 32, 0, 32))
        with txl.if_(warp == 0), txl.then_(), mk.task("pair" if one_task else "store"):
            mk.take(launcher, 0, owns=rows)
            _store(base)
            if wait_st:
                txl.ptx["tcgen05.wait::st.sync.aligned"]()
            if before_st:
                txl.ptx.tcgen05.fence__before_thread_sync()
            if warp_sync:
                txl.cuda.warp_sync()
            with txl.if_(_elected(elect) if elect else lane == 0), txl.then_():
                mk.give(full, 0, at=(0, 0), owns=rows)
            mk.take(back, 0, at=(0, 0), owns=rows)
            if after_st:
                txl.ptx.tcgen05.fence__after_thread_sync()
            _store(base)
            txl.ptx["tcgen05.wait::st.sync.aligned"]()
            mk.give(launcher, 1, owns=rows)
        with txl.if_(warp == 4), txl.then_(), mk.task("pair" if one_task else "load"):
            if synchronized:
                mk.take(full, 0, at=(0, 0), owns=rows)
            if after_ld:
                txl.ptx.tcgen05.fence__after_thread_sync()
            _load(base)
            if wait_ld:
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
            if before_ld:
                txl.ptx.tcgen05.fence__before_thread_sync()
            txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                mk.give(back, 0, at=(0, 0), owns=rows)
        if final_fence:
            txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            _dealloc(base)

    return kernel.func


def _dealloc_after_load(*, wait_ld=True, before_ld=True):
    """Warp 4 loads rows it took and the CTA deallocates after a CTA barrier."""

    @cuda_kernel(warps=5, grid=1, arch="sm_100a")
    def kernel():
        warp = txl.warp_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        pool.commit()
        with txl.if_(warp == 0), txl.then_():
            _alloc(address)
        txl.cuda.cta_sync()
        base = _base(address)
        launcher = mk.link()
        rows = W((address, 0, 32, 0, 32))
        with txl.if_(warp == 4), txl.then_(), mk.task("load"):
            mk.take(launcher, 0, owns=rows)
            _load(base)
            if wait_ld:
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
            if before_ld:
                txl.ptx.tcgen05.fence__before_thread_sync()
            mk.give(launcher, 1, owns=rows)
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            _dealloc(base)

    return kernel.func


def _dealloc_after_store(*, wait_st=True, before_st=True):
    """Warp 4 stores rows it took and the CTA deallocates after a CTA barrier."""

    @cuda_kernel(warps=5, grid=1, arch="sm_100a")
    def kernel():
        warp = txl.warp_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        pool.commit()
        with txl.if_(warp == 0), txl.then_():
            _alloc(address)
        txl.cuda.cta_sync()
        base = _base(address)
        launcher = mk.link()
        rows = W((address, 0, 32, 0, 32))
        with txl.if_(warp == 4), txl.then_(), mk.task("store"):
            mk.take(launcher, 0, owns=rows)
            _store(base)
            if wait_st:
                txl.ptx["tcgen05.wait::st.sync.aligned"]()
            if before_st:
                txl.ptx.tcgen05.fence__before_thread_sync()
            mk.give(launcher, 1, owns=rows)
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            _dealloc(base)

    return kernel.func


def _clean_without_warnings(report):
    clean(report)
    assert not report.warnings, report.warnings


def test_every_fence_and_wait_is_clean_without_warnings():
    _clean_without_warnings(check(_round_trip()))


def test_missing_after_thread_sync_fence_is_a_warning():
    warning(check(_round_trip(after_ld=False)), UNFENCED)


def test_missing_after_thread_sync_fence_before_an_overwrite_is_a_warning():
    warning(check(_round_trip(after_st=False)), UNFENCED)


def test_missing_before_thread_sync_fence_is_a_warning():
    warning(check(_round_trip(before_st=False)), UNFENCED)


def test_missing_before_thread_sync_fence_of_a_load_is_a_warning():
    warning(check(_round_trip(before_ld=False)), UNFENCED)


def test_missing_wait_st_is_an_error():
    error(check(_round_trip(wait_st=False)), r"tcgen05\.st")


def test_missing_wait_ld_is_an_error():
    # User, 2026-11-23: the load's TMEM reaches another thread through the synchronization.
    error(check(_round_trip(wait_ld=False)), r"tcgen05\.ld")


def test_no_synchronization_stays_an_error():
    error(check(_round_trip(synchronized=False)), r".")


def test_other_lanes_reaching_the_arriving_lane_without_bar_warp_sync_stay_an_error():
    error(check(_round_trip(warp_sync=False)), r".")


@pytest.mark.parametrize("elect", [True, "raw"])
def test_an_elected_lane_releasing_for_its_warp_without_bar_warp_sync_is_an_error(elect):
    # User, 2026-11-23: the other lanes' work does not reach the elected lane's release without bar.warp.sync.
    error(check(_round_trip(warp_sync=False, elect=elect)), r".")


def test_an_elected_lane_with_bar_warp_sync_is_clean_without_warnings():
    _clean_without_warnings(check(_round_trip(elect=True)))


def test_dealloc_after_a_fenced_waited_load_is_clean_without_warnings():
    _clean_without_warnings(check(_dealloc_after_load()))


def test_dealloc_after_a_load_without_wait_ld_is_an_error():
    error(check(_dealloc_after_load(wait_ld=False)), r"Tensor Memory lifetime")


def test_dealloc_after_a_load_without_its_fence_is_a_warning():
    warning(check(_dealloc_after_load(before_ld=False)), UNFENCED)


def test_dealloc_after_a_waited_store_without_its_fence_is_a_warning():
    warning(check(_dealloc_after_store(before_st=False)), UNFENCED)


def test_dealloc_after_a_store_without_wait_st_is_an_error():
    error(check(_dealloc_after_store(wait_st=False)), r"Tensor Memory lifetime")


def test_links_inside_one_task_are_an_error():
    # Warp 0 takes back on `back` the rows its own instance gave on `full` (decomposition.md §1.3); the fences and
    # waits of the round trip are the tests above, with the two warps in two Tasks.
    error(
        check(_round_trip(one_task=True)),
        r"a give and its take belong to different Tile occurrences",
    )


def _register_use_without_wait(*, then_store):
    """Warp 4 loads rows it took and uses the registers (a global store) with no wait::ld; with ``then_store`` it
    then stores the same columns (ld -> st, pipelined in one warp). Its later load's wait::ld completes both
    before the release and the deallocation."""

    @cuda_kernel(warps=5, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((32,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        pool.commit()
        with txl.if_(warp == 0), txl.then_():
            _alloc(address)
        txl.cuda.cta_sync()
        base = _base(address)
        launcher = mk.link()
        rows = W((address, 0, 32, 0, 32))
        with txl.if_(warp == 4), txl.then_(), mk.task("load"):
            mk.take(launcher, 0, owns=(rows, W(out[:])))
            values = txl.alloc_local((32,), txl.u32)
            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](*(values[i] for i in range(32)), base)
            txl.ptx.st.global_.u32(out.ptr_to([lane]), values[0])
            if then_store:
                _store(base)
                txl.ptx["tcgen05.wait::st.sync.aligned"]()
            _load(base)
            txl.ptx["tcgen05.wait::ld.sync.aligned"]()
            txl.ptx.tcgen05.fence__before_thread_sync()
            txl.cuda.warp_sync()
            mk.give(launcher, 1, owns=(rows, W(out[:])))
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            _dealloc(base)

    return kernel.func


@pytest.mark.parametrize("then_store", [False, True])
def test_same_thread_register_use_needs_no_wait_ld(then_store):
    import numpy as np

    _clean_without_warnings(
        check(_register_use_without_wait(then_store=then_store), {"out": np.zeros(32, np.uint32)})
    )
