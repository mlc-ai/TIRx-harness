"""`grid.sync` of a cooperative launch is a launch-wide barrier: every thread's accesses before it are ordered before
every thread's accesses after it (release arrive, acquire resume). Residual bytes shared across clusters are not
modeled, so the exchanges run between the two CTAs of a cluster."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import check, clean, cuda_kernel, error

GRID = 4


def _kernel(*, sync, cooperative=True):
    @cuda_kernel(warps=2, grid=GRID, cluster=(2,), cooperative=cooperative)
    def kernel(buf: txl.Tensor((GRID,), txl.u32)):
        cta = txl.cta_id()
        # Warp 1 of each CTA writes its CTA's word; warp 0 of the other CTA of the cluster updates it after the
        # barrier.
        with txl.if_(txl.And(txl.warp_id() == 1, txl.lane_id() == 0)), txl.then_():
            txl.ptx.st.global_.u32(buf.ptr_to([cta]), txl.cast(cta + 1, "uint32"))
        if sync:
            txl.cuda.grid_sync()
        with txl.if_(txl.And(txl.warp_id() == 0, txl.lane_id() == 0)), txl.then_():
            value = txl.local_scalar("uint32")
            txl.ptx.ld.global_.u32(value, buf.ptr_to([cta ^ 1]))
            txl.ptx.st.global_.u32(buf.ptr_to([cta ^ 1]), value + txl.uint32(1))

    return kernel


def _skipping():
    """CTA 3 runs nothing and exits; the other CTAs meet at the grid barrier, which counts every CTA."""

    @cuda_kernel(warps=2, grid=GRID, cluster=(2,), cooperative=True)
    def kernel(buf: txl.Tensor((GRID,), txl.u32)):
        with txl.if_(txl.cta_id() != 3), txl.then_():
            txl.cuda.grid_sync()

    return kernel


def _check(**kwargs):
    return check(_kernel(**kwargs).func, {"buf": np.zeros(GRID, np.uint32)}, workers=2, num_sm=GRID)


@pytest.mark.parametrize("cooperative", [True, False])
def test_grid_sync_orders_writes_before_another_ctas_accesses(cooperative):
    clean(_check(sync=True, cooperative=cooperative))


def test_without_grid_sync_the_accesses_race():
    error(_check(sync=False), r"unordered")


def test_a_cta_that_skips_grid_sync_hangs_the_others():
    report = check(_skipping().func, {"buf": np.zeros(GRID, np.uint32)}, workers=2, num_sm=GRID)
    assert report.verdict != "clean", report.to_dict()
