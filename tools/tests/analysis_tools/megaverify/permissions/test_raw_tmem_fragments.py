import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def _raw_columns(
    width=32,
    read_only=False,
    *,
    rows=False,
    wrong_rows=False,
    split_column_claim=False,
    arch="sm_100a",
    column=0,
):
    @cuda_kernel(warps=4, grid=1, arch=arch)
    def kernel():
        smem = txl.smem_pool()
        address = smem.alloc((1,), txl.i32, align=4)
        warp = txl.warp_id()
        with txl.if_(warp == 0), txl.then_():
            exclusive = "exclusive." if column else ""
            txl.ptx[f"tcgen05.alloc.{exclusive}cta_group::1.sync.aligned.shared::cta.b32"](
                txl.address_of(address[0]), txl.uint32(576 if column else 32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar("int32")
        txl.ptx.ld.volatile.shared.s32(base, txl.address_of(address[0]))
        launcher = mk.link()
        first_row = ((warp + 1) % 4 if wrong_rows else warp) * 32
        columns = (R if read_only else W)((address, column, column + width))
        rectangle = (
            (R if read_only else W)((address, first_row, first_row + 32, column, column + width))
            if rows
            else columns
        )
        with mk.task("raw_columns", 0 if split_column_claim or not rows else warp):
            mk.take(launcher, 0, owns=columns if split_column_claim else rectangle)
            pointer = txl.cast(base + column + ((warp * 32) << 16), "uint32")
            txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                pointer, *(txl.uint32(7) for _ in range(32))
            )
            txl.ptx["tcgen05.wait::st.sync.aligned"]()
            if not rows or split_column_claim:
                txl.cuda.cta_sync()
            mk.give(launcher, 0, owns=rectangle)
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx.tcgen05.fence__after_thread_sync()
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            exclusive = "exclusive." if column else ""
            txl.ptx[f"tcgen05.dealloc.{exclusive}cta_group::1.sync.aligned.b32"](
                txl.cast(base, "uint32"), txl.uint32(576 if column else 32)
            )

    return kernel.func


@pytest.mark.parametrize("arch", ["sm_100a", "sm_107a"])
def test_raw_tmem_fragment_has_physical_attribution(arch):
    clean(check(_raw_columns(arch=arch)))


@pytest.mark.parametrize("width,read_only", [(16, False), (32, True)])
@pytest.mark.parametrize("arch", ["sm_100a", "sm_107a"])
def test_raw_tmem_fragment_rejects_outside_or_wrong_access(width, read_only, arch):
    error(check(_raw_columns(width, read_only, arch=arch)), r"no permission|no declared permission")


@pytest.mark.parametrize("arch", ["sm_100a", "sm_107a"])
def test_independent_tmem_rows_can_return_without_peer_barrier(arch):
    clean(check(_raw_columns(rows=True, arch=arch)))


@pytest.mark.parametrize("arch", ["sm_100a", "sm_107a"])
def test_tmem_column_claim_can_return_as_exact_row_rectangles(arch):
    clean(check(_raw_columns(rows=True, split_column_claim=True, arch=arch)))


@pytest.mark.parametrize("arch", ["sm_100a", "sm_107a"])
def test_raw_tmem_rows_reject_access_to_another_warps_rows(arch):
    error(
        check(_raw_columns(rows=True, wrong_rows=True, arch=arch)),
        r"no permission|no declared permission",
    )


def test_sm107_high_columns_use_the_architectures_real_capacity():
    clean(check(_raw_columns(rows=True, arch="sm_107a", column=544)))


@pytest.mark.parametrize("width", [16, 64])
def test_sm107_high_columns_still_enforce_permission_and_backing_bounds(width):
    error(
        check(_raw_columns(width, rows=True, arch="sm_107a", column=544)),
        r"no permission|no declared permission|outside",
    )
