import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check


def mixed_alias(*, canonical=False, missing_alias=False, returned_alias=False, access=0):
    @cuda_kernel(warps=1, grid=1)
    def kernel():
        pool = txl.smem_pool()
        arena = pool.alloc((16,), txl.i32)
        pool.commit()
        alias = txl.decl_tensor((8,), txl.i32, data=arena.data, scope="shared")
        launch = mk.link()
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with mk.task("mixed_physical_alias", 0):
                left = mk.permission.W(arena[0:8]) if canonical else mk.permission.W(alias[:])
                right = mk.permission.W(arena[8:16])
                if not missing_alias:
                    mk.take(launch, 0, owns=left)
                mk.take(launch, 1, owns=right)
                if returned_alias:
                    mk.give(launch, 0, owns=left)
                txl.ptx.st.shared.s32(arena.ptr_to([access]), txl.int32(7))
                if not missing_alias and not returned_alias:
                    mk.give(launch, 0, owns=left)
                mk.give(launch, 1, owns=right)

    return kernel.func


@pytest.mark.parametrize("canonical", [False, True])
def test_mixed_physical_alias_is_usable(canonical):
    report = check(mixed_alias(canonical=canonical), max_workers=1).to_dict()
    assert report["verdict"] == "clean", report


@pytest.mark.parametrize(
    "change", [dict(missing_alias=True), dict(returned_alias=True), dict(access=16)]
)
def test_mixed_physical_alias_still_requires_exact_live_permission(change):
    report = check(mixed_alias(**change), max_workers=1).to_dict()
    assert report["verdict"] == "error", report
