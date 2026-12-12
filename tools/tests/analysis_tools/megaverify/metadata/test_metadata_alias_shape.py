import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def _alias(*, rows=32, row_offset=0, element_offset=0):
    @cuda_kernel(warps=1, grid=1)
    def kernel(output: txl.Tensor((64, 4), txl.i32), counts: txl.Tensor((1,), txl.i32)):
        lane = txl.lane_id()
        count = txl.local_scalar(txl.i32)
        launch = mk.link()
        with mk.task("read_shape", lane):
            mk.take(launch, lane, owns=R(counts[0:1]))
            txl.ptx.ld.global_.s32(count, counts.ptr_to([0]))
            mk.give(launch, lane, owns=R(counts[0:1]))
        view = txl.decl_tensor(
            (count, 4),
            txl.i32,
            data=txl.ptr_byte_offset(output.data, element_offset * 4, ty=output.data.ty),
        )
        row = lane + row_offset
        with mk.task("write_row", lane):
            owns = W(view[row : row + 1, 0:4])
            mk.take(launch, lane, owns=owns)
            txl.ptx.st.global_.s32(output.ptr_to([row + element_offset // 4, 0]), lane)
            mk.give(launch, lane, owns=owns)

    return kernel.func, {
        "output": np.zeros((64, 4), np.int32),
        "counts": np.array([rows], np.int32),
    }


@pytest.mark.parametrize("element_offset", [0, 64])
def test_metadata_alias_outer_extent_is_evaluated_in_device_context(element_offset):
    clean(check(*_alias(element_offset=element_offset)))


def test_metadata_alias_does_not_expand_its_logical_bounds():
    error(check(*_alias(rows=16)), r"(bounds|outside|exceed|range)")


def test_metadata_alias_may_reach_the_end_of_the_underlying_allocation():
    clean(check(*_alias(rows=64, row_offset=32)))


def test_metadata_alias_does_not_expand_the_underlying_allocation():
    error(check(*_alias(rows=96, row_offset=64)), r"(bounds|outside|exceed|range)")
