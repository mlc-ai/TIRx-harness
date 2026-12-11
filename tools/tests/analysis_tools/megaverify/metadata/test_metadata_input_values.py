import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def _metadata_input(*, dtype="int32", write_at=None, invalid=False):
    @cuda_kernel(warps=1, grid=1)
    def kernel(table: txl.Tensor((4,), dtype), out: txl.Tensor((32,), txl.i32)):
        launcher = mk.link()
        lane = txl.lane_id()
        if write_at == "before":
            with txl.if_(lane == 0), txl.then_():
                with mk.task("change_table", 0):
                    mk.take(launcher, 9, owns=W(table[0:1]))
                    txl.ptx["st.global.s32" if dtype == "int32" else "st.global.s64"](
                        table.ptr_to([0]), txl.cast(1, dtype)
                    )
                    mk.give(launcher, 9, owns=W(table[0:1]))
            txl.cuda.warp_sync()
        item = table[4 if invalid else table[0]]
        with mk.task("output", item):
            mk.take(launcher, item, owns=W(out[lane : lane + 1]))
            txl.ptx.st.global_.s32(out.ptr_to([lane]), txl.int32(7))
            txl.cuda.warp_sync()
            mk.give(launcher, item, owns=W(out[lane : lane + 1]))
        if write_at == "after":
            with txl.if_(lane == 0), txl.then_():
                with mk.task("change_table", 0):
                    mk.take(launcher, 9, owns=W(table[0:1]))
                    txl.ptx["st.global.s32" if dtype == "int32" else "st.global.s64"](
                        table.ptr_to([0]), txl.cast(1, dtype)
                    )
                    mk.give(launcher, 9, owns=W(table[0:1]))

    return kernel.func, {
        "table": np.array([1, 13, 5, 7], dtype=dtype),
        "out": np.zeros(32, np.int32),
    }


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_marker_input_lookup_does_not_create_a_device_load(dtype):
    clean(check(*_metadata_input(dtype=dtype)))


@pytest.mark.parametrize("when", ["before", "after"])
def test_metadata_input_must_be_immutable_for_the_launch(when):
    error(check(*_metadata_input(write_at=when)), r"(readonly|read.only|immutable)")


def test_metadata_input_bounds_are_checked():
    error(check(*_metadata_input(invalid=True)), r"(out.of.bounds|outside|bounds|exceeds)")
