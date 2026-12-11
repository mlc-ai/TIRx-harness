import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel
from tirx_harness import megaverify as mk


def test_specialized_cast_multidimensional_scope_extent():
    @cuda_kernel(warps=1, grid=lambda params: txl.cast(params["rows"], "int32") * 2, check_ir=False)
    def kernel(out: txl.Tensor((6,), txl.i32), rows: txl.i64):
        cta = txl.cta_id()
        row, col = cta % txl.cast(rows, "int32"), cta // txl.cast(rows, "int32")
        lane = txl.lane_id()
        launcher = mk.link()
        with txl.if_(lane == 0), txl.then_():
            item = row * 2 + col
            with mk.task("write", item):
                mk.take(launcher, item, owns=W(out[item : item + 1]))
                txl.ptx.st.global_.s32(out.ptr_to([item]), item)
                mk.give(launcher, item, owns=W(out[item : item + 1]))

    clean(check(kernel.func, {"out": np.zeros(6, np.int32), "rows": 3}))


def test_empty_shared_pool_is_a_valid_zero_byte_backing():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(out: txl.Tensor((32,), txl.i32)):
        _pool = txl.smem_pool()
        lane = txl.lane_id()
        launcher = mk.link()
        with mk.task("write", lane):
            mk.take(launcher, lane, owns=W(out[lane : lane + 1]))
            txl.ptx.st.global_.s32(out.ptr_to([lane]), lane)
            mk.give(launcher, lane, owns=W(out[lane : lane + 1]))

    clean(check(kernel.func, {"out": np.zeros(32, np.int32)}))
