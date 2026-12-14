import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, check, clean, cuda_kernel
from tirx_harness import megaverify as mk


def test_checker_accepts_a_scalar_shaped_internal_view():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def scalar_view(x: txl.Tensor((txl.int64(),), txl.i32), rows: txl.i32, columns: txl.i32):
        launcher = mk.link()
        matrix = txl.decl_tensor((rows, columns), txl.i32, data=x.data)
        with mk.task("view"):
            mk.take(launcher, 0, owns=R(matrix))
            value = txl.local_scalar(txl.i32)
            txl.ptx.ld.global_.s32(value, matrix.ptr_to([0, txl.lane_id()]))

    inputs = {"x": np.arange(32, dtype=np.int32), "rows": np.int32(1), "columns": np.int32(32)}
    clean(check(scalar_view.func, inputs))
