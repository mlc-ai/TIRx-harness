import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean
from tirx_harness import megaverify as mk


def heads_grid(*, wrong_give=False):
    @txl.kernel()
    def kernel(out: txl.Tensor((32 * 4 * 3,), txl.i32), rows: txl.i32, heads: txl.i32):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=(rows, 1, (heads + 7) // 8), block=32),
            backend_config={"cuda": {"arch": "sm_100a"}},
        )
        launch = mk.link()
        cell = (txl.cuda.block_idx("x") * 3 + txl.cuda.block_idx("z")) * 32 + txl.lane_id()
        with mk.task("store", cell):
            mk.take(launch, 0, owns=W(out[cell : cell + 1]))
            txl.ptx.st.global_.s32(out.ptr_to([cell]), cell)
            given = W(out[cell : cell + 1]) if not wrong_give else W(out[0:0])
            mk.give(launch, 1, owns=given)
            if wrong_give:
                txl.ptx.st.global_.s32(out.ptr_to([cell]), cell)
                mk.give(launch, 0, owns=W(out[cell : cell + 1]))
                txl.ptx.st.global_.s32(out.ptr_to([cell]), cell)

    return kernel.func, {
        "out": np.zeros(32 * 4 * 3, np.int32),
        "rows": np.int32(4),
        "heads": np.int32(24),
    }


def test_grid_from_scalar_expression_is_checked():
    clean(check(*heads_grid()))


def test_grid_from_scalar_expression_still_finds_errors():
    report = check(*heads_grid(wrong_give=True))
    assert report.verdict == "error", report.to_dict()
