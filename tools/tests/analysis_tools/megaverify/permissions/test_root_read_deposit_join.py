"""While the bytes are the launch's read shares, the Launcher could have issued the joiner a share of its own; once a
thread wrote them, reusing the return still requires a link."""

import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def _join(written):
    @cuda_kernel(warps=2, grid=1)
    def kernel(x: txl.Tensor((32,), txl.u32)):
        lane, warp = txl.lane_id(), txl.warp_id()
        launch = mk.link()
        value = txl.local_scalar(txl.u32)
        with txl.if_(txl.And(warp == 1, lane == 0)), txl.then_():
            with mk.task("row", 0):
                permission = W(x[0:32]) if written else R(x[0:32])
                mk.take(launch, 1, owns=permission)
                if written:
                    txl.ptx.st.global_.u32(x.ptr_to([0]), txl.uint32(7))
                else:
                    txl.ptx.ld.global_.u32(value, x.ptr_to([0]))
                mk.give(launch, 1, owns=permission)
        txl.cuda.cta_sync()
        with mk.task("item", 0):
            with txl.serial(2) as turn:
                with txl.if_(txl.And(warp == 1 - turn, lane == 0)), txl.then_():
                    mk.take(launch, 7, owns=R(x[0:32]))
                txl.cuda.cta_sync()
            with txl.if_(lane == 0), txl.then_():
                txl.ptx.ld.global_.u32(value, x.ptr_to([lane]))
            txl.cuda.cta_sync()
            with txl.if_(lane == 0), txl.then_():
                mk.give(launch, 7, owns=R(x[0:32]))

    return kernel.func


def test_joining_a_take_of_input_read_shares_is_clean():
    clean(check(_join(written=False), {"x": np.zeros(32, np.uint32)}, workers=2))


def test_joining_a_take_that_reuses_written_bytes_needs_a_link():
    error(
        check(_join(written=True), {"x": np.zeros(32, np.uint32)}, workers=2),
        r"reuses bytes other threads returned|cannot be supplied by the Launcher",
    )
