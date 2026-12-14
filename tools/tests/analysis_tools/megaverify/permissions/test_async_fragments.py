import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def _copy_fragments(*, exchange_without_sync=False):
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(source: txl.Tensor((128,), txl.i32)):
        lane = txl.lane_id()
        smem = txl.smem_pool()
        staged = smem.alloc((128,), txl.i32, align=16)
        launch = mk.link()
        with txl.serial(2) as round:
            with mk.task("copy_fragments", round):
                owns = (R(source[lane * 4 : lane * 4 + 4]), W(staged[lane * 4 : lane * 4 + 4]))
                mk.take(launch, round, owns=owns)
                dest = (lane ^ 1) * 4 if exchange_without_sync else lane * 4
                txl.ptx["cp.async.cg.shared.global"](
                    staged.ptr_to([dest]), source.ptr_to([lane * 4]), 16, 16
                )
                txl.ptx.cp.async_.commit_group()
                txl.ptx.cp.async_.wait_group(0)
                txl.cuda.warp_sync()
                mk.give(launch, round, owns=owns)

    return kernel.func


def test_async_issue_uses_each_permission_fragments_real_lanes():
    clean(check(_copy_fragments(), {"source": np.arange(128, dtype=np.int32)}))


def test_async_issue_cannot_borrow_an_unordered_peer_take():
    error(
        check(
            _copy_fragments(exchange_without_sync=True), {"source": np.arange(128, dtype=np.int32)}
        ),
        "access before take|not ordered|give releases",
    )
