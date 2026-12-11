import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, clean, cuda_kernel
from tirx_harness import megaverify as mk


def test_uniform_item_read_bundle_returns_broadcast_lease_after_barrier():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(values: txl.Tensor((4,), txl.f32), bias: txl.Tensor((1,), txl.f32)):
        lane = txl.lane_id()
        shared = txl.alloc_tensor((4,), "float32", scope="shared")
        launcher = mk.link()
        with mk.task("stage_inputs", 0):
            with txl.if_(lane < 4), txl.then_():
                mk.take(
                    launcher,
                    0,
                    owns=(R(values[lane : lane + 1]), W(shared[lane : lane + 1]), R(bias[0:1])),
                )
                value = txl.local_scalar("float32")
                offset = txl.local_scalar("float32")
                txl.ptx.ld.global_.b32(value, values.ptr_to([lane]))
                txl.ptx.ld.global_.b32(offset, bias.ptr_to([0]))
                txl.ptx.add.f32(value, value, offset)
                txl.ptx.st.shared.b32(shared.ptr_to([lane]), value)
                txl.ptx.bar.warp.sync(txl.uint32(0xF))
                mk.give(launcher, 0, owns=W(shared[lane : lane + 1]))
            txl.cuda.cta_sync()
            with txl.if_(lane < 4), txl.then_():
                mk.give(launcher, 0, owns=(R(values[lane : lane + 1]), R(bias[0:1])))

    clean(check(kernel.func, {"values": np.zeros(4, np.float32), "bias": np.zeros(1, np.float32)}))
