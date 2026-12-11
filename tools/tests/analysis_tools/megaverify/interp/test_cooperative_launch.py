"""A cooperative launch (`LaunchConfig(cooperative=True)`) lowers, and its topology says so."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import cuda_kernel
from tirx_harness.megaverify.check import interp


@pytest.mark.parametrize("cooperative", [True, False])
def test_the_cooperative_launch_field_lowers(cooperative):
    @cuda_kernel(warps=1, grid=2, cooperative=cooperative)
    def kernel(buf: txl.Tensor((2,), txl.u32)):
        with txl.if_(txl.lane_id() == 0), txl.then_():
            txl.ptx.st.global_.u32(buf.ptr_to([txl.cta_id()]), txl.uint32(1))

    func, _ = interp.concretize(kernel.func, {"buf": np.zeros(2, np.uint32)})
    program = interp.lowering.lower(func, strict=False)
    assert not program.unsupported, program.unsupported[:4]
    assert program.topology.cooperative is cooperative
