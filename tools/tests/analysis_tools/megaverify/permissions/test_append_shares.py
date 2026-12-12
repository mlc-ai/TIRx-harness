"""APPEND permits shared envelopes, but actual writes must remain race-free."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def writers(*, overlap, atomic=False, same_cta=False):
    @cuda_kernel(warps=2 if same_cta else 1, grid=1 if same_cta else 2)
    def kernel(output: txl.Tensor((64,), txl.u32)):
        launch = mk.link()
        writer = txl.warp_id() if same_cta else txl.cta_id()
        lane = txl.lane_id()
        with mk.task("append", writer):
            mk.take(launch, 0, owns=mk.permission.APPEND(output))
            slot = lane if overlap else writer * 32 + lane
            if atomic:
                txl.ptx.red.relaxed.gpu.global_.add.u32(output.ptr_to([slot]), txl.uint32(1))
            else:
                txl.ptx.st.global_.u32(output.ptr_to([slot]), txl.uint32(3))
            txl.cuda.warp_sync()
            mk.give(launch, 0, owns=mk.permission.APPEND(output))

    return kernel.func, {"output": np.zeros(64, np.uint32)}


@pytest.mark.parametrize("same_cta", [False, True])
def test_append_disjoint_writes_and_conflicting_control(same_cta):
    clean(check(*writers(overlap=False, same_cta=same_cta), workers=2))
    error(check(*writers(overlap=True, same_cta=same_cta), workers=2), "overlapping APPEND writes")


def test_append_atomic_updates_are_compatible():
    clean(check(*writers(overlap=True, atomic=True), workers=2))
