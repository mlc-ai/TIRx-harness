"""A Task instance holds one share of bytes however many of its threads take them (a repeated take mints nothing),
and a return to the launcher releases the instance's share: every access and take of the instance to the bytes must
precede it (C3, C4). Two warps that each take, read and return the bytes with nothing ordering them break this
whichever returns first, and whichever of a take and the other warp's return is delivered first.
"""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, cuda_kernel, error
from tirx_harness import megaverify as mk


def _readers(*, delay_warp, reader_writes=False):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel(src: txl.Tensor((32,), txl.f32), out: txl.Tensor((64,), txl.f32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        launcher = mk.link()
        with mk.task("pair", 0):
            reader = warp * 32 + lane
            share = R(src[lane : lane + 1])
            mk.take(launcher, reader, owns=share)
            value = txl.local_scalar("float32")
            txl.ptx.ld.global_.f32(value, src.ptr_to([lane]))
            if delay_warp is not None:
                spin = txl.local_scalar("int32", init=0)
                with txl.if_(warp == delay_warp), txl.then_():
                    with txl.serial(512, unroll=False):
                        txl.assign(spin, spin + 1)
            mk.give(launcher, reader, owns=share)
            row = W(out[reader : reader + 1])
            mk.take(launcher, reader, owns=row)
            txl.ptx.st.global_.f32(out.ptr_to([reader]), value)
            mk.give(launcher, reader, owns=row)
            if reader_writes:
                txl.ptx.st.global_.f32(src.ptr_to([lane]), value)

    return kernel.func


INPUTS = {"src": np.arange(32, dtype=np.float32), "out": np.zeros(64, np.float32)}

# The one share's return releases the other warp's take or read, or the take follows a return it is not ordered after.
SAME_SHARE = (
    r"not ordered after the instance's return|does not happen after its take|"
    r"does not happen after the read|the Tile does not hold"
)


@pytest.mark.parametrize("delay_warp", [None, 0, 1])
def test_a_return_releases_the_other_warps_share(delay_warp):
    error(check(_readers(delay_warp=delay_warp), dict(INPUTS)), SAME_SHARE)


def test_a_write_after_the_return_still_needs_a_take():
    error(
        check(_readers(delay_warp=None, reader_writes=True), dict(INPUTS)),
        "no permission covers it",
    )
