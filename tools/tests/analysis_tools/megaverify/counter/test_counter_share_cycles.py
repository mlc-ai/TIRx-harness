import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import ADD, R, W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def _cycle(*, additive=False, omit_peer=False):
    share = ADD if additive else R

    @cuda_kernel(warps=1, grid=2, arch="sm_100a")
    def kernel(x: txl.Tensor((1,), txl.i32), count: txl.Tensor((1,), txl.u32)):
        cta = txl.cta_id()
        lane = txl.lane_id()
        launcher = mk.link()
        meet = mk.link(mk.contracts.Counter, count)
        mk.give(meet, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_(lane == 0), txl.then_():
            initial = (W(x[0 : txl.if_then_else(cta == 0, 1, 0)]),)
            with mk.task("initialize", cta):
                mk.take(launcher, cta, owns=initial)
                with txl.if_(cta == 0), txl.then_():
                    txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(1))
                mk.give(meet, 0, at=(0, 2), owns=initial)
            with mk.task("first_consumer", cta):
                mk.take(meet, 0, at=(0, 2), owns=(share(x[0:1]),))
                value = txl.local_scalar("int32")
                if additive:
                    txl.ptx.atom.global_.add.s32(value, x.ptr_to([0]), txl.int32(1))
                else:
                    txl.ptx.ld.global_.s32(value, x.ptr_to([0]))
                mk.give(launcher, cta, owns=(share(x[0:1]),))
            with mk.task("second_consumer", cta):
                mk.take(launcher, cta, owns=(share(x[0:1]),))
                value = txl.local_scalar("int32")
                if additive:
                    txl.ptx.atom.global_.add.s32(value, x.ptr_to([0]), txl.int32(1))
                else:
                    txl.ptx.ld.global_.s32(value, x.ptr_to([0]))
                width = txl.if_then_else(cta == 0, 1, 0) if omit_peer else 1
                mk.give(meet, 1, at=(0, 4), owns=(share(x[0:width]),))
            with txl.if_(cta == 0), txl.then_():
                with mk.task("merge_and_reset", 0):
                    mk.take(meet, 1, at=(0, 4), owns=(W(x[0:1]),))
                    txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(7))
                    mk.init(meet, at=0)
                    mk.give(launcher, 0, owns=(W(x[0:1]),))

    return kernel.func, {"x": np.zeros(1, np.int32), "count": np.zeros(1, np.uint32)}


@pytest.mark.parametrize("additive", [False, True])
def test_launcher_share_return_preserves_counter_merge(additive):
    kernel, inputs = _cycle(additive=additive)
    clean(check(kernel, inputs, workers=2, num_sm=2))


@pytest.mark.parametrize("additive", [False, True])
def test_counter_merge_requires_every_peer_share(additive):
    kernel, inputs = _cycle(additive=additive, omit_peer=True)
    error(
        check(kernel, inputs, workers=2, num_sm=2),
        r"live (R|ADD) shares of which 1 are given to it.*W needs every share",
    )
