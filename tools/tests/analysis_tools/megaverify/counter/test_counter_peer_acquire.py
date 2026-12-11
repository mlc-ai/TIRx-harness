import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def case(join):
    @cuda_kernel(warps=1, grid=3)
    def kernel(
        flags: txl.Tensor((2,), txl.u32),
        payload: txl.Tensor((2,), txl.i32),
        out: txl.Tensor((1,), txl.i32),
    ):
        launcher = mk.link()
        ready = mk.link(mk.contracts.Counter, flags)
        for word in range(2):
            mk.give(ready, -1, at=(word, 0), owns=(), completion="init")
        lane, cta = txl.lane_id(), txl.cta_id()
        with txl.if_((cta < 2) & (lane == 0)), txl.then_():
            with mk.task("publish", cta):
                mk.take(launcher, cta, owns=W(payload[cta : cta + 1]))
                txl.ptx.st.global_.s32(payload.ptr_to([cta]), txl.int32(11) + cta)
                mk.give(ready, cta, at=(cta, 1), owns=W(payload[cta : cta + 1]))
        with txl.if_(cta == 2), txl.then_():
            with mk.task("consume_prefix", 0):
                for item in range(2):
                    with txl.if_(lane == item), txl.then_():
                        mk.take(ready, item, at=(item, 1), owns=R(payload[item : item + 1]))
                ballot = txl.local_scalar("uint32")
                txl.ptx.vote_sync.ballot.b32(
                    ballot, txl.ptx.pred(txl.int32(1)), txl.uint32(0xFFFFFFFF)
                )
                if join:
                    txl.cuda.warp_sync()
                with txl.if_(lane == 0), txl.then_():
                    mk.take(launcher, 0, owns=W(out[:]))
                    value = txl.local_scalar("int32")
                    txl.ptx.ld.global_.s32(value, payload.ptr_to([1]))
                    txl.ptx.st.global_.s32(out.ptr_to([0]), value)
                    mk.give(launcher, 0, owns=W(out[:]))
                if join:
                    txl.cuda.warp_sync()
                for item in range(2):
                    with txl.if_(lane == item), txl.then_():
                        mk.give(launcher, 0, owns=R(payload[item : item + 1]))

    return kernel.func, {
        "flags": np.zeros(2, np.uint32),
        "payload": np.zeros(2, np.int32),
        "out": np.zeros(1, np.int32),
    }


@pytest.mark.parametrize("join", [False, True])
def test_vote_does_not_transfer_peer_acquire_order(join):
    f, inputs = case(join)
    report = check(f, inputs)
    if join:
        clean(report)
    else:
        error(report, r"access before take")
