"""C-excl: a take's polling read is the Counter's own access, not Residual history; any other access to the word is
rejected."""

import re

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check
from tirx_harness.megaverify.permission import R, W


def _case(intruder=None):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a")
    def kernel(
        counter: txl.Tensor((1,), txl.u32),
        payload: txl.Tensor((32,), txl.u32),
        output: txl.Tensor((32,), txl.u32),
    ):
        cta, lane = txl.cta_id(), txl.lane_id()
        launch = mk.link()
        ready = mk.link(mk.contracts.Counter, counter)
        mk.give(ready, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_(cta == 0), txl.then_():
            with mk.task("source", 0):
                mk.take(launch, 0, owns=W(payload[lane : lane + 1]))
                txl.ptx.st.global_.u32(payload.ptr_to([lane]), txl.cast(lane, "uint32"))
                txl.cuda.warp_sync()
                with txl.if_(lane == 0), txl.then_():
                    mk.give(ready, 0, at=(0, 32), owns=W(payload[:]), weight=32)
        with txl.if_(cta == 1), txl.then_():
            if intruder == "residual_store":
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.st.global_.u32(counter.ptr_to([0]), txl.uint32(0))
            seen = txl.local_scalar("uint32")
            if intruder == "residual_load":
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.ld.global_.u32(seen, counter.ptr_to([0]))
            with mk.task("consume", 0):
                mk.take(ready, 0, at=(0, 32), owns=R(payload[lane : lane + 1]))
                mk.take(launch, 0, owns=W(output[lane : lane + 1]))
                if intruder == "tile_load":
                    with txl.if_(lane == 0), txl.then_():
                        txl.ptx.ld.global_.u32(seen, counter.ptr_to([0]))
                value = txl.local_scalar("uint32")
                txl.ptx.ld.global_.u32(value, payload.ptr_to([lane]))
                txl.ptx.st.global_.u32(output.ptr_to([lane]), value)
                # Every lane's store precedes the Tile's give to the launch.
                txl.cuda.warp_sync()
                mk.give(launch, 0, owns=(R(payload[lane : lane + 1]), W(output[lane : lane + 1])))

    return kernel.func, dict(
        counter=np.zeros(1, np.uint32),
        payload=np.zeros(32, np.uint32),
        output=np.zeros(32, np.uint32),
    )


def test_counter_take_alone_is_clean():
    report = check(*_case(), num_sm=2).to_dict()
    assert report["verdict"] == "clean" and not report["errors"], report["errors"][:2]


# MK knows a word as a Counter word from its first protocol access. CTA 0's give is an atomic, applied at
# the round's serial point, so CTA 1's residual store comes first: it is not yet C-excl, and the take's wait
# then does not match the word's protocol history.
@pytest.mark.parametrize(
    "intruder,reason",
    [
        (
            "residual_store",
            r"outside its protocol \(C-excl\)|the take's wait was satisfied by the word's launch value",
        ),
        ("residual_load", r"outside its protocol \(C-excl\)"),
        ("tile_load", r"accesses a Counter word outside its protocol \(C-excl\)"),
    ],
)
def test_other_access_to_a_counter_word_is_rejected(intruder, reason):
    report = check(*_case(intruder), num_sm=2).to_dict()
    assert report["verdict"] == "error" and any(re.search(reason, e) for e in report["errors"]), (
        intruder,
        report["errors"][:2],
    )
