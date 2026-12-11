import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, cuda_kernel, error
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check_sequence


def relay(*, reset_warp=0, fault=None):
    @cuda_kernel(warps=4, grid=2, arch="sm_100a")
    def kernel(
        data: txl.Tensor((128,), txl.i32),
        out: txl.Tensor((128,), txl.i32),
        count: txl.Tensor((1,), txl.i32),
    ):
        cta, tid = txl.cta_id(), txl.thread_id()
        launch = mk.link()
        ready = mk.link(mk.contracts.Counter, count)
        joined = mk.link(mk.contracts.NamedBarrier, count=128, rendezvous=True)
        with txl.if_((cta == 0) & (tid == 0)), txl.then_():
            with mk.task("producer", 0):
                mk.take(launch, 0, owns=W(data[:]))
                for index in range(128):
                    txl.ptx.st.global_.s32(data.ptr_to([index]), txl.int32(index + 11))
                mk.give(ready, 0, at=(0, 1), owns=W(data[:]))
        with txl.if_(cta == 1), txl.then_():
            with mk.task("relay", tid):
                with txl.if_(tid == 0), txl.then_():
                    if fault != "missing_acquire":
                        mk.take(ready, 0, at=(0, 1), owns=R(data[:]))
                if fault == "reset_before_join":
                    # After the take in the schedule, unordered with it.
                    with txl.serial(256):
                        txl.cuda.warp_sync()
                    with txl.if_(tid == reset_warp * 32), txl.then_():
                        mk.init(ready, at=0)
                mk.give(joined, 0, at=(1,), owns=R(data[: txl.Select(tid == 0, 128, 0)]))
            with mk.task("consumer", tid):
                if fault != "missing_join":
                    mk.take(joined, 0, at=(1,), owns=R(data[tid : tid + 1]))
                if fault not in ("missing_reset", "reset_before_join"):
                    with txl.if_(tid == reset_warp * 32), txl.then_():
                        mk.init(ready, at=0)
                mk.take(launch, 0, owns=W(out[tid : tid + 1]))
                value = txl.local_scalar("int32")
                txl.ptx.ld.global_.s32(value, data.ptr_to([tid]))
                txl.ptx.st.global_.s32(out.ptr_to([tid]), value)
                mk.give(launch, 0, owns=(R(data[tid : tid + 1]), W(out[tid : tid + 1])))

    return kernel.func, dict(
        data=np.zeros(128, np.int32), out=np.zeros(128, np.int32), count=np.zeros(1, np.int32)
    )


def check_relay(*, reset_warp=0, workers=2):
    report = check_sequence(
        [relay(reset_warp=reset_warp)], capture=("out", "count"), max_workers=workers, num_sm=2
    ).to_dict()
    assert report["verdict"] == "clean", report
    for name, expected in (("out", np.arange(128, dtype=np.int32) + 11), ("count", [0])):
        actual = np.frombuffer(bytes.fromhex(report["outputs"][name]["data_hex"]), np.int32)
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("reset_warp", [0, 1])
@pytest.mark.parametrize("workers", [1, 2])
def test_acquired_payload_and_reset_follow_the_real_join(reset_warp, workers):
    check_relay(reset_warp=reset_warp, workers=workers)


@pytest.mark.parametrize(
    "fault,pattern",
    [
        ("missing_acquire", r"(?i)permission|ownership|released|live shares|give"),
        ("missing_join", r"(?i)permission|ownership|acquire|take|rendezvous|pending"),
        ("missing_reset", r"(?i)reset|launch-end"),
    ],
)
def test_relay_requires_acquisition_join_and_terminal_reset(fault, pattern):
    error(check(*relay(fault=fault), workers=2, num_sm=2), pattern)


def test_another_warps_reset_before_the_join_does_not_follow_the_take():
    """Warp 1 resets before the rendezvous that orders it after thread 0's take of the word's last write."""
    error(
        check(*relay(reset_warp=1, fault="reset_before_join"), workers=2, num_sm=2),
        r"C-reset-order: the reset of .* follows no take",
    )
