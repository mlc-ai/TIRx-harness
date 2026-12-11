import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel, init_barriers
from tirx_harness import megaverify as mk


def _terminal_phase(*, arrivals=1, consume=False):
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(out: txl.Tensor((3,), txl.i32)):
        lane = txl.lane_id()
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 2))
        launch = mk.link()
        empty = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(lane < arrivals), txl.then_():
            with mk.task("finish_fragment", lane):
                mk.take(launch, lane, owns=W(out[lane : lane + 1]))
                txl.ptx.st.global_.s32(out.ptr_to([lane]), txl.int32(1))
                mk.give(empty, 0, owns=W(out[lane : lane + 1]))
        if consume:
            with txl.if_(lane == 0), txl.then_():
                with mk.task("reuse_slot", 0):
                    mk.take(empty, 0, owns=())

    return kernel.func, {"out": np.zeros(3, np.int32)}


def test_unconsumed_partial_phase_returns_at_kernel_exit():
    clean(check(*_terminal_phase()))


def test_consumed_phase_still_requires_every_arrival():
    report = check(*_terminal_phase(consume=True)).to_dict()
    assert report["verdict"] != "clean", report
    assert any(
        "deadlock" in str(reason).lower() or "blocked" in str(reason).lower()
        for reason in report["errors"] + report["incomplete"]
    ), report


def test_unused_phase_still_cannot_overcount_arrivals():
    report = check(*_terminal_phase(arrivals=3)).to_dict()
    assert report["verdict"] != "clean", report
    assert any(
        "arriv" in str(reason).lower() or "generation" in str(reason).lower()
        for reason in report["errors"] + report["incomplete"]
    ), report
