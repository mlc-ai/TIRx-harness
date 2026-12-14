import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, cuda_kernel
from tirx_harness import megaverify as mk


def test_launcher_init_read_api_has_no_instruction():
    @cuda_kernel(warps=1, grid=1)
    def kernel(source: txl.Tensor((32,), txl.u32)):
        launch = mk.link()
        mk.give(launch, 0, owns=(R(source[:16]), R(source[16:])), completion="init")

    event = kernel.session._mk_trace["link_events"][0]
    assert event["kind"] == "give" and event["completion"] == "init"
    assert event["task"] is None and event["link"].contract is None
    from tirx_harness.megaverify.lowering import lower

    assert "mk.event" not in str(lower(kernel.func))


@pytest.mark.parametrize("kind", ["empty", "implicit", "W", "ADD", "APPEND", "mixed"])
def test_launcher_init_api_requires_explicit_reads(kind):
    with pytest.raises(ValueError, match="explicit R"):

        @cuda_kernel(warps=1, grid=1, check_ir=False)
        def kernel(source: txl.Tensor((32,), txl.u32)):
            owns = {
                "empty": (),
                "implicit": source,
                "W": W(source),
                "ADD": mk.permission.ADD(source),
                "APPEND": mk.permission.APPEND(source),
                "mixed": (R(source[:16]), W(source[16:])),
            }[kind]
            mk.give(mk.link(), 0, owns=owns, completion="init")


@pytest.mark.parametrize("invalid", ["inside_tile", "physical_position", "transaction"])
def test_launcher_init_api_has_no_device_completion(invalid):
    with pytest.raises(ValueError, match="(outside every|physical at|target transaction)"):

        @cuda_kernel(warps=1, grid=1, check_ir=False)
        def kernel(source: txl.Tensor((32,), txl.u32)):
            launch = mk.link()
            if invalid == "inside_tile":
                with mk.task("invalid"):
                    mk.give(launch, 0, owns=R(source), completion="init")
            elif invalid == "physical_position":
                mk.give(launch, 0, owns=R(source), at=0, completion="init")
            else:
                mk.give(launch, 0, owns=R(source), tx=128, completion="init")


def test_launcher_init_give_is_incomplete():
    @cuda_kernel(warps=1, grid=1)
    def kernel(source: txl.Tensor((32,), txl.u32)):
        launch = mk.link()
        with txl.if_(txl.lane_id() == 0), txl.then_():
            mk.give(launch, -1, owns=R(source[:]), completion="init")
        with mk.task("read", txl.lane_id()):
            mk.take(launch, txl.lane_id(), owns=R(source[txl.lane_id() : txl.lane_id() + 1]))

    report = check(kernel.func, {"source": np.zeros(32, np.uint32)})
    assert report.verdict == "incomplete", report.to_dict()
    assert any("launcher init give" in item for item in report.incomplete), report.incomplete
