import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, clean, cuda_kernel, error
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check_sequence
from tvm_tirx.ir import PrimType, PtrType


def stages(*, return_output=True, missing_take=False):
    @cuda_kernel(warps=1, grid=1)
    def helper(scratch: txl.Tensor((4,), txl.i32)):
        launch = mk.link()
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with mk.task("produce", 0):
                mk.take(launch, 0, owns=W(scratch[:]))
                for i in range(4):
                    txl.ptx.st.global_.s32(scratch.ptr_to([i]), txl.int32(i + 40))
                if return_output:
                    mk.give(launch, 0, owns=W(scratch[:]))

    @cuda_kernel(warps=1, grid=1)
    def main(other_name: txl.Tensor((4,), txl.i32), output: txl.Tensor((4,), txl.i32)):
        launch = mk.link()
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with mk.task("consume", 0):
                mk.take(launch, 0, owns=W(output[:]))
                if not missing_take:
                    mk.take(launch, 0, owns=R(other_name[:]))
                for i in range(4):
                    value = txl.local_scalar(txl.i32)
                    txl.ptx.ld.global_.s32(value, other_name.ptr_to([i]))
                    txl.ptx.st.global_.s32(output.ptr_to([i]), value + txl.int32(2))
                if not missing_take:
                    mk.give(launch, 0, owns=R(other_name[:]))
                mk.give(launch, 0, owns=W(output[:]))

    return helper.func, main.func


def run_case(**options):
    helper, main = stages(**options)
    backing = np.zeros(8, np.int32)
    output = np.zeros(4, np.int32)
    report = check_sequence(
        [
            (helper, {"scratch": backing[2:6]}),
            (main, {"other_name": backing[2:6], "output": output}),
        ],
        capture=("k1:output",),
        max_workers=1,
    )
    assert not backing.any() and not output.any(), "checking must not mutate caller arrays"
    return report


def test_second_launch_reads_first_launch_output_and_preserves_aliases():
    report = run_case()
    clean(report)
    assert report.payload["completed_phases"] == 2
    value = report.payload["outputs"]["k1:output"]
    np.testing.assert_array_equal(
        np.frombuffer(bytes.fromhex(value["data_hex"]), dtype=np.int32), [42, 43, 44, 45]
    )


def test_complete_launch_implicitly_returns_terminal_holds():
    # checker-design §8: what a launch still holds at its end needs no return; the next launch takes it again.
    clean(run_case(return_output=False))


def test_next_launch_still_requires_its_own_take():
    error(run_case(missing_take=True), r"(permission|take)")


def pointer_kernel():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(table: txl.Tensor((1,), txl.u64), out: txl.Tensor((1,), txl.i32)):
        launch = mk.link()
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with mk.task("indirect", 0):
                mk.take(launch, 0, owns=(R(table[:]), W(out[:])))
                address = txl.local_scalar(txl.u64)
                txl.ptx.ld.global_.u64(address, table.ptr_to([0]))
                target = txl.decl_tensor(
                    (1,),
                    txl.i32,
                    data=txl.reinterpret(address, ty=PtrType(PrimType("int32"), "global")),
                )
                mk.take(launch, 1, owns=R(target[:]))
                value = txl.local_scalar(txl.i32)
                txl.ptx.ld.global_.s32(value, target.ptr_to([0]))
                txl.ptx.st.global_.s32(out.ptr_to([0]), value)
                mk.give(launch, 1, owns=R(target[:]))
                mk.give(launch, 0, owns=(R(table[:]), W(out[:])))

    return kernel.func


def test_pointer_target_must_be_explicitly_bound():
    array = np.array([739], np.int32)
    table = np.array([array.ctypes.data], np.uint64)
    report = check_sequence(
        [(pointer_kernel(), {"table": table, "out": np.zeros(1, np.int32)})],
        allocations={"expert": array},
        capture=("out",),
        max_workers=1,
    )
    clean(report)
    assert (
        int.from_bytes(bytes.fromhex(report.payload["outputs"]["out"]["data_hex"]), "little") == 739
    )


@pytest.mark.parametrize("bad", ["unbound", "wrong_address"])
def test_pointer_target_never_dereferences_unbound_host_memory(bad):
    array = np.array([739], np.int32)
    table = np.array([array.ctypes.data if bad == "unbound" else 4096], np.uint64)
    report = check_sequence(
        [(pointer_kernel(), {"table": table, "out": np.zeros(1, np.int32)})],
        allocations={} if bad == "unbound" else {"expert": array},
        max_workers=1,
    )
    assert report.verdict != "clean", report.to_dict()
    assert len(report.payload["phases"]) == 1


def test_live_async_work_stops_before_next_launch():
    from tests.analysis_tools.megaverify.tcgen.test_tcgen_closed_release import _prefetch_handoff

    first, first_inputs = _prefetch_handoff(merged=True, wait=False)
    second, _ = stages()
    report = check_sequence(
        [(first, first_inputs), (second, {"scratch": np.zeros(4, np.int32)})],
        capture=("k1:scratch",),
        max_workers=1,
    )
    assert report.verdict != "clean"
    assert len(report.payload["phases"]) == 1
    assert "before observing the completion of the tcgen05.ld" in str(report.to_dict())
    assert set(bytes.fromhex(report.payload["outputs"]["k1:scratch"]["data_hex"])) == {0}
