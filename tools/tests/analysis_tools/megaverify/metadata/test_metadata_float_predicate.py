import numpy as np
import pytest
import tvm_ffi

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.fixtures.kda_helpers import _mk_needs_stable, _needs_stable
from tests.analysis_tools.megaverify.metadata.test_metadata_ir_contract import _erase_markers
from tests.analysis_tools.megaverify.support import R, W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def _case(*, safe=False, rounded=True, mutate=None, metadata=True):
    @cuda_kernel(warps=1, grid=1)
    def kernel(g: txl.Tensor((32,), txl.f32), out: txl.Tensor((64,), txl.i32)):
        lane = txl.lane_id()
        launch = mk.link()

        def change():
            with mk.task("change_input", lane):
                mk.take(launch, 2, owns=W(g[lane : lane + 1]))
                txl.ptx.st.global_.f32(g.ptr_to([lane]), txl.float32(-4.001))
                mk.give(launch, 2, owns=W(g[lane : lane + 1]))

        if mutate == "before":
            change()
        if metadata:
            x = g[lane]
            shift = (
                txl.Select(
                    (x >= txl.float32(-160)) & (x < txl.float32(-80)),
                    txl.float32(80),
                    txl.float32(0),
                )
                if safe
                else txl.float32(0)
            )
            exp = txl.call_pure_extern("ex2.approx.ftz.f32", x + shift, ty="float32")
            if rounded:
                exp = txl.cast(txl.cast(exp, "bfloat16"), "float32")
            predicate = exp < txl.float32(2.0**-80 if safe else 0.0625)
            if rounded:
                predicate = _mk_needs_stable(x, txl.int32(int(safe)) != txl.int32(0))
        else:
            predicate = txl.int32(0) != txl.int32(0)
        index = lane * 2 + txl.cast(predicate, "int32")
        with mk.task("source_predicate", lane):
            mk.take(launch, 0, owns=(R(g[lane : lane + 1]), W(out[index : index + 1])))
            value = txl.local_scalar("float32")
            txl.ptx.ld.global_.f32(value, g.ptr_to([lane]))
            strong = _needs_stable(value, txl.int32(int(safe)) != txl.int32(0))
            txl.ptx.st.global_.s32(out.ptr_to([lane * 2 + txl.cast(strong, "int32")]), txl.int32(1))
            mk.give(launch, 0, owns=(R(g[lane : lane + 1]), W(out[index : index + 1])))
        if mutate == "after":
            change()

    values = np.array(
        [
            -161.0,
            -160.01,
            -160.0,
            -159.99,
            -150.0,
            -126.0,
            -100.0,
            -80.01,
            -80.0,
            -79.99,
            -4.01,
            -4.001,
            -4.0,
            -3.999,
            0.0,
            1.0,
        ]
        * 2,
        np.float32,
    )
    return kernel.func, {"g": values, "out": np.zeros(64, np.int32)}


@pytest.mark.parametrize("safe", [False, True])
def test_marker_predicate_matches_source_ex2_and_bfloat_rounding(safe):
    clean(check(*_case(safe=safe)))


def test_omitting_bfloat_rounding_does_not_authorize_the_source_destination():
    error(check(*_case(rounded=False)), r"(no permission|no declared permission|reaches bytes)")


@pytest.mark.parametrize("when", ["before", "after"])
def test_float_metadata_input_must_remain_immutable(when):
    error(check(*_case(mutate=when)), r"(readonly|read.only|immutable)")


def test_marker_float_expressions_add_no_device_instructions():
    assert tvm_ffi.structural_equal(
        _erase_markers(_case()[0]), _erase_markers(_case(metadata=False)[0]), map_free_vars=True
    )


def test_ptx_pure_extern_is_rejected_outside_metadata():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(out: txl.Tensor((32,), txl.f32)):
        launch = mk.link()
        lane = txl.lane_id()
        with mk.task("illegal_device_call", lane):
            mk.take(launch, 0, owns=W(out[lane : lane + 1]))
            txl.ptx.st.global_.f32(
                out.ptr_to([lane]),
                txl.call_pure_extern("ex2.approx.ftz.f32", txl.float32(-4.0), ty="float32"),
            )
            mk.give(launch, 0, owns=W(out[lane : lane + 1]))

    report = check(kernel.func, {"out": np.zeros(32, np.float32)})
    assert report.verdict != "clean"
    assert "only supported in MK metadata" in str(report.to_dict())
