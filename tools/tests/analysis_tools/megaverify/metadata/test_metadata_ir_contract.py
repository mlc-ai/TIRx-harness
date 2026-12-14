import pytest
import tvm_ffi

import tirx_kernels.tirx_lite as txl
import tvm_tirx
from tests.analysis_tools.megaverify.support import W, cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.extension import register_region
from tirx_kernels.tirx_lite.low_level_ir import LowLevelIRContractError, check_low_level_ir
from tvm_tirx.tirx.script import ir_builder as I


def _kernel(*, marked):
    @cuda_kernel(warps=1, grid=1)
    def kernel(schedule: txl.Tensor((4,), txl.i32), output: txl.Tensor((4,), txl.i32)):
        value = txl.local_scalar(txl.i32)
        if marked:
            launch = mk.link()
            item = schedule[0] + schedule[schedule[1]]
            with mk.task("source_scheduled_item", item):
                owns = W(output[schedule[2] : schedule[2] + 1])
                mk.take(launch, item, owns=owns)
                txl.ptx.ld.global_.s32(value, schedule.ptr_to([0]))
                txl.ptx.st.global_.s32(output.ptr_to([0]), value)
                mk.give(launch, item, owns=owns)
        else:
            txl.ptx.ld.global_.s32(value, schedule.ptr_to([0]))
            txl.ptx.st.global_.s32(output.ptr_to([0]), value)

    return kernel.func


def _erase_markers(func):
    from tirx_harness.megaverify.lowering import lower

    func = lower(func)
    module = tvm_tirx.IRModule({"main": func})
    for transform in ("StmtSimplify", "RemoveNoOp", "StmtSimplify"):
        module = getattr(tvm_tirx.tirx.transform, transform)()(module)
    return module["main"]


def test_marker_table_reads_emit_no_executable_loads():
    marked, original = _kernel(marked=True), _kernel(marked=False)
    assert check_low_level_ir(marked).ok
    assert tvm_ffi.structural_equal(
        _erase_markers(marked), _erase_markers(original), map_free_vars=True
    )


@pytest.mark.parametrize("operation", ["load", "store", "call"])
def test_known_marker_still_checks_its_executable_body(operation):
    with pytest.raises(
        LowLevelIRContractError,
        match={"load": "buffer_load", "store": "buffer_store", "call": "func_call"}[operation],
    ):

        @cuda_kernel(warps=1, grid=1)
        def invalid(x: txl.Tensor((2,), txl.i32)):
            with mk.task("invalid", x[0]):
                if operation == "load":
                    value = txl.local_scalar(txl.i32)
                    txl.assign(value, x[1])
                elif operation == "store":
                    txl.tensor_store(x, [0], txl.int32(1))
                else:
                    txl.cuda.func_call(
                        "undeclared_helper", source_code="__device__ void undeclared_helper() {}"
                    )


def test_unknown_marker_payload_is_not_exempt():
    with pytest.raises(LowLevelIRContractError, match="buffer_load"):

        @cuda_kernel(warps=1, grid=1)
        def invalid(x: txl.Tensor((2,), txl.i32)):
            register_region("mk.unknown")
            with I.region("mk.unknown", [], attrs={"mk.payload": tvm_ffi.convert([x[0]])}):
                I.evaluate(0)
