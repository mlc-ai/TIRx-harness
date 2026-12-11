import pytest
import tvm_ffi

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.api.test_cuda_marker_erasure import _cuda_source, _normalized
from tests.analysis_tools.megaverify.metadata.test_metadata_alias_erasure import declarations
from tests.analysis_tools.megaverify.support import cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.extension import register_region
from tirx_harness.megaverify.lowering import lower
from tirx_kernels.tirx_lite.low_level_ir import LowLevelIRContractError, check_low_level_ir
from tvm_tirx.ir import PrimType, PtrType
from tvm_tirx.tirx.script import ir_builder as I


def kernel_case(*, marked=True, used=False, unknown=False, opaque=False, raw=False):
    @cuda_kernel(warps=1, grid=1, check_ir=not raw)
    def kernel(table: txl.Tensor((2,), txl.u64), out: txl.Tensor((1,), txl.i32)):
        launch = mk.link()
        if marked or used or unknown:
            address = txl.reinterpret(table[0], ty=PtrType(PrimType("uint8"), "global"))
            if opaque:
                address = txl.call_extern("opaque_metadata_address", address, ty="handle")
            alias = txl.decl_tensor((64,), txl.u8, data=address)
        if marked:
            with mk.task("metadata_pointer", 0):
                mk.take(launch, 0, owns=mk.permission.R(alias[:]))
                mk.give(launch, 0, owns=mk.permission.R(alias[:]))
        if used:
            value = txl.local_scalar(txl.u8)
            txl.ptx.ld.global_.u8(value, alias.ptr_to([0]))
        if unknown:
            register_region("external.pointer")
            with I.region("external.pointer", [], attrs={"mk.payload": tvm_ffi.convert([alias])}):
                I.evaluate(0)
        txl.ptx.st.global_.s32(out.ptr_to([0]), txl.int32(7))

    return kernel.func


def test_pointer_table_metadata_alias_erases_without_extra_gpu_load():
    f = kernel_case()
    before = f.script()
    assert check_low_level_ir(f).ok
    assert f.script() == before
    assert tvm_ffi.structural_equal(
        _normalized(lower(f)), _normalized(kernel_case(marked=False)), map_free_vars=True
    )
    assert _cuda_source(f) == _cuda_source(kernel_case(marked=False))


@pytest.mark.parametrize("option", ["used", "unknown"])
def test_real_or_unknown_use_keeps_pointer_table_binding_strict(option):
    with pytest.raises(LowLevelIRContractError, match="buffer_load"):
        kernel_case(**{option: True})


def test_opaque_address_binding_is_never_erased():
    f = kernel_case(opaque=True, raw=True)
    assert len(declarations(lower(f))) == len(declarations(f))
    with pytest.raises(LowLevelIRContractError, match="buffer_load"):
        check_low_level_ir(f)
