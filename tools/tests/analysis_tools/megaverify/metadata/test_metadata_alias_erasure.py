from contextlib import nullcontext

import pytest
import tvm_ffi

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.api.test_cuda_marker_erasure import _cuda_source, _normalized
from tests.analysis_tools.megaverify.support import cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.extension import register_region
from tirx_harness.megaverify.lowering import lower
from tvm_tirx import ir
from tvm_tirx.tirx.script import ir_builder as I


def case(marked=True, used=False, unknown=False, chain=False, ordinary=False, indirect=False):
    @cuda_kernel(warps=1, grid=1)
    def kernel(out: txl.Tensor((32,), txl.i32)):
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        lane = txl.lane_id()
        launch = mk.link()
        if marked or used or ordinary or unknown:
            alias = txl.decl_tensor(
                (4, 8), txl.i32, data=data.ptr_to([0]) if indirect else data.data, scope="shared"
            )
            if chain:
                alias = txl.decl_tensor((32,), txl.i32, data=alias.data, scope="shared")
        with mk.task("compute", 0) if marked else nullcontext():
            if marked:
                mk.take(launch, 0, owns=mk.permission.W(alias[:]))
            pointer = (
                alias.ptr_to([lane] if chain else [lane // 8, lane % 8])
                if used
                else data.ptr_to([lane])
            )
            txl.ptx.st.shared.s32(pointer, txl.int32(3))
            value = txl.local_scalar(txl.i32)
            txl.ptx.ld.shared.s32(value, pointer)
            txl.ptx.st.global_.s32(out.ptr_to([lane]), value)
            if marked:
                mk.give(launch, 0, owns=mk.permission.W(alias[:]))
            if unknown:
                register_region("external.view_metadata")
                with I.region(
                    "external.view_metadata", [], attrs={"mk.payload": tvm_ffi.convert([alias])}
                ):
                    I.evaluate(0)

    return kernel.func


def declarations(func):
    result = []

    def visit(stmt):
        if (
            isinstance(stmt.value, ir.Call)
            and getattr(stmt.value.op, "name", "") == "tirx.decl_tensor"
        ):
            result.append(stmt)
        return stmt

    tvm_ffi.structural_map(func.body, (ir.Bind, visit))
    return result


def test_unused_metadata_aliases_are_erased_without_touching_input():
    original = case()
    before = str(original)
    erased = lower(original)
    assert str(original) == before
    assert tvm_ffi.structural_equal(
        _normalized(erased), _normalized(case(marked=False)), map_free_vars=True
    )
    assert _cuda_source(original) == _cuda_source(case(marked=False))


@pytest.mark.parametrize("chain", [False, True])
def test_real_alias_load_store_and_binding_dependencies_survive(chain):
    original = case(used=True, chain=chain)
    erased = lower(original)
    assert len(declarations(erased)) == len(declarations(original))
    assert tvm_ffi.structural_equal(
        _normalized(erased),
        _normalized(case(marked=False, used=True, chain=chain)),
        map_free_vars=True,
    )


def test_unknown_attribute_reference_keeps_alias():
    original = case(unknown=True)
    erased = lower(original)
    assert len(declarations(erased)) == len(declarations(original))
    assert "external.view_metadata" in str(erased)


def test_unrelated_unused_alias_is_preserved():
    original = case(marked=False, ordinary=True)
    assert tvm_ffi.structural_equal(lower(original), original)


def test_unused_metadata_pure_address_alias_is_erased():
    original = case(indirect=True)
    assert len(declarations(lower(original))) < len(declarations(original))
    assert _cuda_source(original) == _cuda_source(case(marked=False))
