from contextlib import nullcontext

import pytest
import tvm_ffi

import tirx_kernels.tirx_lite as txl
import tvm_tirx
from tests.analysis_tools.megaverify.api.test_cuda_marker_erasure import _normalized
from tests.analysis_tools.megaverify.support import cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify import _marker
from tirx_harness.megaverify.lowering import lower


def _kernel(marked):
    @cuda_kernel(warps=1, grid=1)
    def kernel(images: txl.Tensor((64,), txl.i64), output: txl.Tensor((32,), txl.i32)):
        lane = txl.lane_id()
        if marked:
            launch = mk.link()
            view = mk.permission.tensor_map(images.ptr_to([16]), (0, 128), (0, 128), (2, 3), (1, 2))
        with mk.task("output_image", lane) if marked else nullcontext():
            if marked:
                mk.take(launch, 0, owns=mk.permission.W(view))
            txl.ptx.st.global_.s32(output.ptr_to([lane]), txl.int32(7))
            if marked:
                mk.give(launch, 0, owns=mk.permission.W(view))

    return kernel


def test_image_projection_marker_keeps_pointer_and_coordinate_order():
    kernel = _kernel(True)
    value = kernel.session._mk_trace["link_events"][0]["owns"]
    encoded = _marker._owned_view(value)
    assert str(encoded[0]) == "W"
    assert encoded[1].same_as(value.value.descriptor_ptr)
    assert (str(encoded[2]), str(encoded[3])) == ("tensormap", "image")
    assert [[int(v) for v in axis] for axis in encoded[4]] == [[0, 128], [0, 128], [2, 1], [1, 1]]
    assert len(encoded[5]) == 0


def test_image_view_adds_no_executable_load_or_synchronization():
    marked, plain = _kernel(True).func, _kernel(False).func
    assert tvm_ffi.structural_equal(
        _normalized(lower(marked)), _normalized(plain), map_free_vars=True
    )


def test_image_view_requires_explicit_read_or_write():
    pointer = tvm_tirx.tirx.Var("image", "handle")
    view = mk.permission.tensor_map(pointer, (0, 16))
    with pytest.raises(TypeError, match="explicit permission"):
        _marker._owned_view(view)
    for kind in (mk.permission.ADD, mk.permission.APPEND):
        with pytest.raises(ValueError, match="only R and W"):
            kind(view)
    with pytest.raises(ValueError, match="cannot specify ctas"):
        mk.permission.R(view, ctas=(0, 2))


@pytest.mark.parametrize("ranges", [(), ((0, 1),) * 6, ((4, 1),)])
def test_image_view_rejects_invalid_rank_or_reversed_static_bounds(ranges):
    with pytest.raises(ValueError):
        mk.permission.tensor_map(tvm_tirx.tirx.Var("image", "handle"), *ranges)


@pytest.mark.parametrize("axis", [(0,), (0, 1, 2), [0, 1]])
def test_image_view_rejects_ambiguous_ranges(axis):
    with pytest.raises(TypeError, match="lo, hi"):
        mk.permission.tensor_map(tvm_tirx.tirx.Var("image", "handle"), axis)


def test_image_view_requires_a_real_expression():
    with pytest.raises(TypeError, match="pointer expression"):
        mk.permission.tensor_map(4096, (0, 16))
