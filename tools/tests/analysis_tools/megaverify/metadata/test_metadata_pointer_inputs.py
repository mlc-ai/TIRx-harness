import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, clean, cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check
from tirx_harness.megaverify.contracts import WarpSync
from tvm_tirx.ir import PrimType, PtrType


def kernel_case(*, mutation=None, real_alias=False):
    @cuda_kernel(warps=1, grid=1, check_ir=not real_alias)
    def kernel(
        table: txl.Tensor((1,), txl.u64),
        target: txl.Tensor((4,), txl.i32),
        output: txl.Tensor((1,), txl.i32),
    ):
        launch = mk.link()
        joined = mk.link(WarpSync)

        def mutate():
            with txl.if_(txl.lane_id() == 0), txl.then_():
                with mk.task("mutate_pointer_table", 0):
                    mk.take(launch, 8, owns=W(table[:]))
                    txl.ptx.st.global_.u64(table.ptr_to([0]), txl.uint64(0))
                    mk.give(joined, 8, owns=W(table[:]))
            txl.cuda.warp_sync()

        if mutation == "before":
            mutate()
        with mk.task("resolve_inputs", 0):
            mk.take(
                joined if mutation == "before" else launch,
                8 if mutation == "before" else 0,
                owns=R(table[:]),
            )
            view = txl.decl_tensor(
                (4,),
                txl.i32,
                data=txl.reinterpret(table[0], ty=PtrType(PrimType("int32"), "global")),
            )
            mk.give(launch, 0, owns=R(table[:]))
            mk.take(launch, 1, owns=R(view[:]))
            if real_alias:
                value = txl.local_scalar(txl.i32)
                txl.ptx.ld.global_.s32(value, view.ptr_to([0]))
            mk.give(launch, 1, owns=R(view[:]))
        if mutation == "after":
            mutate()
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with mk.task("read_real_input", 0):
                mk.take(launch, 2, owns=(R(target[0:1]), W(output[:])))
                value = txl.local_scalar(txl.i32)
                txl.ptx.ld.global_.s32(value, target.ptr_to([0]))
                txl.ptx.st.global_.s32(output.ptr_to([0]), value)
                mk.give(launch, 2, owns=(R(target[0:1]), W(output[:])))

    return kernel.func


def run(**options):
    target = np.arange(4, dtype=np.int32) + 7
    return check(
        kernel_case(**options),
        {
            "target": target,
            "table": np.array([target.ctypes.data], np.uint64),
            "output": np.zeros(1, np.int32),
        },
        max_workers=1,
    )


def test_metadata_pointer_resolution_does_not_require_a_fake_lane_join():
    clean(run())


@pytest.mark.parametrize("when", ["before", "after"])
def test_pointer_table_must_be_immutable_for_the_whole_launch(when):
    report = run(mutation=when)
    assert report.verdict == "error", report.to_dict()
    assert "readonly" in str(report.errors).lower(), report.to_dict()


def test_executable_alias_retains_the_real_collective_read_order_requirement():
    report = run(real_alias=True)
    assert report.verdict == "error", report.to_dict()
    assert "not ordered before" in str(report.errors), report.to_dict()
