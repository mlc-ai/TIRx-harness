from contextlib import nullcontext

import pytest
import tvm_ffi

import tirx_kernels.tirx_lite as txl
import tvm_tirx
from tests.analysis_tools.megaverify.support import cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.lowering import lower
from tvm_tirx.tirx.script import ir_builder as I


def _kernel(marked):
    @cuda_kernel(warps=1, grid=1)
    def kernel(source: txl.Tensor((256,), txl.i32), output: txl.Tensor((256,), txl.i32)):
        lane = txl.lane_id()
        values = txl.alloc_local((4,), txl.i32)
        pool = txl.smem_pool()
        barrier = txl.MBarrier(pool, 1)
        pool.commit()
        if lane == 0:
            barrier.init(1)
        txl.ptx.bar.sync(0)
        launch = mk.link() if marked else None
        with mk.task("load", source[0]) if marked else nullcontext():
            if marked:
                mk.take(launch, lane, owns=mk.permission.R(source[lane * 4 : lane * 4 + 4]))
            for n in range(4):
                txl.ptx.ld.global_.s32(values[n], source.ptr_to([lane * 4 + n]))
            if marked:
                mk.give(launch, lane, owns=mk.permission.R(source[lane * 4 : lane * 4 + 4]))
            if lane == 0:
                barrier.arrive(0)
        with mk.task("consume") if marked else nullcontext():
            barrier.wait(0, 0)
            for n in range(4):
                txl.ptx.st.global_.s32(output.ptr_to([lane * 4 + n]), values[n])

    return kernel.func


def _normalized(func):
    mod = tvm_tirx.IRModule({"main": func})
    for name in ("StmtSimplify", "RemoveNoOp", "StmtSimplify"):
        mod = getattr(tvm_tirx.tirx.transform, name)()(mod)
    return mod["main"]


def _cuda_source(func):
    target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_100a"})
    executable = tvm_tirx.compile(tvm_tirx.IRModule({"main": func}), target=target, pipeline="tirx")
    pending, sources = [executable.mod], []
    while pending:
        module = pending.pop()
        if module.kind == "cuda":
            sources.append(module.inspect_source("cuda"))
        pending.extend(module.imports)
    assert len(sources) == 1
    return sources[0]


def test_erasure_preserves_executable_ir_and_input_function():
    marked, original = _kernel(True), _kernel(False)
    before = str(marked)
    erased = lower(marked)
    assert str(marked) == before and "mk.task" in before
    assert "mk.task" not in str(erased)
    assert tvm_ffi.structural_equal(_normalized(erased), _normalized(original), map_free_vars=True)


def test_cuda_cse_and_local_lifetimes_match_unannotated_source():
    marked = _kernel(True)
    before = str(marked)
    assert _cuda_source(marked) == _cuda_source(_kernel(False))
    assert str(marked) == before and "mk.task" in before


def _guarded_metadata(marked=True, *, effect=None):
    @cuda_kernel(warps=1, grid=1)
    def kernel(output: txl.Tensor((32,), txl.i32)):
        lane = txl.lane_id()
        if marked:
            launch = mk.link()
            with mk.task("guarded", lane):
                with txl.if_(lane % 16 == 0), txl.then_():
                    with txl.serial(2) as n:
                        with txl.if_(lane < 16), txl.then_():
                            mk.take(launch, n, owns=mk.permission.W(output[lane : lane + 1]))
                            if effect == "store":
                                txl.ptx.st.global_.s32(output.ptr_to([lane]), txl.int32(7))
                            mk.give(launch, n, owns=mk.permission.W(output[lane : lane + 1]))
        txl.ptx.st.global_.s32(output.ptr_to([lane]), lane)

    return kernel.func


def test_metadata_guards_with_executable_work_survive():
    erased = str(lower(_guarded_metadata(effect="store")))
    assert "if " in erased and "for " in erased
    assert "mk.link_event" not in erased
    assert "7" in erased


def test_effectful_metadata_condition_is_evaluated_and_unrelated_empty_guard_survives():
    @cuda_kernel(warps=1, grid=1)
    def kernel():
        with txl.if_(txl.cuda.elect_sync()), txl.then_():
            with mk.task("effectful_condition"):
                I.evaluate(0)
        with txl.if_(txl.lane_id() == 0), txl.then_():
            I.evaluate(0)

    erased = str(lower(kernel.func))
    assert "elect_sync" in erased and erased.count("if ") == 2


def test_installation_is_idempotent_and_leaves_other_pipelines_untouched():
    from tirx_kernels.tirx_lite.low_level_ir import _LowLevelIRInspector
    from tvm_tirx.tirx import compilation_pipeline

    before = (
        dict(compilation_pipeline.PIPELINE_MAP),
        _LowLevelIRInspector._visit_region,
        _LowLevelIRInspector.__call__,
    )
    mk.extension.install()
    assert (
        dict(compilation_pipeline.PIPELINE_MAP),
        _LowLevelIRInspector._visit_region,
        _LowLevelIRInspector.__call__,
    ) == before


@pytest.mark.parametrize("missing_producer", [False, True])
def test_checker_receives_original_handoffs_after_cuda_compilation(missing_producer):
    from tests.analysis_tools.megaverify.barrier.test_mbarrier_wait_hints import _case
    from tests.analysis_tools.megaverify.support import check, clean

    marked = _case("none", missing=missing_producer)
    before = str(marked)
    _cuda_source(marked)
    assert str(marked) == before and "mk.link_event" in before
    report = check(marked)
    if missing_producer:
        assert report.verdict != "clean"
    else:
        clean(report)


def test_fence_is_an_op_lowered_to_its_cuda_helper():
    @cuda_kernel(warps=1, grid=2, cluster=2)
    def kernel():
        mk.contracts.fence_release_shared_cta()

    assert "mk.fence_release_shared_cta_cluster" in str(kernel.func) and "func_call" not in str(
        kernel.func
    )
    assert "mk_fence_release_shared_cta_cluster" in str(lower(kernel.func))
    assert "mk_fence_release_shared_cta_cluster();" in _cuda_source(kernel.func)


def test_a_region_with_another_attribute_is_rejected():
    from tirx_harness.megaverify._marker import PAYLOAD, TASK

    with pytest.raises(Exception, match="carries only mk.payload"):

        @cuda_kernel(warps=1, grid=1)
        def kernel():
            with I.region(
                TASK,
                [],
                attrs={PAYLOAD: tvm_ffi.convert(["t", "none", [], "", "0.0", "0.0"]), "extra": 1},
            ):
                I.evaluate(0)
