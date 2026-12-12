import tvm_ffi

import tirx_kernels.tirx_lite as txl
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.lowering import lower
from tvm_tirx import ir


def _region_ops(func):
    names = []

    def record(region):
        names.append(region.op.name)
        return region

    tvm_ffi.structural_map(func.body, (ir.RegionStmt, record))
    return names


def _minimal_kernel():
    @txl.kernel()
    def kernel():
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
        launch = mk.link()
        with mk.task("identity", 0):
            mk.take(launch, 0, owns=())
            mk.give(launch, 0, owns=())

    return kernel.func


def _view_kernel():
    @txl.kernel()
    def kernel(x: txl.Tensor((16,), "float32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
        launch = mk.link()
        with mk.task("view", 0):
            mk.take(launch, 0, owns=mk.permission.R(x[2:10]))
            mk.give(launch, 0, owns=mk.permission.R(x[2:10]))

    return kernel.func


def test_public_api_is_task_link_only():
    assert mk.__all__ == [
        "Link",
        "arm",
        "contracts",
        "give",
        "init",
        "launch_available",
        "link",
        "permission",
        "take",
        "task",
    ]
    for removed in ("tile", "boundary", "Impl"):
        assert not hasattr(mk, removed)


def test_task_and_link_event_are_result_free_regions_erased_before_lowering():
    func = _minimal_kernel()
    assert _region_ops(func).count("tirx.mk.task") == 1
    assert _region_ops(func).count("tirx.mk.link_event") == 2

    erased = lower(func)
    assert "tirx.mk.task" not in _region_ops(erased)
    assert "tirx.mk.link_event" not in _region_ops(erased)


def test_current_tirx_range_views_serialize_in_link_events():
    func = _view_kernel()
    assert _region_ops(func).count("tirx.mk.link_event") == 2
