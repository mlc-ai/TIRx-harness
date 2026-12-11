import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, clean, cuda_kernel, error
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check, check_sequence


def _kernel(target=0, *, grant=True, offset=0, dynamic=False):
    @cuda_kernel(warps=1, grid=1, arch="sm_100a")
    def identity(out: txl.Tensor((32,), txl.i32)):
        lane = txl.lane_id()
        launch = mk.link()
        with mk.task("self-pointer", lane):
            owned = W(out[lane : lane + 1]) if grant else ()
            mk.take(launch, 0, owns=owned)
            ptr = txl.call_extern(
                "nvshmem_ptr",
                out.ptr_to([lane + offset]),
                lane if dynamic else txl.int32(target),
                ty="handle",
            )
            txl.ptx.st.global_.s32(ptr, txl.cast(lane + 1, "int32"))
            mk.give(launch, 0, owns=owned)

    return identity.func


@pytest.mark.parametrize("rank,npes", [(0, 1), (0, 4), (3, 4)])
def test_same_rank_preserves_pointer_values(rank, npes):
    report = check_sequence(
        [(_kernel(rank), dict(out=np.zeros(32, np.int32)))],
        capture=("out",),
        execution_context=dict(nvshmem_rank=rank, nvshmem_npes=npes),
    )
    clean(report)
    values = np.frombuffer(bytes.fromhex(report.to_dict()["outputs"]["out"]["data_hex"]), np.int32)
    assert np.array_equal(values, np.arange(1, 33, dtype=np.int32))


@pytest.mark.parametrize("target", [-1, 1, 4])
def test_other_or_invalid_rank_is_incomplete(target):
    report = check(
        _kernel(target),
        dict(out=np.zeros(32, np.int32)),
        execution_context=dict(nvshmem_rank=0, nvshmem_npes=4),
    )
    assert report.verdict == "incomplete", report.to_dict()
    assert any("nvshmem_ptr" in reason for reason in report.incomplete)


def test_missing_context_is_incomplete():
    report = check(_kernel(), dict(out=np.zeros(32, np.int32)))
    assert report.verdict == "incomplete", report.to_dict()
    assert any("explicit execution_context" in reason for reason in report.incomplete)


@pytest.mark.parametrize("grant,offset", [(False, 0), (True, 1)])
def test_alias_cannot_create_permission_or_change_extent(grant, offset):
    error(
        check(
            _kernel(grant=grant, offset=offset),
            dict(out=np.zeros(32, np.int32)),
            execution_context=dict(nvshmem_rank=0, nvshmem_npes=1),
        ),
        "permission|covered|owner|bounds",
    )


def test_lane_varying_peer_does_not_alias_remote_lanes():
    report = check(
        _kernel(dynamic=True),
        dict(out=np.zeros(32, np.int32)),
        execution_context=dict(nvshmem_rank=0, nvshmem_npes=32),
    )
    assert report.verdict == "incomplete", report.to_dict()


def test_inactive_lanes_do_not_resolve_remote_targets():
    @cuda_kernel(warps=1, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((32,), txl.i32)):
        lane = txl.lane_id()
        launch = mk.link()
        with txl.if_(lane == 0), txl.then_():
            with mk.task("active-self"):
                owned = W(out[0:1])
                mk.take(launch, 0, owns=owned)
                ptr = txl.call_extern("nvshmem_ptr", out.ptr_to([lane]), lane, ty="handle")
                txl.ptx.st.global_.s32(ptr, txl.int32(7))
                mk.give(launch, 0, owns=owned)

    clean(
        check(
            kernel.func,
            dict(out=np.zeros(32, np.int32)),
            execution_context=dict(nvshmem_rank=0, nvshmem_npes=32),
        )
    )


def test_self_pointer_does_not_publish_another_ctas_payload():
    @cuda_kernel(warps=1, grid=2, arch="sm_100a")
    def kernel(payload: txl.Tensor((1,), txl.i32), out: txl.Tensor((1,), txl.i32)):
        with txl.if_(txl.lane_id() == 0), txl.then_():
            ptr = txl.call_extern("nvshmem_ptr", payload.ptr_to([0]), txl.int32(0), ty="handle")
            with txl.if_(txl.cta_id() == 0), txl.then_():
                txl.ptx.st.global_.s32(ptr, txl.int32(7))
            with txl.if_(txl.cta_id() == 1), txl.then_():
                value = txl.local_scalar("int32")
                txl.ptx.ld.global_.s32(value, ptr)
                txl.ptx.st.global_.s32(out.ptr_to([0]), value)

    report = check(
        kernel.func,
        dict(payload=np.zeros(1, np.int32), out=np.zeros(1, np.int32)),
        execution_context=dict(nvshmem_rank=0, nvshmem_npes=1),
        num_sm=2,
        max_workers=2,
    )
    assert report.verdict != "clean", report.to_dict()
    assert any(
        "shared across clusters with a write" in reason
        for reason in report.errors + report.incomplete
    ), report.to_dict()
