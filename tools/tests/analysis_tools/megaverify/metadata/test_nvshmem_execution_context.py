import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check_sequence
from tvm_tirx.script import tirx as T


def _queries(*, grant=True, communication=False):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a")
    def kernel(out: txl.Tensor((txl.int64(),), txl.i32)):
        lane = txl.lane_id()
        cta = txl.cta_id()
        launch = mk.link()
        rank = txl.local_scalar("int32")
        npes = txl.local_scalar("int32")
        txl.assign(rank, txl.nvshmem.my_pe())
        txl.assign(npes, txl.nvshmem.n_pes())
        if communication:
            T.evaluate(txl.nvshmem.barrier_all())
        with mk.task("write_query", cta * 32 + lane):
            index = cta * 32 + lane
            mk.take(launch, 0, owns=W(out[index : index + 1]) if grant else ())
            txl.ptx.st.global_.s32(out.ptr_to([index]), rank * 100 + npes)
            mk.give(launch, 0, owns=W(out[index : index + 1]) if grant else ())

    return kernel.func


@pytest.mark.parametrize("rank,npes", [(0, 1), (0, 4), (3, 4)])
def test_query_values_are_explicit_and_reported(rank, npes):
    context = dict(nvshmem_rank=rank, nvshmem_npes=npes)
    report = check_sequence(
        [(_queries(), {"out": np.zeros(64, np.int32)})],
        capture=("out",),
        max_workers=2,
        execution_context=context,
    )
    clean(report)
    data = report.to_dict()
    assert data["execution_context"] == context
    assert any("external communication" in s for s in data["assumed"])
    output = np.frombuffer(bytes.fromhex(data["outputs"]["out"]["data_hex"]), dtype=np.int32)
    assert np.all(output == rank * 100 + npes)


def test_single_launch_uses_same_context_without_altering_permissions():
    context = dict(nvshmem_rank=2, nvshmem_npes=4)
    clean(check(_queries(), {"out": np.zeros(64, np.int32)}, execution_context=context))
    error(
        check(_queries(grant=False), {"out": np.zeros(64, np.int32)}, execution_context=context),
        "permission|covered|owner",
    )


@pytest.mark.parametrize("sequence", [False, True])
def test_query_without_context_is_incomplete(sequence):
    func, inputs = _queries(), {"out": np.zeros(64, np.int32)}
    report = check_sequence([(func, inputs)]) if sequence else check(func, inputs)
    assert report.verdict == "incomplete"
    assert any("explicit execution_context" in e for e in report.incomplete)


def test_context_does_not_model_communication():
    func = _queries(communication=True)
    assert "nvshmem.barrier_all" in func.script()
    report = check(
        func,
        {"out": np.zeros(64, np.int32)},
        execution_context=dict(nvshmem_rank=0, nvshmem_npes=4),
    )
    assert report.verdict == "incomplete"
    assert any("nvshmem.barrier_all" in e for e in report.incomplete)


@pytest.mark.parametrize(
    "context",
    [
        {"nvshmem_rank": 0},
        {"nvshmem_npes": 4},
        {"nvshmem_rank": -1, "nvshmem_npes": 4},
        {"nvshmem_rank": 4, "nvshmem_npes": 4},
        {"nvshmem_rank": 0, "nvshmem_npes": 0},
        {"nvshmem_rank": 0, "nvshmem_npes": 2**31},
        {"nvshmem_rank": False, "nvshmem_npes": 4},
        {"nvshmem_rank": 0, "nvshmem_npes": 4, "communication_complete": 1},
    ],
)
def test_context_rejects_invalid_or_implicit_values(context):
    with pytest.raises((TypeError, ValueError), match="execution_context|NVSHMEM"):
        check(None, execution_context=context)
