import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import aligned_copy, cluster_rank, cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check_sequence
from tirx_harness.megaverify.permission import R, W


@pytest.mark.parametrize("scope", ["cluster", "cta"])
def test_async_consumer_of_generic_remote_writer(scope):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a", cluster=[2], preferred_cluster=[2])
    def kernel(payload: txl.Tensor((4,), txl.u32), out: txl.Tensor((1,), txl.u32)):
        cta = cluster_rank([2])
        lane = txl.lane_id()
        pool = txl.smem_pool()
        loaded = pool.alloc((4,), txl.u32, align=128)
        published = txl.MBarrier(pool, 1)
        done = txl.MBarrier(pool, 1)
        pool.commit()
        published.init(1)
        done.init(1)
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cluster_sync()
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, published, remote=1, scope=scope)
        complete = mk.link(mk.contracts.Mbarrier, done)
        with txl.if_((cta == 0) & (lane == 0)), txl.then_():
            with mk.task("actual_generic_writer", 0):
                mk.take(launch, 0, owns=W(payload[:]))
                for j in range(4):
                    txl.ptx.st.global_.u32(payload.ptr_to([j]), txl.uint32(23 + j))
                mk.give(launch, 0, owns=W(payload[:]))
                mk.take(launch, 0, owns=R(payload[:]))
                mk.give(ready, 0, at=(0, 0), owns=R(payload[:]))
        with txl.if_((cta == 1) & (lane == 0)), txl.then_():
            with mk.task("actual_async_consumer", 0):
                mk.take(ready, 0, at=(0, 0), owns=R(payload[:]))
                mk.take(launch, 0, owns=(W(loaded[:]), W(out[:])))
                txl.ptx.fence.proxy.async_.global_()
                txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                    loaded.ptr_to([0]), payload.ptr_to([0]), txl.uint32(16), done.ptr_to([0])
                )
                held = (R(payload[:]), W(loaded[:]), W(out[:]))
                mk.give(complete, 0, at=(0, 0), completion="target", tx=16, owns=held)
            with mk.task("actual_async_consumer_landed", 0):
                mk.take(complete, 0, at=(0, 0), owns=held)
                v = txl.local_scalar(txl.u32)
                txl.ptx.ld.shared.u32(v, loaded.ptr_to([0]))
                txl.ptx.st.global_.u32(out.ptr_to([0]), v)

    report = check_sequence(
        [
            (
                kernel.func,
                dict(payload=aligned_copy(np.zeros(4, np.uint32)), out=np.zeros(1, np.uint32)),
            )
        ],
        capture=("out",),
        max_workers=1,
        num_sm=2,
    ).to_dict()
    print("ASYNC_SCOPE_REPRO", scope, report["verdict"], flush=True)
    assert report["verdict"] == "clean", report
    _checked_result(report, scope != "cluster", {"out": [23]})


def _checked_result(report, narrow, values=None):
    # W-scope (user, 2026-11-21): a cross-CTA mbarrier handoff at .cta scope synchronizes, with a warning.
    assert report["verdict"] == "clean", report
    assert any("accepted: W-scope" in w for w in report["warnings"]) == narrow, report
    assert not report["errors"] and (not report["incomplete"]), report
    assert report["expected_phases"] == report["completed_phases"], report
    for name, expected in (values or {}).items():
        output = report["outputs"][name]
        actual = np.frombuffer(
            bytes.fromhex(output["data_hex"]), dtype=np.dtype(output["dtype"])
        ).tolist()
        assert actual == expected, report
