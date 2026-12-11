import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import cluster_rank, cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check_sequence
from tirx_harness.megaverify.permission import R, W


@pytest.mark.parametrize("cluster_size", [2, 4])
@pytest.mark.parametrize("first_scope", ["cta", "cluster"])
@pytest.mark.parametrize("workers,fork", [(1, False), (2, True)], ids=["transfer", "fork"])
def test_mbarrier_to_counter_relay_preserves_original_scope(
    first_scope, cluster_size, workers, fork
):
    @cuda_kernel(
        warps=1, grid=4, arch="sm_100a", cluster=[cluster_size], preferred_cluster=[cluster_size]
    )
    def kernel(
        payload: txl.Tensor((1,), txl.u32),
        flag: txl.Tensor((3,), txl.u32),
        out: txl.Tensor((1,), txl.u32),
    ):
        rank = cluster_rank([cluster_size])
        cta = txl.cta_id()
        lane = txl.lane_id()
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        bar.init(1)
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cluster_sync()
        launch = mk.link()
        notice = mk.link(mk.contracts.Mbarrier, bar, remote=1, scope=first_scope)
        published = mk.link(mk.contracts.Counter, flag)
        mk.give(published, -1, at=(0, 0), owns=(), completion="init")
        if fork:
            mk.give(published, -1, at=(2, 0), owns=(), completion="init")
        with txl.if_((cta == 0) & (rank == 0) & (lane == 0)), txl.then_():
            with mk.task("original_writer", 0):
                mk.take(launch, 0, owns=W(payload[:]))
                txl.ptx.st.global_.u32(payload.ptr_to([0]), txl.uint32(59))
                mk.give(notice, 0, at=(0, 0), owns=W(payload[:]))
        with txl.if_((cta == 1) & (lane == 0)), txl.then_():
            with mk.task("relay_no_payload_access", 0):
                mk.take(notice, 0, at=(0, 0), owns=R(payload[:]))
                mk.give(published, 0, at=(0, 1), owns=R(payload[:]))
        if fork:
            with txl.if_((cta == 2) & (lane == 0)), txl.then_():
                with mk.task("first_reader_without_access", 0):
                    mk.take(published, 0, at=(0, 1), owns=R(payload[:]))
                    mk.give(launch, 0, owns=R(payload[:]))
                    mk.give(published, 2, at=(2, 1), owns=())
        with txl.if_((cta == (3 if fork else 2)) & (lane == 0)), txl.then_():
            value = txl.local_scalar(txl.u32)
            with mk.task("final_counter_reader", 0):
                if fork:
                    # The original input has been consumed. This take must
                    # retain its scope obligation through the read voucher.
                    mk.take(published, 2, at=(2, 1), owns=())
                mk.take(published, 0, at=(0, 1), owns=R(payload[:]))
                mk.take(launch, 0, owns=W(out[:]))
                txl.ptx.ld.global_.u32(value, payload.ptr_to([0]))
                txl.ptx.st.global_.u32(out.ptr_to([0]), value)
                mk.give(launch, 0, owns=(R(payload[:]), W(out[:])))

    report = check_sequence(
        [
            (
                kernel.func,
                dict(
                    payload=np.zeros(1, np.uint32),
                    flag=np.zeros(3, np.uint32),
                    out=np.zeros(1, np.uint32),
                ),
            )
        ],
        capture=("out",),
        max_workers=workers,
        num_sm=4,
    ).to_dict()
    _checked_result(report, first_scope == "cta", {"out": [59]})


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
