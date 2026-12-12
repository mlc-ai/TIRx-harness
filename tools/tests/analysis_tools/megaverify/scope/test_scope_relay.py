import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import cluster_rank, cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check_sequence
from tirx_harness.megaverify.permission import R, W


@pytest.mark.parametrize("first_scope", ["cta", "cluster"])
def test_strong_relay_cannot_repair_an_earlier_narrow_notification(first_scope):
    @cuda_kernel(warps=1, grid=4, arch="sm_100a", cluster=[4], preferred_cluster=[4])
    def kernel(x: txl.Tensor((1,), txl.i32), out: txl.Tensor((1,), txl.i32)):
        cta = cluster_rank([4])
        lane = txl.lane_id()
        pool = txl.smem_pool()
        one = txl.MBarrier(pool, 1)
        two = txl.MBarrier(pool, 1)
        three = txl.MBarrier(pool, 1)
        pool.commit()
        one.init(1)
        two.init(1)
        three.init(1)
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cluster_sync()
        launch = mk.link()
        first = mk.link(mk.contracts.Mbarrier, one, remote=1, scope=first_scope)
        relay = mk.link(mk.contracts.Mbarrier, two, remote=2, scope="cluster")
        back = mk.link(mk.contracts.Mbarrier, three, remote=1, scope="cluster")
        with txl.if_((cta == 0) & (lane == 0)), txl.then_():
            with mk.task("actual_source_writer", 0):
                mk.take(launch, 0, owns=W(x[:]))
                txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(41))
                mk.give(first, 0, at=(0, 0), owns=W(x[:]))
        with txl.if_((cta == 1) & (lane == 0)), txl.then_():
            with mk.task("first_relay_without_read", 0):
                mk.take(first, 0, at=(0, 0), owns=R(x[:]))
                mk.give(relay, 0, at=(0, 0), owns=R(x[:]))
        with txl.if_((cta == 2) & (lane == 0)), txl.then_():
            with mk.task("second_relay_without_read", 0):
                mk.take(relay, 0, at=(0, 0), owns=R(x[:]))
                mk.give(back, 0, at=(0, 0), owns=R(x[:]))
        with txl.if_((cta == 1) & (lane == 0)), txl.then_():
            with mk.task("actual_final_reader", 0):
                mk.take(back, 0, at=(0, 0), owns=R(x[:]))
                v = txl.local_scalar(txl.i32)
                txl.ptx.ld.global_.s32(v, x.ptr_to([0]))
                mk.take(launch, 0, owns=W(out[:]))
                txl.ptx.st.global_.s32(out.ptr_to([0]), v)

    report = check_sequence(
        [(kernel.func, dict(x=np.zeros(1, np.int32), out=np.zeros(1, np.int32)))],
        capture=("out",),
        max_workers=1,
        num_sm=4,
    ).to_dict()
    # W-scope (user, 2026-11-21): a cross-CTA mbarrier handoff at .cta scope synchronizes, with a warning.
    assert report["verdict"] == "clean", report
    assert any("accepted: W-scope" in w for w in report["warnings"]) == (
        first_scope != "cluster"
    ), report
    if True:
        v = report["outputs"]["out"]
        assert np.frombuffer(bytes.fromhex(v["data_hex"]), dtype=np.dtype(v["dtype"])).tolist() == [
            41
        ]
    else:
        assert any("narrower than cluster scope" in e for e in report["errors"]), report
