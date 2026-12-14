import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import cluster_rank, cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check_sequence
from tirx_harness.megaverify.permission import W


@pytest.mark.parametrize(
    "cross,release_scope,acquire_scope,wide_join,host_only",
    [
        (True, "cta", "cta", False, False),
        (True, "gpu", "cta", False, False),
        (True, "cta", "gpu", False, False),
        (True, "cluster", "cluster", False, False),
        (True, "gpu", "gpu", False, False),
        (False, "cta", "cta", False, False),
        (True, "cta", "cta", True, False),
        (True, "gpu", "cta", True, False),
        (True, "cta", "cta", False, True),
    ],
)
def test_actual_wait_reads_the_flag_with_its_declared_scope(
    cross, release_scope, acquire_scope, wide_join, host_only
):
    @cuda_kernel(
        warps=1 if cross else 2,
        grid=2 if cross else 1,
        arch="sm_100a",
        cluster=[2] if cross else None,
        preferred_cluster=[2] if cross else None,
    )
    def kernel(flag: txl.Tensor((1,), txl.u32), out: txl.Tensor((1,), txl.u32)):
        lane = txl.lane_id()
        warp = txl.warp_id()
        cta = cluster_rank([2]) if cross else txl.cta_id()
        actor = cta if cross else warp
        launch = mk.link()
        if not host_only:
            with txl.if_((actor == 0) & (lane == 0)), txl.then_():
                txl.ptx[f"st.release.{release_scope}.global.u32"](flag.ptr_to([0]), txl.uint32(1))
        if wide_join:
            if cross:
                txl.cuda.cluster_sync()
            else:
                txl.ptx.barrier.sync(txl.uint32(0), txl.uint32(64))
        with txl.if_((actor == 1) & (lane == 0)), txl.then_():
            value = txl.local_scalar(txl.u32)
            txl.cuda.wait_until(
                value,
                flag.ptr_to([0]),
                lambda v: v == txl.uint32(1),
                scope=acquire_scope,
                ptx_type="b32",
            )
            with mk.task("capture_observed_word", 0):
                mk.take(launch, 0, owns=W(out[:]))
                txl.ptx.st.global_.u32(out.ptr_to([0]), value)

    report = check_sequence(
        [
            (
                kernel.func,
                dict(
                    flag=np.ones(1, np.uint32) if host_only else np.zeros(1, np.uint32),
                    out=np.zeros(1, np.uint32),
                ),
            )
        ],
        capture=("out",),
        max_workers=1,
        num_sm=2 if cross else 1,
    ).to_dict()
    expected = (
        "error"
        if cross and (not (wide_join or host_only)) and ("cta" in (release_scope, acquire_scope))
        else "clean"
    )
    assert report["verdict"] == expected, report
    if expected == "error":
        assert "unordered write/read on global" in str(report["errors"]), report
    else:
        out = report["outputs"]["out"]
        assert np.frombuffer(
            bytes.fromhex(out["data_hex"]), dtype=np.dtype(out["dtype"])
        ).tolist() == [1]
