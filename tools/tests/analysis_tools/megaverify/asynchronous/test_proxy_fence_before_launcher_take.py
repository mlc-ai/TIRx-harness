import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    aligned_copy,
    cluster_rank,
    cuda_kernel,
    init_barriers,
)
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check_sequence


def case(*, topology="named", fence="before_take", join=True):
    cross = topology == "grid"

    @cuda_kernel(
        warps=1 if cross else 2,
        grid=2 if cross else 1,
        arch="sm_100a",
        cluster=[2] if cross else None,
    )
    def kernel(
        payload: txl.Tensor((4,), txl.u32),
        counter: txl.Tensor((1,), txl.u32),
        out: txl.Tensor((1,), txl.u32),
    ):
        warp, lane, cta = txl.warp_id(), txl.lane_id(), txl.cta_id()
        rank = cluster_rank([2]) if cross else cta
        actor = rank if cross else warp
        smem = txl.smem_pool()
        loaded = smem.alloc((4,), txl.u32, align=128)
        barrier = txl.MBarrier(smem, 1)
        smem.commit()
        init_barriers((barrier, 1))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, barrier)
        if cross:
            join_link = mk.link(mk.contracts.Counter, counter, sense=True)
        else:
            join_link = mk.link(mk.contracts.NamedBarrier, count=64, rendezvous=True)
        with txl.if_((actor == 0) & (lane == 0)), txl.then_():
            with mk.task("writer", 0):
                mk.take(launch, 5620, owns=W(payload[:]))
                for col in range(4):
                    txl.ptx.st.global_.u32(payload.ptr_to([col]), txl.uint32(73 + col))
                mk.give(launch, 5620, owns=W(payload[:]))
        if fence == "before_join":
            with txl.if_((actor == 1) & (lane == 0)), txl.then_():
                txl.ptx.fence.proxy.async_.global_()
        sent = W(payload[0 : txl.Select((actor == 0) & (lane == 0), 4, 0)])
        got = R(payload[0 : txl.Select((actor == 1) & (lane == 0), 4, 0)])
        if join:
            if cross:
                txl.cuda.warp_sync()
                with txl.if_(lane == 0), txl.then_():
                    with mk.task("join", actor):
                        mk.take(launch, 1, owns=sent)
                        mk.give(join_link, 0, at=(0, 2), flip=cta == 0, owns=sent)
                    with mk.task("join_after", actor):
                        mk.take(join_link, 0, at=(0, 2), owns=got)
                        mk.give(launch, 2, owns=got)
                txl.cuda.warp_sync()
            else:
                with mk.task("join", actor):
                    mk.take(launch, 1, owns=sent)
                    mk.give(join_link, 0, at=(3,), owns=sent)
                with mk.task("join_after", actor):
                    mk.take(join_link, 0, at=(3,), owns=got)
                    mk.give(launch, 2, owns=got)
        if fence == "other_lane":
            with txl.if_((actor == 1) & (lane == 1)), txl.then_():
                txl.ptx.fence.proxy.async_.global_()
        with txl.if_((actor == 1) & (lane == 0)), txl.then_():
            if fence == "wrong_domain":
                txl.ptx.fence.proxy.async_.shared__cta()
            if fence == "before_take":
                txl.ptx.fence.proxy.async_.global_()
            with mk.task("consumer", 0):
                mk.take(launch, 9001, owns=(R(payload[:]), W(loaded[:]), W(out[:])))
                if fence == "after_take":
                    txl.ptx.fence.proxy.async_.global_()
                txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                    loaded.ptr_to([0]), payload.ptr_to([0]), txl.uint32(16), barrier.ptr_to([0])
                )
                mk.give(
                    ready,
                    0,
                    at=(0, 0),
                    completion="target",
                    tx=16,
                    owns=(R(payload[:]), W(loaded[:]), W(out[:])),
                )
            with mk.task("consumer_read", 0):
                mk.take(ready, 0, at=(0, 0), owns=(R(payload[:]), W(loaded[:]), W(out[:])))
                value = txl.local_scalar(txl.u32)
                txl.ptx.ld.shared.u32(value, loaded.ptr_to([0]))
                txl.ptx.st.global_.u32(out.ptr_to([0]), value)
                mk.give(launch, 9001, owns=(R(payload[:]), W(loaded[:]), W(out[:])))

    return kernel.func, dict(
        payload=aligned_copy(np.zeros(4, np.uint32)),
        counter=np.zeros(1, np.uint32),
        out=np.zeros(1, np.uint32),
    )


@pytest.mark.parametrize("topology", ["named", "grid"])
@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(
    "variant",
    [
        "before_take",
        "after_take",
        "missing_join",
        "missing_fence",
        "before_join",
        "other_lane",
        "wrong_domain",
    ],
)
def test_actual_consumer_proxy_fence_before_launcher_take(topology, workers, variant):
    selected_fence = {"missing_join": "before_take", "missing_fence": "none"}.get(variant, variant)
    f, inputs = case(topology=topology, fence=selected_fence, join=variant != "missing_join")
    report = check_sequence(
        [(f, inputs)], capture=("out",), max_workers=workers, num_sm=2 if topology == "grid" else 1
    ).to_dict()
    if variant in ("before_take", "after_take"):
        assert report["verdict"] == "clean", report
        out = report["outputs"]["out"]
        actual = np.frombuffer(bytes.fromhex(out["data_hex"]), dtype=out["dtype"]).reshape(
            out["shape"]
        )
        np.testing.assert_array_equal(actual, np.array([73], np.uint32))
    else:
        assert report["verdict"] == "error", report
        expected = (
            "cannot be supplied by the Launcher"
            if variant == "missing_join"
            else "cross-proxy handoff without a proxy fence"
        )
        assert any(expected in error for error in report["errors"]), report
