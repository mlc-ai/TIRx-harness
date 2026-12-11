"""An explicit complete_tx is relaxed: the handoff orders no access before its taker. Whether the taker is ordered
after the bytes' accesses otherwise is not modeled, so a give it completes that names bytes is incomplete (PTX names
no defect in it)."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    check,
    clean,
    cuda_kernel,
    init_barriers,
)
from tirx_harness import megaverify as mk


def _case(publish_data):
    @cuda_kernel(warps=1, grid=1, arch="sm_100a")
    def kernel(source: txl.Tensor((4,), txl.u32)):
        pool = txl.smem_pool()
        stage = pool.alloc((4,), txl.u32, align=16)
        loaded_bar, credit_bar = txl.MBarrier(pool, 1), txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((loaded_bar, 1), (credit_bar, 1))
        launch = mk.link()
        loaded = mk.link(mk.contracts.Mbarrier, loaded_bar)
        credit = mk.link(mk.contracts.Mbarrier, credit_bar)
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with mk.task("copy"):
                mk.take(launch, 0, owns=(R(source[:]), W(stage[:])))
                mk.give(loaded, 0, at=(0, 0), owns=(), completion="target", tx=16)
                txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                    stage.ptr_to([0]), source.ptr_to([0]), txl.uint32(16), loaded_bar.ptr_to([0])
                )
                mk.give(loaded, 0, at=(0, 0), owns=(R(source[:]), W(stage[:])), completion="target")
            with mk.task("credit"):
                mk.take(loaded, 0, at=(0, 0), owns=W(stage[:]))
                mk.give(credit, 0, at=(0, 0), owns=(), completion="target", tx=16)
                address = txl.local_scalar("uint64")
                txl.ptx.mapa.shared__cluster.u64(address, credit_bar.ptr_to([0]), txl.uint32(0))
                txl.ptx.mbarrier.complete_tx.relaxed.cluster.b64(
                    address, txl.uint32(16), pred=txl.uint32(1)
                )
                mk.give(
                    credit,
                    0,
                    at=(0, 0),
                    owns=W(stage[:]) if publish_data else (),
                    completion="target",
                )
                if not publish_data:
                    mk.give(launch, 0, owns=W(stage[:]))
            # The wait in an occurrence of its own (a give and its take belong to different Tile occurrences).
            with mk.task("credit_wait"):
                mk.take(credit, 0, at=(0, 0), owns=())

    return kernel.func, {"source": np.arange(4, dtype=np.uint32)}


def _incomplete(report):
    data = report.to_dict()
    assert data["verdict"] == "incomplete", data
    assert any("relaxed complete_tx cannot release permissions" in m for m in data["incomplete"]), (
        data["incomplete"]
    )


@pytest.mark.parametrize("publish_data", [False, True])
def test_relaxed_credit_has_no_data_release(publish_data):
    report = check(*_case(publish_data))
    if publish_data:
        _incomplete(report)
    else:
        clean(report)


def _cross_thread():
    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(source: txl.Tensor((4,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((4,), txl.u32, align=16)
        loaded_bar, credit_bar = txl.MBarrier(pool, 1), txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((loaded_bar, 1), (credit_bar, 1))
        launch = mk.link()
        loaded = mk.link(mk.contracts.Mbarrier, loaded_bar)
        credit = mk.link(mk.contracts.Mbarrier, credit_bar)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("copy"):
                mk.take(launch, 0, owns=(R(source[:]), W(stage[:])))
                mk.give(loaded, 0, at=(0, 0), owns=(), completion="target", tx=16)
                txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                    stage.ptr_to([0]), source.ptr_to([0]), txl.uint32(16), loaded_bar.ptr_to([0])
                )
                mk.give(loaded, 0, at=(0, 0), owns=(R(source[:]), W(stage[:])), completion="target")
            with mk.task("publish"):
                mk.take(loaded, 0, at=(0, 0), owns=W(stage[:]))
                txl.ptx.mbarrier.complete_tx.relaxed.cta.shared__cta.b64(
                    credit_bar.ptr_to([0]), txl.uint32(16)
                )
                mk.give(credit, 0, at=(0, 0), owns=W(stage[:]), completion="target")
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            value = txl.local_scalar(txl.u32)
            # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
            # belong to different Tile occurrences).
            with mk.task("read_arrive"):
                mk.give(credit, 0, at=(0, 0), owns=(), completion="target", tx=16)
            with mk.task("read"):
                mk.take(credit, 0, at=(0, 0), owns=W(stage[:]))
                txl.ptx.ld.shared.u32(value, stage.ptr_to([0]))
                mk.give(launch, 1, owns=W(stage[:]))

    return kernel.func, {"source": np.arange(4, dtype=np.uint32)}


def test_relaxed_credit_does_not_order_the_taker_after_the_copy():
    _incomplete(check(*_cross_thread()))
