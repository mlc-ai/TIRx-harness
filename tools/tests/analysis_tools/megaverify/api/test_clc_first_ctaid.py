"""Every cluster but cluster 0 waits for cluster 0's done flag, so cluster 0 claims every cluster that has not
started; a mis-decoded item takes a word another item already holds."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, error
from tirx_harness import megaverify as mk
from tvm_tirx.backend.cuda.ptx.engine import SINK

GRID = (2, 2, 2)


def clc_items(*, grid=GRID, cluster=(1, 1, 1), decode="scalar", predicated=True, ignore=(), sms=4):
    gx, gy, gz = grid
    ctas_per_cluster = cluster[0] * cluster[1] * cluster[2]
    multicast = ".multicast::cluster::all" if ctas_per_cluster > 1 else ""

    @txl.kernel(check_ir=False)
    def kernel(out: txl.Tensor((gx * gy * gz,), txl.i32), done: txl.Tensor((1,), txl.i32)):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=list(grid), block=32, cluster=list(cluster)),
            backend_config={"cuda": {"arch": "sm_100a"}},
        )
        lane = txl.lane_id()
        rank = txl.cuda.cluster_cta_id("x") + cluster[0] * (
            txl.cuda.cluster_cta_id("y") + cluster[1] * txl.cuda.cluster_cta_id("z")
        )
        pool = txl.smem_pool()
        full = txl.TMABar(pool, 1)
        response = pool.alloc((4,), "uint32", align=16)
        pool.commit()
        with txl.if_(lane == 0), txl.then_():
            full.init(1)
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cluster_sync()
        launch = mk.link()
        offset = [txl.cuda.cluster_cta_id(axis) for axis in "xyz"]
        first = [
            txl.local_scalar("int32", init=txl.cuda.block_idx(axis) - offset[i])
            for i, axis in enumerate("xyz")
        ]
        claimer = (
            (txl.cuda.block_idx("x") < cluster[0])
            & (txl.cuda.block_idx("y") < cluster[1])
            & (txl.cuda.block_idx("z") < cluster[2])
        )
        valid = txl.local_scalar("int32", init=1)
        phase = txl.local_scalar("int32", init=0)
        with txl.while_(valid != 0):
            with txl.if_(lane == 0), txl.then_():
                x, y, z = (first[i] + offset[i] for i in range(3))
                item = (z * gy + y) * gx + x
                with mk.task("item", item):
                    mk.take(launch, item, owns=W(out[item : item + 1]))
                    txl.ptx.st.global_.s32(out.ptr_to([item]), txl.int32(1))
            with txl.if_(claimer):
                with txl.then_():
                    with txl.if_((lane == 0) & (rank == 0)), txl.then_():
                        txl.ptx[
                            f"clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes"
                            f"{multicast}.b128"
                        ](txl.address_of(response[0]), txl.address_of(full.buf[0]))
                    with txl.if_(lane == 0), txl.then_():
                        full.arrive(0, 16)
                    full.wait(0, phase)
                    txl.assign(phase, phase ^ 1)
                    payload = txl.local_scalar("uint128")
                    canceled = txl.local_scalar("uint32")
                    txl.ptx.ld.acquire.cta.shared.b128(payload, txl.address_of(response[0]))
                    txl.ptx.clusterlaunchcontrol.query_cancel.is_canceled.pred.b128(
                        canceled, payload
                    )
                    pred = canceled if predicated else None
                    if decode == "v4":
                        txl.ptx.clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128(
                            first[0], first[1], first[2], SINK, payload, pred=pred
                        )
                    else:
                        for axis, coordinate in zip("xyz", first):
                            getattr(
                                txl.ptx.clusterlaunchcontrol.query_cancel,
                                f"get_first_ctaid__{axis}",
                            ).b32.b128(coordinate, payload, pred=pred)
                    for axis in ignore:
                        txl.assign(first[axis], txl.int32(0))
                    txl.assign(valid, txl.cast(canceled, "int32"))
                    # The response's next try_cancel write follows every CTA's read of it.
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.cuda.cluster_sync()
                with txl.else_():
                    txl.assign(valid, 0)
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(claimer):
                with txl.then_():
                    with txl.if_(rank == 0), txl.then_():
                        txl.ptx["st.release.gpu.global.s32"](done.ptr_to([0]), txl.int32(1))
                with txl.else_():
                    flag = txl.local_scalar("int32", init=0)
                    with txl.while_(flag == 0):
                        txl.ptx["ld.acquire.gpu.global.s32"](flag, done.ptr_to([0]))

    inputs = {"out": np.zeros(gx * gy * gz, np.int32), "done": np.zeros(1, np.int32)}
    return check(kernel.func, inputs, num_sm=sms)


@pytest.mark.parametrize("decode", ["scalar", "v4"])
def test_cancelled_items_decode_x_y_z(decode):
    report = clc_items(decode=decode)
    clean(report)
    assert report.to_dict()["execution"]["cancelled_cluster_count"] == 4


def test_cancelled_cluster_first_cta_along_y():
    report = clc_items(grid=(2, 4, 2), cluster=(1, 2, 1), sms=8)
    clean(report)
    assert report.to_dict()["execution"]["cancelled_cluster_count"] == 4


@pytest.mark.parametrize("ignore", [(2,), (1, 2)])
def test_ignoring_y_or_z_takes_another_items_word(ignore):
    error(clc_items(ignore=ignore), r"Launcher take of out\[\d+:\d+\] \(W\) cannot be supplied")


def test_get_first_ctaid_on_a_failed_response_is_an_error():
    error(clc_items(predicated=False), r"failed try_cancel is undefined")
