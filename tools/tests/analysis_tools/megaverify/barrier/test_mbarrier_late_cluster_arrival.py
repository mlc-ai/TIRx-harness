import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    check,
    cluster_rank,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check_sequence


def late_arrival(*, target=False, fault=None):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a", cluster=[2], preferred_cluster=[2])
    def kernel(out: txl.Tensor((6,), txl.i32), flag: txl.Tensor((1,), txl.i32)):
        rank = cluster_rank([2])
        lane = txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar, domain="cluster")
        first_taken = mk.link(mk.contracts.Counter, flag)
        mk.give(first_taken, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_(lane == 0), txl.then_():
            with txl.serial(3) as turn:
                with mk.task("produce", (rank, turn)):
                    with txl.if_(rank == 1), txl.then_():
                        mk.take(first_taken, turn, at=(0, turn + 1), owns=())
                    mk.take(launch, 0, owns=W(data[:]))
                    txl.ptx.st.shared.s32(data.ptr_to([0]), turn * 10 + rank + 7)
                    mk.give(launch, 0, owns=W(data[:]))
                    mk.take(launch, 0, owns=R(data[:]))
                    with txl.if_((rank == 0) | txl.bool(fault != "missing_arrival")), txl.then_():
                        payload = (
                            R(data[: txl.if_then_else(rank == 1, 0, 1)])
                            if fault == "missing_payload"
                            else R(data[:])
                        )
                        mk.give(
                            full,
                            0,
                            at=(0,),
                            owns=payload,
                            completion="target" if target else "thread",
                            tx=0 if target else None,
                        )
                with mk.task("consume", (rank, turn)):
                    parity = (
                        (turn & 1) ^ txl.cast(rank == 1, "int32")
                        if fault == "wrong_phase"
                        else turn & 1
                    )
                    mk.take(full, 0, at=(0, parity), owns=R(data[:]))
                    value = txl.local_scalar(txl.i32)
                    txl.ptx.ld.shared.s32(value, data.ptr_to([0]))
                    index = turn * 2 + rank
                    mk.take(launch, index, owns=W(out[index : index + 1]))
                    txl.ptx.st.global_.s32(out.ptr_to([index]), value)
                    mk.give(launch, index, owns=(R(data[:]), W(out[index : index + 1])))
                    with txl.if_(rank == 0), txl.then_():
                        mk.give(first_taken, turn, at=(0, turn + 1), owns=())

    return kernel.func, dict(out=np.full(6, -1, np.int32), flag=np.zeros(1, np.int32))


@pytest.mark.parametrize("target", [False, True])
@pytest.mark.parametrize("workers", [1, 2])
def test_late_peer_arrival_keeps_its_actual_generation(target, workers):
    report = check_sequence(
        [late_arrival(target=target)], capture=("out",), max_workers=workers, num_sm=2
    ).to_dict()
    assert report["verdict"] == "clean", report
    actual = np.frombuffer(bytes.fromhex(report["outputs"]["out"]["data_hex"]), np.int32)
    np.testing.assert_array_equal(actual, [7, 8, 17, 18, 27, 28])


@pytest.mark.parametrize("target", [False, True])
@pytest.mark.parametrize("fault", ["wrong_phase", "missing_arrival", "missing_payload"])
def test_late_peer_still_needs_its_release_and_payload(target, fault):
    error(
        check(
            *late_arrival(target=target, fault=fault),
            workers=2,
            num_sm=2,
            native_loop_iteration_budget=64,
        ),
        r"phase|generation|arrival|deadlock|permission|live|unreturned|released input|no given share or voucher",
    )
