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


def late_target(*, fork=True, fault=None):
    readers = 2 if fork else 1

    @cuda_kernel(warps=1, grid=2, arch="sm_100a", cluster=[2], preferred_cluster=[2])
    def kernel(out: txl.Tensor((readers + 1,), txl.i32), flags: txl.Tensor((3,), txl.i32)):
        rank = cluster_rank([2])
        lane = txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        if fault == "wrong_barrier":
            other = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1), *((other, 1),) if fault == "wrong_barrier" else ())
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cluster_sync()
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar, scope="cluster")
        step = mk.link(mk.contracts.Counter, flags)
        for word in range(3):
            mk.give(step, word, at=(word, 0), owns=(), completion="init")
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(rank == 0), txl.then_():
                with mk.task("first-local-publication", 0):
                    mk.take(launch, 0, owns=W(data[:]))
                    txl.ptx.st.shared.s32(data.ptr_to([0]), txl.int32(7))
                    mk.give(full, 0, at=(0,), owns=W(data[:]))
                with mk.task("first-local-reader", 0):
                    mk.take(full, 0, at=(0, 0), owns=R(data[:]))
                    value = txl.local_scalar(txl.i32)
                    txl.ptx.ld.shared.s32(value, data.ptr_to([0]))
                    mk.take(launch, 0, owns=W(out[0:1]))
                    txl.ptx.st.global_.s32(out.ptr_to([0]), value)
                    mk.give(launch, 0, owns=(R(data[:]), W(out[0:1])))
                with mk.task("late-remote-publication", 0):
                    destination = W(data[:], ctas=(1, 2))
                    mk.take(launch, 0, owns=destination)
                    remote_data, remote_bar = (
                        txl.local_scalar(txl.u32),
                        txl.local_scalar(txl.u32),
                    )
                    txl.ptx.mapa.shared__cluster.u32(
                        remote_data,
                        txl.cuda.cvta_generic_to_shared(data.ptr_to([0])),
                        txl.uint32(1),
                    )
                    txl.ptx.mapa.shared__cluster.u32(
                        remote_bar,
                        txl.cuda.cvta_generic_to_shared(
                            (other if fault == "wrong_barrier" else bar).ptr_to([0])
                        ),
                        txl.uint32(1),
                    )
                    txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.b32(
                        remote_data, txl.uint32(42), remote_bar
                    )
                    mk.give(step, 0, at=(0, 1), owns=())
                    mk.take(step, 1, at=(1, 1), owns=())
                    mk.give(
                        full,
                        0,
                        at=(0,),
                        owns=() if fault == "missing_payload" else destination,
                        completion="target",
                    )
                    mk.give(step, 2, at=(2, 1), owns=())
            with txl.if_(rank == 1), txl.then_():
                with mk.task("late-arm", 0):
                    mk.take(step, 0, at=(0, 1), owns=())
                    mk.give(step, 1, at=(1, 1), owns=())
                    mk.take(step, 2, at=(2, 1), owns=())
                    mk.give(full, 0, at=(0,), owns=(), completion="target", tx=4)
                for reader in range(readers):
                    with mk.task("remote-reader", reader):
                        mk.take(
                            full,
                            0,
                            at=(0, 1 if fault == "wrong_phase" else 0),
                            owns=R(data[:]),
                        )
                        value = txl.local_scalar(txl.i32)
                        txl.ptx.ld.shared.s32(value, data.ptr_to([0]))
                        mk.take(launch, reader, owns=W(out[reader + 1 : reader + 2]))
                        txl.ptx.st.global_.s32(out.ptr_to([reader + 1]), value)
                        mk.give(
                            launch,
                            reader,
                            owns=(R(data[:]), W(out[reader + 1 : reader + 2])),
                        )
        txl.cuda.cluster_sync()

    return kernel.func, dict(out=np.full(readers + 1, -1, np.int32), flags=np.zeros(3, np.int32))


@pytest.mark.parametrize("fork", [False, True])
@pytest.mark.parametrize("workers", [1, 2])
def test_late_target_registration_preserves_completion_and_read_forks(fork, workers):
    report = check_sequence(
        [late_target(fork=fork)],
        capture=("out",),
        max_workers=workers,
        num_sm=2,
    ).to_dict()
    assert report["verdict"] == "clean", report
    actual = np.frombuffer(bytes.fromhex(report["outputs"]["out"]["data_hex"]), np.int32)
    np.testing.assert_array_equal(actual, [7, 42, 42] if fork else [7, 42])


@pytest.mark.parametrize("fault", ["wrong_phase", "wrong_barrier", "missing_payload"])
def test_late_target_still_requires_its_actual_phase_barrier_and_payload(fault):
    expected = {
        "wrong_phase": r"deadlock",
        "wrong_barrier": r"deadlock",
        "missing_payload": r"of which 0 are given to it .* R needs every share",
    }
    error(
        check(
            *late_target(fault=fault),
            workers=2,
            num_sm=2,
            native_loop_iteration_budget=64,
        ),
        expected[fault],
    )
