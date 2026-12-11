import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, cuda_kernel
from tirx_harness import megaverify as mk


def collective_sites(*, rounds=1, empty=False, fault=None):
    @cuda_kernel(warps=2, grid=1)
    def kernel(out: txl.Tensor((rounds * 64,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        tid = warp * 32 + lane
        pool = txl.smem_pool()
        data = pool.alloc((64,), txl.i32)
        pool.commit()
        launch = mk.link()
        joint = mk.link(mk.contracts.NamedBarrier, count=64, rendezvous=True)
        for iteration in range(rounds):
            with mk.task("initialize", (iteration, tid)):
                mk.take(launch, 0, owns=W(data[tid : tid + 1]))
                txl.ptx.st.shared.s32(data.ptr_to([tid]), iteration * 64 + tid + 1)
                mk.give(launch, 0, owns=W(data[tid : tid + 1]))

            def drain(role):
                with mk.task("drain_arena", iteration):
                    mk.take(launch, 0, owns=W(data[tid : tid + 1]))
                    if fault != "missing_old_giver" or role != 1:
                        mk.give(joint, 0, at=(1,), owns=W(data[tid : tid + 1]))
                    if fault != "missing_sync" or role != 1:
                        mk.take(
                            joint,
                            0,
                            at=(2 if fault == "wrong_name" and role == 1 else 1,),
                            owns=W(data[:]),
                        )
                    mk.give(launch, 0, owns=W(data[:]))
                    if fault == "duplicate_return" and role == 0:
                        mk.give(launch, 0, owns=W(data[:]))
                    if fault == "write_after_return" and role == 0:
                        txl.ptx.st.shared.s32(data.ptr_to([lane]), -1)

            with txl.if_(warp == 0), txl.then_():
                drain(0)
            with txl.if_(warp == 1), txl.then_():
                drain(1)
            if not empty:
                with txl.if_(warp == 0), txl.then_():
                    with mk.task("consume", (iteration, lane)):
                        mk.take(
                            launch,
                            0,
                            owns=(
                                W(data[lane * 2 : lane * 2 + 2]),
                                W(out[iteration * 64 + lane * 2 : iteration * 64 + lane * 2 + 2]),
                            ),
                        )
                        value = txl.local_scalar(txl.i32)
                        for j in range(2):
                            txl.ptx.ld.shared.s32(value, data.ptr_to([lane * 2 + j]))
                            txl.ptx.st.global_.s32(
                                out.ptr_to([iteration * 64 + lane * 2 + j]), value
                            )
                        mk.give(
                            launch,
                            0,
                            owns=(
                                W(data[lane * 2 : lane * 2 + 2]),
                                W(out[iteration * 64 + lane * 2 : iteration * 64 + lane * 2 + 2]),
                            ),
                        )
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(64))

    return kernel.func, {"out": np.zeros(rounds * 64, np.int32)}


@pytest.mark.parametrize(
    "fault",
    ["missing_old_giver", "missing_sync", "wrong_name", "duplicate_return", "write_after_return"],
)
def test_collective_site_coalescing_preserves_real_obligations(fault):
    report = check(*collective_sites(fault=fault))
    assert report.verdict == "error", report.to_dict()
