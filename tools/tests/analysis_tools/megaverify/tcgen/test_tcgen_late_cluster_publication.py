"""An early local waiter cannot advance a peer's physical generation."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    check,
    clean,
    cluster_rank,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megaverify as mk


def late_peer(*, wrong_phase=False, missing_payload=False):
    @cuda_kernel(warps=2, grid=2, arch="sm_100a", cluster=[2], preferred_cluster=[2])
    def kernel(out: txl.Tensor((2,), txl.i32), flag: txl.Tensor((1,), txl.i32)):
        rank = cluster_rank([2])
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1024,), txl.u32, align=1024)
        address = pool.alloc((1,), txl.i32)
        bar = txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.i32)
        txl.ptx.ld.shared.s32(base, address.ptr_to([0]))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar, domain="cluster")
        first_taken = mk.link(mk.contracts.Counter, flag, publication="eq")
        tm = W((address, 0, 8))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("copy", 0):
                with txl.if_(rank == 1), txl.then_():
                    mk.take(first_taken, 0, at=(0, 1), owns=())
                mk.take(launch, 0, owns=(W(data[:]), tm))
                with txl.serial(1024) as i:
                    txl.ptx.st.shared.u32(data.ptr_to([i]), txl.uint32(0))
                txl.ptx.fence.proxy.async_.shared__cta()
                descriptor = txl.SmemDescriptor()
                descriptor.init(data.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx["tcgen05.cp.cta_group::1.128x256b"](
                    txl.cast(base, "uint32"), descriptor.desc
                )
                payload = (R(data[:]), tm)
                if missing_payload:
                    with txl.if_(rank == 0), txl.then_():
                        mk.give(full, 0, at=(0, 0), completion="tcgen05", owns=payload)
                    with txl.if_(rank == 1), txl.then_():
                        mk.give(full, 0, at=(0, 0), completion="tcgen05", owns=())
                else:
                    mk.give(full, 0, at=(0, 0), completion="tcgen05", owns=payload)
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("consume", 0):
                mk.take(
                    full,
                    0,
                    at=(0, txl.cast(rank == 1, "int32") if wrong_phase else 0),
                    owns=(R(data[:]), tm),
                )
                mk.take(launch, 0, owns=W(out[rank : rank + 1]))
                txl.ptx.st.global_.s32(out.ptr_to([rank]), txl.int32(1))
                mk.give(launch, 0, owns=(R(data[:]), tm, W(out[rank : rank + 1])))
                with txl.if_(rank == 0), txl.then_():
                    mk.give(first_taken, 0, at=(0, 1), owns=())
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(base, "uint32"), txl.uint32(32)
            )

    return kernel.func, {"out": np.zeros(2, np.int32), "flag": np.zeros(1, np.int32)}


def test_late_cluster_peer_uses_actual_commit_generation():
    clean(check(*late_peer(), workers=2, num_sm=2))


@pytest.mark.parametrize("fault", ["wrong_phase", "missing_payload"])
def test_late_peer_still_requires_actual_phase_and_payload(fault):
    error(
        check(*late_peer(**{fault: True}), workers=2, num_sm=2),
        r"(phase|give|live|permission|unreturned|incomplete|released input)",
    )
