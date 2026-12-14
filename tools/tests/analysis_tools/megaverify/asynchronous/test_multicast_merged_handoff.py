"""A multicast TMA completes on each destination CTA's barrier copy: one handoff binds both barriers.

CTA 0 observes CTA 1's payload through the completion on its own copy, not CTA 1's arrival on CTA 1's copy, which
releases none of CTA 1's thread stores to CTA 0's memory.
"""

import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    check,
    clean,
    cluster_rank,
    cuda_kernel,
    error,
)
from tirx_harness import megaverify as mk

LOAD = "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster"


def case(remote_store):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a", cluster=[2])
    def kernel(tm: txl.Ptr(txl.TensorMap)):
        rank, lane = cluster_rank([2]), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((32, 32), txl.u32, align=1024)
        note = pool.alloc((1,), txl.u32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar, scope="cluster")
        bar.init(1)
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()
        txl.ptx.barrier.cluster.arrive.relaxed()
        txl.ptx.barrier.cluster.wait()
        source = R((tm, (0, 32), (0, 32)))
        both = W(stage[:, :], ctas=(0, 2))
        noted = (W(note[:], ctas=(0, 1)),) if remote_store else ()
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(rank == 0), txl.then_(), mk.task("arm", 0, scope="cluster"):
                mk.give(full, 0, at=(0, 0), completion="target", tx=4096, owns=())
            with txl.if_(rank == 1), txl.then_(), mk.task("load", 0, scope="cluster"):
                mk.take(launch, 0, owns=(both, source, *noted))
                if remote_store:
                    mapped = txl.local_scalar(txl.u32)
                    txl.ptx.mapa.shared__cluster.u32(
                        mapped, txl.cuda.cvta_generic_to_shared(note.ptr_to([0])), txl.uint32(0)
                    )
                    txl.ptx.st.shared__cluster.u32(mapped, txl.uint32(5))
                destination = txl.local_scalar(txl.u64)
                txl.ptx.cvta.to.shared__cluster.u64(destination, stage.ptr_to([0, 0]))
                txl.ptx[LOAD](
                    txl.cast(destination, "uint32"),
                    txl.address_of(tm),
                    txl.int32(0),
                    txl.int32(0),
                    bar.ptr_to([0]),
                    txl.uint16(3),
                )
                # The read-only source stays with this Tile to the end of the launch.
                mk.give(full, 0, at=(0, 0), completion="target", tx=4096, owns=(both, *noted))
            with mk.task("use", rank, scope="cluster"):
                mine = (R(stage[:, :]),) + ((R(note[:]),) if remote_store else ())
                with txl.if_(rank == 0), txl.then_():
                    mk.take(full, 0, at=(0, 0), owns=mine)
                with txl.if_(rank == 1), txl.then_():
                    mk.take(full, 0, at=(0, 0), owns=(R(stage[:, :]),))
                value = txl.local_scalar(txl.u32)
                txl.ptx.ld.shared.u32(value, stage.ptr_to([0, 0]))
        txl.cuda.cta_sync()
        txl.ptx.barrier.cluster.arrive()
        txl.ptx.barrier.cluster.wait()

    from tests.analysis_tools.megaverify.support import aligned_copy
    from tirx_harness.numsim.cases import TensorMap

    data = aligned_copy(np.arange(1024, dtype=np.uint32).reshape(32, 32))
    tm = TensorMap(
        base=data,
        dtype="uint32",
        global_shape=(32, 32),
        global_strides=(128,),
        box_shape=(32, 32),
        element_strides=(1, 1),
        swizzle=None,
        fill_mode="none",
    ).numpy()
    return kernel.func, dict(tm=tm)


def test_multicast_payload_reaches_each_destination_through_its_own_barrier():
    clean(check(*case(False), num_sm=2))


def test_a_thread_store_is_not_released_by_an_arrival_on_another_cta_barrier():
    error(check(*case(True), num_sm=2), r"another barrier|not ordered|before")
