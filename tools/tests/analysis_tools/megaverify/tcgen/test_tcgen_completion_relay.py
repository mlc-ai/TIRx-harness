"""A tcgen05 completion another thread observed reaches the issuer through tcgen05 fences around a cluster-scope
mbarrier pair (PTX 9.7.18.6.3, 9.7.18.6.4.4)."""

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    W,
    check,
    clean,
    cluster_rank,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megaverify as mk


def _case(*, before=True, generic=False, after=True):
    @cuda_kernel(warps=2, grid=2, arch="sm_100a", cluster=[2], preferred_cluster=[2])
    def kernel():
        rank = cluster_rank([2])
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        source = pool.alloc((1024,), txl.u32, align=1024)
        address = pool.alloc((1,), txl.u32)
        copied = txl.TCGen05Bar(pool, 1)
        relayed = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((copied, 1), (relayed, 2))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cluster_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        launch = mk.link()
        done = mk.link(mk.contracts.Mbarrier, copied, cta_group=2, cta_mask=3)
        back = mk.link(mk.contracts.Mbarrier, relayed, remote=0, scope="cluster")
        target = W((address, 0, 128, 0, 8), ctas=(0, 2))
        inputs = W(source[:], ctas=(0, 2))
        with txl.if_((rank == 0) & (warp == 0) & (lane == 0)), txl.then_(), mk.task("copy"):
            mk.take(launch, 1, owns=(target, inputs))
            descriptor = txl.SmemDescriptor()
            descriptor.init(source.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
            txl.ptx["tcgen05.cp.cta_group::2.128x256b"](base, descriptor.desc)
            mk.give(done, 0, at=(0, 0), owns=() if generic else inputs, completion="tcgen05")
            mk.take(back, 0, at=(0, 0), owns=())
            if after:
                txl.ptx.tcgen05.fence__after_thread_sync()
            mk.give(launch, 1, owns=(target, inputs) if generic else target)
        with txl.if_((warp == 1) & (lane == 0)), txl.then_(), mk.task("relay", rank):
            mine = () if generic else W(source[:])
            mk.take(done, 0, at=(0, 0), owns=mine)
            mk.give(launch, 2, owns=mine)
            if before:
                txl.ptx.tcgen05.fence__before_thread_sync()
            mk.give(back, 0, at=(0,), owns=())
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cluster_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::2.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func


def _run(**options):
    return check(_case(**options), workers=2, num_sm=2)


def test_a_relayed_tcgen05_completion_orders_the_issuers_tmem_return():
    clean(_run())


def test_a_relayed_completion_does_not_order_generic_memory():
    error(_run(generic=True), r"asynchronous read .*give releases an access not ordered before it")
