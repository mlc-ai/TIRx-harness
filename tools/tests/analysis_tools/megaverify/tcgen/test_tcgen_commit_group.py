import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import check, clean, cuda_kernel, error, init_barriers
from tirx_harness import megaverify as mk


def test_empty_commit_needs_no_tensor_memory_allocation():
    @cuda_kernel(warps=1, grid=1)
    def kernel():
        pool = txl.smem_pool()
        bar = txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        ready = mk.link(mk.contracts.Mbarrier, bar)
        with mk.task("signal"):
            with txl.if_(txl.lane_id() == 0), txl.then_():
                mk.give(ready, 0, owns=(), completion="tcgen05")
        with mk.task("observe"):
            mk.take(ready, 0, owns=())

    clean(check(kernel.func))


def test_a_commit_of_another_group_than_the_kernels_tcgen05_work_is_an_error():
    """The link's declared group (1 by default) issues the commit; group-two work elsewhere conflicts (PTX: one
    cta_group per kernel)."""

    @cuda_kernel(warps=1, grid=2, cluster=[2])
    def kernel():
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        bar = txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        txl.ptx["tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32"](
            address.ptr_to([0]), txl.uint32(32)
        )
        txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned"]()
        ready = mk.link(mk.contracts.Mbarrier, bar)
        with mk.task("commit"):
            with txl.if_(txl.lane_id() == 0), txl.then_():
                mk.give(ready, 0, owns=(), completion="tcgen05")

    error(
        check(kernel.func, workers=2),
        r"tcgen05\.commit uses \.cta_group::1, another tcgen05 instruction",
    )
