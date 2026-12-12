"""TCGEN implicit pipeline order holds only between instructions the same thread issues, and it does
not complete the earlier one; work handed to another Tile must complete first.
"""

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    check,
    clean,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megaverify as mk


def pipeline_case(*, fault=None):
    @cuda_kernel(warps=1, grid=1, arch="sm_100a")
    def kernel():
        lane = txl.lane_id()
        pool = txl.smem_pool()
        source = pool.alloc((1024,), txl.u32, align=1024)
        rhs = pool.alloc((1024,), txl.u32, align=1024)
        address = pool.alloc((1,), txl.u32)
        completed = txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((completed, 1))
        launcher = mk.link()
        done = mk.link(mk.contracts.Mbarrier, completed)

        txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
            address.ptr_to([0]), txl.uint32(32)
        )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        a_desc, b_desc = txl.SmemDescriptor(), txl.SmemDescriptor()
        a_desc.init(source.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
        b_desc.init(rhs.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
        copied = W((address, 0, 8))
        accumulator = W((address, 16, 32))

        with txl.if_(lane == 0), txl.then_():
            with mk.task("initialize"):
                mk.take(launcher, 0, owns=(W(source[:]), W(rhs[:])))
                with txl.serial(1024) as i:
                    txl.ptx.st.shared.u32(source.ptr_to([i]), txl.uint32(0))
                    txl.ptx.st.shared.u32(rhs.ptr_to([i]), txl.uint32(0))
                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(launcher, 0, owns=(W(source[:]), W(rhs[:])))

            owns = (R(source[:]), copied, R(rhs[:]), accumulator)
            with mk.task("copy_and_mma"):
                mk.take(launcher, 1, owns=owns)
                txl.ptx["tcgen05.cp.cta_group::1.128x256b"](base, a_desc.desc)
                if fault == "give_before_completion":
                    mk.give(launcher, 1, owns=owns)
                elif fault == "copy_to_copy":
                    txl.ptx["tcgen05.cp.cta_group::1.128x256b"](base, a_desc.desc)
                else:
                    txl.ptx["tcgen05.mma.cta_group::1.kind::f16"](
                        base + txl.uint32(16),
                        base,
                        b_desc.desc,
                        txl.uint32(0x08040010),
                        *(txl.uint32(0) for _ in range(4)),
                        txl.ptx.pred(False),
                    )
                    # The MMA orders the copy inside the tensor pipeline only;
                    # the copy may still read source until the commit.
                    if fault == "return_source":
                        mk.give(launcher, 1, owns=R(source[:]))
                        owns = owns[1:]
                if fault != "give_before_completion":
                    mk.give(done, 0, at=(0, 0), owns=owns, completion="tcgen05")

            if fault == "return_source":
                with mk.task("overwrite_source"):
                    mk.take(launcher, 4, owns=W(source[:]))
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.ptx.st.shared.u32(source.ptr_to([0]), txl.uint32(1))
                    mk.give(launcher, 4, owns=W(source[:]))

            if fault in (None, "return_source", "copy_to_copy"):
                with mk.task("finish"):
                    mk.take(done, 0, at=(0, 0), owns=owns)
                    mk.give(launcher, 3, owns=owns)

        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func


def test_copy_then_mma_on_one_thread():
    clean(check(pipeline_case()))


def test_copy_to_copy_is_not_a_pipeline_pair():
    error(check(pipeline_case(fault="copy_to_copy")), r"unordered write/write")


def test_unfinished_tcgen_work_cannot_be_given():
    error(
        check(pipeline_case(fault="give_before_completion")),
        r"asynchronous read .*give releases an access not ordered before it",
    )


def test_pipeline_pair_does_not_complete_the_copy_source():
    error(
        check(pipeline_case(fault="return_source")),
        r"asynchronous read .*give releases an access not ordered before it",
    )


def accumulator_case(successor):
    """The first MMA reads A (columns 0..8) and writes D (16..32)."""

    @cuda_kernel(warps=1, grid=1, arch="sm_100a")
    def kernel():
        lane = txl.lane_id()
        pool = txl.smem_pool()
        source = pool.alloc((1024,), txl.u32, align=1024)
        rhs = pool.alloc((1024,), txl.u32, align=1024)
        address = pool.alloc((1,), txl.u32)
        completed = txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((completed, 1))
        launcher = mk.link()
        done = mk.link(mk.contracts.Mbarrier, completed)

        txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
            address.ptr_to([0]), txl.uint32(32)
        )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        a_desc, b_desc = txl.SmemDescriptor(), txl.SmemDescriptor()
        a_desc.init(source.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
        b_desc.init(rhs.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
        a = (address, 0, 8)
        accumulator = (address, 16, 32)

        def mma(accumulate):
            txl.ptx["tcgen05.mma.cta_group::1.kind::f16"](
                base + txl.uint32(16),
                base,
                b_desc.desc,
                txl.uint32(0x08040010),
                *(txl.uint32(0) for _ in range(4)),
                txl.ptx.pred(accumulate),
            )

        with txl.if_(lane == 0), txl.then_():
            with mk.task("initialize"):
                mk.take(launcher, 0, owns=(W(source[:]), W(rhs[:])))
                with txl.serial(1024) as i:
                    txl.ptx.st.shared.u32(source.ptr_to([i]), txl.uint32(0))
                    txl.ptx.st.shared.u32(rhs.ptr_to([i]), txl.uint32(0))
                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(launcher, 0, owns=(W(source[:]), W(rhs[:])))
            with mk.task("fill"):
                owns = (R(source[:]), W(a))
                mk.take(launcher, 1, owns=owns)
                txl.ptx["tcgen05.cp.cta_group::1.128x256b"](base, a_desc.desc)
                mk.give(done, 0, at=(0, 0), owns=owns, completion="tcgen05")
            with mk.task("filled"):
                owns = (R(source[:]), W(a))
                mk.take(done, 0, at=(0, 0), owns=owns)
                mk.give(launcher, 1, owns=owns)

            with mk.task("two_issues"):
                owns = (R(a), R(rhs[:]), W(accumulator))
                mk.take(launcher, 2, owns=owns)
                mma(False)
                if successor == "mma":
                    mma(True)
                else:
                    # MMA-A -> cp is a documented pair; MMA-D -> cp is not.
                    owns = (*owns, R(source[:]))
                    mk.take(launcher, 3, owns=R(source[:]))
                    txl.ptx["tcgen05.cp.cta_group::1.128x256b"](base + txl.uint32(16), a_desc.desc)
                mk.give(done, 1, at=(0, 1), owns=owns, completion="tcgen05")
            with mk.task("finish"):
                mk.take(done, 1, at=(0, 1), owns=owns)
                mk.give(launcher, 4, owns=owns)

        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func


def test_mma_accumulates_on_the_same_thread():
    clean(check(accumulator_case("mma")))


def test_successor_must_order_every_conflicting_operand():
    error(check(accumulator_case("copy")), r"unordered write/write")
