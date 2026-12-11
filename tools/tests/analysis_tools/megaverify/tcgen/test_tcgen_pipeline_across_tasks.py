"""TCGEN pipeline order across tasks of one warp (PTX ISA 9.5, 9.7.18.6.2).

A task may give Tensor Memory whose TCGEN access is still in flight. The
access travels with the bytes: the taker's first TCGEN access must be its
pipeline successor (same warp, a pair of the table), or follow its completion
(a later commit of the same thread tracks it).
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


def case(variant):
    @cuda_kernel(warps=1, grid=1, arch="sm_100a")
    def kernel():
        lane = txl.lane_id()
        pool = txl.smem_pool()
        source = pool.alloc((1024,), txl.u32, align=1024)
        rhs = pool.alloc((1024,), txl.u32, align=1024)
        address = pool.alloc((1,), txl.u32)
        completed = txl.TCGen05Bar(pool, 3)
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

        def mma():
            # Reads A (columns 0..8), writes D (16..32).
            txl.ptx["tcgen05.mma.cta_group::1.kind::f16"](
                base + txl.uint32(16),
                base,
                b_desc.desc,
                txl.uint32(0x08040010),
                *(txl.uint32(0) for _ in range(4)),
                txl.ptx.pred(False),
            )

        def copy(column):
            txl.ptx["tcgen05.cp.cta_group::1.128x256b"](base + txl.uint32(column), a_desc.desc)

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
                copy(0)
                mk.give(done, 0, at=(0, 0), owns=owns, completion="tcgen05")
            with mk.task("filled"):
                owns = (R(source[:]), W(a))
                mk.take(done, 0, at=(0, 0), owns=owns)
                mk.give(launcher, 1, owns=owns)

            with mk.task("first"):
                mk.take(launcher, 2, owns=(W(a), R(rhs[:]), W(accumulator)))
                mma()
                # B is read from shared memory, which the pipeline does not
                # order: the task keeps it (returned at the end of the launch).
                mk.give(launcher, 2, owns=(W(a), W(accumulator)))

            if variant == "a_then_copy":
                # MMA A read -> cp write: a pair of the table.
                with mk.task("second"):
                    owns = (W(a), R(source[:]))
                    mk.take(launcher, 4, owns=owns)
                    copy(0)
                    mk.give(done, 1, at=(1, 0), owns=owns, completion="tcgen05")
                with mk.task("finish"):
                    mk.take(done, 1, at=(1, 0), owns=owns)
                    mk.give(launcher, 4, owns=owns)
            elif variant == "d_then_copy":
                # MMA D write -> cp write: not a pair.
                with mk.task("second"):
                    owns = (W(accumulator), R(source[:]))
                    mk.take(launcher, 4, owns=owns)
                    copy(16)
                    mk.give(done, 1, at=(1, 0), owns=owns, completion="tcgen05")
                with mk.task("finish"):
                    mk.take(done, 1, at=(1, 0), owns=owns)
                    mk.give(launcher, 4, owns=owns)
            else:
                waits = variant == "commit_then_copy"
                with mk.task("second"):
                    mk.take(launcher, 4, owns=W(accumulator))
                    if waits:
                        mk.give(done, 1, at=(1, 0), owns=W(accumulator), completion="tcgen05")
                    else:
                        mk.give(done, 1, at=(1, 0), owns=(), completion="tcgen05")
                        mk.give(launcher, 4, owns=W(accumulator))
                with mk.task("third"):
                    owns = (W(accumulator), R(source[:]))
                    if waits:
                        mk.take(done, 1, at=(1, 0), owns=W(accumulator))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                    else:
                        mk.take(launcher, 4, owns=W(accumulator))
                    mk.take(launcher, 5, owns=R(source[:]))
                    copy(16)
                    mk.give(done, 2, at=(2, 0), owns=owns, completion="tcgen05")
                with mk.task("finish"):
                    if not waits:
                        mk.take(done, 1, at=(1, 0), owns=())
                    mk.take(done, 2, at=(2, 0), owns=owns)
                    mk.give(launcher, 5, owns=owns)

        # The lane that observed the last commit fences before the barrier the
        # deallocating warp synchronizes with (PTX 9.7.18.6.3, 9.7.18.7.1).
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func


def test_a_read_in_flight_is_pipelined_before_the_next_tasks_copy():
    clean(check(case("a_then_copy")))


def test_d_write_in_flight_is_not_pipelined_before_a_copy():
    error(check(case("d_then_copy")), r"unordered write/write")


def test_a_later_commit_of_the_thread_completes_earlier_work():
    clean(check(case("commit_then_copy")))


def test_without_observing_the_commit_the_copy_races():
    error(check(case("commit_no_wait")), r"unordered write/write")
