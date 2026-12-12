import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.fixtures.mega_moe_tcgen_carrier_frontier import case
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


@pytest.mark.parametrize("workers", [1, 2])
def test_real_tcgen_completion_carries_its_prior_global_acquisition(workers):
    clean(check(*case(), workers=workers))


@pytest.mark.parametrize("fault", ["wrong_phase", "omit_commit", "acquire"])
def test_global_carrier_still_requires_real_publication_and_completion(fault):
    error(
        check(*case(**{fault: fault != "acquire"})),
        (
            "cannot be supplied by the Launcher"
            if fault == "acquire"
            else r"(?i)give|permission|phase|deadlock|completion|arriv"
        ),
    )


def late_global_publication(
    *, following_issue=False, reclaim=False, omit_return=False, intermediate_commit=False
):
    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel(payload: txl.Tensor((1,), txl.i32), out: txl.Tensor((1,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        source = pool.alloc((1024,), txl.u32, align=1024)
        address = pool.alloc((1,), txl.i32)
        source_bar = txl.MBarrier(pool, 1)
        issued_bar = txl.MBarrier(pool, 1)
        late_bar = txl.MBarrier(pool, 1)
        done_bar = txl.TCGen05Bar(pool, 1)
        operand_bar = txl.TCGen05Bar(pool, 1)
        back_bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers(
            (source_bar, 1),
            (issued_bar, 1),
            (late_bar, 1),
            (done_bar, 1),
            (operand_bar, 1),
            (back_bar, 1),
        )
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar("int32")
        txl.ptx.ld.shared.s32(base, address.ptr_to([0]))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, source_bar)
        issued = mk.link(mk.contracts.Mbarrier, issued_bar)
        late = mk.link(mk.contracts.Mbarrier, late_bar)
        done = mk.link(mk.contracts.Mbarrier, done_bar)
        operand = mk.link(mk.contracts.Mbarrier, operand_bar)
        back = mk.link(mk.contracts.Mbarrier, back_bar)
        tm = (W((address, 0, 8)),)
        if following_issue:
            tm += (W((address, 8, 16)),)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("source_then_late_global_writer", 0):
                mk.take(launch, 0, owns=(W(source[:]), W(payload[:])))
                with txl.serial(1024) as i:
                    txl.ptx.st.shared.u32(source.ptr_to([i]), txl.uint32(0))
                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(ready, 0, at=(0, 0), owns=R(source[:]))
                mk.take(issued, 0, at=(0, 0), owns=())
                txl.ptx.st.global_.s32(payload.ptr_to([0]), txl.int32(17))
                mk.give(late, 0, at=(0, 0), owns=R(payload[:]))
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("issue_before_global_acquisition", 0):
                mk.take(ready, 0, at=(0, 0), owns=R(source[:]))
                mk.take(launch, 0, owns=tm)
                descriptor = txl.SmemDescriptor()
                descriptor.init(source.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx["tcgen05.cp.cta_group::1.128x256b"](
                    txl.cast(base, "uint32"), descriptor.desc
                )
                mk.give(issued, 0, at=(0, 0), owns=())
                mk.take(late, 0, at=(0, 0), owns=R(payload[:]))
                if following_issue:
                    txl.ptx["tcgen05.cp.cta_group::1.128x256b"](
                        txl.cast(base + 8, "uint32"), descriptor.desc
                    )
                completed = (R(payload[:]), *tm)
                if intermediate_commit:
                    mk.give(operand, 0, at=(0, 0), owns=R(source[:]), completion="tcgen05")
                else:
                    completed += (R(source[:]),)
                mk.give(done, 0, at=(0, 0), completion="tcgen05", owns=completed)
        with txl.if_((warp == 2) & (lane == 0)), txl.then_():
            with mk.task("consumer_of_late_global_data", 0):
                completed = (R(payload[:]), *tm)
                if not intermediate_commit:
                    completed += (R(source[:]),)
                mk.take(done, 0, at=(0, 0), owns=completed)
                if intermediate_commit:
                    mk.take(operand, 0, at=(0, 0), owns=R(source[:]))
                mk.take(launch, 0, owns=W(out[:]))
                value = txl.local_scalar("int32")
                txl.ptx.ld.global_.s32(value, payload.ptr_to([0]))
                txl.ptx.st.global_.s32(out.ptr_to([0]), value)
                returned = (R(source[:]), W(out[:]), *tm)
                carried = () if omit_return else (R(payload[:]),)
                if reclaim:
                    mk.give(launch, 0, owns=returned)
                    mk.give(back, 0, at=(0, 0), owns=carried)
                else:
                    mk.give(launch, 0, owns=returned + carried)
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        if reclaim:
            with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                with mk.task("reclaim_carried_global_read", 0):
                    mk.take(back, 0, at=(0, 0), owns=W(payload[:]))
                    txl.ptx.st.global_.s32(payload.ptr_to([0]), txl.int32(29))
                    mk.give(launch, 0, owns=W(payload[:]))
            txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(base, "uint32"), txl.uint32(32)
            )

    return kernel.func, {"payload": np.zeros(1, np.int32), "out": np.zeros(1, np.int32)}


@pytest.mark.parametrize("workers", [1, 2])
def test_commit_does_not_publish_work_acquired_after_its_last_issue(workers):
    error(check(*late_global_publication(), workers=workers), "does not happen after its take")


@pytest.mark.parametrize("workers", [1, 2])
def test_a_real_later_issue_can_carry_the_new_acquisition(workers):
    clean(check(*late_global_publication(following_issue=True), workers=workers))


@pytest.mark.parametrize("omit_return", [False, True])
def test_carried_global_share_remains_required_by_the_next_writer(omit_return):
    report = check(
        *late_global_publication(following_issue=True, reclaim=True, omit_return=omit_return)
    )
    if omit_return:
        error(report, r"(?i)live|held|reader|share|permission")
    else:
        clean(report)


@pytest.mark.parametrize("workers", [1, 2])
def test_second_real_commit_carries_the_same_prior_acquisition(workers):
    clean(
        check(
            *late_global_publication(following_issue=True, intermediate_commit=True),
            workers=workers,
        )
    )
