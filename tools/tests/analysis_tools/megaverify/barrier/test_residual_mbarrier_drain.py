import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    W,
    check,
    clean,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megaverify as mk


def _drain(*, action="drain"):
    @cuda_kernel(warps=2, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        shared = pool.alloc((1,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("publish", 0):
                mk.take(launch, 0, owns=W(shared[:]))
                txl.ptx.st.shared.s32(shared.ptr_to([0]), txl.int32(7))
                mk.give(ready, 0, at=(0, 0), owns=W(shared[:]))
        txl.cuda.cta_sync()
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            if action == "arrive":
                bar.arrive(0)
            else:
                bar.wait(0, 0)
            if action in ("read", "launcher_write"):
                with mk.task("use_after_drain", 0):
                    if action == "launcher_write":
                        mk.take(launch, 1, owns=W(shared[:]))
                        txl.ptx.st.shared.s32(shared.ptr_to([0]), txl.int32(9))
                        mk.give(launch, 1, owns=W(shared[:]))
                    else:
                        value = txl.local_scalar(txl.i32)
                        txl.ptx.ld.shared.s32(value, shared.ptr_to([0]))

    return kernel.func


def test_residual_terminal_wait_observes_only_physical_completion():
    clean(check(_drain()))


def test_residual_wait_does_not_supply_missing_take():
    error(check(_drain(action="read")), r"(permission|before.*take|unowned)")


def test_residual_wait_does_not_return_another_boundarys_ownership():
    error(check(_drain(action="launcher_write")), r"(live shares|without a give|released input)")


def test_residual_arrival_may_not_start_a_generation_before_the_last_is_consumed():
    # Generation 0 was given but never taken: the next arrival may complete
    # generations a later waiter has not observed (impl-contracts M-gen). A
    # Residual arrival on a boundary's barrier is rejected outright (M-excl).
    # The interpreter's mbarrier protocol rejects the reuse itself first.
    error(
        check(_drain(action="arrive")),
        r"the barrier of a link, outside any give \(M-excl\)|reuses generation \d+ before it was consumed",
    )


def _raw_publication(*, arm=False, before_binding=False):
    @cuda_kernel(warps=2, grid=1)
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        shared = pool.alloc((1,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1 if arm else 2))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar)

        def raw():
            if arm:
                txl.ptx.mbarrier.expect_tx.shared.b64(bar.ptr_to([0]), txl.uint32(0))
            else:
                bar.arrive(0)

        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            if before_binding:
                raw()
            with mk.task("publish", 0):
                mk.take(launch, 0, owns=W(shared[:]))
                txl.ptx.st.shared.s32(shared.ptr_to([0]), txl.int32(7))
                mk.give(ready, 0, at=(0, 0), owns=W(shared[:]))
            if not before_binding:
                raw()
        txl.cuda.cta_sync()
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("consume", 0):
                mk.take(ready, 0, at=(0, 0), owns=W(shared[:]))
                mk.give(launch, 1, owns=W(shared[:]))

    return kernel.func


def test_raw_arrival_cannot_complete_an_owning_take():
    error(check(_raw_publication()), r"the barrier of a link, outside any give \(M-excl\)")


def test_raw_arm_before_first_binding_cannot_supply_a_consumed_phase():
    error(
        check(_raw_publication(arm=True, before_binding=True)),
        r"raw mbarrier operation outside every give touched generation 0",
    )
