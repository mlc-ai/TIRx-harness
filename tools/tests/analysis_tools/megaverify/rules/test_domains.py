"""Section numbers refer to tools/docs/megaverify/checker-design.md."""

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
    lane0,
    warning,
    write,
)
from tirx_harness import megaverify as mk


def _residual_then_tile(residual_index):
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((64,), txl.i32)
        pool.commit()
        launcher = mk.link()
        with lane0(0):
            write(data, residual_index, 7)
        with lane0(0):
            with mk.task("owner"):
                mk.take(launcher, 0, owns=data[0:32])
                write(data, 0)

    return kernel.func


def test_a_residual_write_disjoint_from_every_tile_region_is_clean():
    clean(check(_residual_then_tile(40)))


def test_a_residual_write_overlapping_a_tile_region_is_rejected():
    """§3.6: Residual and Tile regions must be physically disjoint."""
    error(check(_residual_then_tile(0)), r"is Residual memory written outside every Tile")


def _residual_read_then_link_take(residual_index):
    """Warp 0 reads `x` in the Residual; warp 1 takes R(x[0:32]) from the launch and gives it, and warp 2 takes W."""

    @cuda_kernel(warps=3, grid=1, check_ir=False)
    def kernel(x: txl.Tensor((64,), txl.i32)):
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launcher = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar)
        with lane0(0):
            value = txl.local_scalar(txl.i32)
            txl.ptx.ld.global_.s32(value, x.ptr_to([residual_index]))
        with lane0(1):
            with mk.task("give"):
                # The Residual read reaches the checker first.
                spin = txl.local_scalar("int32", init=0)
                with txl.serial(256, unroll=False):
                    txl.assign(spin, spin + 1)
                mk.take(launcher, 0, owns=R(x[0:32]))
                mk.give(ready, 0, owns=R(x[0:32]))
        with lane0(2):
            with mk.task("write"):
                mk.take(ready, 0, owns=W(x[0:32]))
                txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(1))

    return kernel.func, {"x": np.zeros(64, dtype=np.int32)}


def test_a_residual_read_disjoint_from_a_link_take_is_clean():
    clean(check(*_residual_read_then_link_take(40)))


def test_a_residual_read_of_bytes_a_link_takes_to_write_is_rejected():
    error(check(*_residual_read_then_link_take(0)), r"is Residual memory read outside every Tile")


def test_residual_and_tile_may_both_read_an_input():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(x: txl.Tensor((32,), txl.i32)):
        lane = txl.lane_id()
        first = txl.local_scalar(txl.i32)
        txl.ptx.ld.global_.s32(first, x.ptr_to([0]))
        launcher = mk.link()
        with mk.task("reader"):
            mk.take(launcher, 0, owns=R(x))
            value = txl.local_scalar(txl.i32)
            txl.ptx.ld.global_.s32(value, x.ptr_to([lane]))

    clean(check(kernel.func, {"x": np.arange(32, dtype=np.int32)}))


def _residual_touches_barrier_word(store):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launcher = mk.link()
        h = mk.link(mk.contracts.Mbarrier, bar)
        with lane0(0):
            with mk.task("producer"):
                mk.take(launcher, 0, owns=data[0:32])
                write(data, 0)
                mk.give(h, 0, owns=data[0:32])
        with lane0(1):
            if store:
                txl.ptx.st.shared.u64(bar.ptr_to([0]), txl.uint64(0))
            with mk.task("consumer"):
                mk.take(h, 0, owns=data[0:32])
                write(data, 0, 2)

    return kernel.func


def test_a_boundary_used_only_through_give_and_take_is_clean():
    clean(check(_residual_touches_barrier_word(store=False)))


def test_a_residual_store_into_a_boundary_resource_is_rejected():
    """§3.6 / §4: a boundary's sync storage is operated only by its verified protocol."""
    error(
        check(_residual_touches_barrier_word(store=True)),
        r"storage .* was accessed by Residual/Scheduler code .*operated only by its give and take",
    )


def _consumer(released):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launcher = mk.link()
        h = mk.link(mk.contracts.Mbarrier, bar)
        with lane0(0):
            with mk.task("producer"):
                mk.take(launcher, 0, owns=data[0:32])
                write(data, 0)
                if released:
                    mk.give(h, 0, owns=data[0:32])
                else:
                    mk.give(launcher, 0, owns=data[0:32])
        with lane0(1):
            with mk.task("consumer"):
                mk.take(h, 0, owns=data[0:32])
                write(data, 0, 2)

    return kernel.func


def test_a_released_wait_returns():
    clean(check(_consumer(released=True)))


def test_a_wait_that_can_never_return_is_reported_as_a_deadlock():
    """§5: the checker reports the stall; it does not wait it out or reorder work."""
    report = check(_consumer(released=False))
    error(report, r"deadlock")
    assert report.verdict == "error", report.to_dict()


def _remote_handoff(*, read):
    def kernel(x: txl.Tensor((1,), txl.i32)):
        cbx, _ = cluster_rank([2, 1])
        lane = txl.lane_id()
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        bar.init(1)
        with txl.if_(txl.cuda.thread_rank() == 0), txl.then_():
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx["barrier.cluster.arrive.relaxed.aligned"]()
        txl.ptx["barrier.cluster.wait.acquire.aligned"]()
        launcher = mk.link()
        handoff = mk.link(mk.contracts.Mbarrier, bar, remote=0)
        with txl.if_(cbx == 1), txl.then_():
            with mk.task("producer", cbx):
                mk.take(launcher, 0, owns=x)
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(1))
                    mk.give(handoff, 0, owns=x)
        with txl.if_(cbx == 0), txl.then_():
            with mk.task("consumer", cbx):
                mk.take(handoff, 0, owns=x)
                if read:
                    with txl.if_(lane == 0), txl.then_():
                        value = txl.local_scalar(txl.i32)
                        txl.ptx.ld.global_.s32(value, x.ptr_to([0]))

    return cuda_kernel(
        warps=1, arch="sm_100a", grid=2, check_ir=False, cluster=[2, 1], preferred_cluster=[2, 1]
    )(kernel).func


def test_generic_data_read_by_the_other_cta_at_cta_scope_is_a_warning():
    # W-scope (user, 2026-11-21): a cross-CTA mbarrier handoff at .cta scope synchronizes, with a warning.
    report = check(_remote_handoff(read=True), {"x": np.zeros(1, dtype=np.int32)}, workers=2)
    warning(report, r"accepted: W-scope")


def test_a_narrow_handoff_of_written_data_is_a_warning_even_unread():
    # W-scope (user, 2026-11-21): a cross-CTA mbarrier handoff at .cta scope synchronizes, with a warning.
    report = check(_remote_handoff(read=False), {"x": np.zeros(1, dtype=np.int32)}, workers=2)
    warning(report, r"accepted: W-scope")


def _remote_read_return(*, scope):
    def kernel(x: txl.Tensor((1,), txl.i32), out: txl.Tensor((1,), txl.i32)):
        cbx, _ = cluster_rank([2, 1])
        lane = txl.lane_id()
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        bar.init(1)
        with txl.if_(txl.cuda.thread_rank() == 0), txl.then_():
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx["barrier.cluster.arrive.relaxed.aligned"]()
        txl.ptx["barrier.cluster.wait.acquire.aligned"]()
        launcher = mk.link()
        returned = mk.link(mk.contracts.Mbarrier, bar, remote=0, scope=scope)
        with txl.if_(cbx == 1), txl.then_():
            with mk.task("reader", cbx):
                with txl.if_(lane == 0), txl.then_():
                    mk.take(launcher, 0, owns=(R(x), W(out)))
                    value = txl.local_scalar(txl.i32)
                    txl.ptx.ld.global_.s32(value, x.ptr_to([0]))
                    txl.ptx.st.global_.s32(out.ptr_to([0]), value)
                    mk.give(launcher, 1, owns=W(out))
                    mk.give(returned, 0, owns=R(x))
        with txl.if_(cbx == 0), txl.then_():
            with mk.task("writer", cbx):
                mk.take(returned, 0, owns=R(x))
                with txl.if_(lane == 0), txl.then_():
                    mk.give(launcher, 2, owns=R(x))
                    mk.take(launcher, 3, owns=W(x))
                    txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(5))
                    mk.give(launcher, 4, owns=W(x))

    func = cuda_kernel(
        warps=1, arch="sm_100a", grid=2, check_ir=False, cluster=[2, 1], preferred_cluster=[2, 1]
    )(kernel).func
    return func, {"x": np.zeros(1, dtype=np.int32), "out": np.zeros(1, dtype=np.int32)}


def test_a_returned_read_at_cta_scope_is_a_warning():
    # W-scope (user, 2026-11-21): a cross-CTA mbarrier handoff at .cta scope synchronizes, with a warning.
    warning(check(*_remote_read_return(scope="cta"), workers=2), r"accepted: W-scope")


def test_a_returned_read_at_cluster_scope_is_clean():
    clean(check(*_remote_read_return(scope="cluster"), workers=2))


def _two_ctas_take_one_buffer(hand_off):
    @cuda_kernel(warps=1, grid=2, check_ir=False)
    def kernel(x: txl.Tensor((32,), txl.i32), words: txl.Tensor((1,), txl.i32)):
        cta = txl.cta_id()
        lane = txl.lane_id()
        launcher = mk.link()
        # A one-shot flag: the host zeroes the word before every launch (Impl contract C-launch).
        ready = mk.link(mk.contracts.Counter, words)
        mk.give(ready, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(cta == 0), txl.then_():
                with mk.task("produce"):
                    mk.take(launcher, 0, owns=x)
                    txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(1))
                    if hand_off:
                        mk.give(ready, 0, at=(0, 1), owns=x)
            with txl.if_(cta == 1), txl.then_():
                with mk.task("consume"):
                    if hand_off:
                        mk.take(ready, 0, at=(0, 1), owns=x)
                    else:
                        mk.take(launcher, 1, owns=x)
                    txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(2))

    return kernel.func, {"x": np.zeros(32, dtype=np.int32), "words": np.zeros(1, dtype=np.int32)}


def test_a_counter_hands_a_global_buffer_to_another_cluster():
    clean(check(*_two_ctas_take_one_buffer(True), workers=2))


def test_ctas_of_two_clusters_cannot_both_hold_a_global_buffer():
    error(
        check(*_two_ctas_take_one_buffer(False), workers=2),
        # The two clusters run concurrently: whichever takes second is refused.
        r"Launcher take of x\[0:32\] \(W\) cannot be supplied by the Launcher: .*1 held by Tiles "
        r'(\[Task "produce".* in Task "consume"|\[Task "consume".* in Task "produce")',
    )


def _aliasing_global_views(offset):
    @cuda_kernel(warps=1, grid=2, check_ir=False)
    def kernel(x: txl.Tensor((64,), txl.i32)):
        cta = txl.cta_id()
        lane = txl.lane_id()
        first = txl.decl_tensor((32,), txl.i32, data=x.data)
        second = txl.decl_tensor(
            (32,), txl.i32, data=txl.ptr_byte_offset(x.data, offset * 4, ty=x.data.ty)
        )
        launcher = mk.link()
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(cta == 0), txl.then_():
                with mk.task("first"):
                    mk.take(launcher, 0, owns=first)
                    txl.ptx.st.global_.s32(first.ptr_to([16]), txl.int32(1))
            with txl.if_(cta == 1), txl.then_():
                with mk.task("second"):
                    mk.take(launcher, 1, owns=second)
                    txl.ptx.st.global_.s32(second.ptr_to([0]), txl.int32(2))

    return kernel.func, {"x": np.zeros(64, dtype=np.int32)}


def test_ctas_of_two_clusters_may_hold_disjoint_global_views():
    clean(check(*_aliasing_global_views(32), workers=2))


def test_ctas_of_two_clusters_cannot_hold_aliasing_global_views():
    error(
        check(*_aliasing_global_views(16), workers=2),
        r"through another view|cannot be supplied by the Launcher",
    )


def test_a_global_buffer_returns_across_clusters():
    @cuda_kernel(warps=1, grid=2, check_ir=False)
    def kernel(x: txl.Tensor((32,), txl.i32), words: txl.Tensor((2,), txl.i32)):
        cta = txl.cta_id()
        lane = txl.lane_id()
        launcher = mk.link()
        # One-shot flags: the host zeroes the words before every launch (Impl contract C-launch).
        there = mk.link(mk.contracts.Counter, words)
        back = mk.link(mk.contracts.Counter, words)
        mk.give(there, -1, at=(0, 0), owns=(), completion="init")
        mk.give(back, -1, at=(1, 0), owns=(), completion="init")
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(cta == 0), txl.then_():
                with mk.task("owner"):
                    mk.take(launcher, 0, owns=x)
                    txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(1))
                    mk.give(there, 0, at=(0, 1), owns=x)
                    mk.take(back, 0, at=(1, 1), owns=x)
                    txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(3))
            with txl.if_(cta == 1), txl.then_():
                with mk.task("borrower"):
                    mk.take(there, 0, at=(0, 1), owns=x)
                    txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(2))
                    mk.give(back, 0, at=(1, 1), owns=x)

    inputs = {"x": np.zeros(32, dtype=np.int32), "words": np.zeros(2, dtype=np.int32)}
    clean(check(kernel.func, inputs, workers=2))


def _per_lane_reset(giver, synced):
    """Each lane resets its own word, holding no permission on it; lane ``giver`` gives word 5, which warp 1 takes.
    The give follows lane 5's reset by program order, or within the Tile after a ``__syncwarp``; the take follows
    it through another handoff (C-reset-order)."""

    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel(x: txl.Tensor((32,), txl.i32), words: txl.Tensor((32,), txl.i32)):
        warp = txl.warp_id()
        lane = txl.lane_id()
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launcher = mk.link()
        flags = mk.link(mk.contracts.Counter, words)
        reset = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(warp == 0), txl.then_():
            with mk.task("produce"):
                mk.init(flags, at=lane)
                with txl.if_(lane == 5), txl.then_():
                    mk.give(reset, 0, at=(0, 0), owns=())
                if synced:
                    txl.cuda.warp_sync()
                with txl.if_(lane == giver), txl.then_():
                    mk.take(launcher, 0, owns=x)
                    txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(1))
                    mk.give(flags, 0, at=(5, 1), owns=x)
        with txl.if_(txl.And(warp == 1, lane == 0)), txl.then_():
            with mk.task("consume"):
                mk.take(reset, 0, at=(0, 0), owns=())
                mk.take(flags, 0, at=(5, 1), owns=x)
                txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(2))

    return kernel.func, {"x": np.zeros(32, dtype=np.int32), "words": np.zeros(32, dtype=np.int32)}


def test_a_warp_resets_one_counter_word_per_lane():
    clean(check(*_per_lane_reset(giver=5, synced=False), workers=2))


def test_another_lane_gives_a_reset_word_after_a_syncwarp():
    clean(check(*_per_lane_reset(giver=6, synced=True), workers=2))


def test_another_lane_gives_a_reset_word_unordered_with_the_reset():
    error(check(*_per_lane_reset(giver=6, synced=False), workers=2), r"C-reset-order")


def _unwaited_bulk_store(overwrite_source):
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(out: txl.Tensor((32,), txl.i32)):
        lane = txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        launcher = mk.link()
        pool.commit()
        with mk.task("store"):
            mk.take(launcher, 0, owns=(mk.permission.W(data), mk.permission.W(out)))
            txl.ptx.st.shared.s32(data.ptr_to([lane]), lane)
            txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                txl.ptx["fence.proxy.async.shared::cta"]()
                txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                    out.ptr_to([0]), data.ptr_to([0]), txl.uint32(32 * 4)
                )
                txl.ptx.cp.async_.bulk.commit_group()
            if overwrite_source:
                txl.ptx.st.shared.s32(data.ptr_to([lane]), txl.int32(0))

    return kernel.func, {"out": np.zeros(32, dtype=np.int32)}


def test_kernel_exit_completes_an_unwaited_bulk_group():
    clean(check(*_unwaited_bulk_store(overwrite_source=False)))


def test_kernel_exit_does_not_excuse_overwriting_an_unread_bulk_source():
    error(check(*_unwaited_bulk_store(overwrite_source=True)), r"unordered")


@pytest.mark.parametrize("global_first", [False, True])
def test_launcher_mixed_spaces_preserve_views_on_retake(global_first):
    @cuda_kernel(warps=1, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((32,), txl.i32)):
        lane = txl.lane_id()
        pool = txl.smem_pool()
        shared = pool.alloc((32,), txl.i32)
        pool.commit()
        launch = mk.link()
        output_part, shared_part = W(out[lane : lane + 1]), W(shared[lane : lane + 1])
        parts = (output_part, shared_part) if global_first else (shared_part, output_part)
        with mk.task("producer"):
            mk.take(launch, 0, owns=parts)
            write(shared, lane, 7)
            txl.ptx.st.global_.s32(out.ptr_to([lane]), txl.int32(1))
            # The Tile's permissions are collective: every lane's stores precede every lane's give.
            txl.cuda.warp_sync()
            mk.give(launch, 0, owns=parts)
        with mk.task("consumer"):
            mk.take(launch, 0, owns=parts)
            value = txl.local_scalar(txl.i32)
            txl.ptx.ld.shared.s32(value, shared.ptr_to([lane]))
            txl.ptx.st.global_.s32(out.ptr_to([lane]), value)
            txl.cuda.warp_sync()
            mk.give(launch, 0, owns=parts)

    clean(check(kernel.func, {"out": np.zeros(32, dtype=np.int32)}))


@pytest.mark.parametrize("mixed", [False, True])
def test_cluster_barrier_does_not_transfer_global_launcher_returns(mixed):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a", cluster=[2])
    def kernel(x: txl.Tensor((1,), txl.i32)):
        rank = cluster_rank([2])
        pool = txl.smem_pool()
        shared = pool.alloc((1,), txl.i32)
        pool.commit()
        launch = mk.link()
        with txl.if_((rank == 0) & (txl.lane_id() == 0)), txl.then_():
            with mk.task("producer"):
                mk.take(launch, 0, owns=x)
                txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(1))
                mk.give(launch, 0, owns=x)
        txl.ptx.barrier.cluster.arrive()
        txl.ptx.barrier.cluster.wait()
        with txl.if_((rank == 1) & (txl.lane_id() == 0)), txl.then_():
            with mk.task("consumer"):
                mk.take(launch, 0, owns=(x, W(shared[:])) if mixed else x)
                txl.ptx.st.global_.s32(x.ptr_to([0]), txl.int32(2))

    error(
        check(kernel.func, {"x": np.zeros(1, dtype=np.int32)}, workers=2, num_sm=2),
        r"Launcher take of x\[0:1\] \(W\) cannot be supplied by the Launcher: .*1 returned by other threads",
    )
