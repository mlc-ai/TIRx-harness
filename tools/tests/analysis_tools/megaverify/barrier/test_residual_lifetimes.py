import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    W,
    check,
    clean,
    cluster_rank,
    cuda_kernel,
    error,
    init_barriers,
    warning,
)
from tirx_harness import megaverify as mk


def _wait(bar, variant):
    if variant in ("ok", "no_before_fence"):
        bar.wait(0, 0)
    elif variant == "stale":
        # Parity 1 precedes a fresh barrier's phase: either it returns at once and orders nothing,
        # or the arrival already flipped the phase and it never returns.
        ready = txl.local_scalar("uint32", init=txl.uint32(0))
        with txl.while_(ready == txl.uint32(0)):
            txl.ptx["mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"](
                ready, bar.ptr_to([0]), txl.uint32(1), txl.uint32(10000000)
            )


def _tmem_dealloc(variant):
    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        launch = mk.link()
        rows = W((address, 0, 32, 0, 32))
        with txl.if_(warp == 0), txl.then_():
            with mk.task("read_tmem", 0):
                mk.take(launch, 0, owns=rows)
                txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                    base, *(txl.uint32(1) for _ in range(32))
                )
                txl.ptx["tcgen05.wait::st.sync.aligned"]()
                values = txl.alloc_local((32,), txl.u32)
                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                    *(values[i] for i in range(32)), base
                )
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                mk.give(launch, 0, owns=rows)
            if variant != "no_before_fence":
                txl.ptx.tcgen05.fence__before_thread_sync()
            txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                bar.arrive(0)
        with txl.if_(warp == 1), txl.then_():
            _wait(bar, variant)
            txl.ptx.tcgen05.fence__after_thread_sync()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func


def test_tmem_deallocation_after_a_residual_wait_for_its_reader_is_clean():
    clean(check(_tmem_dealloc("ok")))


def test_tmem_deallocation_without_observing_its_reader_is_rejected():
    error(
        check(_tmem_dealloc("none")),
        r"Tensor Memory lifetime: CTA 0 deallocates Tensor Memory .* before observing",
    )


def test_tmem_deallocation_without_the_readers_before_thread_sync_fence_is_a_warning():
    # W-tcgen (user, 2026-11-21): a missing tcgen05 fence with the synchronization in place is a warning.
    warning(check(_tmem_dealloc("no_before_fence")), r"accepted: W-tcgen")


def test_a_stale_residual_wait_before_tmem_deallocation_is_rejected():
    error(check(_tmem_dealloc("stale")), r"(Tensor Memory lifetime|deadlock)")


def _pair_dealloc(scope, sem=("release", "acquire"), before_fence=True, after_fence=True):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a", cluster=[2], preferred_cluster=[2])
    def kernel():
        rank = cluster_rank([2])
        lane = txl.lane_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cluster_sync()
        txl.ptx["tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32"](
            address.ptr_to([0]), txl.uint32(32)
        )
        txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned"]()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        launch = mk.link()
        rows = W((address, 0, 32, 0, 32))
        with mk.task("use_tmem", rank):
            mk.take(launch, rank, owns=rows)
            txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                base, *(txl.uint32(1) for _ in range(32))
            )
            txl.ptx["tcgen05.wait::st.sync.aligned"]()
            values = txl.alloc_local((32,), txl.u32)
            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](*(values[i] for i in range(32)), base)
            txl.ptx["tcgen05.wait::ld.sync.aligned"]()
            mk.give(launch, rank, owns=rows)
        if before_fence:
            txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.warp_sync()
        if scope is not None:
            with txl.if_(lane == 0), txl.then_():
                remote = txl.local_scalar("uint32")
                txl.ptx.mapa.shared__cluster.u32(
                    remote,
                    txl.cuda.cvta_generic_to_shared(bar.ptr_to([0])),
                    txl.cast(rank ^ 1, "uint32"),
                )
                txl.ptx[f"mbarrier.arrive.{sem[0]}.{scope}.shared::cluster.b64"](remote)
            ready = txl.local_scalar("uint32", init=txl.uint32(0))
            with txl.while_(ready == txl.uint32(0)):
                txl.ptx[f"mbarrier.try_wait.parity.{sem[1]}.{scope}.shared::cta.b64"](
                    ready, bar.ptr_to([0]), txl.uint32(0), txl.uint32(10000000)
                )
            if after_fence:
                txl.ptx.tcgen05.fence__after_thread_sync()
        txl.ptx["tcgen05.dealloc.cta_group::2.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func


def test_a_pair_deallocates_tmem_after_a_cluster_handshake():
    clean(check(_pair_dealloc("cluster"), workers=2, num_sm=2))


RELAXED = ("relaxed", "relaxed")


def test_a_relaxed_cluster_handshake_between_tcgen_fences_orders_the_pairs_tmem():
    clean(check(_pair_dealloc("cluster", RELAXED), workers=2, num_sm=2))


def test_a_relaxed_handshake_without_the_issuing_lanes_before_fence_is_a_warning():
    # W-tcgen (user, 2026-11-21): the handshake orders the work; the missing fence is a warning.
    warning(
        check(_pair_dealloc("cluster", RELAXED, before_fence=False), workers=2, num_sm=2),
        r"accepted: W-tcgen",
    )


def test_the_synchronous_deallocation_needs_no_after_fence():
    # PTX 9.7.18.6.3: tcgen05.fence::after_thread_sync orders only asynchronous tcgen05 operations.
    clean(check(_pair_dealloc("cluster", RELAXED, after_fence=False), workers=2, num_sm=2))


def test_a_pair_deallocation_must_synchronize_with_the_peers_tmem_accesses():
    error(
        check(_pair_dealloc(None), workers=2, num_sm=2),
        r"Tensor Memory lifetime: CTA [01] deallocates Tensor Memory .* before observing",
    )


def test_a_pair_deallocation_after_a_cta_scope_handshake_is_a_warning():
    # W-scope (user, 2026-11-21): a cross-CTA mbarrier handoff at .cta scope synchronizes, with a warning.
    warning(check(_pair_dealloc("cta"), workers=2, num_sm=2), r"accepted: W-scope")


def _remote_arrival(variant):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a", cluster=[2], preferred_cluster=[2])
    def kernel():
        rank = cluster_rank([2])
        lane = txl.lane_id()
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        txl.cuda.cluster_sync()
        with txl.if_((rank == 1) & (lane == 0)), txl.then_():
            remote = txl.local_scalar("uint32")
            txl.ptx.mapa.shared__cluster.u32(
                remote, txl.cuda.cvta_generic_to_shared(bar.ptr_to([0])), txl.uint32(0)
            )
            txl.ptx.mbarrier.arrive.release.cluster.shared__cluster.b64(remote)
        with txl.if_(rank == 0), txl.then_():
            if variant == "ok":
                ready = txl.local_scalar("uint32", init=txl.uint32(0))
                with txl.while_(ready == txl.uint32(0)):
                    txl.ptx["mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64"](
                        ready, bar.ptr_to([0]), txl.uint32(0), txl.uint32(10000000)
                    )

    return kernel.func


def test_a_cta_that_waits_for_the_remote_arrival_outlives_it():
    clean(check(_remote_arrival("ok"), workers=2, num_sm=2))


def test_a_cta_may_not_exit_before_a_remote_arrival_on_its_barrier():
    error(
        check(_remote_arrival("none"), workers=2, num_sm=2),
        r"barrier lifetime: warp 1's arrival on an mbarrier of CTA 0 .*may have exited",
    )


def _global_relay(scope):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a", cluster=[2], preferred_cluster=[2])
    def kernel(x: txl.Tensor((32,), txl.i32)):
        rank = cluster_rank([2])
        lane = txl.lane_id()
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        txl.cuda.cluster_sync()
        launch = mk.link()
        with txl.if_(rank == 0), txl.then_():
            with mk.task("write", 0):
                mk.take(launch, 0, owns=W(x[:]))
                txl.ptx.st.global_.s32(x.ptr_to([lane]), txl.int32(5))
                txl.cuda.warp_sync()
                mk.give(launch, 0, owns=W(x[:]))
            txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                remote = txl.local_scalar("uint32")
                txl.ptx.mapa.shared__cluster.u32(
                    remote, txl.cuda.cvta_generic_to_shared(bar.ptr_to([0])), txl.uint32(1)
                )
                getattr(txl.ptx.mbarrier.arrive.release, scope).shared__cluster.b64(remote)
        with txl.if_(rank == 1), txl.then_():
            ready = txl.local_scalar("uint32", init=txl.uint32(0))
            with txl.while_(ready == txl.uint32(0)):
                txl.ptx[f"mbarrier.try_wait.parity.acquire.{scope}.shared::cta.b64"](
                    ready, bar.ptr_to([0]), txl.uint32(0), txl.uint32(10000000)
                )
            with mk.task("read", 1):
                mk.take(launch, 1, owns=W(x[:]))
                value = txl.local_scalar(txl.i32)
                txl.ptx.ld.global_.s32(value, x.ptr_to([lane]))
                txl.ptx.st.global_.s32(x.ptr_to([lane]), value + txl.int32(1))
                txl.cuda.warp_sync()
                mk.give(launch, 1, owns=W(x[:]))
        txl.cuda.cluster_sync()

    return kernel.func, {"x": np.zeros(32, np.int32)}


@pytest.mark.parametrize("scope", ["cluster", "cta"])
def test_a_residual_wait_does_not_relay_launcher_ownership_across_ctas(scope):
    error(check(*_global_relay(scope), workers=2, num_sm=2), r"cannot be supplied by the Launcher")
