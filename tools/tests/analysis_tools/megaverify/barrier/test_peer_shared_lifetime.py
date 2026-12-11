"""Peer shared-memory lifetime (PTX 9.3 §2.2.2).

A thread may access another CTA's shared memory only after that memory exists (it observed a synchronization of
the CTA) and the CTA may not exit before the access completes (a release after the access is ordered before a
synchronization of the CTA).
"""

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import check, clean, cluster_rank, cuda_kernel, error


def _peer_atomic(variant):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a", cluster=[2], preferred_cluster=[2])
    def kernel():
        rank = cluster_rank([2])
        lane = txl.lane_id()
        pool = txl.smem_pool()
        word = pool.alloc((1,), txl.u32)
        pool.commit()
        if variant == "relaxed_opening_barrier":
            txl.ptx.barrier.cluster.arrive.relaxed()
            txl.ptx.barrier.cluster.wait()
        elif variant != "no_opening_barrier":
            txl.cuda.cluster_sync()
        if variant == "fence_before_access":
            txl.ptx.fence.acq_rel.cluster()
        with txl.if_((rank == 1) & (lane == 0)), txl.then_():
            peer = txl.local_scalar("uint32")
            txl.ptx.mapa.shared__cluster.u32(
                peer, txl.cuda.cvta_generic_to_shared(word.ptr_to([0])), txl.uint32(0)
            )
            old = txl.local_scalar("uint32")
            txl.ptx.atom.shared__cluster.add.u32(old, peer, txl.uint32(1))
        if variant == "fenced_relaxed_closing_barrier":
            txl.ptx.fence.acq_rel.cluster()
        if variant in (
            "relaxed_closing_barrier",
            "fenced_relaxed_closing_barrier",
            "fence_before_access",
        ):
            txl.ptx.barrier.cluster.arrive.relaxed()
            txl.ptx.barrier.cluster.wait()
        elif variant != "no_closing_barrier":
            txl.cuda.cluster_sync()

    return kernel.func


def test_a_peer_atomic_between_cluster_barriers_is_clean():
    clean(check(_peer_atomic("ok"), workers=2, num_sm=2))


def test_the_peer_may_not_exit_before_the_access():
    error(
        check(_peer_atomic("no_closing_barrier"), workers=2, num_sm=2),
        r"Peer shared-memory lifetime: warp 1's access to the shared memory of CTA 0 is not ordered before",
    )


def test_the_peer_shared_memory_must_exist_before_the_access():
    error(
        check(_peer_atomic("no_opening_barrier"), workers=2, num_sm=2),
        r"Peer shared-memory lifetime: warp 1 accesses the shared memory of CTA 0 before observing",
    )


def test_a_relaxed_opening_barrier_shows_the_peer_exists():
    """Existence needs an observed event of the peer, not an ordering: a relaxed arrival suffices."""
    clean(check(_peer_atomic("relaxed_opening_barrier"), workers=2, num_sm=2))


def test_a_relaxed_closing_barrier_does_not_complete_the_access():
    """A relaxed arrival orders no prior access: the peer may pass its wait and exit before the atomic completes."""
    error(
        check(_peer_atomic("relaxed_closing_barrier"), workers=2, num_sm=2),
        r"Peer shared-memory lifetime: warp 1's access to the shared memory of CTA 0 is not ordered before",
    )


def test_a_release_fence_before_a_relaxed_closing_barrier_completes_the_access():
    """fence.acq_rel.cluster and a relaxed arrival form a release pattern for the accesses before the fence."""
    clean(check(_peer_atomic("fenced_relaxed_closing_barrier"), workers=2, num_sm=2))


def test_a_release_fence_orders_only_the_accesses_before_it():
    error(
        check(_peer_atomic("fence_before_access"), workers=2, num_sm=2),
        r"Peer shared-memory lifetime: warp 1's access to the shared memory of CTA 0 is not ordered before",
    )
