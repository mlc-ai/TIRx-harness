import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def _peer_bulk_reuse(*, wait_peer, synchronize, merge=False, fence=True):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel(out: txl.Tensor((8,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((8,), txl.i32, align=16)
        pool.commit()
        launch = mk.link()
        join = mk.link(mk.contracts.NamedBarrier, count=64, rendezvous=True)
        fragment = W(data[warp * 4 : warp * 4 + 4])
        with mk.task("publish_fragment", warp):
            with txl.if_(lane == 0), txl.then_():
                mk.take(launch, warp, owns=(fragment, W(out[warp * 4 : warp * 4 + 4])))
                txl.ptx.st.shared.v4.b32(
                    data.ptr_to([warp * 4]),
                    txl.uint32(1),
                    txl.uint32(2),
                    txl.uint32(3),
                    txl.uint32(4),
                )
                if fence:
                    txl.ptx["fence.proxy.async.shared::cta"]()
                txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                    out.ptr_to([warp * 4]), data.ptr_to([warp * 4]), txl.uint32(16)
                )
                txl.ptx.cp.async_.bulk.commit_group()
                if wait_peer:
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                else:
                    with txl.if_(warp == 0), txl.then_():
                        txl.ptx.cp.async_.bulk.wait_group.read(0)
                if not synchronize:
                    mk.give(launch, warp, owns=fragment)
            if synchronize:
                mk.give(join, 0, at=(0,), owns=fragment)
        reused = W(data[0 if merge else 4 : 8])
        if synchronize:
            with txl.if_(warp == 0), txl.then_(), mk.task("reuse_peer_fragment", 0):
                mk.take(join, 0, at=(0,), owns=reused)
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.st.shared.v4.b32(
                        data.ptr_to([4]), txl.uint32(5), txl.uint32(6), txl.uint32(7), txl.uint32(8)
                    )
                    mk.give(launch, 0, owns=reused)
            with txl.if_(warp == 1), txl.then_(), mk.task("join", 0):
                mk.take(join, 0, at=(0,), owns=())
        else:
            with txl.if_((warp == 0) & (lane == 0)), txl.then_(), mk.task("reuse_peer_fragment", 0):
                mk.take(launch, 0, owns=reused)
                txl.ptx.st.shared.v4.b32(
                    data.ptr_to([4]), txl.uint32(5), txl.uint32(6), txl.uint32(7), txl.uint32(8)
                )
                mk.give(launch, 0, owns=reused)
        with txl.if_(lane == 0), txl.then_(), mk.task("publish_fragment", warp):
            txl.ptx.cp.async_.bulk.wait_group(0)
            mk.give(launch, warp, owns=W(out[warp * 4 : warp * 4 + 4]))

    return kernel.func, {"out": np.zeros(8, np.int32)}


def test_all_issuer_reads_then_cta_barrier_allow_peer_reuse():
    clean(check(*_peer_bulk_reuse(wait_peer=True, synchronize=True)))


def test_cta_barrier_does_not_finish_a_peers_unwaited_bulk_read():
    error(
        check(*_peer_bulk_reuse(wait_peer=False, synchronize=True)),
        r"does not happen after the asynchronous read",
    )


def test_waited_peer_read_still_needs_the_cta_barrier():
    error(
        check(*_peer_bulk_reuse(wait_peer=True, synchronize=False)),
        r"cannot be supplied by the Launcher",
    )


def test_waited_disjoint_async_histories_can_rejoin_after_cta_barrier():
    clean(check(*_peer_bulk_reuse(wait_peer=True, synchronize=True, merge=True)))


@pytest.mark.parametrize("wait_peer,synchronize", [(False, True), (True, False)])
def test_rejoining_async_histories_does_not_replace_wait_or_barrier(wait_peer, synchronize):
    error(
        check(*_peer_bulk_reuse(wait_peer=wait_peer, synchronize=synchronize, merge=True)),
        r"(does not happen after the asynchronous read|cannot be supplied by the Launcher)",
    )


def test_rejoining_async_histories_does_not_replace_proxy_fence():
    error(
        check(*_peer_bulk_reuse(wait_peer=True, synchronize=True, merge=True, fence=False)),
        r"(proxy|unordered)",
    )
