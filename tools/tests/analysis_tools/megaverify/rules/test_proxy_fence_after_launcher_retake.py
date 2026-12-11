"""PTX 9.7.9.26.2: "Accessing the same memory location across multiple proxies needs a cross-proxy fence"; the
completion of a bulk copy implies only the async-to-generic one. So the generic read needs `fence.proxy.async` after it
in the reader, or in the taker after it observed the read, before the rewrite; the returns between do not discharge it,
whichever share comes back first.
"""

import numpy as np
import pytest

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

COPY = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"


def _case(fence, generic_first):
    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel(source: txl.Tensor((4,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((4,), txl.u32, align=16)
        full, again, freed_a, freed_b = (txl.MBarrier(pool, 1) for _ in range(4))
        pool.commit()
        init_barriers((full, 1), (again, 1), (freed_a, 1), (freed_b, 1))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, full)
        reloaded = mk.link(mk.contracts.Mbarrier, again)
        done_a = mk.link(mk.contracts.Mbarrier, freed_a)
        done_b = mk.link(mk.contracts.Mbarrier, freed_b)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("load", 0):
                mk.take(launch, 0, owns=(R(source[:]), W(stage[:])))
                mk.give(ready, 0, at=(0, 0), owns=(), completion="target", tx=16)
                txl.ptx[COPY](
                    stage.ptr_to([0]), source.ptr_to([0]), txl.uint32(16), full.ptr_to([0])
                )
                mk.give(ready, 0, at=(0, 0), owns=(W(stage[:]), R(source[:])), completion="target")
            with mk.task("reload", 0):
                order = (
                    [(done_a, freed_a), (done_b, freed_b)]
                    if generic_first
                    else [(done_b, freed_b), (done_a, freed_a)]
                )
                for link, _ in order:
                    mk.take(link, 0, at=(0, 0), owns=R(stage[:]))
                    mk.give(launch, 0, owns=R(stage[:]))
                mk.take(launch, 0, owns=(R(source[:]), W(stage[:])))
                if fence == "taker":
                    txl.ptx["fence.proxy.async.shared::cta"]()
                mk.give(reloaded, 0, at=(0, 0), owns=(), completion="target", tx=16)
                txl.ptx[COPY](
                    stage.ptr_to([0]), source.ptr_to([0]), txl.uint32(16), again.ptr_to([0])
                )
                mk.give(
                    reloaded, 0, at=(0, 0), owns=(W(stage[:]), R(source[:])), completion="target"
                )
            with mk.task("reload_done", 0):
                mk.take(reloaded, 0, at=(0, 0), owns=(W(stage[:]), R(source[:])))
                mk.give(launch, 0, owns=(W(stage[:]), R(source[:])))
        with txl.if_((warp == 1) & (lane == 0)), txl.then_(), mk.task("generic_reader", 0):
            mk.take(ready, 0, at=(0, 0), owns=R(stage[:]))
            value = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(value, stage.ptr_to([0]))
            if fence == "reader":
                txl.ptx["fence.proxy.async.shared::cta"]()
            mk.give(done_a, 0, at=(0, 0), owns=R(stage[:]))
        with txl.if_((warp == 2) & (lane == 0)), txl.then_(), mk.task("idle_reader", 0):
            mk.take(ready, 0, at=(0, 0), owns=R(stage[:]))
            mk.give(done_b, 0, at=(0, 0), owns=R(stage[:]))

    return kernel.func, dict(source=np.arange(4, dtype=np.uint32))


@pytest.mark.parametrize("generic_first", [True, False])
@pytest.mark.parametrize("fence", ["reader", "taker"])
def test_a_fence_after_the_generic_read_is_clean(fence, generic_first):
    clean(check(*_case(fence, generic_first)))


@pytest.mark.parametrize("generic_first", [True, False])
def test_returns_to_the_launch_do_not_drop_the_proxy_fence(generic_first):
    error(check(*_case(None, generic_first)), r"proxy")


def _joined_case(rounds=3, fence=True):
    """`tcgen05.cp` reads the stage through the async proxy (PTX 9.7.18.6.5). Each writer's fence after the take
    bridges that read (PTX 9.7.9.26.2) in every round: what a joining warp returned in an earlier round is not owed
    again."""

    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        source = pool.alloc((1024,), txl.u32, align=1024)
        address = pool.alloc((1,), txl.u32)
        copied = txl.TCGen05Bar(pool, 1)
        freed = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((copied, 1), (freed, 2))
        launch = mk.link()
        done = mk.link(mk.contracts.Mbarrier, copied)
        rewritten = mk.link(mk.contracts.Mbarrier, freed)
        with txl.if_(warp == 2), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        desc = txl.SmemDescriptor()
        desc.init(source.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
        for r in range(rounds):
            columns = W((address, 8 * r, 8 * r + 8))
            with txl.if_((warp == 2) & (lane == 0)), txl.then_(), mk.task("copy", r):
                if r == 0:
                    mk.take(launch, 0, owns=W(source[:]))
                    with txl.serial(1024) as i:
                        txl.ptx.st.shared.u32(source.ptr_to([i]), txl.uint32(0))
                    txl.ptx.fence.proxy.async_.shared__cta()
                else:
                    mk.take(rewritten, r - 1, at=(0, (r - 1) & 1), owns=W(source[:]))
                mk.take(launch, 2, owns=columns)
                txl.ptx["tcgen05.cp.cta_group::1.128x256b"](base + txl.uint32(8 * r), desc.desc)
                mk.give(done, r, at=(0,), owns=(W(source[:]), columns), completion="tcgen05")
            with txl.if_(warp < 2), txl.then_(), mk.task("writer", r):
                with txl.if_(lane == 0), txl.then_():
                    mk.take(done, r, at=(0, r & 1), owns=R(source[:]))
                    with txl.if_(warp == 0), txl.then_():
                        mk.take(done, r, at=(0, r & 1), owns=columns)
                        mk.give(launch, 3, owns=columns)
                    mk.give(launch, 1, owns=R(source[:]))
                # Warp r % 2 goes first: named barrier 1 orders the other warp after it.
                with txl.if_(warp == r % 2), txl.then_():
                    txl.ptx.bar.arrive(txl.uint32(1), txl.uint32(64))
                with txl.if_(warp != r % 2), txl.then_():
                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
                with txl.if_(lane == 0), txl.then_():
                    mk.take(launch, 1, owns=W(source[:]))
                    if fence:
                        txl.ptx.fence.proxy.async_.shared__cta()
                    txl.ptx.st.shared.u32(source.ptr_to([warp]), txl.uint32(r))
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(rewritten, r, at=(0,), owns=W(source[:]))
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 2), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func


@pytest.mark.parametrize("workers", [1, 2])
def test_a_joined_retake_does_not_owe_an_earlier_rounds_requirement(workers):
    clean(check(_joined_case(), workers=workers))


def test_a_joined_retake_without_the_fence_needs_none():
    # User, 2026-11-23: the generic write after the tcgen05.cp read (async proxy) needs no proxy fence.
    clean(check(_joined_case(fence=False)))


def _bridged_word_case():
    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((4,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        tile = pool.alloc((4,), txl.u32, align=16)
        word = pool.alloc((4,), txl.u32, align=16)
        pool.commit()
        launch = mk.link()
        first = (warp == 0) & (lane == 0)
        with mk.task("write", 0):
            mk.take(launch, 0, owns=(W(tile[:]), W(word[:])))
            with txl.if_(first), txl.then_():
                txl.ptx.st.shared.u32(word.ptr_to([0]), txl.uint32(1))
            txl.cuda.cta_sync()
            mk.give(launch, 0, owns=(W(tile[:]), W(word[:])))
        txl.ptx["fence.proxy.async.shared::cta"]()
        with mk.task("read", 0):
            mk.take(launch, 0, owns=(W(tile[:]), W(word[:])))
            txl.cuda.cta_sync()
            with txl.if_(first), txl.then_():
                mk.take(launch, 1, owns=W(out[:]))
                txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                    out.ptr_to([0]), tile.ptr_to([0]), txl.uint32(16)
                )
                txl.ptx.cp.async_.bulk.commit_group()
                txl.ptx.cp.async_.bulk.wait_group(0)
                mk.give(launch, 1, owns=W(out[:]))

    return kernel.func, dict(out=np.zeros(4, np.uint32))


@pytest.mark.parametrize("workers", [1, 2])
def test_a_joining_warps_bridged_requirement_stays_on_its_bytes(workers):
    clean(check(*_bridged_word_case(), workers=workers))
