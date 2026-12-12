"""A relaxed mbarrier.complete_tx accesses nothing and releases nothing: it belongs to its lane's next target give,
which names no bytes, also when a later give of the same link names bytes on another stage."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def _skipped_round(fault=None):
    """A two-stage ring over rounds 0-2: round 1 (stage 1) skips its copy and completes the stage's bytes with a
    relaxed complete_tx; rounds 0 and 2 copy into stage 0. Each side runs every round in one Task instance. With `fault` "writes", round 1 writes the stage with
    ordinary stores and gives it at the relaxed completion; with "takes", round 1's consumer names the stage."""

    @cuda_kernel(warps=2, grid=1)
    def kernel(source: txl.Tensor((8,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((8,), txl.i32, align=16)
        bar = txl.MBarrier(pool, 2)
        free = txl.MBarrier(pool, 1)
        pool.commit()
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            bar.init(1)
            free.init(1)
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, bar)
        empty = mk.link(mk.contracts.Mbarrier, free)

        def stage(s):
            return W(data[s * 4 : s * 4 + 4])

        def copied(r):
            # Round 0 copies source[0:4], round 2 source[4:8], into stage 0.
            return (stage(0), R(source[r * 2 : r * 2 + 4]))

        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            for r in range(3):
                s, phase = r % 2, (r // 2) % 2
                with mk.task("produce", 0):
                    if r == 1:
                        if fault == "writes":
                            mk.take(launch, 1, owns=stage(1))
                            txl.ptx.st.shared.s32(data.ptr_to([4]), txl.int32(7))
                        txl.ptx.mbarrier.complete_tx.relaxed.cluster.shared__cluster.b64(
                            bar.ptr_to([1]), txl.uint32(16)
                        )
                        mk.give(
                            full,
                            r,
                            at=(s, phase),
                            owns=stage(1) if fault == "writes" else (),
                            completion="target",
                        )
                        continue
                    if r == 0:
                        mk.take(launch, 0, owns=copied(0))
                    else:
                        mk.take(empty, 0, at=(0, 0), owns=stage(0))
                        mk.take(launch, 2, owns=R(source[4:8]))
                    txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                        data.ptr_to([0]), source.ptr_to([r * 2]), txl.uint32(16), bar.ptr_to([0])
                    )
                    mk.give(full, r, at=(s, phase), owns=copied(r), completion="target")
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            value = txl.local_scalar(txl.i32)
            for r in range(3):
                s, phase = r % 2, (r // 2) % 2
                # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                # belong to different Tile occurrences).
                with mk.task("consume_arrive", 0):
                    mk.give(full, r, at=(s, phase), owns=(), completion="target", tx=16)
                with mk.task("consume", 0):
                    if r == 1:
                        mk.take(full, r, at=(s, phase), owns=stage(1) if fault else ())
                        if fault:
                            txl.ptx.ld.shared.s32(value, data.ptr_to([4]))
                        continue
                    mk.take(full, r, at=(s, phase), owns=copied(r))
                    txl.ptx.ld.shared.s32(value, data.ptr_to([0]))
                    mk.give(launch, 1, owns=R(source[r * 2 : r * 2 + 4]))
                    if r == 0:
                        txl.ptx.fence.proxy.async_.shared__cta()
                        mk.give(empty, 0, at=(0,), owns=stage(0))
                    else:
                        mk.give(launch, 1, owns=stage(0))

    return kernel.func, dict(source=np.arange(8, dtype=np.int32))


def test_a_skipped_round_completes_its_stage_without_bytes():
    clean(check(*_skipped_round()))


def test_a_relaxed_complete_tx_does_not_release_ordinary_stores():
    report = check(*_skipped_round("writes"))
    assert report.verdict == "incomplete", report.to_dict()


def test_a_skipped_rounds_bytes_are_not_given():
    error(check(*_skipped_round("takes")), r"hold neither a released input")


def _two_links(gives=("a", "b")):
    """Two one-stage links: round 0 copies into both, round 1 (after the consumer frees round 0) skips both. The
    producer issues both relaxed complete_tx (a, then b) before its two empty gives, which follow in the order
    `gives`: each give takes one."""

    @cuda_kernel(warps=2, grid=1)
    def kernel(source: txl.Tensor((8,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = {"a": pool.alloc((4,), txl.i32, align=16), "b": pool.alloc((4,), txl.i32, align=16)}
        bar = {"a": txl.MBarrier(pool, 1), "b": txl.MBarrier(pool, 1)}
        free = txl.MBarrier(pool, 1)
        pool.commit()
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            bar["a"].init(1)
            bar["b"].init(1)
            free.init(1)
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()
        launch = mk.link()
        full = {name: mk.link(mk.contracts.Mbarrier, bar[name]) for name in ("a", "b")}
        empty = mk.link(mk.contracts.Mbarrier, free)

        def copied(name):
            first = 0 if name == "a" else 4
            return (W(data[name][0:4]), R(source[first : first + 4]))

        with txl.if_((warp == 0) & (lane == 0)), txl.then_(), mk.task("produce", 0):
            mk.take(launch, 0, owns=copied("a") + copied("b"))
            for name, first in (("a", 0), ("b", 4)):
                txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                    data[name].ptr_to([0]),
                    source.ptr_to([first]),
                    txl.uint32(16),
                    bar[name].ptr_to([0]),
                )
                mk.give(full[name], 0, at=(0, 0), owns=copied(name), completion="target")
            mk.take(empty, 0, at=(0, 0), owns=())
            for name in ("a", "b"):
                txl.ptx.mbarrier.complete_tx.relaxed.cluster.shared__cluster.b64(
                    bar[name].ptr_to([0]), txl.uint32(16)
                )
            for name in gives:
                mk.give(full[name], 1, at=(0, 1), owns=(), completion="target")
        # Each arm in a Task of its own, before the consumer's wait (a give and its take belong to different Tile
        # occurrences).
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            value = txl.local_scalar(txl.i32)
            for i, name in enumerate(("a", "b")):
                with mk.task("arm", i):
                    mk.give(full[name], 0, at=(0, 0), owns=(), completion="target", tx=16)
                with mk.task("consume", 0):
                    mk.take(full[name], 0, at=(0, 0), owns=copied(name))
                    txl.ptx.ld.shared.s32(value, data[name].ptr_to([0]))
                    mk.give(launch, 1, owns=copied(name))
            with mk.task("consume", 0):
                mk.give(empty, 0, at=(0,), owns=())
            for i, name in enumerate(("a", "b")):
                with mk.task("arm", 2 + i):
                    mk.give(full[name], 1, at=(0, 1), owns=(), completion="target", tx=16)
                with mk.task("consume", 0):
                    mk.take(full[name], 1, at=(0, 1), owns=())

    return kernel.func, dict(source=np.arange(8, dtype=np.int32))


@pytest.mark.parametrize("gives", [("a", "b"), ("b", "a")])
def test_each_empty_give_takes_one_relaxed_complete_tx(gives):
    # Either order is the same instructions; gives that name no bytes carry nothing whichever barrier places them.
    clean(check(*_two_links(gives)))
