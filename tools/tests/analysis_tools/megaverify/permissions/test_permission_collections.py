"""checker-design §1.7: a collection names the pieces whose collect happens before the use, whatever the schedule."""

import numpy as np
import pytest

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

collect, collection = mk.permission.collect, mk.permission.collection


def _gather(*, joined=True, return_pieces=True, outside=False, read=False, late=False):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel(out: txl.Tensor((32,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        launch = mk.link()
        handoff = launch
        if joined:
            pool = txl.smem_pool()
            bar = txl.MBarrier(pool, 1)
            pool.commit()
            init_barriers((bar, 32))
            handoff = mk.link(mk.contracts.Mbarrier, bar)
        written = collection()
        with txl.if_(warp == 0), txl.then_():
            with mk.task("write", lane):
                mk.take(launch, 0, owns=W(out[lane : lane + 1]))
                txl.ptx.st.global_.s32(out.ptr_to([lane]), lane)
                if not outside and not late:
                    collect(written, W(out[lane : lane + 1]))
                mk.give(handoff, 0, owns=W(out[lane : lane + 1]) if return_pieces else ())
                if late:
                    collect(written, W(out[lane : lane + 1]))
            if outside:
                collect(written, W(out[lane : lane + 1]))
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("publish", 0):
                mk.take(handoff, 0, owns=written)
                if read:
                    value = txl.local_scalar("int32")
                    txl.ptx.ld.global_.s32(value, out.ptr_to([0]))
                mk.give(launch, 1, owns=written)

    return kernel.func, {"out": np.zeros(32, np.int32)}


def test_a_collection_names_every_collected_piece():
    clean(check(*_gather()))
    clean(check(*_gather(read=True)))


def test_an_unordered_collect_is_not_named():
    # No synchronization orders the writers' collects before the publisher's take: it names none of their pieces,
    # in every schedule, so the publisher holds nothing to read.
    clean(check(*_gather(joined=False)))
    error(check(*_gather(joined=False, read=True)), r"no permission covers it")


def test_a_collect_after_the_release_is_not_named():
    # The arrival that releases the writers precedes their collects: the publisher's wait is not ordered after them.
    error(check(*_gather(late=True, read=True)), r"no permission covers it")


def test_a_collection_grants_nothing_it_was_not_given():
    error(check(*_gather(return_pieces=False)), r"W needs every share")


def test_a_collect_belongs_to_a_tile():
    with pytest.raises(Exception, match="inside mk.task"):
        _gather(outside=True)
