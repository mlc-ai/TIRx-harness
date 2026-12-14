"""A Counter word and an mbarrier are distinct synchronization objects even when their numbers agree: the word's
(allocation, byte offset, length) and the mbarrier's (allocation, byte offset, CTA) coincide for a 4-byte word at
offset 0 of the fifth global buffer (allocation 4) and the mbarrier at offset 0 of CTA 4's shared memory
(allocation 4)."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, check, clean, cuda_kernel
from tirx_harness import megaverify as mk


def _case(raw_cta):
    @cuda_kernel(warps=1, grid=5, arch="sm_100a")
    def kernel(
        a: txl.Tensor((1,), txl.u32),
        b: txl.Tensor((1,), txl.u32),
        c: txl.Tensor((1,), txl.u32),
        d: txl.Tensor((1,), txl.u32),
        words: txl.Tensor((1,), txl.u32),
    ):
        cta, lane = txl.cta_id(), txl.lane_id()
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        with txl.if_(lane == 0), txl.then_():
            bar.init(1)
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.warp_sync()
        launch = mk.link()
        order = mk.link(mk.contracts.Counter, words)
        mk.give(order, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_((cta == raw_cta) & (lane == 0)), txl.then_():
            bar.arrive(0)
            bar.wait(0, 0)
            bar.arrive(0)
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(cta == 0), txl.then_():
                with mk.task("first"):
                    # The four buffers before the word's, read so that each is an allocation.
                    mk.take(launch, 0, owns=tuple(R(x[:]) for x in (a, b, c, d)))
                    for x in (a, b, c, d):
                        value = txl.local_scalar("uint32")
                        txl.ptx.ld.global_.u32(value, x.ptr_to([0]))
                    mk.give(order, 0, at=(0, 1), owns=())
            with txl.if_(cta == 1), txl.then_():
                with mk.task("second"):
                    mk.take(order, 0, at=(0, 1), owns=())

    return kernel.func, {name: np.zeros(1, np.uint32) for name in ("a", "b", "c", "d", "words")}


@pytest.mark.parametrize("raw_cta", [3, 4])
def test_counter_word_and_mbarrier_with_equal_numbers_are_distinct(raw_cta):
    clean(check(*_case(raw_cta), num_sm=5))
