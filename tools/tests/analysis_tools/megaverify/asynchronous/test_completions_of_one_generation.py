"""Two asynchronous copies of one lane completing on one mbarrier generation (msa_sparse_atten_fwd's K subtiles), in
the Residual with the source's own barrier code: the waiter is ordered after both, whichever completion is delivered
first. Inside a Task the barrier operations would be a link's (M-link)."""

import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import check, clean, cuda_kernel, error


def _two_copies_one_generation(waits=True):
    """Warp 0's lane 0 arms the barrier for 32 bytes and copies two 16-byte halves of `source` into `data`; warp 1 waits
    the generation (unless not `waits`) and reads both halves."""

    @cuda_kernel(warps=2, grid=1)
    def kernel(source: txl.Tensor((8,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((8,), txl.i32, align=16)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            bar.init(1)
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            txl.ptx.mbarrier.expect_tx.relaxed.cta.shared__cta.b64(bar.ptr_to([0]), txl.uint32(32))
            for half in (0, 1):
                txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                    data.ptr_to([half * 4]),
                    source.ptr_to([half * 4]),
                    txl.uint32(16),
                    bar.ptr_to([0]),
                )
            bar.arrive(0)
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            if waits:
                bar.wait(0, 0)
            value = txl.local_scalar(txl.i32)
            txl.ptx.ld.shared.s32(value, data.ptr_to([0]))
            txl.ptx.ld.shared.s32(value, data.ptr_to([4]))

    return kernel.func, dict(source=np.arange(8, dtype=np.int32))


def test_a_waiter_is_ordered_after_every_completion_of_its_generation():
    clean(check(*_two_copies_one_generation()))


def test_a_reader_that_does_not_wait_races_the_copies():
    error(check(*_two_copies_one_generation(waits=False)), r"unordered")
