import numpy as np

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


def _kernel(*, second_share=True):
    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel(output: txl.Tensor((32,), txl.u32)):
        lane, warp = txl.lane_id(), txl.warp_id()
        pool = txl.smem_pool()
        full = txl.MBarrier(pool, 1)
        done_a = txl.MBarrier(pool, 1)
        done_b = txl.MBarrier(pool, 1)
        scratch = pool.alloc((32,), txl.u32)
        pool.commit()
        init_barriers((full, 32), (done_a, 32), (done_b, 32))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, full)
        read_a = mk.link(mk.contracts.Mbarrier, done_a)
        read_b = mk.link(mk.contracts.Mbarrier, done_b)
        with txl.if_(txl.And(warp == 0, lane == 0)), txl.then_():
            mk.give(read_a, 0, at=(0, 1), completion="init", owns=R(scratch[:32]))
            mk.give(read_b, 0, at=(0, 1), completion="init", owns=R(scratch[:32]))
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            for item, phase in ((0, 1), (1, 0)):
                with mk.task("write", item):
                    mk.take(read_a, item, at=(0, phase), owns=R(scratch[:32]))
                    mk.give(launch, item, owns=R(scratch[:32]))
                    if second_share or item == 1:
                        mk.take(read_b, item, at=(0, phase), owns=R(scratch[:32]))
                        mk.give(launch, item, owns=R(scratch[:32]))
                    else:
                        mk.take(read_b, item, at=(0, phase), owns=())
                    mk.take(launch, item, owns=W(scratch[:32]))
                    txl.ptx.st.shared.u32(scratch.ptr_to([lane]), txl.uint32(7 + item))
                    txl.cuda.warp_sync()
                    if item == 0:
                        mk.give(ready, 0, at=(0,), owns=W(scratch[:32]))
                    else:
                        mk.give(launch, item, owns=W(scratch[:32]))
        for reader, link in ((1, read_a), (2, read_b)):
            with txl.if_(warp == reader), txl.then_():
                with mk.task("read", reader):
                    mk.take(ready, 0, at=(0, 0), owns=R(scratch[:32]))
                    value = txl.local_scalar(txl.u32)
                    txl.ptx.ld.shared.u32(value, scratch.ptr_to([lane]))
                    mk.give(link, 1, at=(0,), owns=R(scratch[:32]))

    return kernel.func, {"output": np.zeros(32, np.uint32)}


def test_writer_recovers_both_initial_and_released_read_shares():
    clean(check(*_kernel()))


def test_writer_missing_one_initial_read_share_is_rejected():
    error(
        check(*_kernel(second_share=False)), r"(live shares|needs every share|cannot be supplied)"
    )
