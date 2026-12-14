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


def _recycle(
    *,
    cycles=2,
    missing_wait=-1,
    missing_return=-1,
    initial_done=False,
    launcher_root=True,
    missing_initial=-1,
):
    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel():
        lane, warp = txl.lane_id(), txl.warp_id()
        pool = txl.smem_pool()
        scratch = pool.alloc((32,), txl.u32)
        free_bar = txl.MBarrier(pool, 1)
        done_bar = txl.MBarrier(pool, 1)
        next_bar = txl.MBarrier(pool, 1)
        start_bar = txl.MBarrier(pool, 1)
        pool.commit()
        launch = mk.link()
        free = mk.link(mk.contracts.Mbarrier, free_bar)
        done = mk.link(mk.contracts.Mbarrier, done_bar)
        next_item = mk.link(mk.contracts.Mbarrier, next_bar)
        start = mk.link(mk.contracts.Mbarrier, start_bar)
        init_barriers((free_bar, 1), (done_bar, 32), (next_bar, 32), (start_bar, 32))
        with txl.if_(txl.And(warp == 0, lane == 0)), txl.then_():
            mk.give(free, -1, at=(0, 1), owns=R(scratch[:32]), completion="init")
            if initial_done:
                mk.give(done, -1, at=(0, 1), owns=R(scratch[:32]), completion="init")
            if launcher_root:
                mk.give(launch, -1, owns=R(scratch[:32]), completion="init")
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            if initial_done and cycles:
                # Like the first Q-ready publication: a producer cannot
                # recycle done until its initial generation was acquired.
                with mk.task("wait_first_input", lane):
                    mk.take(start, 0, at=(0, 0), owns=())
            for item in range(cycles):
                with mk.task("read_idle_state", (item, lane)):
                    mk.take(launch, lane, owns=R(scratch[lane : lane + 1]))
                    value = txl.local_scalar(txl.u32)
                    txl.ptx.ld.shared.u32(value, scratch.ptr_to([lane]))
                    mk.give(
                        done,
                        item,
                        at=(0, item % 2),
                        owns=R(scratch[lane : lane + 1]) if item != missing_return else (),
                    )
                with mk.task("next_source_item", (item, lane)):
                    mk.take(next_item, item, at=(0, item % 2), owns=())
        with txl.if_(warp == 1), txl.then_():
            if initial_done and missing_initial != 0:
                with mk.task("initial_q_recycle", lane):
                    mk.take(done, -1, at=(0, 1), owns=R(scratch[lane : lane + 1]))
                    mk.give(launch, lane, owns=R(scratch[lane : lane + 1]))
            if initial_done and cycles:
                with mk.task("publish_first_input", lane):
                    mk.give(start, 0, at=(0, 0), owns=())
            for item in range(cycles):
                with mk.task("load_item_inputs", (item, lane)):
                    if item != missing_wait:
                        mk.take(done, item, at=(0, item % 2), owns=R(scratch[lane : lane + 1]))
                        mk.give(launch, lane, owns=R(scratch[lane : lane + 1]))
                    mk.give(next_item, item, at=(0, item % 2), owns=())
            with mk.task("first_checkpoint_write", lane):
                if missing_initial != 1:
                    mk.take(free, -1, at=(0, 1), owns=R(scratch[lane : lane + 1]))
                    mk.give(launch, lane, owns=R(scratch[lane : lane + 1]))
                mk.take(launch, lane, owns=W(scratch[lane : lane + 1]))
                txl.ptx.st.shared.u32(scratch.ptr_to([lane]), txl.uint32(7))
                mk.give(launch, lane, owns=W(scratch[lane : lane + 1]))

    return kernel.func


@pytest.mark.parametrize(
    "launcher_root,cycles",
    [
        (False, 0),
    ],
)
def test_two_initial_device_read_sources_require_no_work_index_guess(launcher_root, cycles):
    clean(check(_recycle(initial_done=True, launcher_root=launcher_root, cycles=cycles), workers=2))


@pytest.mark.parametrize("missing_initial", [0, 1])
def test_both_initial_device_read_shares_must_be_acquired(missing_initial):
    error(
        check(
            _recycle(
                initial_done=True, launcher_root=False, cycles=0, missing_initial=missing_initial
            ),
            workers=2,
        ),
        r"(initial|init|live|held|Held|reserved|without happening after|without a give|reclaim)",
    )


@pytest.mark.parametrize("lengths", [(0, 0, 1), (0, 1, 0), (0, 0, 0)])
def test_zero_length_work_does_not_consume_initial_read_sources(lengths):
    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(work: txl.Tensor((3,), txl.i32)):
        lane, warp = txl.lane_id(), txl.warp_id()
        pool = txl.smem_pool()
        scratch = pool.alloc((32,), txl.u32)
        q_bar, free_bar = txl.MBarrier(pool, 1), txl.MBarrier(pool, 1)
        pool.commit()
        launch = mk.link()
        q = mk.link(mk.contracts.Mbarrier, q_bar)
        free = mk.link(mk.contracts.Mbarrier, free_bar)
        init_barriers((q_bar, 1), (free_bar, 1))
        with txl.if_(txl.And(warp == 0, lane == 0)), txl.then_():
            for boundary in (q, free):
                mk.give(boundary, -1, at=(0, 1), owns=R(scratch[:32]), completion="init")
        txl.cuda.cta_sync()
        with txl.if_(warp == 1), txl.then_():
            for item in range(3):
                length = txl.local_scalar(txl.i32)
                txl.ptx.ld.global_.s32(length, work.ptr_to([item]))
                with txl.if_(length > 0), txl.then_():
                    with mk.task("first_nonempty_checkpoint", (item, lane)):
                        for boundary in (q, free):
                            mk.take(boundary, -1, at=(0, 1), owns=R(scratch[lane : lane + 1]))
                            mk.give(launch, lane, owns=R(scratch[lane : lane + 1]))
                        mk.take(launch, lane, owns=W(scratch[lane : lane + 1]))
                        txl.ptx.st.shared.u32(scratch.ptr_to([lane]), txl.uint32(7))
                        mk.give(launch, lane, owns=W(scratch[lane : lane + 1]))

    clean(check(kernel.func, {"work": np.array(lengths, np.int32)}, workers=2))
