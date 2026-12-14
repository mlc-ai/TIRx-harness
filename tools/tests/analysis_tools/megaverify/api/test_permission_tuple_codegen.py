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


def _sum_fragments(item, reads, scalars):
    count = int(item[0])
    return {"output": np.array([count * (count + 1) // 2], np.int32)}


def fragmented(*, count=256, irregular=False, missing_last=False, wrong_phase=False):
    indices = tuple((i ^ 3) if irregular else i for i in range(count))

    @cuda_kernel(warps=2, grid=1)
    def kernel(output: txl.Tensor((1,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((count,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar)
        fragments = tuple(W(data[i : i + 1]) for i in indices)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("produce_fragments", 0):
                mk.take(launch, 0, owns=fragments)
                with txl.serial(count) as i:
                    txl.ptx.st.shared.s32(data.ptr_to([i]), i + 1)
                mk.give(ready, 0, at=(0, 0), owns=fragments)
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("consume_fragments", count, ref=_sum_fragments, tol=(0, 0)):
                reads = tuple(
                    R(data[i : i + 1]) for i in indices if not missing_last or i != count - 1
                )
                mk.take(ready, 0, at=(0, int(wrong_phase)), owns=reads)
                mk.take(launch, 0, owns=W(output[:]))
                value = txl.local_scalar(txl.i32)
                total = txl.local_scalar(txl.i32, init=0)
                with txl.serial(count) as i:
                    txl.ptx.ld.shared.s32(value, data.ptr_to([i]))
                    txl.assign(total, total + value)
                txl.ptx.st.global_.s32(output.ptr_to([0]), total)
                mk.give(launch, 0, owns=(*reads, W(output[:])))

    return kernel.func, {"output": np.zeros(1, np.int32)}


@pytest.mark.parametrize("irregular", [False, True])
def test_large_tuple_keeps_exact_bounds(irregular):
    clean(check(*fragmented(irregular=irregular)))


def test_large_tuple_does_not_grant_missing_fragment():
    error(check(*fragmented(missing_last=True)), r"(permission|cover|no take)")


def test_large_tuple_cannot_replace_real_wait():
    error(check(*fragmented(wrong_phase=True)), r"(phase|barrier|give|blocked|deadlock)")
