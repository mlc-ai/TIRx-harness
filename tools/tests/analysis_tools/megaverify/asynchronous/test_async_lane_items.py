import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.contracts import WarpSync


def _copy(*, warps=1, wrong_destination=False, skip_wait=False, peer_read=False, synchronize=False):
    size = warps * 128

    @cuda_kernel(warps=warps, grid=1)
    def kernel(
        source: txl.Tensor((size,), txl.i32),
        weight: txl.Tensor((1,), txl.i32),
        output: txl.Tensor((warps * 32,), txl.i32),
    ):
        tid = txl.cuda.thread_rank()
        pool = txl.smem_pool()
        staged = pool.alloc((size,), txl.i32, align=16)
        launch = mk.link()
        exchange = mk.link(WarpSync) if peer_read and synchronize else launch
        value = txl.local_scalar(txl.i32)
        scale = txl.local_scalar(txl.i32)
        with txl.serial(2) as round:
            item = round * warps * 32 + tid
            with mk.task("copy_lane", item):
                owns = (
                    R(source[tid * 4 : tid * 4 + 4]),
                    R(weight[0:1]),
                    W(staged[tid * 4 : tid * 4 + 4]),
                )
                mk.take(launch, item, owns=owns[:2])
                with txl.if_(round == 0), txl.then_():
                    mk.take(launch, item, owns=owns[2])
                with txl.if_(round > 0), txl.then_():
                    mk.take(exchange, 1, owns=owns[2])
                dest = (tid ^ 1) * 4 if wrong_destination else tid * 4
                txl.ptx["cp.async.cg.shared.global"](
                    staged.ptr_to([dest]), source.ptr_to([tid * 4]), 16, 16
                )
                txl.ptx.cp.async_.commit_group()
                if not skip_wait:
                    txl.ptx.cp.async_.wait_group(0)
                txl.ptx.ld.global_.s32(scale, weight.ptr_to([0]))
                mk.give(launch, item, owns=owns[:2])
                mk.give(exchange, 0, owns=owns[2])
            if synchronize:
                txl.cuda.warp_sync()
            with mk.task("consume_lane", item):
                index = (tid ^ 1) * 4 if peer_read else tid * 4
                owns = (R(staged[index : index + 4]), W(output[tid : tid + 1]))
                mk.take(exchange, 0, owns=owns[0])
                mk.take(launch, item, owns=owns[1])
                txl.ptx.ld.shared.s32(value, staged.ptr_to([index]))
                txl.ptx.st.global_.s32(output.ptr_to([tid]), value + scale)
                mk.give(exchange, 1, owns=owns[0])
                mk.give(launch, item, owns=owns[1])
            if synchronize:
                txl.cuda.warp_sync()

    return kernel.func, {
        "source": np.arange(size, dtype=np.int32),
        "weight": np.array([3], np.int32),
        "output": np.zeros(warps * 32, np.int32),
    }


@pytest.mark.parametrize("warps", [1, 2])
def test_lane_items_copy_wait_and_share_readonly_weights(warps):
    clean(check(*_copy(warps=warps)))


def test_lane_items_can_exchange_after_a_real_warp_barrier():
    clean(check(*_copy(peer_read=True, synchronize=True)))


def test_lane_copy_cannot_use_a_peers_destination_permission():
    error(check(*_copy(wrong_destination=True)), r"(permission|access before take)")


def test_lane_copy_wait_does_not_acquire_a_peers_return():
    error(check(*_copy(peer_read=True)), r"cannot be supplied by the Launcher")


def test_lane_copy_still_requires_completion_wait():
    error(check(*_copy(skip_wait=True)), r"(unordered|conflict|asynchronous|async)")
