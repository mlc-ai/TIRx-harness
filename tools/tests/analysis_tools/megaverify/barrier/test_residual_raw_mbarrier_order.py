"""The Residual's race check with raw mbarriers (the schedulers of several ports): warp 0 publishes a shared word (or,
through a bulk copy, a global one) and arrives, warp 1 waits and reads. Only a release arrive of the generation the
wait consumes, a wait with acquire, and a full bulk wait order the read after the write."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import check, clean, cuda_kernel, error, init_barriers

RELAXED_ARRIVE = "mbarrier.arrive.relaxed.cta.shared::cta.b64"
RELAXED_WAIT = "mbarrier.try_wait.parity.relaxed.cta.shared::cta.b64"


def _publish(how):
    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((8,), txl.u32), dst: txl.Tensor((8,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        slot = pool.alloc((8,), txl.u32, align=128)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        address = txl.cuda.cvta_generic_to_shared(txl.address_of(bar.buf[0]))
        bulk = how in ("bulk_read_wait", "bulk_full_wait")
        with txl.if_((warp == 2) & (lane == 0)), txl.then_():
            if how == "count_by_another_arrive":
                bar.arrive(0)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            if how == "count_by_another_arrive":
                spin = txl.local_scalar("int32", init=0)
                with txl.serial(4096, unroll=False):
                    txl.assign(spin, spin + 1)
            if bulk:
                with txl.serial(8) as i:
                    txl.ptx.st.shared.u32(slot.ptr_to([i]), txl.uint32(7))
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                    dst.ptr_to([0]), slot.ptr_to([0]), txl.uint32(32)
                )
                txl.ptx.cp.async_.bulk.commit_group()
                if how == "bulk_read_wait":
                    txl.ptx["cp.async.bulk.wait_group.read"](txl.uint32(0))
                else:
                    txl.ptx.cp.async_.bulk.wait_group(0)
            else:
                txl.ptx.st.shared.u32(slot.ptr_to([0]), txl.uint32(7))
            if how == "relaxed_arrive":
                txl.ptx[RELAXED_ARRIVE](address)
            else:
                bar.arrive(0)
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            if how == "relaxed_wait":
                ready = txl.local_scalar("uint32", init=txl.uint32(0))
                with txl.while_(ready == txl.uint32(0)):
                    txl.ptx[RELAXED_WAIT](ready, address, txl.uint32(0))
            else:
                bar.wait(0, 0)
            value = txl.local_scalar(txl.u32)
            if bulk:
                txl.ptx.ld.global_.u32(value, dst.ptr_to([0]))
            else:
                txl.ptx.ld.shared.u32(value, slot.ptr_to([0]))
            txl.ptx.st.global_.u32(out.ptr_to([0]), value)

    return kernel.func, {"out": np.zeros(8, np.uint32), "dst": np.zeros(8, np.uint32)}


@pytest.mark.parametrize("how", ["release_arrive", "bulk_full_wait"])
def test_a_release_arrive_and_an_acquire_wait_order_the_publication(how):
    clean(check(*_publish(how)))


@pytest.mark.parametrize("how", ["relaxed_arrive", "relaxed_wait", "count_by_another_arrive"])
def test_a_relaxed_side_or_another_arrival_orders_nothing(how):
    error(check(*_publish(how)), r"unordered (write/read|read/write) on shared.* in Residual")


def test_a_read_wait_does_not_release_the_bulk_writes():
    error(check(*_publish("bulk_read_wait")), r"unordered write/read on global.* in Residual")
