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


def cyclic(
    *,
    depth=1,
    missing_peer=False,
    wrong_phase=False,
    empty=False,
    consumers=2,
    phase_free_give=False,
    missing_arrival=False,
    stale_phase=False,
):
    steps = 4 * depth + 1

    @cuda_kernel(warps=1 + consumers, grid=1)
    def kernel(out: txl.Tensor((steps * consumers,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((depth,), txl.i32)
        full = txl.MBarrier(pool, depth)
        free = txl.MBarrier(pool, depth)
        pool.commit()
        init_barriers((full, 1), (free, consumers))
        ready = mk.link(mk.contracts.Mbarrier, full)
        reuse = mk.link(mk.contracts.Mbarrier, free)
        launch = mk.link()
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            for slot in range(depth):
                mk.give(
                    reuse,
                    slot if phase_free_give else slot + depth,
                    at=(slot,) if phase_free_give else (slot, 1),
                    completion="init",
                    owns=() if empty else W(data[slot : slot + 1]),
                )
        txl.cuda.cta_sync()
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with txl.serial(steps) as i:
                slot = i % depth
                phase = (i // depth) % 2
                owned = () if empty else W(data[slot : slot + 1])
                with mk.task("produce_ring_item", i):
                    mk.take(
                        reuse,
                        slot if phase_free_give else (i - depth) % (2 * depth),
                        at=(slot, phase ^ 1),
                        owns=owned,
                    )
                    if not empty:
                        txl.ptx.st.shared.s32(data.ptr_to([slot]), i)
                    mk.give(
                        ready,
                        slot if phase_free_give else i % (2 * depth),
                        at=(slot,) if phase_free_give else (slot, phase),
                        owns=owned,
                    )
        with txl.if_((warp > 0) & (lane == 0)), txl.then_():
            with txl.serial(steps) as i:
                slot = i % depth
                phase = (i // depth) % 2
                owned = () if empty else R(data[slot : slot + 1])
                output = W(out[i * consumers + warp - 1 : i * consumers + warp])
                with mk.task("consume_ring_item", (i, warp)):
                    waited_phase = phase ^ (
                        txl.cast(i == 2 * depth, "int32") if stale_phase else int(wrong_phase)
                    )
                    mk.take(
                        ready,
                        slot if phase_free_give else i % (2 * depth),
                        at=(slot, waited_phase),
                        owns=owned,
                    )
                    mk.take(launch, i * consumers + warp, owns=output)
                    value = txl.local_scalar(txl.i32, init=i)
                    if not empty:
                        txl.ptx.ld.shared.s32(value, data.ptr_to([slot]))
                    txl.ptx.st.global_.s32(out.ptr_to([i * consumers + warp - 1]), value)
                    mk.give(launch, i * consumers + warp, owns=output)
                    width = (
                        txl.if_then_else((warp == consumers) & (i == 2 * depth - 1), 0, 1)
                        if missing_peer
                        else 1
                    )
                    returned = () if empty else R(data[slot : slot + width])
                    with (
                        txl.if_(
                            ~((warp == consumers) & (i == 2 * depth - 1))
                            if missing_arrival
                            else txl.bool(True)
                        ),
                        txl.then_(),
                    ):
                        mk.give(
                            reuse,
                            slot if phase_free_give else i % (2 * depth),
                            at=(slot,) if phase_free_give else (slot, phase),
                            owns=returned,
                        )

    return kernel.func, {"out": np.zeros(steps * consumers, np.int32)}


@pytest.mark.parametrize("depth", [1, 2])
def test_closed_data_ring_can_reuse_source_phase_id(depth):
    clean(check(*cyclic(depth=depth)))


@pytest.mark.parametrize("depth", [1, 2])
def test_closed_empty_ring_can_reuse_source_phase_id(depth):
    clean(check(*cyclic(depth=depth, empty=True)))


@pytest.mark.parametrize("depth", [1, 2])
def test_new_generation_cannot_forget_old_peer_share(depth):
    error(check(*cyclic(depth=depth, missing_peer=True)), r"W needs every share")


@pytest.mark.parametrize("depth", [1, 2])
def test_new_generation_requires_real_barrier_phase(depth):
    error(
        check(*cyclic(depth=depth, wrong_phase=True)),
        r"(phase|handoff|NoVoucher|give|blocked|deadlock)",
    )
