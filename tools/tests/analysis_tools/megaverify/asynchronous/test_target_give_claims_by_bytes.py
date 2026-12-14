"""A target give claims the payloads that write the bytes it gives, whatever its place after their issue."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, clean, cuda_kernel
from tirx_harness import megaverify as mk


def _two_halves(placement):
    @cuda_kernel(warps=2, grid=1)
    def kernel(source: txl.Tensor((8,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((8,), txl.i32, align=16)
        bar0 = txl.MBarrier(pool, 1)
        bar1 = txl.MBarrier(pool, 1)
        pool.commit()
        bar0.init(1)
        bar1.init(1)
        launch = mk.link()
        full = (mk.link(mk.contracts.Mbarrier, bar0), mk.link(mk.contracts.Mbarrier, bar1))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()

        def give(half):
            if placement == "missing_second" and half == 1:
                return
            given = 1 - half if placement == "wrong_bytes" and half == 0 else half
            mk.give(
                full[half],
                0,
                at=(0, 0),
                completion="target",
                owns=(W(data[given * 4 : given * 4 + 4]), R(source[given * 4 : given * 4 + 4])),
            )

        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("produce", 0):
                mk.take(launch, 0, owns=(W(data[0:8]), R(source[0:8])))
                for half, bar in ((0, bar0), (1, bar1)):
                    txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                        data.ptr_to([half * 4]),
                        source.ptr_to([half * 4]),
                        txl.uint32(16),
                        bar.ptr_to([0]),
                    )
                    if placement == "between":
                        give(half)
                if placement != "between":
                    give(0)
                    give(1)
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            value = txl.local_scalar(txl.i32)
            for half in (0, 1):
                # Each arm in a Task of its own (a give and its take belong to different Tile occurrences).
                with mk.task("arm", half):
                    mk.give(full[half], 0, at=(0, 0), owns=(), completion="target", tx=16)
                with mk.task("consume", 0):
                    mk.take(
                        full[half],
                        0,
                        at=(0, 0),
                        owns=(W(data[half * 4 : half * 4 + 4]), R(source[half * 4 : half * 4 + 4])),
                    )
                    txl.ptx.ld.shared.s32(value, data.ptr_to([half * 4]))
                    mk.give(
                        launch,
                        half,
                        owns=(W(data[half * 4 : half * 4 + 4]), R(source[half * 4 : half * 4 + 4])),
                    )

    return kernel.func, dict(source=np.arange(8, dtype=np.int32))


@pytest.mark.parametrize("placement", ["after", "between"])
def test_each_give_claims_its_half(placement):
    clean(check(*_two_halves(placement)))


@pytest.mark.parametrize("placement", ["wrong_bytes", "missing_second"])
def test_a_half_without_its_give_is_an_error(placement):
    report = check(*_two_halves(placement))
    assert report.verdict == "error", report.to_dict()
