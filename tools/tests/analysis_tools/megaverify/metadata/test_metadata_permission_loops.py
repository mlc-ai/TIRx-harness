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


def _target_fragments(*, missing_last=False, as_tuple=False):
    count = 128

    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel(source: txl.Tensor((count * 4,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((count * 4,), txl.i32, align=16)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("copy", 0):
                mk.take(launch, 0, owns=(R(source[:]), W(stage[:])))
                mk.give(ready, 0, at=(0, 0), owns=(), completion="target", tx=count * 16)
                txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                    stage.ptr_to([0]), source.ptr_to([0]), txl.uint32(count * 16), bar.ptr_to([0])
                )
                if as_tuple:
                    mk.give(
                        ready,
                        0,
                        at=(0, 0),
                        owns=tuple(W(stage[i * 4 : i * 4 + 4]) for i in range(count)),
                        completion="target",
                    )
                else:
                    with txl.serial(0, count - int(missing_last), unroll=False) as i:
                        mk.give(
                            ready,
                            0,
                            at=(0, 0),
                            owns=W(stage[i * 4 : i * 4 + 4]),
                            completion="target",
                        )
                mk.give(ready, 0, at=(0, 0), owns=R(source[:]), completion="target")
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("consume", 0):
                mk.take(ready, 0, at=(0, 0), owns=R(stage[:]))
                value = txl.local_scalar("int32")
                txl.ptx.ld.shared.s32(value, stage.ptr_to([count * 4 - 1]))
                mk.give(launch, 0, owns=R(stage[:]))

    return kernel.func, dict(source=np.arange(count * 4, dtype=np.int32))


@pytest.mark.parametrize("as_tuple", [False, True])
def test_target_payload_can_publish_one_collection_of_fragments(as_tuple):
    clean(check(*_target_fragments(as_tuple=as_tuple)))


def test_collection_does_not_supply_an_omitted_fragment():
    error(check(*_target_fragments(missing_last=True)), r"live W shares of which 0 are given to it")
