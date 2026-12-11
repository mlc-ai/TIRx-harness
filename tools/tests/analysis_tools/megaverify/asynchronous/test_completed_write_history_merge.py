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
from tirx_harness.megaverify.contracts import WarpSync


def case(
    *,
    omit_wait=False,
    omit_arrival=False,
    reuse_source=False,
    omit_acquire=False,
    omit_proxy=False,
    omit_publish_proxy=False,
):
    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel(output: txl.Tensor((64,), txl.u32)):
        pool = txl.smem_pool()
        source = pool.alloc((2, 32), txl.u32, align=128)
        done = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((done, 2))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, done)
        exchange = mk.link(WarpSync)
        warp, lane = txl.warp_id(), txl.lane_id()
        with txl.if_(warp < 2), txl.then_():
            with mk.task("produce", (warp, lane)):
                own = W(source[warp, lane : lane + 1])
                mk.take(launch, 0, owns=own)
                txl.ptx.st.shared.u32(
                    source.ptr_to([warp, lane]), txl.cast(lane + warp * 32, "uint32")
                )
                if not omit_publish_proxy:
                    txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(exchange, 0, owns=own)
            txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                with mk.task("bulk_store", warp):
                    staged = (W if reuse_source else R)(source[warp, :])
                    own = (staged, W(output[warp * 32 : (warp + 1) * 32]))
                    mk.take(exchange, 0, owns=staged)
                    mk.take(launch, 0, owns=own[1])
                    txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                        output.ptr_to([warp * 32]), source.ptr_to([warp, 0]), txl.uint32(128)
                    )
                    txl.ptx.cp.async_.bulk.commit_group()
                    if not omit_wait:
                        txl.ptx.cp.async_.bulk.wait_group(0)
                    if omit_arrival:
                        with txl.if_(warp == 0), txl.then_():
                            mk.give(ready, 0, owns=own)
                    else:
                        mk.give(ready, 0, owns=own)
        with txl.if_(warp == 2), txl.then_():
            with mk.task("reuse", 0):
                own = W(source[:, :]) if reuse_source else W(output[:])
                mk.take(launch if omit_acquire else ready, 0, owns=own)
                if reuse_source:
                    if not omit_proxy:
                        txl.ptx.fence.proxy.async_.shared__cta()
                    for i in range(2):
                        txl.ptx.st.shared.u32(source.ptr_to([i, lane]), txl.uint32(4))
                else:
                    for i in range(2):
                        txl.ptx.st.global_.u32(output.ptr_to([lane + i * 32]), txl.uint32(4))
                txl.cuda.warp_sync()
                mk.give(launch, 0, owns=own)

    return kernel.func, dict(output=np.zeros(64, np.uint32))


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("reuse_source", [False, True])
def test_completed_writes_merge(workers, reuse_source):
    clean(check(*case(reuse_source=reuse_source), workers=workers))


@pytest.mark.parametrize("missing", ["wait", "arrival", "acquire"])
@pytest.mark.parametrize("reuse_source", [False, True])
def test_required_completion(missing, reuse_source):
    error(
        check(*case(reuse_source=reuse_source, **{f"omit_{missing}": True}), workers=2),
        r"(?i)asynchronous|unordered|deadlock|arriv|without happening after|cannot be supplied by the Launcher",
    )


@pytest.mark.parametrize("workers", [1, 2])
def test_bulk_completion_already_provides_the_return_proxy_bridge(workers):
    # PTX 9.4 9.7.10.28.2: observed bulk completion includes a generic/async
    # proxy fence. The extra consumer fence is legitimately redundant here.
    clean(check(*case(reuse_source=True, omit_proxy=True), workers=workers))


@pytest.mark.parametrize("workers", [1, 2])
def test_bulk_source_still_requires_the_actual_publication_fence(workers):
    error(
        check(*case(reuse_source=True, omit_publish_proxy=True), workers=workers),
        r"(?i)proxy|fence",
    )
