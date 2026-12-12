import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def _case(wait):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a")
    def kernel(
        payload: txl.Tensor((32,), txl.u32),
        flag: txl.Tensor((1,), txl.u32),
        completed: txl.Tensor((1,), txl.u32),
    ):
        cta, lane = txl.cta_id(), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((32,), txl.u32, align=128)
        pool.commit()
        launch = mk.link()
        ready = mk.link(mk.contracts.Counter, flag)
        mk.give(ready, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(cta == 0):
                with txl.then_():
                    with mk.task("producer"):
                        mk.take(launch, 0, owns=(W(stage[:]), W(payload[:])))
                        with txl.serial(32) as i:
                            txl.ptx.st.shared.u32(stage.ptr_to([i]), txl.uint32(1))
                        txl.ptx.fence.proxy.async_.shared__cta()
                        txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                            payload.ptr_to([0]), stage.ptr_to([0]), txl.uint32(128)
                        )
                        txl.ptx.cp.async_.bulk.commit_group()
                        if wait == "before":
                            txl.ptx.cp.async_.bulk.wait_group(0)
                        # This permits physical completion without observing it.
                        value = txl.local_scalar("uint32", init=txl.uint32(0))
                        with txl.serial(128) as i:
                            txl.assign(value, value + txl.cast(i, "uint32"))
                        mk.give(ready, 0, at=(0, 1), owns=W(payload[:]))
                        if wait in ("after", "unobserved"):
                            txl.ptx.cp.async_.bulk.wait_group(0)
                    if wait in ("after", "unobserved"):
                        txl.ptx.st.release.gpu.global_.u32(completed.ptr_to([0]), txl.uint32(1))
                with txl.else_():
                    if wait in ("after", "unobserved"):
                        value = txl.local_scalar("uint32")
                        if wait == "after":
                            txl.cuda.wait_until(
                                value,
                                completed.ptr_to([0]),
                                lambda v: v == txl.uint32(1),
                                scope="gpu",
                                ptx_type="b32",
                            )
                        else:
                            txl.ptx.ld.relaxed.gpu.global_.u32(value, completed.ptr_to([0]))
                    with mk.task("consumer"):
                        mk.take(ready, 0, at=(0, 1), owns=W(payload[:]))
                        mk.give(launch, 0, owns=W(payload[:]))

    return kernel.func, dict(
        payload=np.zeros(32, np.uint32),
        flag=np.zeros(1, np.uint32),
        completed=np.zeros(1, np.uint32),
    )


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("wait", ["none", "before", "after", "unobserved"])
def test_grid_take_requires_an_acquired_completion_publication(workers, wait):
    report = check(*_case(wait), workers=workers, num_sm=2)
    if wait == "before":
        clean(report)
    else:
        # A wait after the give does not order the copy before the give's release (checker-design §3.5).
        error(
            report,
            r"does not happen after the asynchronous write .* give releases an access not ordered before it",
        )
