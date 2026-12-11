import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.contracts import WarpSync


def _returned_proxy(*, warps=1, fence="all", publication=True):
    size = warps * 32

    @cuda_kernel(warps=warps, grid=1)
    def kernel(output: txl.Tensor((size,), txl.i32)):
        tid = txl.thread_id()
        warp = txl.warp_id()
        pool = txl.smem_pool()
        shared = pool.alloc((size,), txl.i32, align=16)
        pool.commit()
        launch = mk.link()
        if warps == 1:
            exchange = mk.link(WarpSync)
        else:
            exchange = mk.link(mk.contracts.NamedBarrier, count=size, rendezvous=True)
        at = None if warps == 1 else (0,)
        with mk.task("write_checkpoint_fragment", tid):
            mk.take(launch, tid, owns=W(shared[tid : tid + 1]))
            txl.ptx.st.shared.s32(shared.ptr_to([tid]), tid)
            mk.give(
                launch if publication else exchange,
                tid if publication else 0,
                at=None if publication else at,
                owns=W(shared[tid : tid + 1]),
            )

        def visibility_fence():
            if fence == "all":
                txl.ptx.fence.proxy.async_.shared__cta()
            elif fence == "first":
                with txl.if_(warp == 0), txl.then_():
                    txl.ptx.fence.proxy.async_.shared__cta()

        if publication:
            with mk.task("publish_staging", tid):
                mk.take(launch, tid, owns=W(shared[tid : tid + 1]))
                visibility_fence()
                mk.give(exchange, 0, at=at, owns=W(shared[tid : tid + 1]))
        else:
            visibility_fence()
        if warps == 1:
            txl.cuda.warp_sync()
        with mk.task("publish_checkpoint", tid):
            width = txl.if_then_else(tid == 0, size, 0)
            mk.take(exchange, 0, at=at, owns=R(shared[0:width]))
            with txl.if_(tid == 0), txl.then_():
                mk.take(launch, 0, owns=W(output[:]))
                txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                    output.ptr_to([0]), shared.ptr_to([0]), txl.uint32(size * 4)
                )
                txl.ptx.cp.async_.bulk.commit_group()
                txl.ptx.cp.async_.bulk.wait_group(0)
                mk.give(launch, 0, owns=(R(shared[:]), W(output[:])))

    return kernel.func, {"output": np.zeros(size, np.int32)}


@pytest.mark.parametrize("warps", [1, 2])
def test_returned_writes_observe_original_proxy_fence(warps):
    clean(check(*_returned_proxy(warps=warps)))


@pytest.mark.parametrize("warps,fence", [(1, "none"), (2, "none"), (2, "first")])
def test_returned_writes_still_require_each_writers_proxy_fence(warps, fence):
    error(check(*_returned_proxy(warps=warps, fence=fence)), r"(cross.proxy|proxy fence|unordered)")


@pytest.mark.parametrize("warps", [1, 2])
def test_publication_tile_preserves_source_executable_ir(warps):
    import tvm_ffi

    from tests.analysis_tools.megaverify.metadata.test_metadata_ir_contract import _erase_markers

    marked, _ = _returned_proxy(warps=warps)
    original, _ = _returned_proxy(warps=warps, publication=False)
    assert tvm_ffi.structural_equal(
        _erase_markers(marked), _erase_markers(original), map_free_vars=True
    )
