"""A generic write reaches another CTA's bulk asynchronous read only through a fence.proxy.async that follows the
observation (PTX proxy causality order)."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import check, clean, cuda_kernel, error, init_barriers
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import R, W

CHAIN = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"


def build(mode):
    @cuda_kernel(warps=2, grid=2, arch="sm_100a")
    def kernel(word: txl.Tensor((1,), txl.u32), buf: txl.Tensor((32,), txl.u32)):
        cta, warp, lane = txl.cta_id(), txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        dst = pool.alloc((32,), txl.u32, align=128)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launcher = mk.link()
        grid = mk.link(mk.contracts.Counter, word, sense=True)
        loaded = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_((cta == 1) & (warp == 0) & (lane == 0)), txl.then_(), mk.task("write", 0):
            mk.take(launcher, 0, owns=W(buf[0:32]))
            for i in range(32):
                txl.ptx.st.global_.u32(buf.ptr_to([i]), txl.uint32(i))
            mk.give(launcher, 0, owns=W(buf[0:32]))
        txl.cuda.cta_sync()
        if mode == "before_round":
            with txl.if_(cta == 0), txl.then_():
                txl.ptx.fence.proxy.async_.global_()
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            sent = W(buf[0 : txl.Select(cta == 1, 32, 0)])
            got = R(buf[0 : txl.Select(cta == 0, 32, 0)])
            with mk.task("round", cta):
                mk.take(launcher, 2, owns=sent)
                mk.give(grid, 0, at=(0, 2), flip=cta == 0, owns=sent)
            with mk.task("round_after", cta):
                mk.take(grid, 0, at=(0, 2), owns=got)
                mk.give(launcher, 3, owns=got)
        txl.cuda.cta_sync()
        if mode == "before_take":
            txl.ptx.fence.proxy.async_.global_()
        with txl.if_((cta == 0) & (warp == 0) & (lane == 0)), txl.then_(), mk.task("load", 0):
            mk.take(launcher, 1, owns=(R(buf[0:32]), W(dst[:])))
            if mode == "after_take":
                txl.ptx.fence.proxy.async_.global_()
            txl.ptx[CHAIN](
                dst.ptr_to([0]),
                buf.ptr_to([0]),
                txl.uint32(128),
                bar.ptr_to([0]),
                txl.uint64(0x12F0000000000000),
            )
            mk.give(loaded, 0, at=(0,), completion="target", tx=128, owns=(R(buf[0:32]), W(dst[:])))
        with (
            txl.if_((cta == 0) & (warp == 0) & (lane == 0)),
            txl.then_(),
            mk.task("load_landed", 0),
        ):
            mk.take(loaded, 0, at=(0, 0), owns=(R(buf[0:32]), W(dst[:])))
            mk.give(launcher, 1, owns=(R(buf[0:32]), W(dst[:])))

    return kernel.func, dict(word=np.zeros(1, np.uint32), buf=np.zeros(32, np.uint32))


@pytest.mark.parametrize(
    "mode,ok",
    [("none", False), ("before_round", False), ("before_take", True), ("after_take", True)],
)
def test_cross_cluster_generic_write_reaches_async_read_through_a_fence(mode, ok):
    report = check(*build(mode), num_sm=2)
    if ok:
        clean(report)
    else:
        error(report, "cross-proxy handoff without a proxy fence")
