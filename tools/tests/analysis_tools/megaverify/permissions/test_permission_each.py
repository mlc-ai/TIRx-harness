import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import R, W, each

ROWS = 16


def build(form, *, reader_rows=ROWS, extra=0):
    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(buf: txl.Tensor((2 * ROWS,), txl.u32), n: txl.i32):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), txl.uint32(1))
        txl.cuda.cta_sync()
        launcher = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar)

        def rows(count, kind, width):
            def piece(r):
                return kind(buf[r : r + txl.Select(r < n, width, 0)])

            if form == "each":
                return (each(count, piece),)
            return tuple(piece(r) for r in range(count))

        with txl.if_(warp == 0), txl.then_(), mk.task("write", 0):
            mk.take(launcher, 0, owns=rows(ROWS, W, 1))
            with txl.if_(lane < ROWS), txl.then_():
                txl.ptx.st.global_.u32(buf.ptr_to([lane]), txl.cast(lane, "uint32"))
            txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                mk.give(ready, 0, at=(0,), owns=rows(ROWS, W, 1))
        with txl.if_(warp == 1), txl.then_(), mk.task("read", 0):
            mk.take(ready, 0, at=(0, 0), owns=rows(reader_rows, R, 1 + extra))
            value = txl.local_scalar("uint32")
            with txl.if_(lane < reader_rows), txl.then_():
                txl.ptx.ld.global_.u32(value, buf.ptr_to([lane]))
            txl.cuda.warp_sync()
            mk.give(launcher, 1, owns=rows(reader_rows, R, 1 + extra))

    return kernel.func, dict(buf=np.zeros(2 * ROWS, np.uint32), n=np.int32(ROWS))


@pytest.mark.parametrize("form", ["unrolled", "each"])
def test_each_names_the_unrolled_pieces(form):
    clean(check(*build(form)))


@pytest.mark.parametrize("form", ["unrolled", "each"])
def test_each_takes_no_more_than_was_given(form):
    error(check(*build(form, extra=1)), r"neither a released input")


def test_each_and_unrolled_reject_alike():
    unrolled = check(*build("unrolled", extra=1)).to_dict()["errors"]
    rolled = check(*build("each", extra=1)).to_dict()["errors"]

    def strip(errors):
        return [e.split(" (")[0] for e in errors]

    assert strip(unrolled) == strip(rolled), (unrolled, rolled)


def test_each_counts_are_static():
    with pytest.raises(ValueError):
        each(0, lambda i: W(i))
    with pytest.raises(ValueError):
        each((4, -1), lambda i, j: W(i))
