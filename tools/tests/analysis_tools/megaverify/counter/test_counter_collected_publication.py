"""Permission collections (checker-design §1.7) published on a Counter whose take is relaxed polling with a final
acquire (impl-contracts, relaxed equality polling)."""

import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.contracts import WarpSync
from tirx_harness.megaverify.permission import R, W, collect, collection

CTAS = 2


def _relaxed_only_take(self, id, *, at=None):
    ptr, target = self._position(at)
    value = txl.local_scalar("uint32")
    target = txl.cast(target, "uint32")
    txl.ptx.ld.relaxed.gpu.global_.u32(value, ptr)
    with txl.while_(value != target):
        txl.ptx.ld.relaxed.gpu.global_.u32(value, ptr)


def _scatter_then_gather(*, publish_after_join=True, read_after_join=True):
    @cuda_kernel(warps=2, grid=CTAS, arch="sm_100a", check_ir=False)
    def kernel(
        word: txl.Tensor((1,), txl.u32),
        route: txl.Tensor((CTAS * 32,), txl.i32),
        out: txl.Tensor((CTAS * 32,), txl.i32),
        total: txl.Tensor((CTAS * 32,), txl.i32),
        epoch: txl.u32,
    ):
        cta, warp, lane = txl.cta_id(), txl.warp_id(), txl.lane_id()
        launcher = mk.link()
        joined = mk.link(WarpSync)
        done = mk.link(mk.contracts.Counter, word, poll="relaxed")
        mk.give(done, -1, at=(0, (epoch - 1) * CTAS), owns=(), completion="init")
        written = collection()
        target = epoch * txl.uint32(CTAS)
        with txl.if_(warp == 0), txl.then_():
            index = txl.local_scalar("int32")
            with mk.task("route", (cta, lane)):
                mk.take(launcher, 0, owns=R(route[cta * 32 + lane : cta * 32 + lane + 1]))
                txl.ptx.ld.global_.s32(index, route.ptr_to([cta * 32 + lane]))
                mk.give(launcher, 0, owns=R(route[cta * 32 + lane : cta * 32 + lane + 1]))
            with mk.task("store", (cta, lane)):
                mk.take(launcher, 1, owns=W(out[index : index + 1]))
                txl.ptx.st.global_.s32(out.ptr_to([index]), cta * 32 + lane)
                mk.give(joined, 1, owns=W(out[index : index + 1]))
                collect(written, W(out[index : index + 1]))
            if publish_after_join:
                txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                with mk.task("publish", cta):
                    mk.take(joined, 1, owns=written)
                    mk.give(done, 0, at=(0, target), owns=written)
        with txl.if_(warp == 1), txl.then_():
            with txl.if_(lane == 0), txl.then_():
                with mk.task("ready", cta):
                    mk.take(done, 0, at=(0, target), owns=R(out[cta * 32 : cta * 32 + 32]))
                    mk.give(joined, 3, owns=R(out[cta * 32 : cta * 32 + 32]))
            if read_after_join:
                txl.cuda.warp_sync()
            value = txl.local_scalar("int32")
            with mk.task("gather", (cta, lane)):
                mk.take(joined, 3, owns=R(out[cta * 32 + lane : cta * 32 + lane + 1]))
                mk.take(launcher, 4, owns=W(total[cta * 32 + lane : cta * 32 + lane + 1]))
                txl.ptx.ld.global_.s32(value, out.ptr_to([cta * 32 + lane]))
                txl.ptx.st.global_.s32(total.ptr_to([cta * 32 + lane]), value)
                mk.give(
                    launcher,
                    4,
                    owns=(
                        R(out[cta * 32 + lane : cta * 32 + lane + 1]),
                        W(total[cta * 32 + lane : cta * 32 + lane + 1]),
                    ),
                )

    return kernel.func


def _inputs(epoch=3, launch_value=None):
    route = np.random.default_rng(7).permutation(CTAS * 32).astype(np.int32)
    word = np.array([(epoch - 1) * CTAS if launch_value is None else launch_value], np.uint32)
    return dict(
        word=word,
        route=route,
        out=np.zeros(CTAS * 32, np.int32),
        total=np.zeros(CTAS * 32, np.int32),
        epoch=np.uint32(epoch),
    )


def test_collected_pieces_reach_other_ctas_through_the_counter():
    clean(check(_scatter_then_gather(), _inputs()))


def test_the_declared_launch_value_must_match_launch_memory():
    error(
        check(_scatter_then_gather(), _inputs(launch_value=0)),
        r"C-count: a Counter give added \d+ to its word \(4 -> 1\)",
    )


def test_the_publication_takes_each_store_after_its_return():
    error(
        check(_scatter_then_gather(publish_after_join=False), _inputs()),
        r"a WarpSync take .* follows no common `__syncwarp` of those lanes",
    )


def test_readers_must_follow_the_acquiring_thread():
    error(
        check(_scatter_then_gather(read_after_join=False), _inputs()),
        r"a WarpSync take .* follows no common `__syncwarp` of those lanes",
    )


def test_relaxed_polling_needs_its_final_acquire(monkeypatch):
    monkeypatch.setattr(mk.contracts.Counter, "_take", _relaxed_only_take)
    error(
        check(_scatter_then_gather(), _inputs()),
        r"read inside a Counter ContractEnter is not part of its protocol",
    )
