import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import R, W

BLOCK_M = 16


def inputs():
    return dict(
        counter=np.zeros(1, np.uint32),
        payload=np.zeros(2, np.uint32),
        observed=np.zeros(2, np.uint32),
    )


def build_raw(*, release=True, delta_bias=0):
    @cuda_kernel(warps=1, arch="sm_100a", grid=3)
    def dispatch_weighted_raw(
        counter: txl.Tensor((1,), txl.u32),
        payload: txl.Tensor((2,), txl.u32),
        observed: txl.Tensor((2,), txl.u32),
    ):
        cta, lane = txl.cta_id(), txl.lane_id()
        with txl.if_(lane == 0), txl.then_():
            value = txl.local_scalar(txl.u32)
            with txl.if_(cta < 2):
                with txl.then_():
                    txl.ptx.st.global_.u32(payload.ptr_to([cta]), txl.cast(cta + 7, "uint32"))
                    delta = txl.Select(
                        cta == 1, txl.uint32(BLOCK_M) - txl.cast(cta, "uint32"), txl.uint32(1)
                    )
                    instr = (
                        "atom.release.gpu.global.add.u32"
                        if release
                        else "atom.relaxed.gpu.global.add.u32"
                    )
                    txl.ptx[instr](value, counter.ptr_to([0]), delta + txl.uint32(delta_bias))
                with txl.else_():
                    txl.cuda.wait_until(
                        value,
                        counter.ptr_to([0]),
                        value == txl.uint32(BLOCK_M),
                        scope="gpu",
                        ptx_type="b32",
                    )
                    for token in range(2):
                        txl.ptx.ld.global_.u32(value, payload.ptr_to([token]))
                        txl.ptx.st.global_.u32(observed.ptr_to([token]), value)

    return dispatch_weighted_raw


def build_marked(*, unpublished_payload=False):
    """``unpublished_payload`` gives the second writer's ownership back to its
    own Launcher and publishes only an empty counter arrival; a consumer
    cannot obtain those payload bytes from the weighted counter.
    """

    @cuda_kernel(warps=1, arch="sm_100a", grid=3)
    def dispatch_weighted_marked(
        counter: txl.Tensor((1,), txl.u32),
        payload: txl.Tensor((2,), txl.u32),
        observed: txl.Tensor((2,), txl.u32),
    ):
        cta, lane = txl.cta_id(), txl.lane_id()
        launcher = mk.link()
        ready = mk.link(mk.contracts.Counter, counter)
        mk.give(ready, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(cta < 2):
                with txl.then_():
                    with mk.task("dispatch_publish_token", cta):
                        fragment = W(payload[cta : cta + 1])
                        mk.take(launcher, cta, owns=fragment)
                        txl.ptx.st.global_.u32(payload.ptr_to([cta]), txl.cast(cta + 7, "uint32"))
                        delta = txl.Select(
                            cta == 1, txl.uint32(BLOCK_M) - txl.cast(cta, "uint32"), txl.uint32(1)
                        )
                        if unpublished_payload:
                            with txl.if_(cta == 1):
                                with txl.then_():
                                    mk.give(launcher, cta, owns=fragment)
                                    mk.give(ready, 0, at=(0, BLOCK_M), owns=(), weight=delta)
                                with txl.else_():
                                    mk.give(ready, 0, at=(0, BLOCK_M), owns=fragment, weight=delta)
                        else:
                            mk.give(ready, 0, at=(0, BLOCK_M), owns=fragment, weight=delta)
                with txl.else_():
                    with mk.task("load_a_acquire_batch", 0):
                        mk.take(ready, 0, at=(0, BLOCK_M), owns=R(payload[:]))
                        mk.take(launcher, 0, owns=W(observed[:]))
                        value = txl.local_scalar(txl.u32)
                        for token in range(2):
                            txl.ptx.ld.global_.u32(value, payload.ptr_to([token]))
                            txl.ptx.st.global_.u32(observed.ptr_to([token]), value)
                        mk.give(launcher, 0, owns=(R(payload[:]), W(observed[:])))

    return dispatch_weighted_marked


def warp_inputs():
    return dict(
        counter=np.zeros(1, np.uint32),
        payload=np.zeros(64, np.uint32),
        observed=np.zeros(64, np.uint32),
    )


def build_marked_warp(*, synchronize=True):
    @cuda_kernel(warps=1, arch="sm_100a", grid=3)
    def dispatch_weighted_warp(
        counter: txl.Tensor((1,), txl.u32),
        payload: txl.Tensor((64,), txl.u32),
        observed: txl.Tensor((64,), txl.u32),
    ):
        cta, lane = txl.cta_id(), txl.lane_id()
        launcher = mk.link()
        ready = mk.link(mk.contracts.Counter, counter)
        mk.give(ready, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_(cta < 2):
            with txl.then_():
                with mk.task("dispatch_lane_payload", cta):
                    fragment = W(payload[cta * 32 + lane : cta * 32 + lane + 1])
                    mk.take(launcher, 0, owns=fragment)
                    txl.ptx.st.global_.u32(
                        payload.ptr_to([cta * 32 + lane]), txl.cast(cta + lane + 7, "uint32")
                    )
                    if synchronize:
                        txl.cuda.warp_sync()
                    with txl.if_(lane == 0), txl.then_():
                        delta = txl.Select(cta == 1, txl.uint32(15), txl.uint32(1))
                        mk.give(
                            ready,
                            0,
                            at=(0, BLOCK_M),
                            owns=W(payload[cta * 32 : (cta + 1) * 32]),
                            weight=delta,
                        )
            with txl.else_():
                with txl.if_(lane == 0), txl.then_():
                    with mk.task("load_a_lane_payload", 0):
                        mk.take(ready, 0, at=(0, BLOCK_M), owns=R(payload[:]))
                        mk.take(launcher, 1, owns=W(observed[:]))
                        value = txl.local_scalar(txl.u32)
                        for i in range(64):
                            txl.ptx.ld.global_.u32(value, payload.ptr_to([i]))
                            txl.ptx.st.global_.u32(observed.ptr_to([i]), value)
                        mk.give(launcher, 1, owns=(R(payload[:]), W(observed[:])))

    return dispatch_weighted_warp


def build_repeated(*, repeats=2):
    @cuda_kernel(warps=1, arch="sm_100a", grid=3)
    def repeated(
        counter: txl.Tensor((1,), txl.u32),
        payload: txl.Tensor((64,), txl.u32),
        observed: txl.Tensor((64,), txl.u32),
    ):
        cta, lane = txl.cta_id(), txl.lane_id()
        launcher = mk.link()
        ready = mk.link(mk.contracts.Counter, counter)
        mk.give(ready, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_(cta < 2):
            with txl.then_():
                with mk.task("dispatch_once", cta):
                    fragment = W(payload[cta * 32 + lane : cta * 32 + lane + 1])
                    mk.take(launcher, 0, owns=fragment)
                    txl.ptx.st.global_.u32(
                        payload.ptr_to([cta * 32 + lane]), txl.cast(cta + lane + 7, "uint32")
                    )
                    txl.cuda.warp_sync()
                    with txl.if_(lane == 0), txl.then_():
                        mk.give(
                            ready,
                            0,
                            at=(0, BLOCK_M),
                            owns=W(payload[cta * 32 : (cta + 1) * 32]),
                            weight=txl.Select(cta == 1, txl.uint32(15), txl.uint32(1)),
                        )
            with txl.else_():
                with txl.if_(lane == 0), txl.then_():
                    with txl.serial(0, repeats) as ncluster:
                        with mk.task("load_repeated", ncluster):
                            mk.take(ready, 0, at=(0, BLOCK_M), owns=R(payload[:]))
                            mk.take(launcher, 1, owns=W(observed[:]))
                            value = txl.local_scalar(txl.u32)
                            for i in range(64):
                                txl.ptx.ld.global_.u32(value, payload.ptr_to([i]))
                                txl.ptx.st.global_.u32(observed.ptr_to([i]), value)
                            mk.give(launcher, 1, owns=(R(payload[:]), W(observed[:])))

    return repeated
