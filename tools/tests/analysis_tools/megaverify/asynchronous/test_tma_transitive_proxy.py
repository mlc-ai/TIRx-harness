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


def kernel_case(
    prior_tcgen=True,
    alias=True,
    phase=0,
    collective=False,
    split_previous=False,
    old_tma=False,
    tma_rows=32,
    write_index=0,
):
    copied = tma_rows * 32
    size = 2048 if split_previous else 1024
    oldcols = 16 if split_previous else 8

    @cuda_kernel(warps=4, grid=1, arch="sm_100a")
    def kernel(tm: txl.Ptr(txl.TensorMap), old_tm: txl.Ptr(txl.TensorMap)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((size,), txl.u32, align=1024)
        addr = pool.alloc((1,), txl.i32)
        oldready = txl.MBarrier(pool, 1)
        olddone = txl.TCGen05Bar(pool, 1)
        full = txl.MBarrier(pool, 1)
        done = txl.TCGen05Bar(pool, 1)
        relay = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((oldready, 1), (olddone, 1), (full, 1), (done, 1), (relay, 1))
        previous = txl.decl_tensor((size // 32, 32), "uint32", data=stage.data) if alias else stage
        launch = mk.link()
        oldb = mk.link(mk.contracts.Mbarrier, oldready)
        oldcb = mk.link(mk.contracts.Mbarrier, olddone)
        fullb = mk.link(mk.contracts.Mbarrier, full)
        _doneb = mk.link(mk.contracts.Mbarrier, done)
        relayb = mk.link(mk.contracts.Mbarrier, relay)
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                addr.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.i32)
        txl.ptx.ld.shared.s32(base, addr.ptr_to([0]))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("old_prepare", 0):
                mk.take(launch, 0, owns=W(previous[:]))
                if old_tma:
                    mk.take(launch, 0, owns=R((old_tm, (0, 32), (0, size // 32))))
                    mk.give(oldb, 0, at=(0, 0), owns=(), completion="target", tx=size * 4)
                    txl.ptx[
                        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                    ](
                        stage.ptr_to([0]),
                        txl.address_of(old_tm),
                        txl.int32(0),
                        txl.int32(0),
                        oldready.ptr_to([0]),
                    )
                    mk.give(oldb, 0, at=(0, 0), owns=W(previous[:]), completion="target")
                    mk.give(launch, 0, owns=R((old_tm, (0, 32), (0, size // 32))))
                else:
                    with txl.serial(size) as i:
                        txl.ptx.st.shared.u32(stage.ptr_to([i]), txl.uint32(0))
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(oldb, 0, at=(0, 0), owns=W(previous[:]))
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("old_read", 0):
                mk.take(oldb, 0, at=(0, 0), owns=R(previous[:]))
                if prior_tcgen:
                    mk.take(launch, 0, owns=W((addr, 0, oldcols)))
                    d = txl.SmemDescriptor()
                    d.init(stage.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                    txl.ptx["tcgen05.cp.cta_group::1.128x256b"](txl.cast(base, "uint32"), d.desc)
                    if split_previous:
                        d3 = txl.SmemDescriptor()
                        d3.init(stage.ptr_to([1024]), ldo=1, sdo=8, swizzle=0)
                        txl.ptx["tcgen05.cp.cta_group::1.128x256b"](
                            txl.cast(base + 8, "uint32"), d3.desc
                        )
                else:
                    v = txl.local_scalar("uint32")
                    txl.ptx.ld.shared.u32(v, stage.ptr_to([0]))
                    txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(
                    oldcb,
                    0,
                    at=(0, 0),
                    completion="tcgen05",
                    owns=((W((addr, 0, oldcols)),) if prior_tcgen else ()) + (R(previous[:]),),
                )
        with txl.if_((warp == 2) & (lane == 0)), txl.then_():
            with mk.task("old_completion", 0):
                mk.take(
                    oldcb,
                    0,
                    at=(0, 0),
                    owns=((W((addr, 0, oldcols)),) if prior_tcgen else ()) + (R(previous[:]),),
                )
                mk.give(launch, 0, owns=(W((addr, 0, oldcols)),) if prior_tcgen else ())
                mk.give(relayb, 0, at=(0, 0), owns=R(previous[:]))
        txl.cuda.cta_sync()
        with txl.if_((warp == 0) & ((lane == 0) | collective)), txl.then_():
            with mk.task("new_tma", 1):
                mk.take(relayb, 0, at=(0, 0), owns=W(stage[:1024]))
                mk.take(launch, 1, owns=R((tm, (0, 32), (0, tma_rows))))
                with txl.if_(lane == 0), txl.then_():
                    mk.give(
                        fullb,
                        1,
                        at=(0, 0),
                        owns=W(stage[copied:1024]) if copied < 1024 else (),
                        completion="target",
                        tx=copied * 4,
                    )
                    txl.ptx[
                        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                    ](
                        stage.ptr_to([0]),
                        txl.address_of(tm),
                        txl.int32(0),
                        txl.int32(0),
                        full.ptr_to([0]),
                    )
                    mk.give(
                        fullb,
                        1,
                        at=(0, 0),
                        owns=(W(stage[:copied]), R((tm, (0, 32), (0, tma_rows)))),
                        completion="target",
                    )
        with txl.if_((warp == 1) & (lane == 0)), txl.then_():
            with mk.task("new_generic", 1):
                mk.take(
                    fullb, 1, at=(0, phase), owns=(W(stage[:1024]), R((tm, (0, 32), (0, tma_rows))))
                )
                txl.ptx.st.shared.u32(stage.ptr_to([write_index]), txl.uint32(7))
                mk.give(launch, 1, owns=(W(stage[:1024]), R((tm, (0, 32), (0, tma_rows)))))
        # The lanes that observed the copies fence before the deallocating warp syncs with them (M-life).
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(base, "uint32"), txl.uint32(32)
            )

    from tests.analysis_tools.megaverify.support import aligned_copy
    from tirx_harness.numsim.cases import TensorMap

    data = aligned_copy(np.arange(1024, dtype=np.uint32).reshape(32, 32))
    tm = TensorMap(
        base=data,
        dtype="uint32",
        global_shape=(32, 32),
        global_strides=(128,),
        box_shape=(32, tma_rows),
        element_strides=(1, 1),
        swizzle=None,
        fill_mode="none",
    ).numpy()
    old_data = aligned_copy(np.arange(size, dtype=np.uint32).reshape(size // 32, 32))
    old_tm = TensorMap(
        base=old_data,
        dtype="uint32",
        global_shape=(32, size // 32),
        global_strides=(128,),
        box_shape=(32, size // 32),
        element_strides=(1, 1),
        swizzle=None,
        fill_mode="none",
    ).numpy()
    return kernel.func, (dict(tm=tm, old_tm=old_tm) if old_tma else dict(tm=tm))


@pytest.mark.parametrize("tma_rows,write_index", [(32, 0), (16, 0)])
def test_completed_tma_overwrite_bridges_older_tcgen_read(tma_rows, write_index):
    clean(check(*kernel_case(tma_rows=tma_rows, write_index=write_index)))


def test_a_generic_write_of_unwritten_padding_after_the_tcgen_read_needs_no_fence():
    # User, 2026-11-23: a generic write after an async-proxy read needs no proxy fence; nothing is reported.
    clean(check(*kernel_case(tma_rows=16, write_index=512)))


def test_wrong_tma_phase_does_not_supply_an_implicit_bridge():
    # A parity-1 wait at phase 0 returns at once (the preceding phase counts
    # as complete): its take finds no give of that generation.
    error(check(*kernel_case(phase=1)), r"(phase|without a give|no give arrived|pending)")
