import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.contracts import WarpSync


def bulk_ring(
    *,
    reclaim_pending=1,
    drain="full",
    launcher_store=False,
    raw_wait_before_take=False,
    reuse_ids=False,
):
    @cuda_kernel(warps=1, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((128,), txl.u32)):
        lane = txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((2, 32), txl.u32, align=128)
        pool.commit()
        launch = mk.link()
        bulk = mk.link(mk.contracts.BulkGroup)
        exchange = mk.link(WarpSync)
        for iteration in range(4):
            slot = iteration % 2
            if iteration >= 2:
                with txl.if_(lane == 0), txl.then_():
                    with mk.task("reclaim_slot", iteration):
                        source = R(stage[slot, 0:32])
                        if raw_wait_before_take:
                            txl.ptx.cp.async_.bulk.wait_group.read(reclaim_pending)
                        group_id = (iteration - 2) % 2 if reuse_ids else iteration - 2
                        mk.take(bulk, group_id, at=(reclaim_pending, "read"), owns=source)
                        mk.give(exchange, 0, owns=source)
            txl.cuda.warp_sync()
            with mk.task("write_fragment", (iteration, lane)):
                fragment = W(stage[slot, lane : lane + 1])
                mk.take(exchange if iteration >= 2 else launch, 0, owns=fragment)
                txl.ptx.st.shared.u32(
                    stage.ptr_to([slot, lane]), txl.cast(iteration + lane, "uint32")
                )
                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(exchange, 0, owns=fragment)
            txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                with mk.task("issue_store", iteration):
                    source = R(stage[slot, 0:32])
                    target = W(out[iteration * 32 : (iteration + 1) * 32])
                    mk.take(exchange, 0, owns=source)
                    mk.take(launch, 0, owns=target)
                    txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                        out.ptr_to([iteration * 32]), stage.ptr_to([slot, 0]), txl.uint32(128)
                    )
                    if launcher_store:
                        txl.ptx.cp.async_.bulk.commit_group()
                        mk.give(launch, 0, owns=(source, target))
                    else:
                        group_id = iteration % 2 if reuse_ids else iteration
                        mk.give(bulk, group_id, owns=(source, target))
        with txl.if_(lane == 0), txl.then_():
            with mk.task("drain", 0):
                for iteration in range(4):
                    target = W(out[iteration * 32 : (iteration + 1) * 32])
                    owns = (target, R(stage[iteration % 2, 0:32])) if iteration >= 2 else (target,)
                    pending = 3 - iteration
                    at = (pending,) if drain == "full" else (pending, "read")
                    if not launcher_store:
                        group_id = iteration % 2 if reuse_ids else iteration
                        mk.take(bulk, group_id, at=at, owns=owns)
                    mk.give(launch, 0, owns=owns)
        if launcher_store:
            txl.ptx.cp.async_.bulk.wait_group(0)
        txl.cuda.warp_sync()

    return kernel.func, {"out": np.zeros(128, np.uint32)}


def test_bulk_group_ring_is_clean():
    clean(check(*bulk_ring()))


def test_bulk_group_reuses_a_logical_id_only_after_its_take():
    @cuda_kernel(warps=1, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((128,), txl.u32)):
        lane = txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((32,), txl.u32, align=128)
        pool.commit()
        launch = mk.link()
        bulk = mk.link(mk.contracts.BulkGroup)
        exchange = mk.link(WarpSync)
        with mk.task("initialize", lane):
            fragment = W(stage[lane : lane + 1])
            mk.take(launch, 0, owns=fragment)
            txl.ptx.st.shared.u32(stage.ptr_to([lane]), txl.cast(lane, "uint32"))
            txl.ptx.fence.proxy.async_.shared__cta()
            mk.give(exchange, 0, owns=fragment)
        txl.cuda.warp_sync()
        with txl.if_(lane == 0), txl.then_():
            with mk.task("gather", 0):
                mk.take(exchange, 0, owns=R(stage[:]))
                mk.give(launch, 0, owns=R(stage[:]))
            for iteration in range(4):
                owns = (R(stage[:]), W(out[iteration * 32 : (iteration + 1) * 32]))
                group_id = iteration % 2
                with mk.task("issue", iteration):
                    mk.take(launch, 0, owns=owns)
                    txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                        out.ptr_to([iteration * 32]), stage.ptr_to([0]), txl.uint32(128)
                    )
                    mk.give(bulk, group_id, owns=owns)
                with mk.task("complete", iteration):
                    mk.take(bulk, group_id, at=(0,), owns=owns)
                    mk.give(launch, 0, owns=owns)

    clean(check(kernel.func, {"out": np.zeros(128, np.uint32)}))


def test_bulk_group_take_must_cover_the_given_group():
    error(check(*bulk_ring(reclaim_pending=2)), r"BulkGroup take .* did not execute its wait")


def test_bulk_group_written_bytes_need_full_completion():
    error(check(*bulk_ring(drain="read")), r"pending at FullComplete")


def test_launcher_cannot_carry_an_unfinished_bulk_store():
    error(
        check(*bulk_ring(launcher_store=True)),
        r"does not happen after the asynchronous (read|write)",
    )


def test_group_give_must_commit_the_operation_it_exports():
    @cuda_kernel(warps=1, grid=1, arch="sm_100a")
    def kernel(out: txl.Tensor((32,), txl.u32)):
        pool = txl.smem_pool()
        stage = pool.alloc((32,), txl.u32, align=128)
        pool.commit()
        launch = mk.link()
        bulk = mk.link(mk.contracts.BulkGroup)
        with txl.if_(txl.lane_id() == 0), txl.then_(), mk.task("issue", 0):
            source = W(stage[:])
            target = W(out[:])
            mk.take(launch, 0, owns=(source, target))
            txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                out.ptr_to([0]), stage.ptr_to([0]), txl.uint32(128)
            )
            txl.ptx.cp.async_.bulk.commit_group()
            mk.give(bulk, 0, owns=(source, target))

    error(
        check(kernel.func, {"out": np.zeros(32, np.uint32)}),
        r"committed no asynchronous operation|not covered by this Impl's commit_group",
    )


def test_raw_wait_before_take_cannot_prove_the_group_handoff():
    error(
        check(*bulk_ring(raw_wait_before_take=True)),
        r"leaves the given group .* pending",
    )


def test_classic_cp_async_group_closes_its_own_issue_and_wait():
    @cuda_kernel(warps=1, grid=1, arch="sm_100a")
    def kernel(source: txl.Tensor((4,), txl.u32)):
        lane = txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((4,), txl.u32, align=16)
        pool.commit()
        launch = mk.link()
        copied = mk.link(mk.contracts.CpAsyncGroup)
        with txl.if_(lane == 0), txl.then_():
            owns = (R(source[:]), W(stage[:]))
            with mk.task("issue", 0):
                mk.take(launch, 0, owns=owns)
                txl.ptx["cp.async.cg.shared.global"](stage.ptr_to([0]), source.ptr_to([0]), 16, 16)
                mk.give(copied, 0, owns=owns)
            with mk.task("consume", 0):
                mk.take(copied, 0, at=(0,), owns=owns)
                value = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(value, stage.ptr_to([0]))
                mk.give(launch, 1, owns=owns)

    clean(check(kernel.func, {"source": np.arange(4, dtype=np.uint32)}))
