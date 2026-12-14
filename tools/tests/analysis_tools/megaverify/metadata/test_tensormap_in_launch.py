"""The runtime registry only checks that some thread of the CTA acquired; the checker checks the lanes."""

import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    aligned_copy,
    clean,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check_sequence
from tirx_harness.megaverify.contracts import WarpSync
from tvm_tirx.ir import PrimType, PtrType


def kernel(*, release=True, release_lane=0, acquire=True, acquire_lane=0, early_acquire=False):
    def prelude(params):
        descriptor = txl.stack_alloca("tensormap", 1)
        txl.cu_tensor_map_encode_tiled(
            descriptor, "float32", 2, params["table"].data, 4, 8, 16, 4, 8, 1, 1, 0, 0, 2, 0
        )
        return descriptor

    @cuda_kernel(warps=2, grid=1, host_prelude=prelude, check_ir=False)
    def main(
        table: txl.Tensor((4,), txl.u64),
        workspace: txl.Tensor((128,), txl.u8),
        output: txl.Tensor((32,), txl.f32),
        *,
        host,
    ):
        pool = txl.smem_pool()
        stage = pool.alloc((32,), txl.f32, align=128)
        published = txl.MBarrier(pool, 1)
        loaded = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((published, 1), (loaded, 1))
        launch = mk.link()
        handoff = mk.link(mk.contracts.Mbarrier, published)
        ready = mk.link(mk.contracts.Mbarrier, loaded)
        image = txl.decl_tensor(
            (128,),
            txl.u8,
            data=txl.reinterpret(txl.address_of(host), ty=PtrType(PrimType("uint8"), "global")),
        )
        warp, lane = txl.warp_id(), txl.lane_id()
        with txl.if_(txl.And(warp == 0, lane == 0)), txl.then_():
            with mk.task("encode", 0):
                regions = (R(table[0:1]), R(image[0:64]), W(workspace[0:64]))
                mk.take(launch, 0, owns=regions)
                ptr = txl.local_scalar(txl.u64)
                txl.ptx.ld.global_.u64(ptr, table.ptr_to([0]))
                for i in range(8):
                    word = txl.local_scalar(txl.u64)
                    txl.ptx.ld.global_.u64(
                        word,
                        txl.reinterpret(
                            txl.reinterpret(txl.address_of(host), ty="uint64") + txl.uint64(i * 8),
                            ty="handle",
                        ),
                    )
                    if i == 0:
                        txl.assign(word, ptr)
                    txl.ptx.st.global_.u64(workspace.ptr_to([i * 8]), word)
                if release and release_lane == 0:
                    txl.ptx["fence.proxy.tensormap::generic.release.gpu"]()
                mk.give(handoff, 0, at=(0, 0), owns=W(workspace[0:64]))
                mk.give(launch, 0, owns=(R(table[0:1]), R(image[0:64])))
        if release and release_lane == 1:
            with txl.if_(txl.And(warp == 0, lane == 1)), txl.then_():
                txl.ptx["fence.proxy.tensormap::generic.release.gpu"]()
        if acquire and acquire_lane == 1:
            with txl.if_(txl.And(warp == 1, lane == 1)), txl.then_():
                txl.ptx["fence.proxy.tensormap::generic.acquire.gpu"](workspace.ptr_to([0]))
        with txl.if_(txl.And(warp == 1, lane == 0)), txl.then_():
            with mk.task("load", 0):
                if acquire and acquire_lane == 0 and early_acquire:
                    txl.ptx["fence.proxy.tensormap::generic.acquire.gpu"](workspace.ptr_to([0]))
                mk.take(handoff, 0, at=(0, 0), owns=R(workspace[0:64]))
                mk.take(launch, 1, owns=(R(workspace[64:128]), R(table[0:1]), W(stage[:])))
                ptr = txl.local_scalar(txl.u64)
                txl.ptx.ld.global_.u64(ptr, table.ptr_to([0]))
                expert = txl.decl_tensor(
                    (32,),
                    txl.f32,
                    data=txl.reinterpret(ptr, ty=PtrType(PrimType("float32"), "global")),
                )
                mk.take(launch, 2, owns=R(expert[:]))
                if acquire and acquire_lane == 0 and not early_acquire:
                    txl.ptx["fence.proxy.tensormap::generic.acquire.gpu"](workspace.ptr_to([0]))
                mk.give(ready, 0, at=(0, 0), owns=(), completion="target", tx=128)
                txl.ptx[
                    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                ](
                    stage.ptr_to([0]),
                    workspace.ptr_to([0]),
                    txl.int32(0),
                    txl.int32(0),
                    loaded.ptr_to([0]),
                )
                # The TMA reads the descriptor and the expert until it completes: they go with its completion.
                mk.give(
                    ready,
                    0,
                    at=(0, 0),
                    owns=(W(stage[:]), R(workspace[:]), R(expert[:])),
                    completion="target",
                )
                mk.give(launch, 1, owns=R(table[0:1]))
            with mk.task("store", 0):
                mk.take(ready, 0, at=(0, 0), owns=(R(stage[:]), R(workspace[:]), R(expert[:])))
                mk.give(launch, 1, owns=R(workspace[:]))
                mk.give(launch, 2, owns=R(expert[:]))
                mk.take(launch, 3, owns=W(output[:]))
                for i in range(32):
                    value = txl.local_scalar(txl.f32)
                    txl.ptx.ld.shared.f32(value, stage.ptr_to([i]))
                    txl.ptx.st.global_.f32(output.ptr_to([i]), value)
                mk.give(launch, 3, owns=(R(stage[:]), W(output[:])))

    return main.func


def run(**options):
    expert = aligned_copy(np.arange(32, dtype=np.float32) + 53)
    table = aligned_copy(np.array([expert.ctypes.data, 0, 0, 0], np.uint64))
    workspace = aligned_copy(np.zeros(128, np.uint8))
    output = np.zeros(32, np.float32)
    return check_sequence(
        [(kernel(**options), {"table": table, "workspace": workspace, "output": output})],
        allocations={"expert": expert},
        capture=("output",),
        max_workers=1,
    )


def test_release_handoff_acquire_is_clean():
    report = run()
    clean(report)
    np.testing.assert_array_equal(
        np.frombuffer(
            bytes.fromhex(report.payload["outputs"]["output"]["data_hex"]), dtype=np.float32
        ),
        np.arange(32) + 53,
    )


def test_a_descriptor_without_its_writers_release_is_an_error():
    error(run(release=False), r"without a fence\.proxy\.tensormap::generic\.release by the writer")


def test_a_release_by_another_thread_does_not_publish_the_writes():
    error(run(release_lane=1), r"without a fence\.proxy\.tensormap::generic\.release by the writer")


def test_another_lanes_acquire_does_not_serve_the_issuing_lane():
    error(
        run(acquire_lane=1),
        r"no fence\.proxy\.tensormap::generic\.acquire\.gpu of the descriptor by this lane",
    )


def test_an_acquire_before_the_take_does_not_count():
    error(
        run(early_acquire=True),
        r"no fence\.proxy\.tensormap::generic\.acquire\.gpu of the descriptor by this lane",
    )


def same_task_kernel(*, release=True, acquire=True):
    def prelude(params):
        descriptor = txl.stack_alloca("tensormap", 1)
        txl.cu_tensor_map_encode_tiled(
            descriptor, "float32", 2, params["table"].data, 4, 8, 16, 4, 8, 1, 1, 0, 0, 2, 0
        )
        return descriptor

    @cuda_kernel(warps=1, grid=1, host_prelude=prelude, check_ir=False)
    def main(
        table: txl.Tensor((4,), txl.u64),
        workspace: txl.Tensor((128,), txl.u8),
        output: txl.Tensor((32,), txl.f32),
        *,
        host,
    ):
        pool = txl.smem_pool()
        stage = pool.alloc((32,), txl.f32, align=128)
        loaded = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((loaded, 1))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, loaded)
        image = txl.decl_tensor(
            (128,),
            txl.u8,
            data=txl.reinterpret(txl.address_of(host), ty=PtrType(PrimType("uint8"), "global")),
        )
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with mk.task("encode_and_load", 0):
                mk.take(
                    launch, 0, owns=(R(table[0:1]), R(image[0:64]), W(workspace[:]), W(stage[:]))
                )
                ptr = txl.local_scalar(txl.u64)
                txl.ptx.ld.global_.u64(ptr, table.ptr_to([0]))
                for i in range(8):
                    word = txl.local_scalar(txl.u64)
                    txl.ptx.ld.global_.u64(
                        word,
                        txl.reinterpret(
                            txl.reinterpret(txl.address_of(host), ty="uint64") + txl.uint64(i * 8),
                            ty="handle",
                        ),
                    )
                    if i == 0:
                        txl.assign(word, ptr)
                    txl.ptx.st.global_.u64(workspace.ptr_to([i * 8]), word)
                if release:
                    txl.ptx["fence.proxy.tensormap::generic.release.gpu"]()
                expert = txl.decl_tensor(
                    (32,),
                    txl.f32,
                    data=txl.reinterpret(ptr, ty=PtrType(PrimType("float32"), "global")),
                )
                mk.take(launch, 1, owns=R(expert[:]))
                if acquire:
                    txl.ptx["fence.proxy.tensormap::generic.acquire.gpu"](workspace.ptr_to([0]))
                mk.give(ready, 0, at=(0, 0), owns=(), completion="target", tx=128)
                txl.ptx[
                    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                ](
                    stage.ptr_to([0]),
                    workspace.ptr_to([0]),
                    txl.int32(0),
                    txl.int32(0),
                    loaded.ptr_to([0]),
                )
                mk.give(
                    ready,
                    0,
                    at=(0, 0),
                    owns=(W(stage[:]), W(workspace[:]), R(expert[:])),
                    completion="target",
                )
                mk.give(launch, 0, owns=(R(table[0:1]), R(image[0:64])))
            with mk.task("store", 0):
                mk.take(ready, 0, at=(0, 0), owns=(R(stage[:]), W(workspace[:]), R(expert[:])))
                mk.give(launch, 0, owns=W(workspace[:]))
                mk.give(launch, 1, owns=R(expert[:]))
                mk.take(launch, 2, owns=W(output[:]))
                for i in range(32):
                    value = txl.local_scalar(txl.f32)
                    txl.ptx.ld.shared.f32(value, stage.ptr_to([i]))
                    txl.ptx.st.global_.f32(output.ptr_to([i]), value)
                mk.give(launch, 2, owns=(W(stage[:]), W(output[:])))

    return main.func


def run_same_task(**options):
    expert = aligned_copy(np.arange(32, dtype=np.float32) + 53)
    table = aligned_copy(np.array([expert.ctypes.data, 0, 0, 0], np.uint64))
    workspace = aligned_copy(np.zeros(128, np.uint8))
    output = np.zeros(32, np.float32)
    return check_sequence(
        [(same_task_kernel(**options), {"table": table, "workspace": workspace, "output": output})],
        allocations={"expert": expert},
        capture=("output",),
        max_workers=1,
    )


def test_same_task_release_then_acquire_is_clean():
    clean(run_same_task())


def test_same_task_without_the_release_is_an_error():
    error(
        run_same_task(release=False),
        r"needs that writer's fence\.proxy\.tensormap::generic\.release",
    )


def test_same_task_without_any_acquire_is_stopped_by_the_registry():
    # No thread of the CTA acquired: the runtime registry has no visible image to look up.
    error(run_same_task(acquire=False), r"not bound|not acquired")


def later_release_kernel(*, consumer_lane=0, rewrite_in_flight=False):
    """Lane 0 hands the descriptor back to the launch before its tensormap release, as FlashInfer GDN prefill does."""

    def prelude(params):
        descriptor = txl.stack_alloca("tensormap", 1)
        txl.cu_tensor_map_encode_tiled(
            descriptor, "float32", 2, params["table"].data, 4, 8, 16, 4, 8, 1, 1, 0, 0, 2, 0
        )
        return descriptor

    @cuda_kernel(warps=1, grid=1, host_prelude=prelude, check_ir=False)
    def main(
        table: txl.Tensor((4,), txl.u64),
        workspace: txl.Tensor((128,), txl.u8),
        output: txl.Tensor((32,), txl.f32),
        *,
        host,
    ):
        pool = txl.smem_pool()
        stage = pool.alloc((32,), txl.f32, align=128)
        loaded = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((loaded, 1))
        launch = mk.link()
        exchange = mk.link(WarpSync)
        ready = mk.link(mk.contracts.Mbarrier, loaded)
        image = txl.decl_tensor(
            (128,),
            txl.u8,
            data=txl.reinterpret(txl.address_of(host), ty=PtrType(PrimType("uint8"), "global")),
        )
        lane = txl.lane_id()
        with txl.if_(lane == 0), txl.then_():
            with mk.task("encode", 0):
                mk.take(launch, 0, owns=(R(table[0:1]), R(image[0:64]), W(workspace[:])))
                ptr = txl.local_scalar(txl.u64)
                txl.ptx.ld.global_.u64(ptr, table.ptr_to([0]))
                for i in range(8):
                    word = txl.local_scalar(txl.u64)
                    txl.ptx.ld.global_.u64(
                        word,
                        txl.reinterpret(
                            txl.reinterpret(txl.address_of(host), ty="uint64") + txl.uint64(i * 8),
                            ty="handle",
                        ),
                    )
                    if i == 0:
                        txl.assign(word, ptr)
                    txl.ptx.st.global_.u64(workspace.ptr_to([i * 8]), word)
                mk.give(launch, 0, owns=(R(table[0:1]), R(image[0:64])))
                mk.give(exchange, 0, owns=W(workspace[:]))
        txl.cuda.warp_sync()
        with txl.if_(lane == 0), txl.then_():
            txl.ptx["fence.proxy.tensormap::generic.release.gpu"]()
        with txl.if_(lane == consumer_lane), txl.then_():
            with mk.task("load", 0):
                mk.take(exchange, 0, owns=W(workspace[:]))
                mk.take(launch, 1, owns=(R(table[0:1]), W(stage[:])))
                ptr = txl.local_scalar(txl.u64)
                txl.ptx.ld.global_.u64(ptr, table.ptr_to([0]))
                expert = txl.decl_tensor(
                    (32,),
                    txl.f32,
                    data=txl.reinterpret(ptr, ty=PtrType(PrimType("float32"), "global")),
                )
                mk.take(launch, 2, owns=R(expert[:]))
                txl.ptx["fence.proxy.tensormap::generic.acquire.gpu"](workspace.ptr_to([0]))
                mk.give(ready, 0, at=(0, 0), owns=(), completion="target", tx=128)
                txl.ptx[
                    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                ](
                    stage.ptr_to([0]),
                    workspace.ptr_to([0]),
                    txl.int32(0),
                    txl.int32(0),
                    loaded.ptr_to([0]),
                )
                if rewrite_in_flight:
                    mk.give(
                        ready, 0, at=(0, 0), owns=(W(stage[:]), R(expert[:])), completion="target"
                    )
                    mk.give(launch, 1, owns=(W(workspace[:]), R(table[0:1])))
                else:
                    mk.give(
                        ready,
                        0,
                        at=(0, 0),
                        owns=(W(stage[:]), W(workspace[:]), R(expert[:])),
                        completion="target",
                    )
                    mk.give(launch, 1, owns=R(table[0:1]))
            if rewrite_in_flight:
                with mk.task("rewrite", 0):
                    mk.take(launch, 3, owns=W(workspace[64:72]))
                    txl.ptx.st.global_.u64(workspace.ptr_to([64]), txl.uint64(0))
                    mk.give(launch, 3, owns=W(workspace[64:72]))
            with mk.task("store", 0):
                if rewrite_in_flight:
                    mk.take(ready, 0, at=(0, 0), owns=(R(stage[:]), R(expert[:])))
                else:
                    mk.take(ready, 0, at=(0, 0), owns=(R(stage[:]), W(workspace[:]), R(expert[:])))
                    mk.give(launch, 1, owns=W(workspace[:]))
                mk.give(launch, 2, owns=R(expert[:]))
                mk.take(launch, 4, owns=W(output[:]))
                for i in range(32):
                    value = txl.local_scalar(txl.f32)
                    txl.ptx.ld.shared.f32(value, stage.ptr_to([i]))
                    txl.ptx.st.global_.f32(output.ptr_to([i]), value)
                mk.give(launch, 4, owns=(W(stage[:]), W(output[:])))

    return main.func


def run_later_release(**options):
    expert = aligned_copy(np.arange(32, dtype=np.float32) + 53)
    table = aligned_copy(np.array([expert.ctypes.data, 0, 0, 0], np.uint64))
    workspace = aligned_copy(np.zeros(128, np.uint8))
    output = np.zeros(32, np.float32)
    return check_sequence(
        [
            (
                later_release_kernel(**options),
                {"table": table, "workspace": workspace, "output": output},
            )
        ],
        allocations={"expert": expert},
        capture=("output",),
        max_workers=1,
    )


def test_the_writers_own_later_release_and_acquire_are_clean():
    clean(run_later_release())


def test_another_lane_does_not_see_a_release_after_the_handoff():
    error(
        run_later_release(consumer_lane=1),
        r"without a fence\.proxy\.tensormap::generic\.release by the writer",
    )


def test_a_descriptor_rewritten_while_its_tma_may_be_in_flight_is_a_warning():
    # PTX 9.7.9.26.1: undefined behavior, accepted with a warning.
    report = run_later_release(rewrite_in_flight=True)
    clean(report)
    assert any(
        "TensorMap descriptor is given or modified before a TMA" in w for w in report.warnings
    ), report.warnings
