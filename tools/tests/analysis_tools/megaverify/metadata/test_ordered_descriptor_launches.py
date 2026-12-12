import re

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    aligned_copy,
    clean,
    cuda_kernel,
    init_barriers,
)
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check_sequence
from tvm_tirx.ir import PrimType, PtrType


def kernels(
    *,
    release=True,
    acquire=True,
    partial=False,
    live_async=False,
    late_write=False,
    release_lane=0,
    join=False,
    fragmented=False,
    missing_fragment=False,
    trailer=False,
    descriptor_slot=0,
):
    workspace_size = 384 if trailer else 128
    offset = descriptor_slot * 128

    def prelude(params):
        descriptor = txl.stack_alloca("tensormap", 1)
        txl.cu_tensor_map_encode_tiled(
            descriptor, "float32", 2, params["table"].data, 4, 8, 16, 4, 8, 1, 1, 0, 0, 2, 0
        )
        return descriptor

    @cuda_kernel(warps=1, grid=1, host_prelude=prelude, check_ir=False)
    def helper(
        table: txl.Tensor((4,), txl.u64), workspace: txl.Tensor((workspace_size,), txl.u8), *, host
    ):
        launch = mk.link()
        image = txl.decl_tensor(
            (128,),
            txl.u8,
            data=txl.reinterpret(txl.address_of(host), ty=PtrType(PrimType("uint8"), "global")),
        )
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with mk.task("encode_expert", 0):
                regions = (R(table[0:1]), R(image[0:64]), W(workspace[offset : offset + 64]))
                mk.take(launch, 0, owns=regions)
                ptr = txl.local_scalar(txl.u64)
                txl.ptx.ld.global_.u64(ptr, table.ptr_to([0]))
                for i in range(4 if partial else 8):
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
                    if late_write and i == 4:
                        txl.ptx["fence.proxy.tensormap::generic.release.gpu"]()
                    txl.ptx.st.global_.u64(workspace.ptr_to([offset + i * 8]), word)
                if release and release_lane == 0 and not late_write:
                    txl.ptx["fence.proxy.tensormap::generic.release.gpu"]()
                mk.give(launch, 0, owns=regions)
            if trailer:
                with mk.task("reset_separate_scheduler_counter", 0):
                    mk.take(launch, 4, owns=W(workspace[256:260]))
                    txl.ptx.st.global_.u32(workspace.ptr_to([256]), txl.uint32(0))
                    mk.give(launch, 4, owns=W(workspace[256:260]))
        if release and release_lane == 1:
            if join:
                txl.cuda.warp_sync()
            with txl.if_(txl.lane_id() == 1), txl.then_():
                txl.ptx["fence.proxy.tensormap::generic.release.gpu"]()

    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def main(
        ptrs: txl.Tensor((4,), txl.u64),
        descriptor: txl.Tensor((workspace_size,), txl.u8),
        output: txl.Tensor((32,), txl.f32),
    ):
        pool = txl.smem_pool()
        stage = pool.alloc((32,), txl.f32, align=128)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with mk.task("load_expert", 0):
                mk.take(launch, 0, owns=(R(ptrs[0:1]), R(descriptor[:]), W(stage[:])))
                ptr = txl.local_scalar(txl.u64)
                txl.ptx.ld.global_.u64(ptr, ptrs.ptr_to([0]))
                expert = txl.decl_tensor(
                    (32,),
                    txl.f32,
                    data=txl.reinterpret(ptr, ty=PtrType(PrimType("float32"), "global")),
                )
                expert_reads = (
                    tuple(
                        R(expert[i * 8 : (i + 1) * 8]) for i in range(3 if missing_fragment else 4)
                    )
                    if fragmented
                    else (R(expert[:]),)
                )
                mk.take(launch, 1, owns=expert_reads)
                if acquire:
                    txl.ptx["fence.proxy.tensormap::generic.acquire.gpu"](
                        descriptor.ptr_to([offset])
                    )
                mk.give(ready, 0, at=(0, 0), owns=(), completion="target", tx=128)
                txl.ptx[
                    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                ](
                    stage.ptr_to([0]),
                    descriptor.ptr_to([offset]),
                    txl.int32(0),
                    txl.int32(0),
                    bar.ptr_to([0]),
                )
                # The TMA reads the descriptor and the expert until it completes: they go with its completion.
                mk.give(
                    ready,
                    0,
                    at=(0, 0),
                    owns=(W(stage[:]), R(descriptor[:]), *expert_reads),
                    completion="target",
                )
                mk.give(launch, 0, owns=R(ptrs[0:1]))
            if not live_async:
                with mk.task("store_expert", 0):
                    mk.take(
                        ready, 0, at=(0, 0), owns=(R(stage[:]), R(descriptor[:]), *expert_reads)
                    )
                    mk.give(launch, 1, owns=(R(descriptor[:]), *expert_reads))
                    mk.take(launch, 2, owns=W(output[:]))
                    for i in range(32):
                        value = txl.local_scalar(txl.f32)
                        txl.ptx.ld.shared.f32(value, stage.ptr_to([i]))
                        txl.ptx.st.global_.f32(output.ptr_to([i]), value)
                    mk.give(launch, 2, owns=(R(stage[:]), W(output[:])))

    return helper.func, main.func


def run(*, missing_helper=False, wrong_pointer=False, missing_target=False, **options):
    helper, main = kernels(**options)
    expert = aligned_copy(np.arange(32, dtype=np.float32) + 53)
    table = aligned_copy(
        np.array([4096 if wrong_pointer else expert.ctypes.data, 0, 0, 0], np.uint64)
    )
    workspace = aligned_copy(np.zeros(384 if options.get("trailer") else 128, np.uint8))
    output = np.zeros(32, np.float32)
    phases = [] if missing_helper else [(helper, {"table": table, "workspace": workspace})]
    phases.append((main, {"ptrs": table, "descriptor": workspace, "output": output}))
    report = check_sequence(
        phases,
        allocations={} if missing_target else {"expert": expert},
        capture=(("output" if missing_helper else "k1:output"),),
        max_workers=1,
    )
    assert not workspace.any() and not output.any()
    return report


def test_actual_helper_image_drives_next_launch_tma():
    report = run()
    clean(report)
    np.testing.assert_array_equal(
        np.frombuffer(
            bytes.fromhex(report.payload["outputs"]["k1:output"]["data_hex"]), dtype=np.float32
        ),
        np.arange(32) + 53,
    )


@pytest.mark.parametrize("slot", [0, 1])
def test_unrelated_later_counter_does_not_contaminate_descriptor_publication(slot):
    clean(run(trailer=True, descriptor_slot=slot))


@pytest.mark.parametrize("slot", [0, 1])
def test_ordered_completion_publishes_ordinary_image_without_producer_fence(slot):
    report = run(trailer=True, descriptor_slot=slot, release=False)
    clean(report)
    np.testing.assert_array_equal(
        np.frombuffer(
            bytes.fromhex(report.payload["outputs"]["k1:output"]["data_hex"]), dtype=np.float32
        ),
        np.arange(32) + 53,
    )


def test_opaque_tma_input_can_be_covered_by_exact_adjacent_fragments():
    report = run(fragmented=True)
    clean(report)
    np.testing.assert_array_equal(
        np.frombuffer(
            bytes.fromhex(report.payload["outputs"]["k1:output"]["data_hex"]), dtype=np.float32
        ),
        np.arange(32) + 53,
    )


def test_opaque_tma_input_cannot_skip_an_unowned_fragment():
    report = run(fragmented=True, missing_fragment=True)
    assert report.verdict != "clean", report.to_dict()


@pytest.mark.parametrize(
    "option", ["missing_helper", "wrong_pointer", "missing_target", "partial", "acquire"]
)
def test_missing_protocol_or_descriptor_is_not_accepted(option):
    report = run(**{option: False if option == "acquire" else True})
    if option == "missing_target":
        # The table holds the host address of an array not supplied as an allocation; where the heap put it
        # decides how the address reads: a 32-bit value is a shared::cluster window address naming no CTA of the
        # cluster (an error), a wider one names no bound allocation (incomplete: memory outside the bindings may
        # exist), or one that lands in a bound allocation past its end (out of bounds). Either way the descriptor's
        # target is not accepted.
        data = report.to_dict()
        assert report.verdict != "clean", data
        assert any(
            re.search(
                r"outside the cluster|names no bound allocation|memory space disagrees|out-of-bounds access",
                e,
            )
            for e in data["errors"] + data["incomplete"]
        ), data
        return
    assert report.verdict == "error", report.to_dict()
    expected = {
        "missing_helper": "invalid magic",
        "partial": "invalid magic",
        "acquire": "not acquired",
        "wrong_pointer": "out-of-bounds",
        "missing_target": "memory space disagrees",
    }[option]
    assert expected in str(report.errors), report.to_dict()


def test_publication_after_a_real_lane_join_covers_the_writer():
    clean(run(release_lane=1, join=True))


@pytest.mark.parametrize("options", [{"late_write": True}, {"release_lane": 1}])
def test_complete_helper_publishes_writes_independently_of_its_release_instruction(options):
    # An early or peer GPU fence alone would not publish these stores.
    report = run(**options)
    clean(report)
    np.testing.assert_array_equal(
        np.frombuffer(
            bytes.fromhex(report.payload["outputs"]["k1:output"]["data_hex"]), dtype=np.float32
        ),
        np.arange(32) + 53,
    )


@pytest.mark.parametrize("slot", [0, 1])
def test_api_completion_does_not_replace_consumer_acquire(slot):
    report = run(trailer=True, descriptor_slot=slot, release=False, acquire=False)
    assert report.verdict == "error", report.to_dict()
    assert "not acquired" in str(report.errors), report.to_dict()
