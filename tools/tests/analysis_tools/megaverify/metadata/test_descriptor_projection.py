import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.metadata.test_ordered_descriptor_launches import kernels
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


def consumer(*, acquire=True, write=False, narrow=False, wrong_rank=False, bad_bounds=False):
    @cuda_kernel(warps=1, grid=1)
    def main(descriptor: txl.Tensor((128,), txl.u8), output: txl.Tensor((32,), txl.f32)):
        pool = txl.smem_pool()
        stage = pool.alloc((32,), txl.f32, align=128)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with mk.task("descriptor_payload", 0):
                mk.take(launch, 0, owns=(R(descriptor[:]), W(stage[:])))
                if acquire:
                    txl.ptx["fence.proxy.tensormap::generic.acquire.gpu"](descriptor.ptr_to([0]))
                ranges = ((0, 5 if bad_bounds else 4), (0, 4 if narrow else 8))
                if wrong_rank:
                    ranges = ranges[:1]
                backing = mk.permission.tensor_map(descriptor.ptr_to([0]), *ranges)
                owned = W(backing) if write else R(backing)
                mk.take(launch, 1, owns=owned)
                if write:
                    for i in range(32):
                        txl.ptx.st.shared.f32(stage.ptr_to([i]), txl.float32(i + 101))
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.ptx["cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"](
                        descriptor.ptr_to([0]), txl.int32(0), txl.int32(0), stage.ptr_to([0])
                    )
                    txl.ptx.cp.async_.bulk.commit_group()
                    txl.ptx.cp.async_.bulk.wait_group(0)
                    mk.give(launch, 0, owns=W(stage[:]))
                    mk.give(launch, 1, owns=owned)
                    mk.give(launch, 0, owns=R(descriptor[:]))
                else:
                    mk.give(ready, 0, at=(0, 0), owns=(), completion="target", tx=128)
                    txl.ptx[
                        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                    ](
                        stage.ptr_to([0]),
                        descriptor.ptr_to([0]),
                        txl.int32(0),
                        txl.int32(0),
                        bar.ptr_to([0]),
                    )
                    # The TMA reads the descriptor and its source until it completes: they go with its completion.
                    mk.give(
                        ready,
                        0,
                        at=(0, 0),
                        owns=(W(stage[:]), R(descriptor[:]), owned),
                        completion="target",
                    )
            if not write:
                with mk.task("read_loaded_values", 0):
                    mk.take(ready, 0, at=(0, 0), owns=(R(stage[:]), R(descriptor[:]), owned))
                    mk.give(launch, 1, owns=owned)
                    mk.give(launch, 0, owns=R(descriptor[:]))
                    mk.take(launch, 2, owns=W(output[:]))
                    for i in range(32):
                        value = txl.local_scalar(txl.f32)
                        txl.ptx.ld.shared.f32(value, stage.ptr_to([i]))
                        txl.ptx.st.global_.f32(output.ptr_to([i]), value)
                    mk.give(launch, 2, owns=(R(stage[:]), W(output[:])))

    return main.func


def run(*, release=True, write=False, **options):
    helper, _ = kernels(release=release)
    expert = aligned_copy(np.arange(32, dtype=np.float32) + 53)
    table = aligned_copy(np.array([expert.ctypes.data, 0, 0, 0], np.uint64))
    workspace = aligned_copy(np.zeros(128, np.uint8))
    output = np.zeros(32, np.float32)
    phases = [
        (helper, {"table": table, "workspace": workspace}),
        (consumer(write=write, **options), {"descriptor": workspace, "output": output}),
    ]
    if write:
        phases.append((consumer(), {"descriptor": workspace, "output": output}))
    report = check_sequence(
        phases,
        allocations={"expert": expert},
        capture=(f"k{len(phases) - 1}:output",),
        max_workers=1,
    )
    return report


@pytest.mark.parametrize("write", [False, True])
def test_real_descriptor_projects_exact_backing_without_base_argument(write):
    report = run(write=write)
    clean(report)
    np.testing.assert_array_equal(
        np.frombuffer(
            bytes.fromhex(report.payload["outputs"][f"k{2 if write else 1}:output"]["data_hex"]),
            dtype=np.float32,
        ),
        np.arange(32) + (101 if write else 53),
    )


# A completed helper launch publishes its writes without a producer release; the acquire stays required.
@pytest.mark.parametrize(
    "options",
    [
        {"acquire": False},
        {"narrow": True},
        {"wrong_rank": True},
        {"write": True, "bad_bounds": True},
    ],
)
def test_projection_does_not_replace_protocol_or_actual_byte_coverage(options):
    report = run(**options)
    assert report.verdict == "error", report.to_dict()
    expected = (
        "not acquired"
        if options.get("acquire") is False
        else "no permission"
        if options.get("narrow")
        else "disagrees with TensorMap image rank"
        if options.get("wrong_rank")
        else "outside [0, 4)"
    )
    assert expected in str(report.errors), report.to_dict()
