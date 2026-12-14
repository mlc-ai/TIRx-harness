import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, clean, cuda_kernel, init_barriers
from tirx_harness import megaverify as mk


def _pipeline(*, factor=2.0, expect=2.0):
    """Warp 0 doubles x into shared memory; warp 1 adds one and writes y."""

    @cuda_kernel(warps=2, grid=1)
    def kernel(x: txl.Tensor((32,), txl.f32), y: txl.Tensor((32,), txl.f32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        s = pool.alloc((32,), txl.f32)
        full_bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((full_bar, 32))
        launch = mk.link()
        full = mk.link(mk.contracts.Mbarrier, full_bar)

        def produce(item, taken, scalars):
            return {s: [taken[x][0] * np.float32(expect)]}

        def consume(item, taken, scalars):
            return {y: [taken[s][0] + np.float32(1)]}

        with txl.if_(warp == 0), txl.then_(), mk.task("produce", 0, ref=produce):
            mk.take(launch, 0, owns=(R(x[:]), W(s[:])))
            v = txl.local_scalar(txl.f32)
            txl.ptx.ld.global_.f32(v, x.ptr_to([lane]))
            txl.ptx.st.shared.f32(s.ptr_to([lane]), v * txl.float32(factor))
            mk.give(full, 0, at=(0, 0), owns=W(s[:]))
        with txl.if_(warp == 1), txl.then_(), mk.task("consume", 0, ref=consume):
            mk.take(full, 0, at=(0, 0), owns=R(s[:]))
            mk.take(launch, 1, owns=W(y[:]))
            v = txl.local_scalar(txl.f32)
            txl.ptx.ld.shared.f32(v, s.ptr_to([lane]))
            txl.ptx.st.global_.f32(y.ptr_to([lane]), v + txl.float32(1.0))
            txl.cuda.warp_sync()
            mk.give(launch, 1, owns=W(y[:]))

    return kernel


def _inputs():
    return {"x": np.arange(32, dtype=np.float32), "y": np.zeros(32, dtype=np.float32)}


def test_references_check_each_task():
    report = check(_pipeline().func, _inputs())
    clean(report)
    assert report.numerical == {
        "status": "checked",
        "checked": 2,
        "errors": [],
        "incomplete": [],
    }, report.numerical


def test_a_wrong_computation_is_caught_in_its_task():
    report = check(_pipeline(factor=3.0).func, _inputs())
    clean(report)
    assert report.numerical["status"] == "error", report.numerical
    assert all("Task produce" in e for e in report.numerical["errors"]), report.numerical


@pytest.mark.parametrize("expect", [3.0])
def test_a_wrong_reference_is_caught(expect):
    report = check(_pipeline(expect=expect).func, _inputs())
    assert report.numerical["status"] == "error", report.numerical


def test_block_scaled_decoders():
    import ml_dtypes

    from tirx_harness.megaverify.check.numerical import fp4_e2m1, scale_factor_atoms, ue4m3, ue8m0

    codes = np.arange(256, dtype=np.uint8)
    fp4 = np.arange(16, dtype=np.uint8).view(ml_dtypes.float4_e2m1fn).astype(np.float32)
    assert np.array_equal(
        fp4_e2m1(codes[None]), np.stack([fp4[codes & 0xF], fp4[codes >> 4]], -1).reshape(1, -1)
    )
    assert ue4m3(np.array([0x30, 0x38, 0x40], np.uint8)).tolist() == [0.5, 1.0, 2.0]
    assert ue8m0(np.array([126, 127, 128], np.uint8)).tolist() == [0.5, 1.0, 2.0]
    # Row r, K block k of a 256-row, 8-block tile: atom (r // 128, k // 4), byte (r % 32) * 16 + (r % 128 // 32) * 4 + k % 4.
    rows, blocks = 256, 8
    raw = np.zeros(rows * blocks, np.uint16)
    for r in range(rows):
        for k in range(blocks):
            atom = (r // 128) * (blocks // 4) + k // 4
            raw[atom * 512 + (r % 32) * 16 + (r % 128 // 32) * 4 + k % 4] = r * blocks + k
    assert np.array_equal(
        scale_factor_atoms(raw.astype(np.uint8), rows),
        (np.arange(rows * blocks).reshape(rows, blocks) % 256).astype(np.uint8),
    )
