"""CPU Synccheck regression coverage for mbarrier phase reuse."""

from __future__ import annotations

import numpy as np
import pytest

from tirx_harness.numsim.checkers import _run_synccheck
from tvm_tirx.script import tirx as T

BULK = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"


@T.function
def mbarrier_phase_reuse(source: T.Tensor((32,), "uint8"), acknowledge: T.int32, split: T.int32):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    warp = T.cuda.warp_id()
    lane = T.cuda.lane_id()
    barriers = T.alloc_shared((3,), "uint64", align=8)
    payload = T.alloc_shared((32,), "uint8", align=16)
    if warp == 0 and lane < 3:
        T.ptx.mbarrier.init.shared.b64(T.address_of(barriers[lane]), 1)
        T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    if warp == 0 and lane == 0:
        T.ptx.mbarrier.arrive.shared.b64(T.address_of(barriers[1]))
        T.cuda.mbarrier_wait(T.address_of(barriers[1]), 0)
        T.ptx.mbarrier.arrive.expect_tx.shared.b64(
            T.address_of(barriers[0]), T.uint32(16 * (split + 1))
        )
        T.ptx[BULK](payload.ptr_to([0]), source.ptr_to([0]), 16, barriers.ptr_to([0]))
        if split != 0:
            T.ptx[BULK](payload.ptr_to([16]), source.ptr_to([16]), 16, barriers.ptr_to([0]))
        T.cuda.mbarrier_wait(T.address_of(barriers[0]), 0)
        pause = T.local_scalar("int32")
        pause = 0
        while pause < 128:
            pause = pause + 1
        if acknowledge != 0:
            T.cuda.mbarrier_wait(T.address_of(barriers[2]), 0)
        T.ptx.mbarrier.arrive.shared.b64(T.address_of(barriers[0]))
        T.cuda.mbarrier_wait(T.address_of(barriers[0]), 1)
    if warp == 1:
        if lane < 2:
            T.cuda.mbarrier_wait(T.address_of(barriers[lane]), 0)
        if lane == 0:
            T.ptx.mbarrier.arrive.shared.b64(T.address_of(barriers[2]))
            T.cuda.mbarrier_wait(T.address_of(barriers[2]), 0)


@pytest.mark.parametrize("acknowledge", [0, 1])
@pytest.mark.parametrize("split", [0, 1])
def test_mbarrier_phase_reuse_requires_consumer_acknowledgement(tmp_path, acknowledge, split):
    report = _run_synccheck(
        mbarrier_phase_reuse,
        inputs={
            "source": np.arange(32, dtype=np.uint8),
            "acknowledge": acknowledge,
            "split": split,
        },
        cache_dir=tmp_path,
    )

    assert report.verdict == ("clean" if acknowledge else "error"), report.format()
    native = report.to_dict()["native"]
    assert native["incomplete"] == []
    if acknowledge:
        assert native["findings"] == []
        assert native["coverage"]["eligible_for_clean"] is True
    else:
        # The live execution may reach the deadlock before fixed verification.
        assert any(finding.kind == "deadlock" for finding in report.findings)
