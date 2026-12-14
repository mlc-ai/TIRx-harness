"""Live completion controls with uniform-address mbarrier wait sites."""

from __future__ import annotations

import os
import signal
import subprocess
import sys

import numpy as np
import pytest

from tests.numsim.microtests.harness import NUMSIM_GPU_MARK, require_numsim_gpu
from tvm_tirx.script import tirx as T

BULK = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"


@T.function
def phase_reuse_uniform_waits(
    source: T.Tensor((32,), "uint8"), acknowledge: T.int32, split: T.int32
):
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
        if acknowledge != 0:
            T.cuda.mbarrier_wait(T.address_of(barriers[2]), 0)
        T.ptx.mbarrier.arrive.shared.b64(T.address_of(barriers[0]))
        T.cuda.mbarrier_wait(T.address_of(barriers[0]), 1)
    # The compiler helper uses bra.uni: each wait site has one active lane
    # and one address. The CPU regression separately covers a batched wait.
    if warp == 1 and lane == 0:
        T.cuda.mbarrier_wait(T.address_of(barriers[0]), 0)
        T.ptx.mbarrier.arrive.shared.b64(T.address_of(barriers[2]))
        T.cuda.mbarrier_wait(T.address_of(barriers[2]), 0)
    if warp == 1 and lane == 1:
        T.cuda.mbarrier_wait(T.address_of(barriers[1]), 0)


def _run_acknowledged_control(split: int, device: int) -> None:
    import torch

    from tests.numsim.microtests.harness import run_gpu_primfunc

    torch.cuda.set_device(device)
    source = np.arange(32, dtype=np.uint8)
    actual = run_gpu_primfunc(
        phase_reuse_uniform_waits,
        {"source": source, "acknowledge": np.int32(1), "split": np.int32(split)},
        outputs=("source",),
    )
    np.testing.assert_array_equal(actual["source"], source)


@NUMSIM_GPU_MARK
@pytest.mark.parametrize("split", [0, 1])
def test_acknowledged_phase_reuse_finishes_on_gpu(pytestconfig, split):
    require_numsim_gpu(pytestconfig)
    import torch

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path)
    code = (
        "from tests.analysis_tools.synccheck.test_mbarrier_phase_reuse_gpu "
        "import _run_acknowledged_control; "
        f"_run_acknowledged_control({split}, {torch.cuda.current_device()})"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", code],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        pytest.fail(f"GPU completion control exceeded 60 seconds: {stdout}\n{stderr}")
    assert process.returncode == 0, (stdout, stderr)
