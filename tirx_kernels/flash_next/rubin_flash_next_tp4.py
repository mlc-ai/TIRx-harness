# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Experimental four-rank Flash-Next decode and MTP verification step."""

KERNEL_META = {
    "name": "rubin_flash_next_tp4",
    "category": "flash_next",
    "runtime_cuda_archs": ["sm_107a"],
}


def setup(data):
    """Prepare a replayable call using the workload input and output buffers."""
    from tirx_kernels.flash_next._flash_next_tp4.solution import setup as prepare

    return prepare(data)


CONFIGS = [{"label": "full_step"}]


def run_test(**kwargs):
    """Verify synthetic full-step decode and MTP trajectories on four local GPUs."""
    import subprocess
    import sys
    import tempfile

    from ._flash_next_tp4.build import binaries

    binaries()
    with tempfile.TemporaryDirectory() as outputs:
        for role in ("reference", "candidate"):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node=4",
                    "-m",
                    "tirx_kernels.flash_next._flash_next_tp4.verify",
                    role,
                    outputs,
                ],
                check=True,
            )
