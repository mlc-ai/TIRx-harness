# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Declarative RMSNorm validation frontier.

This module contains only the migration-specific matrices, builders, and negative
controls consumed by ``python -m mvtools.example``.
"""

from __future__ import annotations


import numpy as np

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.norm import rmsnorm as original


def case(hidden, batch=None):
    result = {"label": f"h{hidden}" if batch is None else f"h{hidden}_b{batch}", "hidden": hidden}
    if batch is not None:
        result["batch"] = batch
    return result



_CHECKER_CASES = tuple(
    case(hidden, batch)
    for hidden, batch in (
        (128, 1),
        (128, 305),
        (4096, 305),
    )
)

# The benchmark rows (16384 rows: about 108 per CTA on the fixed 152-CTA grid) at their real shape: one warp
# (H 128) and the heaviest row (H 8192).
_LARGE_CASES = (case(128, 16384), case(8192, 16384))

_GPU_CASES = tuple(
    case(config["hidden_size"], config["batch_size"])
    for config in original.CONFIGS
)
_GPU_BENCH_CASES = _GPU_CASES + tuple(
    case(hidden, 16384) for hidden in (128, 4096, 5120, 8192)
)
# The original's configurations that, with the frontiers, take every value of every parameter (example.covering).
_GPU_ONLY = covering(_GPU_CASES, covered=_CHECKER_CASES + _LARGE_CASES + tuple(_GPU_BENCH_CASES))


_FAULTS = {
    'remove_first_bar0': Fault(
        ('                    txl.ptx[ST_S_F32](sum_sq_smem.ptr_to([warp]), ss[0])\n'
         '                cta_sync(0)\n'
         '                with txl.if_(warp == 0):\n'),
        ('                    txl.ptx[ST_S_F32](sum_sq_smem.ptr_to([warp]), ss[0])\n'
         '                pass  # validation fault: removed barrier\n'
         '                with txl.if_(warp == 0):\n'),
        {'h128_b305': {'verdict': 'clean'}, 'h4096_b305': {'verdict': 'error', 'pattern': 'unordered (read/write|write/read)'}}),
    'remove_second_bar0': Fault(
        ('                            txl.ptx[ST_S_F32](sum_sq_smem.ptr_to([0]), ss[0])\n'
         '                cta_sync(0)\n'
         '                mk.give(launch, row, owns=(*scratch, source))\n'),
        ('                            txl.ptx[ST_S_F32](sum_sq_smem.ptr_to([0]), ss[0])\n'
         '                pass  # validation fault: removed barrier\n'
         '                mk.give(launch, row, owns=(*scratch, source))\n'),
        {'h128_b305': {'verdict': 'error', 'pattern': 'does not happen after'}, 'h4096_b305': {'verdict': 'error', 'pattern': 'no (?:declared )?permission'}}),
    'remove_bar1': Fault(
        '                cta_sync(1)\n',
        '                pass  # validation fault: removed barrier\n',
        {'h128_b305': {'verdict': 'error', 'pattern': 'does not happen after'}, 'h4096_b305': {'verdict': 'error', 'pattern': 'does not happen after'}}),
    # CTAs past the last row (batch under the 152-CTA grid) skip the loop.
    'empty_ctas_take_row': Fault(
        '        with txl.while_(row < batch_size):\n',
        '        with txl.while_(row < batch_size + 1):\n',
        {'h128_b1': {'verdict': 'error'}}),
    'no_launch_take': Fault(
        'mk.take(launch, ',
        '(lambda *_, **__: None)(launch, ',
        {'h128_b1': {'verdict': 'error'}}, count=None),
}


class Rmsnorm(Example):
    original, program = original, program
    small = _CHECKER_CASES
    large = _LARGE_CASES
    gpu_only = _GPU_ONLY
    bench = _GPU_BENCH_CASES
    faults = _FAULTS

    def get_kernel(self, module, config):
        hidden = config["hidden"]
        return module.get_kernel(hidden)

    def checker_inputs(self, config):
        hidden, batch = config["hidden"], config["batch"]
        return {
            "inp": np.linspace(-1, 1, batch * hidden, dtype=np.float16),
            "wgt": np.ones(hidden, dtype=np.float16),
            "out": np.zeros(batch * hidden, dtype=np.float16),
            "batch_size": batch,
        }




EXAMPLE = Rmsnorm()
