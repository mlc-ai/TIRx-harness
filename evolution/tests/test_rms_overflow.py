"""Finite outputs can overflow intermediate float32 RMS reductions."""

import pytest
import torch

from evolution.benchmark.flashinfer_bench_evolve.benchmark_common import (
    compare_outputs,
    compare_tensors,
)


@pytest.mark.parametrize("compare", [compare_outputs, compare_tensors])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scale", [0.0, 0.9921875, 1.0])
def test_large_finite_rms(compare, dtype, scale):
    reference = torch.full((8,), 2.0**66, dtype=dtype)
    # Loosen the elementwise check to exercise just the RMS gate.
    result = compare(reference * scale, reference, 0.0, 1.0, 1.0, [0.005])
    assert result[3] == pytest.approx(1.0 - scale)
    assert result[0] is (scale == 1.0)


def test_scaled_atol_stays_finite():
    reference = torch.full((8,), 1e20)
    result = compare_outputs(
        torch.zeros_like(reference), reference, 0.01, 0.01, 1.0, scale_atol_by_rms=True
    )
    assert not result[0]
    assert result[4] == 0.0
