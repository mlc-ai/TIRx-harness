"""Hardware litmus on an SM100 GPU (run directly, not collected by pytest): source-equivalent split barrier."""

import hashlib
import json

import torch

from tests.analysis_tools.megaverify.api.test_cuda_marker_erasure import _cuda_source
from tests.analysis_tools.megaverify.barrier.test_named_barrier import named_handoff
from tirx_kernels.runner import compile_kernel


def main():
    for rounds in (1, 3, 8):
        marked = named_handoff(rounds=rounds)[0]
        raw = named_handoff(marked=False, rounds=rounds)[0]
        source = _cuda_source(marked)
        assert source == _cuda_source(raw)
        kernels = [compile_kernel(f) for f in (marked, raw)]
        expected = torch.arange(1, rounds * 32 + 1, dtype=torch.int32, device="cuda")
        for executable in kernels:
            output = torch.empty_like(expected)
            for _ in range(10):
                output.zero_()
                executable(output)
                torch.cuda.synchronize()
                assert torch.equal(output, expected)
        print(
            json.dumps(
                dict(
                    rounds=rounds,
                    outputs="exact",
                    launches=20,
                    cuda_sha256=hashlib.sha256(source.encode()).hexdigest(),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
