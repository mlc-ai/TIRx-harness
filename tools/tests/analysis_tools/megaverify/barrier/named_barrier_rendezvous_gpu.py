"""Hardware litmus on an SM100 GPU (run directly, not collected by pytest): the joint barrier lowering is
byte-identical to the source."""

import hashlib
import json

import torch

from tests.analysis_tools.megaverify.api.test_cuda_marker_erasure import _cuda_source
from tests.analysis_tools.megaverify.barrier.test_named_barrier_rendezvous import rendezvous
from tirx_kernels.runner import compile_kernel


def main():
    for rounds in (1, 3, 8):
        marked = rendezvous(rounds=rounds)[0]
        raw = rendezvous(rounds=rounds, marked=False)[0]
        source = _cuda_source(marked)
        assert source == _cuda_source(raw)
        kernels = [compile_kernel(f) for f in (marked, raw)]
        peer = torch.arange(64, device="cuda", dtype=torch.int32) ^ 32
        expected = torch.cat([peer + 1 + 64 * i for i in range(rounds)])
        for executable in kernels:
            output = torch.empty_like(expected)
            for _ in range(10):
                output.zero_()
                executable(output)
                torch.cuda.synchronize()
                assert torch.equal(output, expected)
        print(
            json.dumps(
                {
                    "rounds": rounds,
                    "outputs": "exact",
                    "launches": 20,
                    "cuda_sha256": hashlib.sha256(source.encode()).hexdigest(),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
