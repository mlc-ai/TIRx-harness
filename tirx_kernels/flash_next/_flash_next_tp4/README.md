# Flash-Next TP4

Run the offline verification on four SM107a GPUs from a Python environment with this
package, CUDA 13.5 nvcc, CUDA Python bindings, cuBLAS 13, PyTorch with NCCL and
symmetric memory support, Triton, NVIDIA CUTLASS DSL, and matching FlashInfer
0.7.3 Python and cubin packages installed.

```sh
python -c 'from tirx_kernels.flash_next.rubin_flash_next_tp4 import run_test; run_test()'
```

The test generates deterministic BF16 weights for all 48 target layers. Replicated
weights agree across ranks, each tensor-parallel shard has its own values, and
the n-gram embedding uses a compact synthetic vocabulary. It exercises two
requests in single-token decode and four-token MTP verification. A second step
uses the carried cache after each request accepts its own number of tokens.

The reference model and the optimized candidate run in separate four-rank
process groups. The test uses CUDA graphs and compares the full FP32 logits and
every rank-local cache view after each replay. It creates its temporary reference
outputs locally and compiles the bundled CUDA sources into the user's cache.

The projection specialization follows cuBLAS 13.1.1 accumulation order. With
other cuBLAS versions, the step uses the installed library for those projections.
The verifier requires exact tensor values, shapes and dtypes for all logits and
cache views on each rank.
