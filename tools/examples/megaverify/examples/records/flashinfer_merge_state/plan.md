# FlashInfer merge-state migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/cascade/merge_state.py"
sha256 = "3ae98d42ad135efb1080f767c3473b4f22bd4cb64fda5b2afd43f4c428c18fb6"
```

The kernel merges two partial attention vectors using weights derived from their base-2 log-sum-exp values,
then optionally writes the merged log-sum-exp.  One CTA handles each sequence position; each source thread
owns one vector slice within one head.

## Decomposition

`merge_vector(position, head, vector)` is one source thread's complete work item.  It owns read permissions for
the two shared head scalars and its two disjoint vector slices, plus write permission for its merged vector.
The `tx == 0` thread temporarily owns the optional scalar output inside the unchanged source guard.  All loans
are returned through the launch link before the source thread exits.

Blend weights, vector conversion/arithmetic, and packed stores stay in the same task and the same source
registers.  Padded threads remain outside the task.  There is no shared memory, barrier, asynchronous copy,
cross-thread transfer, or added synchronization.

## Frontiers

One CTA per position, one task per (head, vector); no shared memory, no synchronization, no persistence. Dtype,
head dimension (vector width, threads per head) and head count change values and fragment shapes only.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: no ring or barrier | | |
| S2 padding threads of a partial last warp | `fp16_partial_warp_d64_check` (8 of 32 threads work) | small | `padding_threads_merge`, `missing_vector_take`, `missing_scalar_take` (launch) |
| S3 boundaries | none beyond S2: every head is a whole number of vectors | | |
| S4 cross-CTA | none: positions share nothing | | |
| S5 configuration | none changes the synchronization | | |
| S6 schedule-dependent distribution | none: static grid | | |
| S7 benchmark per-CTA work (32 heads at d 128 / 256, 8 at d 512) | `large_bf16_s16_h32_d128`, `large_fp16_s16_h32_d256`, `large_fp16_s16_h8_d512` | large | |
| pressure | `pressure_fp16_s16384_h32_d128` (the largest grid; est. 200 s: 1024 x the d 128 large frontier), `pressure_fp16_s2048_h32_d256` (the heaviest CTA; est. 60 s) | pressure | |
| 64-bit offsets (over 2^31 elements) | none: at least 131073 CTAs and 12 GB of operands; it changes only the index width | beyond every tier | |
| Thor flattened index | none: sm_110a only | unreachable | |

- Removed `bf16_partial_warp_d128_check`, `fp16_full_warps_d256_check`, `bf16_vec16_d512_check`: value-only (dtype,
  head dimension, vector width); the large frontiers and the benchmark rows on the GPU run them. `missing_scalar_take`
  moved to `fp16_partial_warp_d64_check`.
- Changed the large frontiers to the benchmark's per-CTA work: added `large_fp16_s16_h32_d256` (the largest CTA) and
  `large_fp16_s16_h8_d512`; removed `large_fp16_s32_h8_d128` (8 heads at d 128 is no benchmark CTA).
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, take every value of every parameter at least once
  (`covering`), 6 configurations (was 15: the whole matrix less the frontiers).
- Controls 4 -> 3: added the padding-thread guard (S2); removed `vector_output_declared_read_only`,
  `scalar_output_declared_read_only` (launch declarations; represented by `missing_vector_take`,
  `missing_scalar_take`). The kernel has no PDL path; launch loans have no give control.

## Scope

The cost tier measures position and head-count growth. No source defect is approved.
