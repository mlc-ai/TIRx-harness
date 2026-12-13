# FlashInfer QK RMSNorm migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the pinned source.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/norm/qk_rmsnorm.py"
sha256 = "b9941413d375aaf1a0f9afe17dab473129352ca9bd591e6848eb4af9794dc174"
```

The accepted source under `examples/flashinfer_qk_rmsnorm` uses the older frontend API. Normalizing its kernel
declaration, type spellings, and backend propagation gives the pinned kernel body. Its two-task decomposition is
migrated mechanically and its launch loans are refined to source-thread fragments for the current checker.

## Decomposition

A CTA processes `rows` adjacent flattened `(batch, head)` rows. `statistics(row_i32)` loads one row's exact input
and weight fragments, stages input through shared memory where selected by the source, and computes `rstd` through
the source warp/CTA reduction. `normalize(row_i32)` reuses the same thread-local values (and staged input on async
paths), applies RMSNorm or Gemma RMSNorm, and stores its output fragments.

| Task | Item | Takes | Gives |
|---|---|---|---|
| `statistics` | source flattened row `row_i32` | per-thread input, weight, and staged fragments; exact row reduction scratch | per-thread loans to launch; row scratch collectively after the closing CTA barrier |
| `normalize` | source flattened row `row_i32` | per-thread staged-input and output fragments | the same fragments after the final source access |

| Boundary | Contract/resource | Giver → taker | Owned memory |
|---|---|---|---|
| launch | `mk.link()`, no instruction | launch ↔ both tasks | exact global fragments, staged input fragments, and row-local reduction scratch |

`thread_item = row_i32 * threads + tid` separates launcher loans by source thread. Invalid runtime rows receive
empty input/output slices. The reduction scratch is a row-wide collective loan because multiple warps access it
around the source barrier. The final source `bar.sync 0` closes `statistics`; `x_f32`, `w_f32`, and `rstd` remain
thread-local registers held by the same source thread across the task boundary.

The input, weight, staged-input, and output loans are one fragment per source vector block. Specializations with
at most eight blocks spell those fragments as ordinary tuples. Larger specializations use
`mk.permission.each(vec_blocks, ...)`, which represents the same static per-thread fragments with one symbolic
metadata index. This is checker-only compression: marker erasure removes it completely, while expanding 28--65
copies of every address expression made generated Rust compilation dominate the check.

## Source synchronization classification

| Source construct | Classification |
|---|---|
| block/row IDs, B/N division, stride and vector calculations | control code |
| PDL wait and launch-dependents | residual launch scheduling |
| `cp.async` commit/wait | task-internal staging |
| warp shuffles and first multi-warp `bar.sync 0` | task-internal reduction |
| final `bar.sync 0` | closes `statistics` before `normalize` |
| input, weight, output, staged bytes, and reduction scratch | exact launch takes/gives |

Merging the tasks would erase the source's closing CTA phase boundary. Splitting either would invent a handoff
not present in the source. All shared bytes remain in the task(s) that access them and every launcher loan is
returned after its final source access.

## Frontiers

Each CTA owns `rows` (batch, head) rows once; no cluster, no ring. Vector width, threads per row, H = 1, dtype and
variant change values and fragment shapes, not the synchronization.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: no ring; the barriers close one row block | | |
| S2 empty work | none: the grid is `ceil(B * N / rows)`, so every CTA has a valid row | | |
| S3 rows past B*N in the last CTA | `h64_async_vec8_check` (6 rows, 16 per CTA), `strided_abi_check` (15 rows, 8 per CTA) | small | `store_past_rows` |
| S3 columns past H | `strided_abi_check` (H 66), `h111_sync_vec1_check`, `h16385_sync_multiwarp_check` | small | `store_past_columns`, `missing_output_take` |
| S4 cross-CTA | none: CTAs share nothing | | |
| S5 warps per row: one (shuffles only) / several (shared partials, `bar.sync`) | `h64_async_vec8_check`, `h111_sync_vec1_check` / `h4096_multiwarp_check`, `h16385_sync_multiwarp_check` | small | `no_block_reduce_bar_sync`, `missing_statistics_close_barrier`, `missing_statistics_take` |
| S5 input staging: `cp.async` / direct loads, with one and several warps | `h64_async_vec8_check`, `h4096_multiwarp_check` / `h111_sync_vec1_check`, `h16385_sync_multiwarp_check` | small | `no_cp_async_wait`, `missing_staged_take` |
| S5 PDL | `h64_async_vec8_check_pdl` | small | `missing_pdl_wait` |
| S6 schedule-dependent distribution | none: static grid | | |
| S7 benchmark per-CTA work | `large_rms_bf16_b32_n32_h128_xc_yc_pdl0` (1024 rows of H 128 on 128 CTAs, the real shape) | large | |
| pressure | none: the large frontier is the benchmark row at its real shape (every benchmark row has 1024 rows of H 128), 0.5 s | | |
| Thor H = 128 path | none: sm_110a only | unreachable | |

- Removed `h1_scalar_check` and its PDL twin, `h66_vec2_tail_check`, `h68_vec4_tail_check`, `h128_async_full_check`,
  `h512_two_blocks_check`, `h57344_async_large_check`, `h57352_sync_large_check`: value-only variants (H = 1, vector
  widths 2 / 4, full tiles, two vector blocks, 256 threads) of synchronization the kept frontiers reach; columns past
  H are `strided_abi_check`'s. `missing_staged_take` moved to `h64_async_vec8_check`, `missing_pdl_wait` to
  `h64_async_vec8_check_pdl`.
- Removed `large_rms_f16_b16_n64_h128_xc_yc_pdl0`, `large_gemma_bf16_b32_n32_h128_xc_yc_pdl0`: the same per-CTA
  work as `large_rms_bf16_b32_n32_h128_xc_yc_pdl0`.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, take every value of every parameter and every pair of
  values of `dtype`, `variant`, both layouts, `enable_pdl` at least once (`covering`), 10 configurations (was 399: the
  whole matrix less the frontiers).
- Controls 5 -> 9: added the block-reduction `bar.sync`, the `cp.async` wait, the row and column store guards.
  `launch_dependents` has no control (removing it only delays the dependent launch); launch loans have no give
  control (the launch end returns every loan).

## Differences and known gaps

Marker erasure is structurally equal to the pinned source. No instruction is added and no original repair is
present.

The `enable_pdl=True` specialization launches with programmatic stream serialization; MK checks it for this
kernel alone (TIRx-harness tools/docs/megaverify/checker-design.md §3.17). Every thread executes `griddepcontrol.wait` before its first global access, so
nothing is declared launch-available. One small frontier, a structural case and the `missing_pdl_wait` control
cover it; the GPU matrices cover both specializations; cost series stay `enable_pdl=False`.

The source grid is `ceildiv(runtime_B * runtime_N, rows)`. For cost cases only, the frontier binds this to the
equivalent constant computed from B and N because NumSim's non-analysis floor requires a static launch. Every cost
input passes those same runtime values; the device body and ABI remain unchanged.
