# FlashInfer quantized RMSNorm migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the pinned source.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/norm/rmsnorm_quant.py"
sha256 = "3a69c8d916fc94f1a9b118df5a87845dee092cdcd687d838b2b890a9d5fbe8e9"
```

The pinned FlashInfer source commit is `f2e04400e330fb2debe0bf8730d9424a1d37927f`.

The `enable_pdl=True` specialization launches with programmatic stream serialization; MK checks it for this
kernel alone (TIRx-harness tools/docs/megaverify/checker-design.md §3.17). Every thread executes `griddepcontrol.wait` before its first global access, so
nothing is declared launch-available. Two small frontiers, a structural case and the `missing_pdl_wait` control
cover it; the GPU matrices cover both specializations; cost series stay `enable_pdl=False`.

## Execution and decomposition

The source selects 1/2/4/8/16 CTAs per cluster, 8--256 threads per row, a vector width, and a bounded number of
vector blocks. Each source thread reads the scalar output scale, stages or directly loads its input fragment,
loads its weight fragment, reduces the row sum of squares, applies RMSNorm/Gemma weight bias, clamps, converts,
and stores FP8.

`load_scale(thread_item)` owns the exact scalar read. `statistics(row)` owns exact input/weight/staging
fragments and single-CTA reduction scratch. On a cluster, each sending lane takes its remote four-byte partial,
performs the source target-completed store, and gives it through `sums`. `reduce(thread_item)` waits on the
source transaction mbarrier, reads its exact subset of completed partials, and computes the source rstd.
`normalize_quantize(row)` reacquires staged input fragments and owns exact output fragments. Thread-local
register values flow in source program order and require no memory handoff.

| Boundary | Contract | Giver → taker | Owned memory |
|---|---|---|---|
| launch | `mk.link()`, no instruction | launch ↔ all tasks | scalar scale, exact global fragments, local staging/scratch |
| `sums` | source transaction `Mbarrier`, cluster domain | `statistics` → `reduce` | one four-byte partial per source warp and destination CTA |

The mbarrier link uses `at=(0, 0)` because the source allocates one physical count-one word per CTA. Its arming
give owns no data; every `st.async` gives its exact target-completed payload. Each task returns every permission
it acquired.

## Structural and scale notes

Single-CTA marker erasure is expected to reproduce the pinned source. Cluster specializations split the source
shared-byte allocation at the mbarrier offset so the contract can name the final eight bytes; total shared
storage, byte offsets, PTX, and ordering remain unchanged.

The source computation unrolls at most 32 vector blocks per thread. Permission fragment sets use
`mk.permission.each` above eight blocks, so marker metadata adds bounded overhead. H=131072 and H=1048576
therefore have essentially the same traced size; the remaining large IR is already present in the pinned
source's bounded 32-block arithmetic, not an H-sized port expansion.

## Frontiers

Each CTA (or cluster) owns `rows` rows once; the `sums` mbarrier is one-shot. Vector width, threads per row,
dtypes, the scale and H = 1 change values and fragment shapes, not the synchronization. The H = 4096 and H = 8192
specializations (compact, full columns, `cp.async`) add `__syncwarp`s.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: no ring; every barrier is used once per launch | | |
| S2 empty work | none: the grid is `ceil(M / rows)`, so every CTA has a valid row | | |
| S3 rows past M in the last CTA | `bf16_e4m3_strided_check` (19 rows, 4 per CTA), `bf16_e4m3_h4096_check` (3 rows, 2 per CTA) | small | `store_past_rows` |
| S3 columns past H | `bf16_e4m3_strided_check` (H 500), `fp16_e4m3_sync_vec1_check` (H 16385) | small | `store_past_columns` |
| S4 cluster: `st.async` partials to every peer, `sums` mbarrier, cluster barriers | `fp16_e4m3_cluster2_check` | small | `missing_partial_target_give` (complete-tx arrival), `no_sums_expect_tx_give` (expect-tx arrive), `missing_sum_take` (mbarrier wait), `no_mbarrier_init_fence` (fence), `no_final_cluster_barrier` (cluster barrier) |
| S5 cluster size 2 / 4 / 8 / 16 (one pass over 16 partials ... four passes over 128) | `fp16_e4m3_cluster2_check` / `fp16_e4m3_cluster4_check` / `fp16_e4m3_cluster8_check` / `bf16_e5m2_cluster16_check` | small | as S4 |
| S5 warps per row: one (shuffles only) / several (shared partials, `bar.sync`) | `fp16_e4m3_subwarp_full_check` / `fp16_e4m3_sync_vec1_check`, `bf16_e4m3_h4096_check` | small | `no_block_reduce_bar_sync` |
| S5 input staging: `cp.async` / direct loads | `fp16_e4m3_subwarp_full_check` / `fp16_e4m3_sync_vec1_check`, the clusters | small | `no_cp_async_wait` |
| S5 H = 4096 specialization (`__syncwarp` after the staged loads and in the weight loads), without and with PDL | `bf16_e4m3_h4096_check`, `bf16_e4m3_h4096_check_pdl` | small | `no_input_warp_sync` (may be accepted: each lane stages only its own fragments) |
| S5 H = 8192 specialization (`__syncwarp` in the weight loads) | `bf16_e4m3_h8192_check` | small | `no_h8192_weight_warp_sync` (may be accepted) |
| S5 PDL, one CTA and a cluster | `fp16_e4m3_subwarp_full_check_pdl`, `fp16_e4m3_cluster2_check_pdl` | small | `missing_pdl_wait` |
| S6 schedule-dependent distribution | none: static grid | | |
| S7 benchmark per-CTA work | `large_bf16_e4m3_m32_h4096_xc_yc_pdl0_s1`, `large_bf16_e4m3_m64_h8192_xc_yc_pdl0_s1`, `large_fp16_e4m3_m989_h111_xs_yc_pdl0_s1`, `large_fp16_e4m3_m3_h65536_xc_yc_pdl0_s1_cluster1_sync_capacity`, `large_bf16_e5m2_m3_h1048576_xc_yc_pdl1_s1_cluster16_sync` (est. 25 s); the benchmark rows at their real shape | large | |
| pressure | none: the large frontiers are the benchmark rows at their real shape (the m989 rows of H 66 and 500 do the per-CTA work of the H 111 row) | | |
| launch loans | every frontier | small | `missing_output_take` |

- Added `bf16_e4m3_h4096_check`, `bf16_e4m3_h8192_check`, `bf16_e4m3_h4096_check_pdl`: the H = 4096 / 8192
  specializations had no small frontier (H = 8192 none at all).
- Added `fp16_e4m3_cluster4_check`, `fp16_e4m3_cluster8_check`, `bf16_e5m2_cluster16_check`: only a cluster of 2 had a
  frontier.
- Added `fp16_e4m3_cluster2_check_pdl`: PDL with a cluster.
- Removed `bf16_e4m3_vec2_tail_check` and its PDL twin: value-only (bf16, vector width 2); columns past H are
  `bf16_e4m3_strided_check`'s, PDL `fp16_e4m3_subwarp_full_check_pdl`'s.
- Added large `large_bf16_e4m3_m64_h8192_xc_yc_pdl0_s1`, `large_fp16_e4m3_m3_h65536_xc_yc_pdl0_s1_cluster1_sync_capacity`,
  `large_bf16_e5m2_m3_h1048576_xc_yc_pdl1_s1_cluster16_sync`: the benchmark's largest per-CTA work (65536 values) and
  its H = 8192 row had no large frontier.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, take every value of every parameter and every pair of
  values of `input_dtype`, `output_dtype`, both layouts, `enable_pdl` at least once (`covering`), 13 configurations (was
  1546: the whole matrix less the frontiers).
- Controls 6 -> 13: added the mbarrier-init fence, the expect-tx give, the final cluster barrier, the block-reduction
  `bar.sync`, the `cp.async` wait, the `__syncwarp` of each specialization, the row and column store guards. Removed
  `missing_scale_take`, `missing_input_take` (launch takes; represented by `missing_output_take`). Not added: the setup
  cluster barrier (`no_final_cluster_barrier`), the closing `bar.sync` (`no_block_reduce_bar_sync`), the H = 4096
  weight-load `__syncwarp` (`no_input_warp_sync`). `launch_dependents` has no control (removing it only delays the
  dependent launch); launch loans have no give control (the launch end returns every loan).
