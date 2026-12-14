# FlashInfer fused add/RMSNorm FP4 quantization migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/norm/add_rmsnorm_fp4quant.py"
sha256 = "364e54427a69e4d341efc886fafb6b9b6f9455b667a823210969bd058c3761d0"
```

The kernel adds `x` into the in-place residual, computes the row RMS, applies the weight, and quantizes
16- or 32-value blocks to packed FP4.  It supports E4M3 or UE8M0 scales, linear or swizzled scale storage,
an optional second linear scale output, and an optional normalized output.

## Decomposition

`statistics(actual_row)` owns each source thread's exact input, residual, shared staging, and (for a
single CTA) staged weight and updated-residual fragments.  It computes the sum-of-squares partial.  Cluster
specializations issue the source target-completed DSMEM partial stores through the `sums` Mbarrier link;
`reduce(thread_item)` waits on that link and completes the reciprocal standard deviation.  The source's final
CTA/cluster rendezvous remains in the reduction helper.

`publish_residual(actual_row)` writes each lane's exact updated-residual fragments.  For a cluster, the
`residual_ready` CTA rendezvous reshapes those producer fragments into the 16- or 32-value blocks read by each
consumer thread.  `quantize(actual_row * num_scale_blocks + sf_index)` then owns one exact input
and weight block (or the corresponding single-CTA staged copies), packed output bytes, scale bytes, and any
optional outputs.  The launch link carries these exact loans; invalid runtime rows have empty global slices.
Large per-thread fragment collections use `mk.permission.each`, keeping permission construction symbolic.
The single-CTA warp-reduction scratch is dead after statistics reads it, so its write share remains with that
task until task/launch end.  Returning the dead share would require a metadata-only cross-lane release proof
that is not present in the source and is unnecessary because the bytes are never reused.

| Boundary | Contract/resource | Giver → taker | Memory |
|---|---|---|---|
| launch | no instruction | launch ↔ all tasks | exact global and shared fragments |
| `sums` | `Mbarrier`, cluster domain | `statistics` → `reduce` | one four-byte warp partial per destination CTA |
| `residual_ready` | `NamedBarrier(count=threads, rendezvous=True, spelling="bar_sync")` | `publish_residual` → `residual_handoff` | repaired CTA-local residual fragments, producer layout → consumer layout |

PDL wait and launch-dependents, mbarrier initialization, the init fence, the reduction's native cluster rendezvous,
`cp.async` commit/wait, and warp shuffles remain at their source sites.  The Mbarrier contract emits the existing
expect-transaction arrival and wait; asynchronous payload ownership is given only with target completion.

## Defect of the original

For `cluster_n > 1`, the pinned source computes every output `sf_index` from `thread_in_row` without adding
`block_y`, while its loop bound covers the full row.  Every CTA therefore writes the same packed outputs and
scales.  The port applies the old accepted repair: each CTA begins at
`block_y * (cols / block_size)` and iterates only over `cols / block_size` local blocks.  Input staging already
uses those disjoint CTA column slices.  After that repair, residual consumers are also strictly CTA-local, so
the source cluster-wide residual rendezvous is replaced by the equivalent `residual_ready` CTA `bar.sync`.
This is the closed reusable contract MK can check and emits one rendezvous, not an added second barrier.
Structural cluster cases declare the output partition, shared-allocation split, and synchronization narrowing;
checker cases require the original race and a clean marker-erased repair.  A fault control restores the
original loop.

## Frontiers

Each CTA (or cluster) owns `rows` rows once; the `sums` mbarrier and the `staged_ready` / `residual_ready` barriers
are used once per row block; input and residual are always staged with `cp.async`. Threads per row, dtype, block
size and scale format, the swizzled layout and the global-scale value change values, item sizes and addresses, not
the synchronization. The optional outputs (both scale layouts, the normalized output) add stores only.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: no ring; every barrier is used once per launch | | |
| S2 empty work | none: the grid is `ceil(M / rows)`, so every CTA has a valid row | | |
| S3 rows past M in the last CTA; tail scale-block iterations; columns past H | `nv_fp16_subwarp_check` (17 rows, 16 per CTA), `nv_bf16_column_tail_swizzled_check` (H 80, 129 rows), `nv_bf16_tpr64_check` (H 3088) | small | `quantize_past_rows`, `missing_quantize_take` (launch) |
| S4 cluster: `st.async` partials to every peer, `sums` mbarrier, cluster barriers, the residual handoff; each CTA quantizes its own column slice (repaired) | `nv_bf16_cluster2_check` | small | `restore_original_cluster_output_loop` (the repair), `missing_partial_target_give` (complete-tx arrival), `no_sums_expect_tx_give` (expect-tx arrive), `missing_sum_take` (mbarrier wait), `no_mbarrier_init_fence` (fence), `no_final_cluster_barrier` (cluster barrier), `no_residual_ready_take` (`bar.sync`) |
| S5 cluster size 2 / 4 / 8 / 16 | `nv_bf16_cluster2_check` / `nv_bf16_cluster4_check` / `nv_bf16_cluster8_check` / `nv_bf16_cluster16_check` (est. 20 s) | small | as S4 |
| S5 one CTA: the staged handoff (`bar.sync`) before quantization | `nv_fp16_subwarp_check` | small | `no_staged_ready_take` |
| S5 warps per row: one (shuffles only) / several (shared partials, `bar.sync`) | `nv_fp16_subwarp_check` / `nv_bf16_tpr64_check` | small | `no_block_reduce_bar_sync` |
| S5 global-scale read (e4m3 scales) / none (MX); optional outputs (both layouts / normalized output) | `nv_fp16_subwarp_check` / `mx_bf16_subwarp_check`; `nv_bf16_column_tail_swizzled_check` / `block32_e4m3_global_check` | small | no synchronization of their own |
| S5 input and residual staging (`cp.async`, always) | every frontier | small | `no_cp_async_wait` |
| S5 PDL, one CTA and a cluster | `nv_fp16_subwarp_check_pdl`, `nv_bf16_cluster2_check_pdl` | small | `missing_pdl_wait` |
| S6 schedule-dependent distribution | none: static grid | | |
| S7 benchmark per-CTA work | `large_bench_nv_bf16_m32_h4096_...`, `large_bench_nv_large_bf16_m64_h8192_...`, `large_bench_nv_3d_bf16_b32_s32_h128_...`, `large_bench_nv_both_large_bf16_m64_h8192_...` (the benchmark rows at their real shape) | large | |
| pressure | none: the large frontiers are the benchmark rows at their real shape (heaviest per-CTA work H 8192, largest grid `bench_nv_3d`), each under 2 s | | |

- Removed `mx_fp16_column_tail_check`, `nv_fp16_warp_reduce`, `nv_bf16_tpr32_check`, `nv_bf16_tpr128_check`,
  `nv_bf16_tpr256_check`: value-only (threads per row, MX column tail); `mx_bf16_subwarp_check_pdl` (PDL is
  `nv_fp16_subwarp_check_pdl`'s).
- Added `nv_bf16_cluster4_check`, `nv_bf16_cluster8_check`, `nv_bf16_cluster16_check`: only a cluster of 2 had a
  frontier. Added `nv_bf16_cluster2_check_pdl`: PDL with a cluster.
- Removed large `large_bench_nv_global_...`, `large_bench_nv_swizzled_...`, `large_bench_mx_...`,
  `large_bench_nv_both_...` (H 4096), `large_bench_nv_both_global_...`, `large_bench_mx_both_...`: the per-CTA work
  of a kept row with other values.
- `gpu_only`: the original's `CONFIGS` (`case` is a name only) that, with the frontiers, take every value of every
  parameter and every pair of values of `input_dtype`, `input_ndim`, `block_size`, `scale_format`, `swizzled`,
  `global_scale_mode`, `output_norm`, `output_both_sf_layouts`, `enable_pdl` at least once (`covering`), 38
  configurations (was 1236: the whole matrix less the frontiers).
- Controls 5 -> 13: added the mbarrier-init fence, the expect-tx give, the final cluster barrier, both handoff
  barriers' takes, the block-reduction `bar.sync`, the `cp.async` wait, the row guard of the quantization (S3). Not
  added: the setup cluster barrier (`no_final_cluster_barrier`). `launch_dependents` has no control (removing it
  only delays the dependent launch); launch loans have no give control.

## Scope and size discipline

The `enable_pdl=True` specialization launches with programmatic stream serialization; MK checks it for this
kernel alone (TIRx-harness tools/docs/megaverify/checker-design.md §3.17). Every thread executes `griddepcontrol.wait` before its first global access, so
nothing is declared launch-available. Two small frontiers, a structural case and the `missing_pdl_wait` control
cover it; the GPU matrices cover both specializations; cost series stay `enable_pdl=False`.
The scale loop remains rolled for large shapes, and symbolic permission sets prevent host IR from expanding with
every vector fragment.

For cost cases only, the dynamic row grid is bound to the equal static `ceildiv(M, rows)` used by NumSim; every
case supplies `runtime_M == M`.
