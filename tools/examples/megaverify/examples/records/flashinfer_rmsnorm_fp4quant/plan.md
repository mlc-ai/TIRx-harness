# FlashInfer RMSNorm FP4 quantization migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/norm/rmsnorm_fp4quant.py"
sha256 = "dff7d1389a163959fa8c3cc41ccba8a49427513ef444192b53414158be47ba98"
```

The accepted source under `examples/flashinfer_rmsnorm_fp4quant` predates the pinned frontend API. After the
mechanical `device_entry`, `Tensor`, `LaunchConfig`, conditional, type, and reinterpretation renames, its kernel
arithmetic and statement order match the pinned source. The old port also records the cluster output race
described below. This migration applies its minimal repair to the current pinned source.

## Decomposition

The source chooses rows per CTA, threads per row, and 1/2/4/8/16 CTAs per cluster. `statistics(actual_row)`
stages each source thread's exact eight-value input fragments and computes its sum-of-squares partial. A
single-CTA specialization completes the reduction in that task. For a cluster, each source warp broadcasts its
partial with `st.async`; the target-completed store gives the exact four-byte partial to `sums`.
`reduce(thread_item)` takes the local cluster partials assigned to the source lane at the mbarrier wait, completes
the reduction and reciprocal standard deviation, loads the optional global scale, and executes the source final
cluster rendezvous. `quantize((actual_row, block_y, local_iteration, thread_in_row))` takes one exact 16- or
32-value input and weight block, its packed output bytes, and its one linear or swizzled scale byte; it performs the unchanged
multiply, absmax, scale conversion, FP4 packing, and stores.

| Task | Item | Takes | Gives |
|---|---|---|---|
| `statistics` | source row `actual_row` | independently named per-thread input and staged fragments; single-CTA reduction scratch; optional global-scale read | cluster partials through `sums`; all other loans to launch |
| `reduce` | flattened source CTA/thread | local cluster partial fragments through `sums`; optional global-scale read | every lane's partial and scale loans to launch after the closing cluster rendezvous |
| `quantize` | flattened `(actual_row, sf_index)` | exact input/weight block, packed output bytes, and one scale byte; empty slices for a source tail item | every item loan to launch after its last store |

| Boundary | Contract/resource | Giver → taker | Owned memory |
|---|---|---|---|
| launch | no instruction | launch ↔ all tasks | exact global fragments, local staging, and single-CTA reduction scratch |
| `sums` | `Mbarrier`, source count-one word | `statistics` → `reduce` | each warp's four-byte partial on every destination CTA, then the complete local partial array |

The `sums` item is `block_x`; `at=(0, 0)` preserves the source's one-shot physical barrier. The expect-transaction
arrival carries no data. Each asynchronous store gives its real payload only after issue with target completion.
Launcher loans use distinct source-thread IDs, except for the source's CTA-shared global-scale read, which retains
its original `block_x` item. Invalid runtime rows and tail scale-block iterations receive empty global slices and
distinct source-loop items so they cannot alias the following row's valid item. Large vector-block sets use `mk.permission.each`, which symbolically names the same exact fragments
without expanding repeated permission address trees in the host compiler.

## Source synchronization classification

| Source construct | Classification |
|---|---|
| grid/cluster IDs, row calculations, scale-block loops | control code |
| PDL wait and launch-dependents | residual launch scheduling |
| mbarrier init, init fence, initial cluster rendezvous | residual setup |
| `cp.async` commit/wait | task-internal staging |
| warp shuffles and single-CTA reduction barriers | task-internal reduction |
| `st.async` broadcasts and expect-transaction arrival | `sums` Mbarrier gives |
| cluster mbarrier wait | `sums` Mbarrier take |
| final CTA/cluster rendezvous | closes statistics/reduction before quantization |
| exact global, staging, and reduction-scratch permissions | launch takes/gives |

Merging statistics with reduction would erase the cluster handoff. Merging reduction with quantization would
erase the final rendezvous and the independently scheduled scale-block items. Splitting a scale block would
invent synchronization absent from the source. No task uses an empty or whole-launch permission to hide memory.

## Defect of the original

For `cluster_n > 1`, the pinned source launches a second grid dimension but computes
`scale_blocks_per_thread = ceil(num_scale_blocks / tpr)` and `sf_index = thread_in_row + iteration * tpr`
without `block_y`. Every CTA in a row therefore writes every packed output and scale block. Current Racecheck on
`M=1, H=131072, block_size=16` reports unordered write/write races between the two cluster CTAs; Synccheck is
clean. The same indexing is present in the upstream FlashInfer source at commit
[`f2e04400`](https://github.com/flashinfer-ai/flashinfer/blob/f2e04400e330fb2debe0bf8730d9424a1d37927f/flashinfer/cute_dsl/rmsnorm_fp4quant.py).

The port applies the old accepted minimal repair: each CTA starts at
`block_y * (cols / block_size)` and iterates only over `cols / block_size` local scale blocks. This uses the
source's existing disjoint CTA column slices, removes duplicate work and overlapping stores, and does not add a
synchronization instruction. Structural cluster cases declare this difference; checker cases record the
original's Racecheck error and require the erased repaired port to be clean. A control restores the original
unpartitioned indices and must reproduce the race.

## Frontiers

Each CTA (or cluster) owns `rows` rows once; the `sums` mbarrier is one-shot; input is always staged with
`cp.async`. Threads per row, dtype, block size and scale format, the swizzled scale layout and the global-scale
value change values, item sizes and addresses, not the synchronization; the global-scale read (e4m3 scales) is a
CTA-shared loan held across the closing barrier.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: no ring; every barrier is used once per launch | | |
| S2 empty work | none: the grid is `ceil(M / rows)`, so every CTA has a valid row | | |
| S3 rows past M in the last CTA; tail scale-block iterations; columns past H | `nv_fp16_subwarp_check` (17 rows, 16 per CTA), `nv_bf16_column_tail_swizzled_check` (H 80, 129 rows), `nv_bf16_tpr64_check` (H 3088) | small | `quantize_past_rows`, `missing_quantize_take` (launch) |
| S4 cluster: `st.async` partials to every peer, `sums` mbarrier, cluster barriers; each CTA quantizes its own column slice (repaired) | `nv_bf16_cluster2_check` | small | `restore_original_cluster_output_loop` (the repair), `missing_partial_target_give` (complete-tx arrival), `no_sums_expect_tx_give` (expect-tx arrive), `missing_sum_take` (mbarrier wait), `no_mbarrier_init_fence` (fence), `no_final_cluster_barrier` (cluster barrier) |
| S5 cluster size 2 / 4 / 8 / 16 | `nv_bf16_cluster2_check` / `nv_bf16_cluster4_check` / `nv_bf16_cluster8_check` / `nv_bf16_cluster16_check` | small | as S4 |
| S5 warps per row: one (shuffles only) / several (shared partials, `bar.sync`) | `nv_fp16_subwarp_check` / `nv_bf16_tpr64_check` | small | `no_block_reduce_bar_sync` |
| S5 global-scale read (e4m3 scales) / none (MX) | `nv_fp16_subwarp_check` / `mx_bf16_subwarp_check` | small | |
| S5 input staging (`cp.async`, always) | every frontier | small | `no_cp_async_wait` |
| S5 PDL, one CTA and a cluster | `nv_fp16_subwarp_check_pdl`, `nv_bf16_cluster2_check_pdl` | small | `missing_pdl_wait` |
| S6 schedule-dependent distribution | none: static grid | | |
| S7 benchmark per-CTA work | `large_bench_nv_bf16_m32_h4096_...`, `large_bench_nv_large_bf16_m64_h8192_...`, `large_bench_nv_3d_bf16_b32_s32_h128_...` (the benchmark rows at their real shape) | large | |
| pressure | none: the large frontiers are the benchmark rows at their real shape (heaviest per-CTA work H 8192, largest grid `bench_nv_3d`), each under 2 s | | |

- Removed `mx_fp16_column_tail_check`, `nv_fp16_warp_reduce`, `nv_bf16_tpr32_check`, `nv_bf16_tpr128_check`,
  `nv_bf16_tpr256_check`, `block32_e4m3_global_check`: value-only (threads per row, block size with e4m3, a
  non-unit global scale) of the kept synchronization; `mx_bf16_subwarp_check_pdl` (PDL is
  `nv_fp16_subwarp_check_pdl`'s).
- Added `nv_bf16_cluster2_check_pdl`: PDL with a cluster.
- Removed large `large_bench_nv_global_...`, `large_bench_nv_swizzled_...`, `large_bench_mx_...`: the per-CTA work
  of `large_bench_nv_bf16_m32_h4096_...` with other values.
- `gpu_only`: the original's `CONFIGS` (`case` is a name only) that, with the frontiers, take every value of every
  parameter and every pair of values of `input_dtype`, `input_ndim`, `block_size`, `scale_format`, `swizzled`,
  `global_scale_mode`, `enable_pdl` at least once (`covering`), 44 configurations (was 1021: the whole matrix less the
  frontiers).
- Controls 5 -> 11: added the mbarrier-init fence, the expect-tx give, the final cluster barrier, the block-reduction
  `bar.sync`, the `cp.async` wait, the row guard of the quantization (S3). Not added: the setup cluster barrier
  (`no_final_cluster_barrier`), the closing `bar.sync` (`no_block_reduce_bar_sync`). `launch_dependents` has no
  control (removing it only delays the dependent launch); launch loans have no give control.

## Other differences and known gaps

Cluster cases also split the source shared-byte allocation at the mbarrier offset so the existing `Mbarrier`
contract can name its barrier allocation; byte offsets, total storage, and emitted synchronization remain the
same. A helper factors the reciprocal-standard-deviation, global-scale load, and final-rendezvous statements at
their original site. Mbarrier wait and expect-transaction instructions are emitted by the contract.

The `enable_pdl=True` specialization launches with programmatic stream serialization; MK checks it for this
kernel alone (TIRx-harness tools/docs/megaverify/checker-design.md §3.17). Every thread executes `griddepcontrol.wait` before its first global access, so
nothing is declared launch-available. Two small frontiers, a structural case and the `missing_pdl_wait` control
cover it; the GPU matrices cover both specializations; cost series stay `enable_pdl=False`.

The source launch extent is dynamic in `runtime_M`. For cost cases only, `frontier.py` will bind it to the exactly
equivalent `ceildiv(M, rows)` required by NumSim's non-analysis floor; all cost inputs pass `runtime_M == M`.
