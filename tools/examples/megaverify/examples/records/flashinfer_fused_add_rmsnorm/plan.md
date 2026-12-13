# FlashInfer fused-add RMSNorm migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below. Its relative helper import is satisfied by the
byte-for-byte pinned `_tirx_lite_helpers.py` beside it (SHA-256
`f27e7924085a58b3503f52ebcc6aa2ca1a949716fe07af329b8195c23114bd15`).

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/norm/fused_add_rmsnorm.py"
sha256 = "caac42fe162d1b922df379c9a70d8cffce40292c4d1636f389cadbffef606260"
```

The accepted source under `examples/flashinfer_fused_add_rmsnorm` predates the pinned frontend API. Comparing it
with the pinned source shows the same fused-add arithmetic, residual update, indexing, reduction tree,
instructions, and statement order after the mechanical API renames. The pinned source replaces launch tags with
`device_entry`, `Tensor` parameters, and `LaunchConfig`, propagates `backend_config`, and rolls fragment loops
whose per-thread extent exceeds 512. The decomposition below is migrated onto that pinned source.

## Decomposition

The source first loads one input and residual fragment per thread, forms their FP32 sum, writes the narrowed sum
back to residual, reduces its squares, then normalizes the retained FP32 values into the in-place input buffer.
It chooses rows per CTA, threads per row, vector width, and 1/2/4/8/16 CTAs per cluster. A CTA owns one column
slice of a row block.

`statistics(row_i32)` takes the exact per-thread input, residual, weight, and (when asynchronous copies are used)
two staged fragments. It performs the fused add, residual store, and partial sum. For a single CTA it also
completes the reduction and reciprocal standard deviation. For a cluster, each source warp broadcasts its partial
with `st.async`; the target-completed store gives that exact four-byte partial to `sums`.
`reduce(block_x, warp)` takes the local cluster partials assigned to one source warp at the mbarrier wait, reduces
them, computes the reciprocal standard deviation, and executes the source cluster rendezvous.
`normalize(row_i32)` takes the same thread's exact input-buffer fragments for writing, applies the source RMSNorm
or Gemma RMSNorm arithmetic to the retained registers, and stores them in place.

| Task | Item | Takes | Gives |
|---|---|---|---|
| `statistics` | source row index `row_i32` | independently named per-thread input reads, residual writes, weight reads, staged input/residual writes; the row's single-CTA reduction scratch | cluster partials through `sums`; all other loans to launch after their last access and the source closing rendezvous |
| `reduce` | flattened `(block_x, warp)` | the warp's local cluster partial fragments through `sums` | each lane's partial fragments to launch after the final cluster rendezvous |
| `normalize` | source row index `row_i32` | independently named per-thread input-buffer writes | each thread's fragments to launch after its final store |

| Boundary | Contract/resource | Giver → taker | Owned memory |
|---|---|---|---|
| launch | no instruction | launch ↔ all tasks | exact global fragments, local staged fragments, and single-CTA reduction scratch |
| `sums` | `Mbarrier`, source count-one word | `statistics` → `reduce` | each warp's four-byte partial on every destination CTA, then the complete local partial array |

The `sums` item is `block_x`; `at=(0, 0)` preserves the source's one-shot physical barrier independently of the
logical item. The source expect-transaction arrival carries no data. Each asynchronous store gives only its real
four-byte payload after issue with target completion. Invalid runtime rows receive empty global slices. Launcher
loans use distinct source-thread IDs, so equal weight fragments retain independent read shares, and an input
fragment changes from read ownership in `statistics` to write ownership in `normalize` only after the same source
thread returns it. Small vector-block sets are explicit tuples; large sets use `mk.permission.each`, a symbolic
description of the same exact fragments that avoids expanding repeated permission address trees in the host
compiler.

## Source synchronization classification

| Source construct | Classification |
|---|---|
| grid/cluster IDs, shape dispatch, row and column calculations | control code |
| PDL wait and launch-dependents | residual launch scheduling |
| mbarrier init, init fence, initial cluster rendezvous | residual setup |
| `cp.async` commit/wait | task-internal: each source thread stages and consumes its own two fragments |
| warp shuffles and single-CTA reduction barriers | task-internal reduction |
| `st.async` broadcasts and expect-transaction arrival | `sums` Mbarrier gives |
| cluster mbarrier wait | `sums` Mbarrier take |
| final CTA/cluster rendezvous | closes `statistics`/`reduce` before `normalize` |
| exact global fragments, local staging, and reduction scratch | launch takes/gives |

Merging `statistics` with `reduce` would erase the cluster handoff; merging either with `normalize` would erase
the source's final rendezvous. Splitting one further would invent a handoff absent from the source. Every reused
byte changes hands at its source synchronization. No task uses an empty or whole-launch permission to hide memory,
and the decomposition introduces no new instruction.

## Frontiers

Each CTA (or cluster) owns `rows` rows once; the `sums` mbarrier is one-shot. Vector width, threads per row,
dtype and variant change values and fragment shapes, not the synchronization.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: no ring; every barrier is used once per launch | | |
| S2 empty work | none: the grid is `ceil(M / rows)`, so every CTA has a valid row | | |
| S3 rows past M in the last CTA | `fused_fp16_tpr8_check` (19 rows, 16 per CTA) | small | `store_past_rows` |
| S3 columns past H | `fused_fp16_strided_check` (H 500), `gemma_bf16_sync_vec1` (H 16385) | small | `store_past_columns` |
| S4 cluster: `st.async` partials to every peer, `sums` mbarrier, cluster barriers | `fused_fp16_cluster2_check` | small | `missing_partial_target_give` (complete-tx arrival), `no_sums_expect_tx_give` (expect-tx arrive), `missing_sum_take` (mbarrier wait), `no_mbarrier_init_fence` (fence), `no_final_cluster_barrier` (cluster barrier) |
| S5 cluster size 2 / 4 / 8 / 16; a cluster with direct loads | `fused_fp16_cluster2_check` / `gemma_bf16_cluster4_check` / `fused_fp16_cluster8_check` / `gemma_bf16_cluster16_check`; `fused_fp16_cluster16_sync_check` | small | as S4 |
| S5 warps per row: one (shuffles only) / several (shared partials, `bar.sync`) | `fused_fp16_tpr8_check` / `fused_fp16_warp_reduce`, `gemma_bf16_sync_vec1` | small | `no_block_reduce_bar_sync` |
| S5 input and residual staging: `cp.async` / direct loads | `fused_fp16_tpr8_check` / `gemma_bf16_sync_vec1` | small | `no_cp_async_wait` |
| S5 PDL, one CTA and a cluster | `fused_fp16_tpr8_check_pdl`, `fused_fp16_cluster2_check_pdl` | small | `missing_pdl_wait` |
| port declarations in rolled fragment loops (over 512 values per thread: symbolic fragment sets) | `gemma_bf16_cluster1_sync_fallback_check` (one row; est. 15 s) | small | |
| S6 schedule-dependent distribution | none: static grid | | |
| S7 benchmark per-CTA work | `large_fused_bf16_m32_h4096_xc_rc_pdl0`, `large_fused_bf16_m64_h8192_xc_rc_pdl0` (the benchmark rows at their real shape, 16 and 64 CTAs) | large | |
| pressure | none: the large frontiers are the benchmark rows at their real shape (heaviest per-CTA work and largest grid: M 64, H 8192), each under 2 s | | |
| launch loans | every frontier | small | `no_launch_take` |

- Changed `fused_fp16_tpr8_check` (and its PDL twin) from 16 to 19 rows: no frontier had a CTA with rows past M.
- Changed `gemma_bf16_cluster1_sync_fallback_check` from 3 rows to 1 (45 s, over the small limit; est. 15 s): its
  rolled loop is per CTA; several CTAs are the other frontiers'.
- Added `fused_fp16_cluster2_check_pdl`: PDL with a cluster (the PDL wait before the cluster setup).
- Removed `gemma_bf16_vec2_check` and its PDL twin: value-only (gemma, vector width 2); columns past H are
  `fused_fp16_strided_check`'s, PDL `fused_fp16_tpr8_check_pdl`'s.
- Removed `large_gemma_bf16_m32_h4096_xc_rc_pdl0`, `large_gemma_bf16_m64_h8192_xc_rc_pdl0`: the same per-CTA work as
  the fused rows.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, take every value of every parameter and every pair of
  values of `dtype`, `variant`, both layouts, `enable_pdl` at least once (`covering`), 15 configurations (was 276: the
  whole matrix less the frontiers).
- Controls 3 -> 11: added the mbarrier-init fence, the expect-tx give, the final cluster barrier, the block-reduction
  `bar.sync`, the `cp.async` wait, the launch takes, the row and column store guards. Not added, represented by
  another of the same mechanism and situation: the setup cluster barrier (`no_final_cluster_barrier`), the closing
  `bar.sync` (`no_block_reduce_bar_sync`). `launch_dependents` has no control (removing it only delays the
  dependent launch); launch loans have no give control (the launch end returns every loan).

## Differences and known gaps

Marker erasure must equal the pinned original for single-CTA structural cases. Cluster cases have one approved
structural difference: the source's shared-byte allocation is split at the mbarrier offset so that the existing
`Mbarrier` contract can name its barrier allocation; byte offsets, total shared storage, and emitted instructions
remain unchanged. A helper factors the reciprocal-standard-deviation and closing-rendezvous statements without
reordering them. The mbarrier wait and expect-transaction operations are emitted by the `Mbarrier` contract at
their original sites.

The `enable_pdl=True` specialization launches with programmatic stream serialization; MK checks it for this
kernel alone (TIRx-harness tools/docs/megaverify/checker-design.md §3.17). Every thread executes `griddepcontrol.wait` before its first global access, so
nothing is declared launch-available. Two small frontiers, a structural case and the `missing_pdl_wait` control
cover it; the GPU matrices cover both specializations; cost series stay `enable_pdl=False`. There is no repair of the original.

The source launch extent is `ceildiv(runtime_M, rows)`. NumSim's non-analysis cost floor requires a constant
launch. For cost cases only, `frontier.py` will bind that extent to the exactly equivalent `ceildiv(M, rows)`;
every cost input passes `runtime_M == M`, and checker/GPU kernels remain unchanged.
