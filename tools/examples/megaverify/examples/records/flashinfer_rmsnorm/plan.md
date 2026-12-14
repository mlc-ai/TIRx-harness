# FlashInfer RMSNorm migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "14c672dbbf038dcaee001e1777ae888cf7b78277"
source = "tirx_kernels/ported/flashinfer/norm/rmsnorm.py"
sha256 = "79e3060ef03b6b63746dfed914f258c28373162cff2e63c88fe17a7d4d85f39d"
```

The accepted source under `examples/flashinfer_rmsnorm` predates the pinned frontend API. Comparing it with the
pinned source shows the same kernel arithmetic, indexing, reduction tree, instructions, and statement order after
the mechanical API renames. The pinned source adds explicit `backend_config` propagation and replaces launch tags
with `device_entry`, `Tensor` parameters, and `LaunchConfig`; the decomposition below is migrated onto that source.

## Decomposition

The source chooses rows per CTA, threads per row, vector width, and 1/2/4/8/16 CTAs per cluster. A CTA owns one
column slice of a row block. `statistics(row_i32)` loads one row's exact per-thread input and weight fragments,
stages input when required, and computes the partial sum of squares. For a single CTA it also completes the
reduction. For a cluster, each source warp broadcasts its partial with `st.async`; the actual target-completed
store gives the exact four-byte partial to `sums`. `reduce(block_x, warp)` takes the local partials assigned to one
warp at the source mbarrier wait, reduces them, computes the reciprocal standard deviation, and executes the source
cluster rendezvous. `normalize(row_i32)` takes the row's staged-input and output fragments, performs the source
normalization, and stores the result.

| Task | Item | Takes | Gives |
|---|---|---|---|
| `statistics` | source row index `row_i32` | independently named per-thread input, weight and staged-input fragments; the row's reduction scratch | cluster partials through `sums`; all other loans to launch |
| `reduce` | flattened `(block_x, warp)` | the warp's local cluster partial fragments through `sums` | each lane's fragments to launch after the final cluster rendezvous |
| `normalize` | source row index `row_i32` | independently named per-thread staged-input and output fragments | each thread's loans to launch after its final access |

| Boundary | Contract/resource | Giver → taker | Owned memory |
|---|---|---|---|
| launch | no instruction | launch ↔ all tasks | exact input, weight and output fragments; local staged input and reduction scratch |
| `sums` | `Mbarrier`, source count-one word | `statistics` → `reduce` | each warp's four-byte partial on every destination CTA, then the complete local partial array |

The `sums` item is `block_x`; `at=(0, 0)` preserves the source's one-shot physical barrier independently of that
logical item. The source's expect-transaction arrival gives no data. Each asynchronous store gives only its real
four-byte payload after issue with target completion. A task returns every loan it still holds before ending.

## Source synchronization classification

| Source construct | Classification |
|---|---|
| grid/cluster IDs, shape dispatch, row and column calculations | control code |
| PDL wait and launch-dependents | Residual launch scheduling |
| mbarrier init, init fence, initial cluster rendezvous | Residual setup |
| `cp.async` commit/wait | task-internal: the same threads stage and consume their own input |
| warp shuffles and single-CTA reduction barriers | task-internal reduction |
| `st.async` broadcasts and expect-transaction arrival | `sums` Mbarrier gives |
| cluster mbarrier wait | `sums` Mbarrier take |
| final CTA/cluster rendezvous | closes `statistics`/`reduce` before `normalize` |
| exact input, weight, output and local scratch permissions | launch takes/gives |

The tasks use the source's roles and row/warp items. Launcher loans use distinct source-thread IDs so equal weight
fragments retain separate read shares and each output fragment returns after its own writer; only the source's
row-wide reduction scratch is a collective loan, returned after the closing CTA barrier. Merging `statistics` with `reduce` would erase the cluster
handoff; merging either with `normalize` would erase the source's final rendezvous. Splitting any one would invent
a handoff absent from the source. Every reused byte changes hands at its source synchronization. No task uses an
empty or whole-launch permission to hide memory, and the decomposition introduces no new instruction.

## Frontiers

Each CTA (or cluster) owns `rows` rows once; the `sums` mbarrier is one-shot. Vector width, threads per row,
dtype and variant change values and fragment shapes, not the synchronization.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: no ring; every barrier is used once per launch | | |
| S2 empty work | none: the grid is `ceil(M / rows)`, so every CTA has a valid row | | |
| S3 rows past M in the last CTA | `rms_fp16_tpr8_check` (19 rows, 16 per CTA) | small | `store_past_rows` |
| S3 columns past H | `rms_fp16_strided_check` (H 500), `gemma_bf16_sync_vec1` (H 16385) | small | `store_past_columns` |
| S4 cluster: `st.async` partials to every peer, `sums` mbarrier, cluster barriers | `rms_fp16_cluster2_check` | small | `missing_partial_target_give` (complete-tx arrival), `no_sums_expect_tx_give` (expect-tx arrive), `missing_sum_take` (mbarrier wait), `no_mbarrier_init_fence` (fence), `no_final_cluster_barrier` (cluster barrier) |
| S5 cluster size 2 / 4 / 8 / 16 | `rms_fp16_cluster2_check` / `gemma_bf16_cluster4_check` / `rms_fp16_cluster8_check` / `gemma_bf16_cluster16_check` | small | as S4 |
| S5 warps per row: one (shuffles only) / several (shared partials, `bar.sync`) | `rms_fp16_tpr8_check` / `rms_fp16_warp_reduce`, `gemma_bf16_sync_vec1` | small | `no_block_reduce_bar_sync` |
| S5 input staging: `cp.async` / direct loads | `rms_fp16_tpr8_check` / `gemma_bf16_sync_vec1`, the clusters | small | `no_cp_async_wait` |
| S5 PDL, one CTA and a cluster | `rms_fp16_tpr8_check_pdl`, `rms_fp16_cluster2_check_pdl` | small | `missing_pdl_wait` |
| S6 schedule-dependent distribution | none: static grid | | |
| S7 benchmark per-CTA work | `large_rms_bf16_m32_h4096_xc_yc_pdl0`, `large_rms_bf16_m64_h8192_xc_yc_pdl0` (the benchmark rows at their real shape, 16 and 64 CTAs) | large | |
| pressure | none: the large frontiers are the benchmark rows at their real shape (heaviest per-CTA work and largest grid: M 64, H 8192), each under 2 s | | |
| launch loans | every frontier | small | `no_launch_take` |
| Thor paths (`thor_*`, cluster cap 8, leader-warp finalize) | none: sm_110a only | unreachable | |

- Changed `rms_fp16_tpr8_check` (and its PDL twin) from 16 to 19 rows: no frontier had a CTA with rows past M.
- Removed `gemma_bf16_vec2_check` (value-only: gemma, vector width 2; columns past H are `rms_fp16_strided_check`'s),
  `rms_fp16_cluster1_capacity_check` (the same synchronization as `gemma_bf16_sync_vec1`: direct loads, eight warps),
  `rms_fp16_strided_check_pdl` (PDL is `rms_fp16_tpr8_check_pdl`'s).
- Removed `large_gemma_bf16_m32_h4096_xc_yc_pdl0`, `large_gemma_bf16_m64_h8192_xc_yc_pdl0`: the same per-CTA work as
  the rmsnorm rows.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, take every value of every parameter and every pair of
  values of `dtype`, `variant`, both layouts, `enable_pdl` at least once (`covering`), 16 configurations (was 275: the
  whole matrix less the frontiers).
- Controls 3 -> 11: added the mbarrier-init fence, the expect-tx give, the final cluster barrier, the block-reduction
  `bar.sync`, the `cp.async` wait, the launch takes, the row and column store guards. Not added, represented by
  another of the same mechanism and situation: the setup cluster barrier (`no_final_cluster_barrier`), the closing
  `bar.sync` (`no_block_reduce_bar_sync`). `launch_dependents` has no control (removing it only delays the
  dependent launch); launch loans have no give control (the launch end returns every loan).

## Differences and known gaps

Marker erasure equals the pinned original for the single-CTA structural cases. Cluster cases record one approved
structural difference: separating the source's shared byte allocation from its mbarrier allocation while preserving
byte offsets, total storage, and emitted instructions. A helper factors the common
reciprocal-standard-deviation and final-rendezvous statements without reordering them. The mbarrier wait and
expect-transaction operations are emitted by the `Mbarrier` contract at their original sites.

The `enable_pdl=True` specialization launches with programmatic stream serialization; MK checks it for this kernel
alone (TIRx-harness tools/docs/megaverify/checker-design.md §3.17). Every thread executes `griddepcontrol.wait` before its first global access, so nothing is
declared launch-available. Two small frontiers (one CTA, a cluster of two) and a structural case cover
it; the GPU matrices cover both specializations; cost series stay `enable_pdl=False`. There is no repair of the
original.

The source launch extent is `ceildiv(runtime_M, rows)`. NumSim's analysis-capable checker path evaluates that
dynamic extent, but its non-analysis cost floor requires a constant launch. For `COST_CASES` only, `frontier.py`
binds the launch extent to the exactly equivalent `ceildiv(M, rows)` because every cost input passes
`runtime_M == M`; it leaves the kernel body, runtime argument, instructions, and all checker/GPU kernels unchanged.
