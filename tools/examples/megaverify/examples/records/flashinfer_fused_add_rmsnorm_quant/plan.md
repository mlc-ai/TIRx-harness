# FlashInfer fused-add RMSNorm FP8 quantization migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below. Its relative helper import is satisfied by the
byte-for-byte pinned `_tirx_lite_helpers.py` beside it (SHA-256
`f27e7924085a58b3503f52ebcc6aa2ca1a949716fe07af329b8195c23114bd15`). The two small relative shims resolve
the pinned package's shape and FP8 arithmetic helpers without changing the snapshot.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/norm/fused_add_rmsnorm_quant.py"
sha256 = "b6cd347810fd19e0d481d38b1d43c54917863d5a9dd929987cdacaa1a000683e"
```

The accepted source under `examples/flashinfer_fused_add_rmsnorm_quant` has the same arithmetic, reduction,
FP8 conversion, layouts, and instruction order before the pinned frontend migration. The pinned source changes
frontend conditionals, tensor annotations, launch construction, backend propagation, and rolls fragment loops
whose per-thread extent exceeds 512. The accepted decomposition is migrated onto that source.

## Computation and execution

Each source thread loads one input fragment and residual fragment, adds them in FP32, narrows the sum back into
the residual, and accumulates its square. The source reduces the sum of squares within one CTA or across a
1/2/4/8/16-CTA cluster, applies approximate reciprocal square root and the input-dtype weight, divides by the
runtime scale, clamps to the selected E4M3/E5M2 range, and stores FP8 output. Compact and explicit-int64 strided
ABIs, runtime rows, tails, synchronous/asynchronous staging, and rolled fragment loops remain unchanged.

## Decomposition

`load_scale(thread_item)` reads the one-element scale buffer and computes its reciprocal. `statistics(row_i32)`
takes the exact thread input, residual, weight, optional staged input/residual fragments, and single-CTA
reduction scratch. In a cluster, every source warp broadcasts one four-byte partial to every destination CTA;
the target-completed store gives that exact payload through `sums`. `reduce(block_x, warp)` takes its local
partials at the source mbarrier wait, reduces them, and closes with the source cluster rendezvous.
`normalize_quantize(row_i32)` takes the exact FP8 output fragments and performs the source normalization,
clamping, conversion, and stores. Register values flow by program order.

| Task | Item | Takes | Gives |
|---|---|---|---|
| `load_scale` | source thread | one shared read of `scale_buffer[0]` | the read share to launch after the source load |
| `statistics` | source row | independently named per-thread input reads, residual writes, weight reads, optional staged fragments; row-local reduction scratch | cluster partials through `sums`; other loans to launch after last access and closing rendezvous |
| `reduce` | flattened `(block_x, warp)` | the warp's local cluster partials through `sums` | each lane's partial fragments to launch after the final cluster rendezvous |
| `normalize_quantize` | source row | independently named per-thread FP8 output writes | output fragments to launch after final store |

| Boundary | Contract/resource | Giver → taker | Owned memory |
|---|---|---|---|
| launch | no instruction | launch ↔ all tasks | exact global fragments, staged fragments, and single-CTA scratch |
| `sums` | `Mbarrier`, source count-one word | `statistics` → `reduce` | each remote four-byte partial, then the complete local partial array |

The `sums` item is `block_x`; `at=(0, 0)` names the source's one physical barrier. The expect-transaction give
owns no bytes, and each `st.async` gives its real payload after issue with target completion. Invalid runtime
rows receive empty global slices. Launcher identities include the source thread, so equal weight/scale reads are
independent shares and mutable fragments return to the same threads. Large fragment sets use
`mk.permission.each`, the exact symbolic equivalent of the small tuples, preventing H-sized host expansion.

## Source synchronization classification

| Source construct | Classification |
|---|---|
| grid/cluster IDs, layout dispatch, row/column calculations | control |
| PDL wait and launch-dependents | residual launch scheduling |
| mbarrier init, init fence, initial cluster rendezvous | residual setup |
| `cp.async` commit/wait | task-internal staging by the same source thread |
| warp shuffles and single-CTA barriers | task-internal reduction |
| `st.async` broadcasts and expect-transaction arrival | `sums` target-completed gives |
| cluster mbarrier wait | `sums` take |
| final CTA/cluster rendezvous | closes statistics/reduce before normalization |
| scale/input/residual/weight/output, staging, scratch | exact launch takes/gives |

Merging statistics with reduce would erase the cluster handoff; merging normalization would erase the final
rendezvous. Splitting further would invent a source handoff. No marker adds an instruction.

## Frontiers

Each CTA (or cluster) owns `rows` rows once; the `sums` mbarrier is one-shot. Vector width, threads per row,
input and output dtypes and the scale change values and fragment shapes, not the synchronization.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: no ring; every barrier is used once per launch | | |
| S2 empty work | none: the grid is `ceil(M / rows)`, so every CTA has a valid row | | |
| S3 rows past M in the last CTA | `bf16_e4m3_full_strided_check` (19 rows, 4 per CTA), `fp16_e4m3_cluster2_check` (3 rows, 2 per cluster) | small | `store_past_rows` |
| S3 columns past H | `bf16_e4m3_full_strided_check` (H 500), `fp16_e4m3_sync_vec1_check` (H 16385) | small | `store_past_columns` |
| S4 cluster: `st.async` partials to every peer, `sums` mbarrier, cluster barriers | `fp16_e4m3_cluster2_check` | small | `missing_partial_target_give` (complete-tx arrival), `no_sums_expect_tx_give` (expect-tx arrive), `missing_sum_take` (mbarrier wait), `no_mbarrier_init_fence` (fence), `no_final_cluster_barrier` (cluster barrier) |
| S5 cluster size 2 / 4 / 8 / 16 | `fp16_e4m3_cluster2_check` / `bf16_e4m3_cluster4_check` / `fp16_e4m3_cluster8_check` / `bf16_e4m3_cluster16_check` | small | as S4 |
| S5 warps per row: one (shuffles only) / several (shared partials, `bar.sync`) | `fp16_e4m3_tpr8_check` / `fp16_e4m3_warp_reduce`, `fp16_e4m3_sync_vec1_check` | small | `no_block_reduce_bar_sync` |
| S5 input and residual staging: `cp.async` / direct loads | `fp16_e4m3_tpr8_check` / `fp16_e4m3_sync_vec1_check`, the clusters | small | `no_cp_async_wait` |
| S5 PDL, one CTA and a cluster | `fp16_e4m3_tpr8_check_pdl`, `fp16_e4m3_cluster2_check_pdl` | small | `missing_pdl_wait` |
| port declarations in rolled fragment loops (symbolic fragment sets) | `bf16_e4m3_cluster1_fallback_check` (one row; est. 15 s) | small | |
| S6 schedule-dependent distribution | none: static grid | | |
| S7 benchmark per-CTA work | `large_bf16_e4m3_m32_h4096_xc_rc_yc_pdl0_s1`, `large_bf16_e4m3_m64_h8192_xc_rc_yc_pdl0_s1` (the benchmark rows at their real shape) | large | |
| pressure | none: the large frontiers are the benchmark rows at their real shape (heaviest per-CTA work and largest grid: M 64, H 8192), each under 2 s | | |
| launch loans | every frontier | small | `missing_output_take` |

- Changed `bf16_e4m3_cluster1_fallback_check` from 3 rows to 1 (44 s, over the small limit; est. 15 s): its rolled
  loop is per CTA; several CTAs are the other frontiers'.
- Added `fp16_e4m3_cluster2_check_pdl`: PDL with a cluster.
- Removed `bf16_e4m3_vec2_check` and its PDL twin (value-only: bf16, vector width 2; columns past H are
  `bf16_e4m3_full_strided_check`'s), `fp16_e4m3_cluster16_large_check` (a cluster of 16 is
  `bf16_e4m3_cluster16_check`'s; one row per CTA instead of two changes no synchronization).
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, take every value of every parameter and every pair of
  values of `input_dtype`, `output_dtype`, the three layouts, `enable_pdl` at least once (`covering`), 18 configurations
  (was 1551: the whole matrix less the frontiers).
- Controls 5 -> 11: added the mbarrier-init fence, the expect-tx give, the final cluster barrier, the block-reduction
  `bar.sync`, the `cp.async` wait, the row and column store guards. Removed `missing_scale_take` (a launch take;
  represented by `missing_output_take`). Not added: the setup cluster barrier (`no_final_cluster_barrier`), the
  closing `bar.sync` (`no_block_reduce_bar_sync`). `launch_dependents` has no control (removing it only delays the
  dependent launch); launch loans have no give control (the launch end returns every loan).

## Differences and known gaps

Marker erasure must equal the pinned original for single-CTA cases. Cluster cases have the accepted structural
difference: the source shared-byte allocation is split at the mbarrier offset so the `Mbarrier` contract can name
its barrier allocation; byte offsets, total shared storage, emitted instructions, and order are unchanged.

The `enable_pdl=True` specialization launches with programmatic stream serialization; MK checks it for this
kernel alone (TIRx-harness tools/docs/megaverify/checker-design.md §3.17). Every thread executes `griddepcontrol.wait` before its first global access, so
nothing is declared launch-available. Two small frontiers, a structural case and the `missing_pdl_wait` control
cover it; the GPU matrices cover both specializations; cost series stay `enable_pdl=False`.

The launch grid is `ceildiv(runtime_M, rows)`. For cost only, the frontier binds it to the equivalent static
`ceildiv(M, rows)` required by NumSim's floor; every input passes `runtime_M=M`. No original defect or arithmetic
repair is currently known.
