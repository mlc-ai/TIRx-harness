# FlashInfer filtered top-k migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/topk/filtered_topk.py"
sha256 = "ec7e9ab5f8e29c6f58d134c1cfd1a45f7c2863a077bd17d0d8f212ffa2de9403"
```

## Kernels

`FilteredTopKUnifiedKernel`: one CTA of 1024 threads per row. A 256-bin coarse histogram over a lossy key, a
suffix scan for the threshold bin, compaction of that bin's candidates into a 128 KiB shared arena, byte-wise
refinement (or full-row fallback passes when a bin overflows the arena), and the collection of the selected
indices (racing back-fill, or a CUB-scan collector for deterministic and tie-broken modes), all through shared
memory, shared atomics and CTA barriers. The page-table and ragged modes transform indices on output (deferred to
the finalizer when deterministic). `FinalizeTopKIndicesKernel`: one CTA per row loads the selected indices,
block-radix-sorts them ascending (with values on Plain), and applies the deferred transform.

## Decomposition

| Task | Kernel | Item | Takes from the launch | Gives |
|---|---|---|---|---|
| `select_row` | unified | the row | its metadata (length, starts, batch, ragged offset); once read, R the row's input from its start, W its index and value outputs, W the shared arena (histograms, indices, scalars, scan scratch, candidates), R the batch's page row | nothing: its last stores have no barrier after them |
| `finalize_row` | finalizer | the row | W its indices (and values when sorted), W the sort's shared union and scan scratch, the row metadata; once the batch is read, R its page row | nothing |

There is no link: every handoff is inside one CTA and ordered by its barriers. The unified kernel and the
finalizer are separate launches; each frontier names one (`kernel`), and the finalizer's inputs are a unified
kernel's output (each row's selected local indices).

## Differences from the original

None: the program is the original with task markers.

## Frontiers

One CTA per row and no row loop; the finalizer is a separate, stream-ordered launch. All synchronization is inside
one CTA: `bar.sync` (the CTA barriers live in the shared helpers `filtered_topk_ops` and `block_radix_sort`; a
control there rebinds the program's helper entry to a copy of the helper with the barrier removed), shared atomics,
warp shuffles in the CUB-style scans, and the launch's takes. The rows reuse the shared arena within a row: the
suffix scan ping-pongs two histogram buffers over eight steps, the refine rounds two candidate buffers, the fallback
rebuilds the histogram each round.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ping-pong buffers within a row: the suffix scan's eight steps, the refine rounds' candidate buffers | every non-trivial frontier; `f32_plain_r2_l4096_k256` | small | `no_scan_step_barrier` |
| S2 rows no longer than k (trivial early-out); k resolved by the coarse pass (row 0 of k = 1) | `f32_rag_r2_l4096_k256_trivial`; `f32_plain_r2_l4096_k1` | small | `no_coarse_exit_barrier` |
| S3 ties at the pivot: racing back-fill, CUB-scan collectors (deterministic, tie breaks small / large); k = 2048 | `bf16_plain_r2_l4096_k128_tie_heavy`, `f32_plain_det_r2_l4096_k256`, `f32_plain_tsmall_r2_l4096_k256`, `f32_plain_tlarge_r2_l4096_k2048` | small | `no_raking_barrier` |
| S4 cross-CTA | none: a row is one CTA's | unreachable | |
| S5 overflow fallbacks (the candidate arena full): fp32 four rebuild rounds, 16-bit re-histogram | `f32_plain_r1_l131072_k256_quantized`; `bf16_plain_r2_l4096_k128_tie_heavy` | small | `no_fallback_round_barrier`, `no_16bit_rehist_barrier` |
| S5 dtype, mode (page table with row starts, page-table row starts, row-to-batch; ragged), DSA graph-safe | `f16_plain_r2_l2048_k512`, `f32_pt_r4_l4096_k256_rs_pts_r2b`, `f32_pt_det_r2_l4096_k256`, `f32_rag_r2_l4096_k256`, `f32_plain_r2_l4096_k256_dsa` | small | `no_candidate_arena` (the arena's take) |
| S5 the finalizer: sorting keys and values, keys only, the transform only | `finalize_f32_plain_det_r2_l4096_k256`, `finalize_f16_plain_det_r2_l4096_k512`, `finalize_f32_rag_det_r2_l4096_k256`, `finalize_f32_pt_tsmall_r4_l4096_k256_r2b` | small | `no_sort_exchange_barrier`, `sorted_values_read_only` |
| S6 schedule | none: CTA r takes row r | unreachable | |
| S7 benchmark per-CTA work: one row of 524288 (deterministic); rows of 65536 with k = 2048 | `large_f32_plain_det_r1_l524288_k256` (est. 9 s: 4 x the quantized 131072 row), `large_f32_plain_r16_l65536_k2048` (1 s) | large | |
| pressure | `pressure_f32_plain_r256_l8192_k256` (256 CTAs, 9 s), `pressure_f32_plain_det_r2_l524288_k256_endbit` (est. 18 s), `pressure_f16_plain_r2_l131072_k256_tie_heavy` (est. 5 s) | pressure | |
| PDL | none: neither kernel has `griddepcontrol` | | |

- Moved `large_f32_plain_r256_l8192_k256` (the benchmark's largest grid, 9 s) to pressure as
  `pressure_f32_plain_r256_l8192_k256`; added the large `large_f32_plain_det_r1_l524288_k256` (the benchmark's
  heaviest row on its CTA) and the pressure frontiers.
- Warp shuffles are warp-internal and have no control.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, take every value of every parameter and every pair of
  values of `dtype`, `mode`, `deterministic`, `tie_break`, `dsa_graph_safe`, `row_starts`, `page_table_row_starts`,
  `row_to_batch`, `trivial`, `pattern` at least once (`covering`), 22 configurations (was none: the GPU cases were the
  frontiers).
- The GPU runs each main-kernel frontier (and pressure case) with the checker's scores (`gpu_inputs` overwrites the
  original's draws). On the GPU every frontier runs the dispatcher's pipeline for its configuration (the main
  kernel, then the finalizer when the dispatcher issues one): the checked kernel's build is the same, and the
  other launch adds only stream order. A `finalize_*` frontier's finalizer reads the main kernel's output instead
  of the checker's permutation prefix; its synchronization does not depend on that input.
- Controls 2 -> 8: added a CTA barrier for each situation (`no_scan_step_barrier`, `no_coarse_exit_barrier`,
  `no_raking_barrier`, `no_fallback_round_barrier`, `no_16bit_rehist_barrier`, `no_sort_exchange_barrier`). The
  controls are `Fault`s now (they were a hand-written `fault_kernel`).
