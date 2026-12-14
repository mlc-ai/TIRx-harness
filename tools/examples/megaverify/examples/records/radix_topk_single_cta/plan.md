# Single-CTA radix top-k migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/topk/radix_topk_single_cta.py"
sha256 = "0c9a02cb2b7b792aa4d7fbf6720c8c92e0534c00681e87a82b155d92ec161b50"
```

Against the source the port was first written for, the kernel body is the
same after the API renames; only the kernel declaration (`device_entry`, `Tensor` parameters, no launch tags)
and the host's `backend_config` plumbing changed.

## Decomposition

The accepted port's tasks, one 1024-thread CTA per row: `copy_row` per element for rows no longer than k,
then `stage_keys`, `histogram` and `select_digit` per radix round, `count_selected` (deterministic),
`emit_selected` and `emit_ties` (non-deterministic). Each CTA-wide task ends with the source's CTA barrier and
returns its bytes to the launch; the next task's threads, the same threads, take them back.

One meeting changes. In page-table mode the row's indices are appended to `out_idx` by whichever thread wins
an atomic slot, and the remap then rewrites slot `i` on thread `i mod 1024`: a thread reads indices other
threads wrote. The Launcher is not synchronization, so the source's CTA barrier before the remap becomes the
`cta_join` link (`NamedBarrier`, rendezvous, spelled `bar_sync`): the last emission (`emit_selected`
deterministic, `emit_ties` otherwise) gives the indices to it, and one CTA-wide `remap_selected` task takes them
there, with the row's page-table entries from the launch. No barrier follows the remap, so the task keeps both
until the launch ends. The accepted port had a `remap_selected` task per element taking from the launch.
Deterministic emission ends with its own CTA barrier, so only the non-deterministic `emit_ties` needs the link;
both modes use it so that the remap takes from one place.

## Repair of the source

The source's non-deterministic collection (FlashInfer `RadixCollectIndices`, which this port follows) ends
with no CTA barrier after its tie loop, and the next row's staging (`LoadToSharedOrdered`) rewrites `s_ordered`
before its first barrier. A CTA with a second row (more rows than SMs) can overwrite a key a slower thread of
the previous row has yet to read. In basic and ragged mode the port adds that barrier at the end of
`emit_ties`, which becomes one CTA-wide task returning its bytes after it; in page-table mode the remap's
barrier already orders it, and `emit_ties` gives everything to `cta_join`, where `remap_selected` returns the
scratch to the launch.

The API changes are those of the multi-CTA migration: `tile` became `task`, `boundary` became `link`, link
contracts are in `mk.contracts`, and the lowercase control builders and value-first `reinterpret` are used.

## Frontiers

Each row is one CTA's (no cross-CTA data); the grid is persistent, `min(sms, rows)` CTAs stepping by the grid, so a
CTA with a second row reuses its shared memory (`s_ordered`, `s_hist`, `s_suffix`, `s_scalars`, `s_scan`) and the
`cta_join` barrier. `sms` (the SM count the launch plan reads, `TIRX_PREPARE_NUM_SMS` while the kernel is built)
puts every row on one CTA. The synchronization is `bar.sync`, the `cta_join` named barrier (page-table remap), warp
shuffles and the launch's takes and gives. The mode, the collection (deterministic or not) and the key width (four
or two radix rounds) change the tasks and barriers; the values, k and the vector width do not.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 a CTA's next row over the shared memory of its last (non-deterministic: after the tie collection; deterministic: after the collection's last barrier; page table: after the remap) | `basic_nondet`, `page_table_nondet_ties`, `page_table_det_mixed`, `ragged_nondet_mixed`, `ragged_det_ties` (sms 1, 3-4 rows), `basic_det_ties` (sms 2, 5 rows) | small | `source_cross_row_race` (repair), `no_barrier_after_det_emit`, `no_barrier_after_reset` (the per-row select state) |
| S2 rows no longer than k (copy path; mixed with selecting rows on one CTA), basic k = length, idle threads (128-element rows on 1024 threads) | `ragged_short_starts`, `page_table_det_mixed`, `ragged_nondet_mixed`, `basic_trivial`, every small frontier | small | `copy_past_k` |
| S3 ties at the k-th value (equal-to-pivot collection, deterministic scan of both counts); staging tails (row lengths 1-3 short of a vector) | `basic_nondet`, `basic_det_ties`, `page_table_nondet_ties`, `ragged_det_ties` (tails), `basic_bf16_det_ties` | small | `no_barrier_in_scan` |
| S4 cross-CTA | none: a row is one CTA's (the multi-CTA kernel is `radix_topk_multi_cta`) | unreachable | |
| S5 mode x collection: basic / page table (`cta_join` from the last emission) / ragged, each deterministic and not | `basic_nondet`, `basic_det_ties`; `page_table_nondet_ties`, `page_table_det_mixed`; `ragged_nondet_mixed`, `ragged_det_ties` | small | `remap_without_barrier` (named barrier; clean on the deterministic page table, whose emission ends in a barrier) |
| S5 16-bit keys (two radix rounds), deterministic and not | `basic_bf16_det_ties`, `ragged_f16_nondet` | small | `no_barrier_after_histogram` |
| S5 row starts, page-table row starts, row-to-batch (scalar addressing) | `page_table_starts_batch`, `ragged_short_starts` | small | |
| S6 the persistent grid stride | every row on one CTA (sms 1 frontiers); rows 0, 2, 4 / 1, 3 on two CTAs (`basic_det_ties`) | small | `grid_stride_overlap` |
| S7 benchmark per-CTA work: two maximum-length rows (256 rows on 148 CTAs) | `large_basic_nondet_maxchunk`, `large_page_table_det_maxchunk`, `large_bf16_ragged_nondet_maxchunk` (sms 1; est. under 2 s each: 2 of the 256 rows of `bench_basic_nondet_r256_l57592`, 33 s) | large | |
| pressure | `pressure_f32_basic_nondet_r256_maxchunk` (33 s), `pressure_f32_page_table_det_r256_maxchunk` (est. 35 s), `pressure_bf16_ragged_nondet_r256_maxchunk` (est. 60 s): the benchmark's maximum-length rows at 256 x 148 CTAs | pressure | |
| launch takes | every frontier | small | `no_launch_take` |
| deterministic collection with `eq_limit == 0` | none: the pivot is the k-th largest key, so fewer than k keys exceed it and `eq_limit = k - gt_count > 0` | unreachable | |
| PDL | none: the kernel has no `griddepcontrol` | | |

- Changed `basic_nondet`, `page_table_nondet_ties` (2 -> 3 rows), `page_table_det_mixed`, `ragged_nondet_mixed`
  (4 rows) to one CTA (sms 1), and `basic_det_ties` to 5 rows on two CTAs (sms 2): at the default 148 SMs each row
  had its own CTA and no shared memory was reused. `ragged_det_ties` is on one CTA with staging tails (3 rows).
- Removed `basic_nondet_persistent`, `ragged_nondet_persistent`, `page_table_nondet_persistent`,
  `basic_det_persistent` (150 rows on 148 CTAs, 12-14 s each: two CTAs with a second row): the sms 1 and 2
  frontiers reuse deeper at a fraction of the work.
- Changed the large frontiers from `bench_basic_nondet_r256_l57592`, `bench_page_table_det_r64_l32768` (the real
  grid) to the benchmark's per-CTA work on one CTA; the real grid is pressure.
- Warp shuffles are warp-internal and have no control; the staging tail is ordered by the staging barriers, with no
  sync of its own.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, take every value of every parameter and every pair of
  values of `dtype`, `mode`, `deterministic`, `row_starts`, `page_table_row_starts`, `row_to_batch`, `trivial` at least
  once (`covering`), 14 configurations (was none: the GPU cases were the frontiers).
- The GPU runs each frontier (and pressure case) with the checker's keys and row lengths (`gpu_inputs` overwrites
  the original's draws), so it runs the copy/select paths, ties and radix rounds MK checked.
- Controls 6 -> 9: added `no_barrier_after_det_emit` (S1, deterministic), `copy_past_k` (S2), `grid_stride_overlap`
  (S6), `no_launch_take`; kept the five, moved to the frontiers that trigger their situation (`no_barrier_after_reset`
  to `basic_nondet` only, `no_barrier_after_histogram` to `basic_bf16_det_ties`, `no_barrier_in_scan` to
  `ragged_det_ties`).
