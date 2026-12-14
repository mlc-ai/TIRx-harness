# Multi-CTA radix top-k migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/topk/radix_topk_multi_cta.py"
sha256 = "ff7e65740b7ff3684a16a9b4f4cf2dbba7da126fa9d4aa25522cae7a8841b360"
```

## Decomposition

The decomposition is the accepted one in `examples/radix_topk_multi_cta/plan.md`: the same tasks, the same
`Counter` link on the source's arrival word, and the same permissions at each meeting. This migration changes
only the API:

- `tile` became `task`, `boundary` became `link`, and the link contracts moved to `mk.contracts`;
- the kernel declares `device_entry(LaunchConfig(...))` with `Tensor` parameters;
- the lowercase control builders and value-first `cast`/`reinterpret` are used.

## Equivalence with the accepted port

For the three checker frontiers, the CUDA lines that differ between the original and the port are the same
under the old and the new toolchain, after normalizing variable names.

## Frontiers

A row is one group's: `ctas` CTAs, each a chunk of the row; the groups (`min(sms // ctas, rows)`) loop over the
rows. The group meets through the `Counter` on its arrival word (thread 0's release-add and poll, fanned out by the
two CTA barriers around `phase += 1`, or the `cta_join` named barrier): at a row's entry, after each radix round's
histogram (merged by global atomics into a three-slot ring of generations, CTA 0 zeroing the next), at the
collection (non-deterministic: the output counter; deterministic: the per-CTA count cells), before the page-table
remap, and at the exit, whose last arriver clears the workspace. `sms` (`TIRX_PREPARE_NUM_SMS` while the kernel is
built) puts the rows on one or two groups; the checker runs on as many SMs (every group resident).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 the histogram ring: 8 and 12 generations on three slots; a group's next row over its CTAs' shared memory | `page_table_det` (one group, 2 rows), `basic_nondet` (group 0: 3 rows), `ragged_mixed` (one group, copy and select rows alternating), `basic_f16_det` (two rounds a row) | small | `ring_slot_zeroed_early`, `no_barrier_after_equal` (repair) |
| S2 rows no longer than k (copied by CTA 0), basic k = length (copy only, exit meeting only), empty chunks (CTAs past a short row) | `ragged_mixed`, `basic_det_trivial`, `ragged_nondet_empty_chunk` | small | `every_cta_copies_ragged_short_row` (repair), `chunk_past_row`, `no_cleanup_take` (repair, on `basic_det_trivial` too) |
| S3 partial chunks (a row shorter than its CTAs' chunks); ties at the k-th value (the ramp keys repeat in 16 bits) | `ragged_nondet_empty_chunk`, `basic_f16_det` | small | `chunk_past_row` |
| S4 the group meetings (Counter), the merged histograms and counters, the remap slices, the last arriver's cleanup | every frontier; two groups: `basic_nondet`, `ragged_nondet_empty_chunk`, `page_table_nondet_starts_batch`; ten CTAs a group: `large_basic_nondet_l524288` | small, large | `early_meeting_poll`, `no_meeting_barriers`, `no_barrier_before_det_end_row`, `no_barrier_after_equal` (page table), `no_cleanup_take` |
| S5 mode x collection: basic / page table (remap meeting) / ragged, deterministic (counts meeting, `cta_join`) and not (output counter) | `basic_nondet`, `basic_f16_det`, `basic_det_trivial`; `page_table_det`, `page_table_nondet_starts_batch`; `ragged_mixed`, `ragged_nondet_empty_chunk` | small | `no_barrier_before_det_end_row`, `no_barrier_after_equal` |
| S5 16-bit keys (two rounds a row, the ring's phase per row) | `basic_f16_det` | small | `ring_slot_zeroed_early` |
| S5 group size 2 / 3 / 10 | every small frontier / `ragged_nondet_empty_chunk` / `large_basic_nondet_l524288` | small, large | |
| S5 row starts, page-table row starts, row-to-batch | `ragged_mixed`, `page_table_nondet_starts_batch` | small | |
| S6 the row loop over the groups | one group takes every row (`page_table_det`, `ragged_mixed`, `basic_f16_det`); two groups, 3 and 2 rows (`basic_nondet`) | small | `group_stride_overlap` |
| S7 benchmark per-group work: two rows of 2-CTA groups (148 rows on 74 groups); one 10-CTA row | the one-group small frontiers; `large_basic_nondet_l524288` (est. 10 s) | small, large | |
| pressure | `pressure_f32_basic_nondet_r148`, `pressure_f32_page_table_det_r148` (est. 130 s each), `pressure_bf16_ragged_nondet_r148` (est. 260 s): 148 rows on 74 groups | pressure | |
| launch takes | every frontier | small | `no_launch_take` |
| workspace reuse across launches (`reuse_workspace`) | none: a second launch on the same workspace is host-side; the checker runs one launch (its exit cleanup is checked) | unreachable | |
| PDL | none: the kernel has no `griddepcontrol` | | |

- Changed `page_table_det` (1 -> 2 rows) and `ragged_mixed` (3 -> 4 rows) to one group (sms 2) and `basic_nondet`
  (1 -> 5 rows) to two groups (sms 4): at 148 SMs every row had its own group, so no group took a second row and
  the ring turned at most once. Removed `basic_nondet_rows2` (two groups, one row each).
- Added `ragged_nondet_empty_chunk` (the original's `short_rows`: empty and partial chunks, three CTAs a group),
  `page_table_nondet_starts_batch` (pointer branches; page table without determinism), `basic_f16_det` (no
  frontier had 16-bit keys or a deterministic basic row), `basic_det_trivial` (k = length), the large
  `large_basic_nondet_l524288` (the widest group) and the pressure frontiers.
- Real-budget backstop: the three `*_r148` pressure frontiers, already the benchmark rows (`f32_basic_r148_l57596`,
  `f32_pt_det_r148_l55468`, `bf16_rag_r148_l115192`) on 148 SMs without `sms` (74 groups, 148 CTAs). Their `ctas` 2
  is no budget knob: it picks the row length, from which the launch plan derives two CTAs a group.
- The checker runs on the SM count the launch plan assumed (`num_sm` was 2: a three-CTA group would have waited
  for a CTA that never started).
- Warp shuffles are warp-internal and have no control.
- `gpu_only`: the original's `CONFIGS` that run on the GPU (less the 12 misaligned ones) and, with the frontiers,
  take every value of every parameter and every pair of values of `dtype`, `mode`, `deterministic`, `row_starts`,
  `page_table_row_starts`, `row_to_batch`, `trivial`, `short_rows`, `reuse_workspace` at least once (`covering`),
  29 configurations (was none: the GPU cases were the frontiers).
- The GPU runs each frontier (and pressure case) with the checker's keys and row lengths (`gpu_inputs` overwrites
  the original's draws), so it runs the copy rows of `ragged_mixed`, the ties, radix rounds and output-counter
  claims MK checked.
- Controls 5 -> 10: added `early_meeting_poll` (S4), `ring_slot_zeroed_early` (S1), `no_barrier_before_det_end_row`
  (S5), `chunk_past_row` (S2, S3), `group_stride_overlap` (S6), `no_launch_take`; removed `one_meeting_barrier`
  (one of the two barriers around a meeting, expected clean; `no_meeting_barriers` stands for the meeting's
  barriers). The controls are `Fault`s now (they were a hand-written `fault_kernel`).
