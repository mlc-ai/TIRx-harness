# FlashInfer clustered exact top-k migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/topk/fast_topk_clusters.py"
sha256 = "3ad0c1f6414cf1900b782bfe61a9ce0f5394beb47805f43f8a9f8248ae5222fe"
```

## Kernel

One row per cluster of `nc` CTAs (1, 2, 4 or 8), 1024 threads per CTA. Each CTA histograms its slice of the row
into shared memory and chooses the threshold bin from the cluster-wide sum: between `barrier.cluster` arrive and
wait, it reads its peers' histograms through `mapa` and `ld.shared::cluster`. Candidates in the threshold bin go to
a double-buffered shared cache that spills to the CTA's global ring, and are re-classified one byte per round (four
rounds for 32-bit keys, two for 16-bit). At the end each CTA adds its count into rank 0's cursor with
`atom.shared::cluster`, between two cluster barriers, and writes its results at the returned offset. With `nc = 1` the
cluster barriers are not emitted.

## Decomposition

| Task | Instance | Takes / gives |
|---|---|---|
| `row` | the row's cluster (`nc > 1`) or CTA | from the launch: the row's logits (R) and outputs, its length and page table or offset (R), each CTA's overflow ring and shared buffers |

One Task per row, the source's unit of work. With `nc > 1` the Task is cluster-scoped, so the peers' DSMEM reads and
atomics are accesses of the same instance. They are ordered by the source's own `barrier.cluster` arrive/wait, inside
the Task. The Task never gives its memory back: nothing reads it after the row.

## Differences from the original

One change. Each refinement round's thread 0 resets the bank counter `num_cached_count[phase]` at the round's start.
The previous round read that counter in every thread. With `nc > 1` the cluster barrier at the round's start orders
those reads; with `nc = 1` nothing does, so thread 0 may reset it while another warp is still reading it (upstream
Racecheck reports the race on the original). For `nc = 1` and the rounds after the first, the port adds `__syncthreads()`
where the cluster wait stands.

## MK changes

Peer shared-memory lifetime (PTX 9.3 §2.2.2): a synchronous access to another CTA's
shared memory must come after a synchronization of that CTA has been observed (its memory exists). A release after the
access must also be ordered before a synchronization of that CTA (it has not exited). Without the closing cluster
barrier of the cursor exchange, rank 0 could exit while a peer's atomic is in flight (fault `no_exit_barrier`).

## Frontiers

A row is one cluster's (`nc` = 1, 2, 4 or 8 CTAs, from the batch and the row length), one row per CTA or cluster
and no row loop. The synchronization is `bar.sync`, the cluster barrier (split arrive/wait between the rounds; the
histogram publication; the cursor exchange and its closing barrier), DSMEM reads and rank 0's `atom.shared::cluster`
counters, warp shuffles and `bar.warp.sync` in the threshold scan, and the launch's take. The rounds reuse the
ping-pong histogram banks, candidate caches and bank counters (four rounds for 32-bit keys, two for 16-bit).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 the ping-pong banks over four rounds: one CTA (the round barrier the port adds), a cluster (arrive after the round's last read) | `f32_all_equal_spill_nc1`, `f32_ragged_neg`; `f32_tie_heavy_nc8`, `f32_plain_nc8` | small | `no_round_barrier` (repair), `early_round_arrive` |
| S2 rows no longer than k: trivial rows beside worker rows in one launch, split over a cluster's CTAs | `bf16_page_table_rowvar_nc8`, `f32_plain_i64_trivial` | small | `trivial_cta_overlap` |
| S3 the candidate cache full (spill to the overflow ring); ties rationed on rank 0's counter in the last round; a scalar tail (row of 4098) | `f32_all_equal_spill_nc1`; `f32_tie_heavy_nc8`; `bf16_page_table_rowvar_nc8` | small | `short_ring` |
| S4 the cluster: peer histograms through DSMEM, rank 0's tie counter and output cursor, the exit after the peers' atomics | `f32_plain_nc8`, `f32_tie_heavy_nc8`, `bf16_page_table_rowvar_nc8` (8 CTAs), `f32_ragged_nc4` (4), `large_f32_b128_l65536_k1024` (2) | small, large | `no_cursor_barrier`, `no_exit_barrier`, `no_publish_barrier` |
| S5 cluster width 1 / 2 / 4 / 8 | `f16_plain_nc1`, `f32_all_equal_spill_nc1`, `f32_ragged_neg`, `f32_plain_i64_trivial` / `large_f32_b128_l65536_k1024` / `f32_ragged_nc4` / `f32_plain_nc8`, `f32_tie_heavy_nc8`, `bf16_page_table_rowvar_nc8` | small, large | `no_publish_barrier` (4) |
| S5 mode (plain / page table / ragged), 16-bit keys (two rounds), int64 indices | `f32_plain_nc8`, `bf16_page_table_rowvar_nc8`, `f32_ragged_nc4`, `f32_ragged_neg`; `f16_plain_nc1`; `f32_plain_i64_trivial` | small | |
| S6 schedule | none: CTA c takes row c / nc, fixed by the launch | unreachable | |
| S7 benchmark per-CTA work: 2048 elements a CTA (the base shape); 32768 (the heaviest rows) | `large_f32_b16_l16384_k256` (2 s), `large_f32_b128_l65536_k1024` (est. 70 s: 32 x the base shape's elements) | large | |
| pressure | `pressure_f32_plain_b200_l65536_k1024` (400 CTAs, est. 110 s), `pressure_bf16_rag_b300_l16384_k256` (300 CTAs, est. 40 s), `pressure_bf16_plain_b64_l65536_k1024` (four-CTA clusters, est. 35 s) | pressure | |
| launch take | every frontier | small | `no_shared` |
| the overflow ring full (candidates dropped) | none: a CTA's ring holds `seq_len / nc` pairs a phase, as many as its elements | unreachable | |
| PDL | none: the kernel has no `griddepcontrol` | | |

- Changed `bf16_page_table_rowvar` to `bf16_page_table_rowvar_nc8` (row length 4096 -> 8196): at 4096 the row is a
  one-CTA row, so no trivial row was split over a cluster; 8196 also gives the middle row (4098) a scalar tail.
- Added `f32_ragged_nc4` (no frontier had four-CTA clusters or a ragged cluster row), the large
  `large_f32_b128_l65536_k1024` (two-CTA clusters, the benchmark's heaviest per-CTA work) and the pressure frontiers.
- Warp shuffles and the scan's `bar.warp.sync` are warp-internal and have no control.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, take every value of every parameter and every pair of
  values of `dtype`, `mode`, `idx_dtype`, `pattern` at least once (`covering`), 8 configurations (was none: the GPU
  cases were the frontiers).
- The GPU runs each frontier (and pressure case) with the checker's logits (`gpu_inputs` overwrites the original's
  draws), so it runs the candidate counts, spills and atomics MK checked.
- Controls 5 -> 8: added `early_round_arrive` (S1, cluster), `trivial_cta_overlap` (S2), `no_publish_barrier` (S4,
  four-CTA clusters).
