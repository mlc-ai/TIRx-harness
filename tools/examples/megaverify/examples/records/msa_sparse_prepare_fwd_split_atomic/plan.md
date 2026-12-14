# MSA sparse-attention forward split-slot preparation migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/msa/sparse_prepare_fwd_split_atomic.py"
sha256 = "d3d6a81340a8b27321ccb19ab4cbd56ba6f8909ddb6891c095b15bea4186460b"
```

## Kernel

One 256-thread CTA per work item of the flat schedule; CTAs past `work_count` exit at once. Every thread reads the
item's head; thread 0 reads the rest of the item and the row's CSR base, and stores the row's first edge, edge count
and batch to `srow`; after `bar.sync 0` every thread reads `srow`. The threads stride over the row's edges: for an
edge with a valid query index, an atomic on `split_counts[q_abs, head]` returns the edge's slot, and the edge's
`k2q_qsplit_indices` entry gets the query index with the slot (when the slot is below `topk`).

## Decomposition

| Task | Item | Takes from the launch | Links |
|---|---|---|---|
| `split` | the CTA (work item) | `work_count`; the item's head (thread 0: all five fields); thread 0: `srow` and the row's CSR base; ADD `split_counts`; once the row is known: R its q indices, W its split entries, R the batch's `cu_seqlens_q` | none: thread 0 writes `srow` and every thread reads it after the source's `bar.sync 0`, a barrier inside the Task |

Different work items cover disjoint edges (a row's chunks), so each CTA's split entries are its own; the threads of
one CTA write different edges (a stride of 256).

## Differences from the original

None: the program is the original with task markers.

## Frontiers

The kernel is not persistent: a CTA owns one work item, `srow` is written once and read once (one `bar.sync 0`).
Across CTAs the split counters are atomics: each valid edge's `atom.add` returns its slot.
The GPU runs each frontier's checker inputs (edges, work list, `work_count`, the grid `work_capacity`).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring reuse | none: one publication a CTA, no rings | | |
| S2 tail CTAs past `work_count` (every frontier: two spare CTAs), invalid (-1) query indices, degrees above `topk` (stores skipped) | every frontier; `over_topk_invalid` | small | none: the early-out precedes every shared access and the barrier, the guards skip stores only |
| S3 rows of more edges than threads (threads loop, the last stride partial) | `long_rows` (three rows of 300 edges, an item each: threads 0-43 run a second stride) | small | `no_edge_take` |
| the row publication (thread 0's `srow`, `bar.sync 0`) | every frontier | small | `no_publish_wait` |
| S4 the split counters across CTAs (two heads, ragged batches) | `uniform_b2_h2`, `varlen_b3` | small | `no_counter_take` |
| S5 configuration | none changes the synchronization | | |
| S6 schedule-dependent distribution | none: a CTA per work item, the item count read at run time (the tail CTAs, S2) | | |
| S7 the benchmark's largest prefill (1024 rows, four items a row) | `large_prefill_b1_k131072_h1` (9.7 s recorded) | large | |
| pressure | `pressure_decode_b128_k65536_h4` (the largest grid, about 262144 work items; est. 400 s, MK / floor 1.5 on the cost cases) | pressure | |
| PDL | none: no `griddepcontrol` | | |

- Frontiers unchanged; added the pressure frontier. `long_rows` was 256 keys and 1200 queries: a batch's queries
  are at most its keys, so its rows had 256 edges, one stride of the 256 threads (no loop); now 384 keys and 300
  queries.
- `gpu_only`: `covering` over `CONFIGS` (no parameter changes the synchronization, so no pairs) chooses
  `tiny_b2_k384_uneven`, `sparse_b4_k2048_h1_topk1`.
- Controls 2 -> 3: added `no_counter_take` (S4); `no_edge_take` moved from `varlen_b3` to `long_rows` (S3).
- Cost: 64, 128 and 256 rows at two kv heads.
