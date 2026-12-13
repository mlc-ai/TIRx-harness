# MSA sparse-attention flat-schedule preparation migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/msa/sparse_prepare_flat_schedule.py"
sha256 = "5cefb37c45e2c25d918c8ef6be55d5b1261362586237a0dc8e5e6126a320f74b"
```

## Kernel

One warp per `(CSR row, kv head)`. Lane 0 reads the row's two CSR bounds, decodes the row's `(batch, kv block)`
by scanning `cu_seqlens_k`, and splits the row into `ceil(count / target)` chunks; the lanes receive lane 0's values
through shuffles (registers only). Each lane then takes chunks `lane, lane + 32, ...`: it reserves a slot with a
relaxed device-scope `atom.add` on `work_count` and stores the six-field work item to that slot of
`scheduler_metadata` (when the slot is below the capacity).

## Decomposition

| Task | Item | Takes from the launch |
|---|---|---|
| `schedule` | the thread | lane 0 of a warp with a row: R its two CSR bounds and R `cu_seqlens_k`; every thread: ADD `work_count`, APPEND `scheduler_metadata` |

Each slot is the value its atomic returned, so no two threads store to the same slot: the table is an APPEND share.

## Differences from the original

None: the program is the original with task markers.

## Frontiers

The kernel's only synchronization is the work counter: each thread's relaxed `atom.add` reserves its slot of the
table (an APPEND share); lane 0's decode reaches the other lanes through shuffles (registers only). No rings, no
barriers, no reuse; each warp owns one row.
The GPU runs each frontier's checker inputs (CSR fanout drawn up to `max_count`, `target`, capacity).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring reuse | none: no rings or barriers | | |
| S2 rows with no fanout (emit nothing), grid-tail warps without a row | `sparse_b3_h3` | small | `no_tail_guard` |
| S3 the row's CSR bounds; rows of more than 32 chunks (lanes loop), the last chunk short | `varlen_b5_h1`, `long_rows_b1` | small | `short_bounds` |
| S4 the work counter across CTAs (slots reserved by `atom.add`, the table filled at them) | every frontier; `uniform_b2_h2_split` (up to three slots a row) | small | `no_table` |
| S5 configuration | none changes the synchronization (target, kv heads, varlen change values) | | |
| S6 schedule-dependent distribution | the slot order is atomic-arrival order; nothing in the kernel reads a slot | | |
| S7 the benchmark's largest prefill (1024 rows, 600-reference sink rows) | `large_prefill_b1_k131072_h1` (4.7 s recorded) | large | |
| pressure | `pressure_decode_b128_k65536_h4` (the largest grid, 65536 CTAs; est. 160 s: 256 x the 1024-row cost case) | pressure | |
| PDL | none: no `griddepcontrol` | | |

- Frontiers unchanged; added the pressure frontier.
- `gpu_only`: `covering` over `CONFIGS` (no parameter changes the synchronization, so no pairs) chooses
  `tiny_b2_k384_uneven`, `sparse_b4_k2048_h1_topk1`.
- Controls 2 -> 3: added `no_tail_guard` (S2). The shuffles are register exchanges inside a warp: no control.
- Cost: 256, 512 and 1024 rows at two kv heads.
