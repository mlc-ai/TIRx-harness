# cuDNN SM100 blk64 block-sparse attention forward migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the forward kernel below. The public entry
(`block_sparse_attention_forward_sm100_blk64.py`) only prepares data and calls the package's `kernel.get_kernel`:
this forward kernel, followed by `kernel.make_combine_kernel` when `kv_splits > 1`. The program ports both; the
combine kernel's source is pinned by its hash below and read from the installed package at the same commit.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/bsa/_block_sparse_attention_forward_sm100_blk64/source_kernel.py"
sha256 = "7bcd0df9978e557dbb4a9299a925529b074141e03398e4f80a58518ff24f3a2f"
```

```toml
[provenance.combine]
source = "tirx_kernels/ported/cudnn/bsa/_block_sparse_attention_forward_sm100_blk64/kernel.py"
sha256 = "4431508e7fb4abaae53414290bb1a43dce4f56eaaae4b8f61da2ab63bc4a8526"
```

The legacy port (since removed) annotated an older copy whose kernel body differs
after the API renames: its `exchange` and `o_smem` started 20480 bytes into `kv_smem`, the current ones at its start.
The program is ported from the current source.

## Kernel

### Forward

One CTA of 16 warps per work item `(64-query block, head, batch[, split])`. Without CLC the grid is the work and a CTA
runs one item; with CLC (`use_clc`, singleton clusters, never with splits) a CTA that finishes claims further items
with `try_cancel`. An item visits its `raw_count` sparse 64-key blocks in groups of four, from the last group to the
first; `n_iter = ((raw_count + 7) & -8) / 4` groups (even, at least 2 when the item has work).

Warp 14 TMA-loads the item's Q block (`q_full`/`q_empty`, one 16 KiB buffer) and `2 n_iter` K or V groups (four
blocks, 64 KiB) through a ring of three stages (`kv_full` armed with `arrive.expect_tx`, `kv_empty` by
`tcgen05.commit`), in the order K, K, then V and K alternately, then V, V. Warp 12 allocates 512 TMEM columns and
issues QK into two score stages (64 x 256, `.ws`) and PV into two output accumulators. Softmax warps 0-3 and 4-7
each own one score stage: they load S, mask the block tails, write P back into TMEM, and pass the rescale factor,
and at the end the row sum and maximum, to correction warps 8-11 through `stats_smem` and named barriers
`3 + stage * 4 + warp` (64 threads). The correction warps rescale the accumulators; at the end of the item each
combines its two accumulators into the `exchange` buffer, partner warps (`w`, `w ^ 2`) exchange row statistics
through `pair_smem` and `reduce_bar`, and warps 8-9 sum the two halves into `o_smem` and write the LSE. Warp 13
stores `o_smem` with TMA. Warp 15 issues the CLC requests. Between CLC items every thread passes `bar.sync 0` and
reads the CLC response.

`exchange` (64 KiB) is KV stage 0 and `o_smem` (the first 16 KiB of stage 1, or 32 KiB with the fp32 split output)
lies in KV stage 1: the end of each item reuses the K/V ring.

### Combine

With `kv_splits > 1` the forward writes fp32 partial outputs and LSEs per split, and a second kernel (4 warps per
16-row tile and 64-column half) `cp.async`-loads the tile's partial LSEs and the first three splits' partial outputs,
reduces the weights after `wait_group 3` and `bar.sync 0`, writes the LSE, and after a second `bar.sync 0` walks the
live splits through a four-stage `cp.async` ring.

## Decomposition

### Forward

No link has its giver and its taker in one instance (decomposition.md §1.3). The Tiles are per CTA, over all its
work items, except warp 15's.

| Task | Warps | Instance |
|---|---|---|
| `load` | 14 | one per CTA |
| `correction` | 8-11 | one per CTA |
| `epilogue` | 13 | one per CTA |
| `mma` | 12 | one per CTA |
| `softmax` | 0-3, 4-7 | one per CTA and score stage |
| `clc_request`, `clc_read` | 15 | one per CTA and round each, alternately (CLC only) |

The alias region (below) moves between the load, correction and epilogue Tasks by links; between items with CLC
it goes to the load warp at `bar 0` (change 6). The partner reduction (`pair_smem`, `exchange`) stays inside
`correction`, its rendezvous on named barriers (change 7). Warp 15 both
writes the CLC response (`clc_full`) and reads it, so it alternates two Tiles, numbered by its round `rnd` (a counter
only the markers read).

TMEM is allocated, published (`bar.sync 2`) and deallocated by Residual code before and after the roles' Tiles, as
in `flash_attention4`; each Tile takes the columns it first uses from the launch.

| Link | Contract | Giver -> taker | Memory |
|---|---|---|---|
| `q_full`, `kv_full` | Mbarrier, target (TMA, armed with `tx`) | load -> MMA | the Q buffer, the stage |
| `q_empty`, `kv_empty` | Mbarrier, tcgen05 commit; init gives | MMA -> load | the Q buffer, the stage (less its alias part after an item's last three releases) |
| `score_full` (`spo_full`) | Mbarrier, tcgen05 commit | MMA -> softmax | the score stage `S[s]`, with `O[s]` once a PV preceded the QK (the commit covers it) |
| `p_first` (`spo_empty`) | Mbarrier, 256 thread arrivals | softmax, correction -> MMA | P's first fragment (softmax, after its store), `O[s]` (correction: its first arrivals, after a rescale, at an item's end) |
| `p_last` (`plast_full`) | Mbarrier, 4 arrivals | softmax -> MMA | the rest of `S[s]` (all of P written, the score loads complete) |
| `stats` (named barriers `3 + 4 s + w`) | NamedBarrier, 64 threads, arrive / sync | softmax warp -> correction warp | the warp's rows of the statistics cells, with `O[s]` when the score commit carried it |
| `stats_free` (`stats_empty`) | Mbarrier, 128 arrivals; init gives | correction -> softmax | the statistics cells |
| `output_full` (`oacc_full`) | Mbarrier, tcgen05 commit | MMA -> correction | `O[s]`; stage 1 also the alias region |
| `clc_full` | Mbarrier `remote=0`, target (`try_cancel`, 16 bytes) | `clc_request` -> every reader | the response (W, read as R) |
| `clc_empty` | Mbarrier `remote=0`, every thread arrives; init give | the readers -> `clc_request` | the response |
| `staged` / `staged_free` (`oepi_full` / `oepi_empty`) | Mbarrier, 128 / 32 arrivals; init give | correction -> epilogue -> correction | `o_smem`'s part of the alias region / none |
| `boundary` (bar 0, CLC) | NamedBarrier, 512 threads | correction, epilogue (`bar.arrive`) -> load (`bar.sync`) | the alias region: `exchange`'s part from the correction warps, `o_smem`'s from the epilogue |
| `alias_pass` (empty items) | Mbarrier, 32 arrivals | load -> correction | the alias region, for an item without work |

**The alias region.** `exchange` and `o_smem` cover `kv_smem[0 : 32768 + o]` (`o` = 8192 elements, 16384 with the
fp32 output): all of stage 0 and the first `o` elements of stage 1. An item's first three loads touch each stage once
and its last three releases release each stage once.

- `load` takes the region from the launch at its start. `kv_empty`'s init gives, and the MMA's last three releases
  of an item (release ordinal `>= 2 n_iter - 3`), carry the stage less its alias part; the load warp's first three
  `kv_empty` takes of an item take that, and its hold of the alias part completes the stage it gives to `kv_full`.
- The MMA gives the region back with the item's last accumulator commit (`oacc_full[1]`); the correction warps take
  it with their wait. For an item without work the load warp gives it to them on `alias_pass` instead.
- The correction warps give `o_smem`'s part to the epilogue on `oepi_full`; with CLC both give their parts to the load
  warp at the next item's `bar 0`.

**TMEM.** `S[s]` is columns `[128 s, 128 s + 128)`, P its first 64 columns (the first fragment its first 16),
`O[s]` columns `[256 + 128 s, 384 + 128 s)`, each in four lane quarters (one per warp of a role). The MMA takes both
score stages from the launch. `correction` takes both accumulators from the launch and gives them on `spo_empty` (the
correction warps' first arrivals); afterwards `O[s]` goes MMA -> (`spo_full`) softmax -> (`stats`) correction ->
(`spo_empty`) MMA, and at an item's end MMA -> (`oacc_full`) correction -> (`spo_empty`) MMA.

Barrier initialization stays outside every Tile.

### Combine

| Task | Item | Takes from the launch |
|---|---|---|
| `combine` | the CTA | R the partial outputs and LSEs, W the shared arena, each thread's two output fragments and, for a stats thread of the first column half, its row's LSE |

The CTA's `cp.async` groups and CTA barriers stay inside the Task.

## Differences from the original

The links spell the source's own waits, arrives and commits: the linked barriers' takes wait with the source's
`mbarrier_wait(bar, phase)` (`_wait_directly`). The combine kernel is the original with task markers. Seven changes
in the forward:

1. **Warp 15's round counter.** Warp 15 counts its CLC rounds in `rnd` for its Tiles' items; only the markers read
   it.

2. **Arming order.** The load warp arms `q_full` and `kv_full`, and warp 15 arms `clc_full` (lane 0), before the
   copies or the `try_cancel`; a target give publishes the copies issued before it, so the program arms after them
   (inside the electing branch). The phase still completes only when both the arrival and the bytes have landed (the
   tx-count may go below zero meanwhile: its range is -(2^20 - 1) .. 2^20 - 1, PTX 9.3 9.7.14.16.3).
3. **TMEM fences after a wait.** PTX 9.3 9.7.17.6.4: after the mbarrier wait that observes a tcgen05 commit or a
   peer's tcgen05 accesses, "tcgen05.fence::after_thread_sync is needed" before the thread's own tcgen05 accesses.
   The source has these fences after `q_full`, `kv_full` and `oacc_full`; the program adds them after `spo_full`
   (softmax, before loading S), after `plast_full` (MMA, before the PV reads the last P fragments) and after the
   statistics barrier (correction, before a rescale).
4. **TMEM fences before an arrive.** The producer side: a thread's tcgen05.st (or ld) is ordered before the arrive
   that frees or publishes the columns only through `tcgen05.fence::before_thread_sync` (same section). Added before
   the softmax's `spo_empty` arrive (first P fragment) and its `plast_full` arrive (all of P), after the correction's
   rescale (before its `spo_empty` arrive), and before the correction's item-end `spo_empty` arrives. The softmax
   relays the PV's completion, which it observed through `spo_full`, to the correction's rescale with `O[s]` on the
   statistics barrier: a chain of handoffs, so it needs no fence of its own (the one-Task port needed one there).
5. **Load completion.** PTX 9.3 9.7.17.6.4.5: "avoiding anti-dependency hazards around tcgen05.ld, tcgen05.wait::ld
   must be used". The softmax frees all 128 S columns with `plast_full` (the next QK overwrites them), and the
   correction warps free the accumulators at the item's end (the next item's PV, or the deallocation), without
   waiting for their loads; the program waits (`tcgen05.wait::ld`) before those arrives.
6. **The alias region's hand-offs between items.** With CLC the source orders an item's `exchange` and `o_smem`
   accesses before the next item's writes of the same bytes only by every thread's `bar.sync 0` in `advance_work`;
   the next writer is the load warp (an item with work) or the correction warps (an item without), known only after
   that barrier, and a take has one taker. The program hands the region to the load warp at that barrier: the
   correction and epilogue warps `bar.arrive 0, 512` (their give) instead of `__syncthreads()`, the load warp
   `bar.sync 0, 512` (the take), and the other warps `bar.sync 0, 512`. Every warp names the count: PTX 9.3
   9.7.14.1 allows "different forms of the barrier{.cta} instruction using the same barrier name and thread count",
   and "a non-zero thread count is required for barrier{.cta}.arrive"; on B200 a count-less `__syncthreads()` on
   bar 0 mixed with the counted forms traps (illegal instruction). For an item without work (`variable_empty`
   only) the load warp then arrives on a new mbarrier `alias_pass` (32 arrivals, after the prefix's `clc_response`)
   and the correction warps wait on it before their zero output. The correction warps' `oepi_empty` waits now
   carry nothing.
7. **The partner rendezvous on named barriers.** The correction warps `w` and `w ^ 2` meet twice an item on
   `reduce_bar[w & 1]` (each arrives, then waits). Inside one Task an mbarrier operation is a link's, and the give
   and the take of one handoff belong to different Tasks; both partners give and take. The program's partners
   `bar.sync 11 + (w & 1), 64` instead (as `vsa_multishape`'s blk64 correction warps do); `reduce_bar` stays
   allocated and initialized, unused.

## Frontiers

`sms` is the SM count the checker runs on: with CLC, fewer SMs than items put several items on a CTA; the CLC
pressure row runs on the device's 148. Without CLC a CTA runs one item (its groups turn the ring); the combine is one
tile a CTA. The GPU runs each forward frontier's checker inputs (Q, K, V and block metadata), and each combine
frontier's combine kernel alone on the checker's partial output and LSE (dead splits and dead rows, which the
forward never writes).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 the three-stage K/V ring (every item wraps it; 18 loads on one CTA), Q, the alias region, the output staging and the CLC response reused across items | `h2_sq65_skv255_kv4_mask`, `clc_sq320_skv1024_kv16_var_empty_sm1`; `clc_sq192_skv1024_kv16_nomask_rescale_sm2` (the MMA's pair loop) | small | `no_kv_full_take` (TMA), `no_kv_empty_take` (commit), `epi_no_wait_group` (bulk `wait_group.read`) |
| S1 the TMEM handoffs within an item (score stages, P, accumulators) | `h2_sq65_skv255_kv4_mask`, `clc_sq192_skv1024_kv16_nomask_rescale_sm2` | small | `no_score_full_take`, `no_p_first_take`, `no_p_last_take` (the S/P/O links), `no_score_fence`, `no_rescale_after_fence` (change 3), `no_p_fence`, `no_rescale_before_fence`, `no_final_fence` (change 4), `no_score_wait_ld`, `no_final_wait_ld` (change 5), `no_dealloc_barrier` (named barrier, TMEM deallocation) |
| S1 the combine's four-stage `cp.async` ring over nine splits | `combine_sq16_s9` | small | `combine_no_ring_wait` |
| S2 empty items (zero output), after and before items with work on one CTA | `gqa3_sq129_skv512_var_empty_nomask`, `gqa2_sq65_skv512_var_empty_s2`, `clc_sq320_skv512_var_empty_sm2`, `clc_sq320_skv1024_kv16_var_empty_sm1` | small | `no_kv_empty_take` (the empty item's stages on one CTA) |
| S3 the item's end: the last releases keep the alias region for the correction warps (`exchange`, `o_smem`); a partial second query block; a 63-key last block; a partial combine tile | `h2_sq65_skv255_kv4_mask`, `combine_h2_sq17_s3` | small | `release_alias`, `no_oacc_full_take`, `short_out`, `combine_short_out` |
| S4 CLC: a CTA cancels other CTAs' launch and takes their items, along x, y and z | `clc_sq320_skv512_var_empty_sm2`, `clc_gqa2_b2_sq96_skv512_var_empty_sm2`, `clc_sq320_skv1024_kv16_var_empty_sm1` | small | `no_clc_full_take` (try_cancel completion), `no_clc_empty_take` (every thread's arrive) |
| S5 the correction warp pairs' exchange and the output staging (every item) | `h2_sq65_skv255_kv4_mask` | small | `no_exchange_wait` (named barrier, change 7), `no_o_smem_proxy_fence` (proxy fence) |
| S5 head maps (ratio 2 shift, ratio 3 reciprocal), no block sizes (fixed register split), two splits (fp32 output, the alias size), the rescale path | `gqa2_*`, `gqa3_*`, `clc_sq192_skv1024_kv16_nomask_rescale_sm2` | small | `no_stats_barrier` (rescale, the statistics link), `no_stats_free_take` (the cells' return) |
| S5 the combine: weights after the second CTA barrier | `combine_h2_sq17_s3` | small | `combine_no_weights_barrier` |
| S6 the CLC schedule: every item on one CTA | `clc_sq320_skv1024_kv16_var_empty_sm1` | small | `no_clc_empty_take`, `no_kv_empty_take`, `epi_no_wait_group` |
| S7 benchmark per-CTA work: CLC p04 (4 items a CTA on 16 SMs); p01 (64 blocks an item); p06 (128 blocks a split item); the p09 combine | `large_clc_sq4096_skv8192_maxkv32_var_sm16` (4 s), `large_p01_h2_sq4097_skv8191_kv64` (12 s), `large_p06_h4_sq1024_skv32768_kv256_s2` (17 s), `large_combine_h8_sq2048_s8` (16 s) | large | |
| pressure | `pressure_clc_p04_h8_sq4096_skv8192_maxkv32_var` (512 items on 148 SMs, est. 30 s), `pressure_p02_b2_h8_sq4096_skv8191_kv32` (2048 CTAs, est. 90 s), `pressure_p09_h8_sq2048_skv65536_kv512_s8` (2048 split items, est. 180 s) | pressure | |
| PDL | none: the kernels have no `griddepcontrol` | | |

Cost: CLC items (8, 16, 32, 16 blocks each) and blocks per item (64, 128, 256 at 16 items).

- Added `clc_sq320_skv1024_kv16_var_empty_sm1` (S1, S6): no frontier put more than two or three items on a CTA.
  `clc_gqa2_b2_sq96_skv512_var_empty_sm2` had no verdict recorded (never checked); kept.
- Removed `large_clc_sq4097_skv8191_maxkv32_empty_sm16` (empty items at depth do no loop; the p04 CLC row is as deep)
  and `large_sq512_skv32768_kv256_s4` (four splits change offsets only; p06 is the deeper split item).
- `gpu_only`: the source's `spec.correctness_configs()` that, with the frontiers and the benchmark rows, take every
  value of every parameter and every pair of values of `has_block_sizes`, `block_count_mode`, `kv_splits`, `use_clc`,
  `tensor_layout`, `use_int64_kv_strides` (`covering`), 8 of the 35 (was none).
- Controls 24 -> 23. Removed by class: `no_q_full_take`
  (`no_kv_full_take`: TMA completion), `no_q_empty_take` (`no_kv_empty_take`: a commit-released stage reused),
  `no_alias_handoff` (`release_alias`: the alias region at the item's end), `short_lse`, `short_kv_box`
  (`short_out`: the declared global memory). Added `epi_no_wait_group`, `no_o_smem_proxy_fence`, `no_exchange_wait`,
  `no_stats_barrier`, `no_dealloc_barrier`, `combine_no_ring_wait`.
- Repair controls: one site per (situation, mechanism) of each change (10 -> 7). Change 3: after a wait in the
  loop `no_score_fence` (stands for `no_plast_after_fence`), the rescale `no_rescale_after_fence`. Change 4: before an
  arrive in the loop `no_p_fence` (for `no_plast_fence`), the rescale
  `no_rescale_before_fence`, the item's end `no_final_fence`. Change 5: `no_score_wait_ld`, the item's end
  `no_final_wait_ld`.

## GPU

The GPU runs every frontier, the pressure frontiers, `gpu_only` and the 23 benchmark rows (`spec.benchmark_configs()`),
each its whole pipeline but the combine frontiers (the combine alone, on the checker's partials);
`bshd` layouts and 64-bit K/V strides change only the host's data and TensorMaps.

## Known gaps

- Upstream NumSim rejects the K/V TensorMaps when a head's last 64-key block reaches into the next head (two heads of
  255 keys: global stride 65280 bytes under a 65536-byte span); the upstream checkers do not run on that frontier.
  MK and the GPU do.
