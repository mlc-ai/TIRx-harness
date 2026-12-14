# cuDNN SM100 DSA sparse attention backward migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the package module below; `spec.py` re-exports the sibling module it
imports (`from . import spec`). The public entry (`tirx_kernels/ported/cudnn/dsa/sparse_attention_backward.py`) only
prepares data and calls this module's `get_kernel`, which returns the source's four launches: the row statistics,
the main backward, the dKV conversion and the sink gradient. The program ports all four.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/dsa/_sparse_attention_backward/kernel.py"
sha256 = "b72cb7cedd59e0f85d69b1538337c5fa3199929f1c1321e02cbde86c30e59536"
```

The legacy port (since removed) annotated an older copy of this
module. The two kernel bodies differ only by the TIRx API renames (`If`/`Then`/`While` to `if_`/`then_`/`while_`,
`gptr` parameters to `Tensor`, the `@txl.kernel` arguments to `device_entry`, `txl.f32` to `"float32"`, the
`reinterpret` and `Cast` argument order, `tvm_warp_activemask`) and formatting. Its program is written in the retired
Tile marker API, so the program is ported from the current source.

## Kernel

**Row statistics** (`sum_odo`). A CTA of 4 warps (8 head-dim lanes by 16 query lanes) per (block of 40 or 41
queries, head). Each query lane multiplies its O and dO row in the narrow type, the 8 lanes sum by butterfly
shuffles, and lane 0 writes `-sum(O dO)` to the workspace's sum plane and the sink-folded `-log2` LSE to its LSE
plane (slot `query * heads + head`).

**Backward** (`bwd`). A CTA of 20 warps per query token (heads on the MMA M axis; one head block, since there are at
most 64 heads). Every thread reads the token's top-k length; with none (`topk <= 0`) the CTA zeroes the token's dQ
rows and does nothing else. Otherwise, after the barrier initialization and `bar.sync 0`:

- Warp 17 (load), once: the elected lane waits `qdo_empty` (initial phase), arms `qdo_full` with
  `arrive.expect_tx` (Q and dO bytes) and issues the Q and dO TMA boxes; the 32 lanes `cp.async` the token's 64
  LSE and 64 sum values (`lse_full`, `sum_full`, `cp.async.mbarrier.arrive.noinc`; lanes past the heads ignore the
  source).
- Warps 0-3 (load_kv), per top-k tile from the last (ragged) one down: lane 0 of each warp reads 16 indices and
  broadcasts them; after `k_empty` the 128 lanes `cp.async` the gathered KV rows into `sK` (or store zeros past the
  length / for invalid indices), `wait_group 0`, `fence.proxy.async`, `bar.sync 5, 128`, `k_full` (128 arrivals).
- Warp 16 (MMA) waits `qdo_full` and `dq_empty` once, then per tile: `k_full`, `s_empty`, S = Q K^T (`s_full`);
  `dp_empty`, dP = dO V^T (`dp_full`); `p_full`, `dkv_empty`, after the first tile `bar.sync war_a` (288), dKV0/1 =
  dO^T P, then `ds_full`, += Q^T dS (`dkv_full`); with d 576 `bar.sync 7`, dKV4 = Q^T dS (`dkv_full`, no empty
  wait); dQ0..3 (dQ4) += K^T dS; `k_empty`; `bar.sync war_b`, `dkv_empty`, dKV2/3 = dO^T P (`p_empty`), += Q^T dS
  (`dkv_full`, `ds_empty`). After the loop: `bar.sync war_a` (the skipped first one's partner), `dq_full`,
  `qdo_empty`. Every release is a `tcgen05.commit` of the elected lane.
- Warps 4-7 (compute): warp 4 allocates the 512 TMEM columns, `bar.sync 2, 416`; `lse_full`, `sum_full`, then per
  tile: `s_full`, `p_empty`, load S, P = exp2 in the narrow type, `bar.sync 3`, `stmatrix.trans` into `sP`,
  `fence.proxy.async`, `p_full`, `s_empty`; `dp_full`, `ds_empty`, load dP, dS, `dp_empty`, `bar.sync 3`,
  `stmatrix.trans` into `sdS`, `fence.proxy.async`, `ds_full`. After the loop `lse_empty`, `sum_empty`; `dq_full`,
  `fence.proxy.async`, then four (five) rounds: warp 4 `wait_group.read 0`, `bar.sync 3`, load 128 dQ columns, store
  them narrow into the staging at the start of `sK`, `bar.sync 3`, `fence.proxy.async`, `bar.sync 3`, warp 4's lane
  0 TMA-stores two (one) boxes, `bar.sync 3`. Then `dq_empty`, `wait_group.read 0`; warp 4 `bar.sync 9, 288` and
  deallocates.
- Warps 8-15 (reduce, two warpgroups of 32 KV rows): per tile, the 8 rows of each thread (index or -1); per dKV
  generation `dkv_full`, load its TMEM columns, `bar.sync` (7 after A, 8 after the d 576 tail, `war_a` after B),
  `atom.global.add.v4.f32` (v2 for the tail) per row into the dKV workspace, `bar.sync 6, 256`, `dkv_empty`.
  Finally `bar.arrive 9, 288`.
- Warps 18-19 idle.

TMEM: S (lanes 0-15 of each sub-partition) and dP (lanes 16-31) share columns 0-63; dKV0 64, dKV1 128, dQ0..3 192-447,
dQ4 448 (d 576); dKV2 448 (d 512) or 64 (d 576), dKV3 128, dKV4 64. The named barriers 7, 8, 10 (288: reduce and
MMA warps) order each dKV generation's MMA after the reduce warps' loads of the columns it overwrites:
`war_a`/`war_b` are 8/7 at d 512 and 10/8 at d 576.

**Conversion** (`convert`). A CTA of `32 x threads_seq` threads per block of KV rows: each thread converts its 16
(18) scalars of the dKV workspace to the narrow type, undoing the atomics' fragment layout.

**Sink gradient** (`sum_dsink`). One warp per (256 queries, head): `exp2(sink log2e + lse) * sum` over its queries,
warp-reduced, lane 0 `atom.add` into `d_sink[head]`.

## Decomposition

| Task | Instance | Takes from the launch |
|---|---|---|
| `row_statistics` | the CTA | per query lane: R its O and dO rows; lane 0: R the LSE value and the sink, W its two workspace slots |
| `zero_dq` | a CTA with `topk <= 0` | W the token's dQ rows |
| `mma` | warp 16 | the dKV columns (d 512: dKV2's apart) and dQ's |
| `compute` | the compute warps until their last tile | |
| `reduce` | the reduce warps | R the token's top-k indices; per tile, each reduce thread ADD its slots of its 8 dKV workspace rows |
| `reduce_join` | the reduce warps at their bar.sync on barriers 7, 8, 10 | none |
| `load` | warp 17 | R the Q and dO boxes, each lane R its two LSE and two sum slots |
| `load_kv` | the load_kv warps | R the token's top-k indices; per tile, each lane R its slots of the gathered KV rows |
| `dq_epilogue` | the compute warps after their last tile, before the deallocation | compute warp 4's lane 0: W the dQ box |
| `convert` | the CTA | per row: R its workspace row, W its dKV row |
| `sink_gradient` | the CTA | per query: R its two workspace slots; lane 0: ADD `d_sink[head]` |

| Link | Contract | Giver -> taker | Memory |
|---|---|---|---|
| `qdo_empty` | Mbarrier, init give; tcgen05 commit after the loop (never taken) | launch -> load warp | `sQ` and `sdO` |
| `qdo_full` | Mbarrier, target (TMA, `tx` the Q and dO bytes) | load warp -> MMA warp | `sQ` and `sdO` |
| `k_empty` | Mbarrier, init give; tcgen05 commit per tile | MMA warp -> load_kv warps | `sK` (the last commit: less the dQ staging) |
| `k_full` | Mbarrier, 128 thread arrivals | load_kv warps -> MMA warp | `sK` |
| `dq_full` | Mbarrier, tcgen05 commit after the loop | MMA warp -> `dq_epilogue` | the dQ staging (the start of `sK`) and the dQ columns |
| `lse_full`, `sum_full` | Mbarrier, `cp.async` completion (`noinc`) | load warp -> compute warps | the LSE / sum buffer (W, read as R) |
| `lse_empty`, `sum_empty` | Mbarrier, init give; 128 thread arrivals after the loop (never taken) | launch -> load warp | the LSE / sum buffer |
| `s_full`, `dp_full` | Mbarrier, tcgen05 commit | MMA warp -> compute warps | S (columns 0-63, the first 16 lanes of each quarter), dP (the same columns, the other 16 lanes) |
| `s_empty`, `dp_empty` | Mbarrier, 128 thread arrivals; init give | compute warps -> MMA warp | S, dP |
| `p_full`, `ds_full` | Mbarrier, 128 thread arrivals | compute warps -> MMA warp | `sP`, `sdS` |
| `p_empty`, `ds_empty` | Mbarrier, tcgen05 commit; init give | MMA warp -> compute warps | `sP`, `sdS` |
| `dkv_full` | Mbarrier, tcgen05 commit | MMA warp -> reduce warps | the generation's dKV columns |
| `dkv_empty` | Mbarrier, 256 thread arrivals (after the atomics); init gives | reduce warps -> MMA warp | none: the columns return at the named barriers |
| barriers 7, 8, 10 | NamedBarrier, 288 threads, rendezvous | reduce warps -> MMA warp | the generation's dKV columns, after the reduce warps' loads; their `bar.sync` is a take in `reduce_join` |
| `dq_empty` | Mbarrier, init give; 128 arrivals after the dQ epilogue (never taken) | launch -> MMA warp | none |

No link has its giver and its taker in one instance (decomposition.md §1.3): each role is a Task of its own. The
named barriers 3 and 6 stay inside `compute` and `reduce`. TMEM is allocated, published (barrier 2) and deallocated
(barrier 9) outside the Tasks. The barrier initialization stays outside the Tasks. The reduce warps' atomics into the dKV workspace are ADD shares: the CTAs of
other tokens add into the same rows.

**The dQ staging.** The dQ epilogue stages its tiles at the start of `sK` (16384 bytes, 24576 with d 576), after the
MMA's last read of K. The MMA's `k_empty` release of the last tile (`idx == 0`) carries `sK` less the staging, which
it keeps; `dq_full` (after every MMA) gives the staging to the compute warps.

## Differences from the original

The links spell the source's own waits and commits. The row statistics, the conversion and the sink gradient are
the original with Task markers. In the backward kernel:

1. **Arming order.** The load warp arms `qdo_full` with `arrive.expect_tx` (the Q and dO bytes) before the copies;
   a target give publishes the copies issued before it, so the program issues the same `arrive.expect_tx` after
   them. The phase still completes only when the arrival and every byte have landed (the tx-count may go below zero
   meanwhile: PTX 9.3 9.7.14.16.3).
2. **TMEM fences after a synchronization.** PTX 9.3 9.7.17.6.4: after the synchronization that observes another
   thread's tcgen05 operations, "tcgen05.fence::after_thread_sync is needed" before the thread's own. The source has
   none. Added (`tcgen05.fence::after_thread_sync`): in the MMA warp after the generation-A barrier (`war_a`, before
   dKV0/1, which overwrite the columns the reduce warps loaded), after barrier 7 and the d 576 tail's `dkv_empty`
   (before dKV4) and after generation B's `dkv_empty` (before dKV2/3); in the compute warps after `p_empty` (before
   loading S) and `ds_empty` (before loading dP) and after `dq_full` (before loading dQ); in the reduce warps after
   each `dkv_full`.
3. **TMEM fences before a synchronization.** The producer side: after `tcgen05.wait::ld`,
   `tcgen05.fence::before_thread_sync` before the arrive or barrier that hands the columns on: in the compute warps
   before `dp_empty`, and after the last dQ load (round four, or the d 576 fifth round) before the barriers that
   reach the deallocating warp 4 (PTX 9.3 9.7.17.5: "Before attempting to deallocate Tensor Memory, it suffices to
   ensure that there are no concurrent Tensor Memory accesses"; warps 5-7's loads reach warp 4 only through
   `bar.sync 3`); in the reduce warps before each generation's barrier (7, 8, `war_a`) to the MMA warp.
4. **The d 576 tail generation's `dkv_empty` wait** (a port difference, not a defect). The MMA issues dKV4 without
   waiting `dkv_empty` (the source relies on barrier 7); generation B's release on that stage is then never
   consumed by a wait, and the reduce warps' next arrival joins the following generation. The source is correct:
   barrier 7 orders every arrival of the earlier generation before the MMA's commit. MK's generation rule
   (impl-contracts M-gen) admits only a wait as that evidence, so the program waits `dkv_empty` there, after
   barrier 7, where the phase has already completed.
5. **The reduce warps arrive at barriers 7, 8 and 10.** The source's reduce warps `bar.sync` there with the MMA
   warp; they only hand it the generation's columns (their next steps are register atomics), and a give and its take
   belong to different Tasks, so the program's reduce warps `bar.arrive` (the link's give) and the MMA warp keeps
   its `bar.sync` (the take). The barriers' counts are unchanged.

Each added instruction has a control without it. With a fence also before the MMA's S and dP and before the compute
warps' `s_empty`, removing it left MK clean, and the PTX rules hold without them: the
compute warps' `dp_empty` fence also precedes their `ds_full` arrive, after whose wait the MMA's generation-B fence
precedes the next tile's S and dP. So the program does not add them.

The generated CUDA differs from the original's only by the lines above (dumped with `python -m mvtools.source`).

## Frontiers

A backward CTA's work is fixed by the launch: one query token, its top-k tiles from the last (ragged) one down. The
tiles turn the one-stage K, S, dP, P and dS handoffs and the two dKV stages (two generations a tile, three at d 576);
the dQ epilogue reuses the staging over four (five) rounds. CTAs meet only in global memory: `atom.add`s into the dKV
workspace rows (every token whose top-k selects the row) and into `d_sink[head]` (ADD shares). The row statistics,
the conversion and the sink gradient are one block a CTA.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 the one-stage rings over three tiles, the two dKV stages over 6 (9 at d 576) generations, the dQ staging over 4 (5) rounds | `d512_bf16_len_q4_t192`, `d576_fp16_nolen_q2_t192` | small | `compute_no_fence_s`, `mma_no_fence_dkv_a` (change 2), `compute_no_fence_dp_empty`, `reduce_no_fence_dkv01_bar` (change 3), `no_k_empty_take` (commit), `no_k_full_take` (128 arrivals), `no_qdo_full_take` (TMA), `no_lse_full_take` (`cp.async` arrive), `no_lse_empty_take`, `dq_no_wait_group` (bulk `wait_group.read`) |
| S2 empty and negative top-k lengths (the zeroed dQ rows, no pipeline) | `d512_bf16_len_q4_t192`, `d576_bf16_len_q3_t128` | small | `short_zero_rows` |
| S3 the ragged first tile; -1 indices after the valid prefix (zero-filled rows); the last tile keeps the staging for the dQ epilogue; partial row-statistics, conversion and sink blocks | `d512_bf16_len_q4_t192`, `d576_fp16_nolen_q2_t192`, `sum_odo_*`, `convert_*`, `sum_dsink_*` | small | `short_kv_sources`, `k_release_keeps_no_staging`, `short_q_box`, `sum_odo_short_row`, `convert_short_row` |
| S4 dKV `atom.add`s from several tokens' CTAs; `d_sink` adds from several query blocks | every backward frontier; `sum_dsink_h64_q300` | small | `short_dkv_targets`, `sum_dsink_no_add` |
| S5 d 512 / d 576 (64 / 32 heads; the dKV4 tail generation, barriers 7, 8, 10); bf16 / fp16; compact lengths / non-compact (-1 indices) | `d512_*` / `d576_*` | small | `mma_no_fence_dkv4`, `no_dkv4_empty_wait` (d 576, repairs) |
| S5 the kernels: row statistics, backward, conversion, sink gradient | `sum_odo_*`, the backward frontiers, `convert_*`, `sum_dsink_*` | small | `sum_odo_short_row`, `convert_short_row`, `sum_dsink_no_add` |
| S6 schedule | none: the token is the CTA's index | unreachable | |
| S7 benchmark per-CTA depth: 32 tiles a CTA at both geometries | `large_d512_bf16_sq48_skv4096_t2048` (184 s), `large_d576_bf16_sq40_skv8192_t2048` (207 s) | large | |
| pressure | `pressure_sum_odo_d512_bf16_sq8192_t2048` (90 s), `pressure_convert_d576_bf16_skv8192_t2048` (3 s), `pressure_sum_dsink_h64_sq8192` (6 s): the other kernels at the benchmark's full size | pressure | |
| PDL | none: no `griddepcontrol` | | |

The small backward frontiers carry the upstream verdicts (`expected_verdicts`): on the original Racecheck reports
the K proxy defect, and at d 576 Synccheck the generation of change 4; on the marker-erased program Synccheck is
clean and Racecheck stops with "analysis incomplete" at the vector atomics (`atom.global.add.v4.f32`), an upstream
coverage gap. On the other kernels' frontiers both are clean on both. Cost: tiles per CTA (top-k 512, 1024, 2048 at
16 queries) and CTAs (16, 32, 64 queries at top-k 2048).

- Each backward CTA of the S1 frontiers runs three tiles (2 x 1 + 1 for the one-stage rings) and 6 or 9 dKV
  generations (2 x 2 + 1); a one-CTA version would add no situation and lose the dKV adds of several CTAs (S4).
- Removed `large_d512_bf16_sq512_skv8192_t128` (512 CTAs of two tiles: shallower than the small frontiers),
  `large_sum_odo_d576_bf16_sq8192_t1024` and `large_convert_d512_bf16_skv8192_t512` (one block a CTA; the small
  frontiers have both geometries); moved the row statistics, conversion and sink gradient at full size to pressure.
- `gpu_only`: the source's `spec.correctness_configs()` that, with the frontiers and the benchmark rows, take every
  value of every parameter and every pair of values of `head_dim`, `dtype`, `has_topk_length`, `topk_mode`,
  `sink_mode` (`covering`), 4 of the 12 (was none).
- Controls 38 -> 23. Removed by class:
  `no_qdo_empty_take` (`no_k_empty_take`: a commit-released buffer refilled), `no_dq_full_take` and `short_staging`
  (`k_release_keeps_no_staging`: the staging at the item's end), `short_do_box`, `short_dq_box`, `short_lse_slots`,
  `short_sum_slots`, `short_topk_idxs` (`short_q_box`: the backward's declared reads and stores),
  `short_dkv_tail_targets` (`short_dkv_targets`: the dKV adds). Added `no_lse_full_take` (`cp.async` arrive; it was a clean control while the LSE buffer stayed in `backward`:
  `p_sum`'s wait covers the LSE copies too) and
  `dq_no_wait_group` (bulk `wait_group.read`). The load warps' `bar.sync 5` before `k_full` has no control: every
  gathering thread arrives on `k_full` itself.
- Repair controls: one site per (situation, mechanism) of each change (15 -> 7 TMEM fences). Change 2: an mbarrier
  wait `compute_no_fence_s` (stands for `compute_no_fence_dp`, `reduce_no_fence_dkv01`, `reduce_no_fence_dkv23`), the
  MMA after a named barrier `mma_no_fence_dkv_a` (for `mma_no_fence_dkv_b`), the d 576 tail `mma_no_fence_dkv4` (for
  `reduce_no_fence_dkv4`), the dQ epilogue `compute_no_fence_dq`. Change 3: an mbarrier arrive
  `compute_no_fence_dp_empty`, a named barrier `reduce_no_fence_dkv01_bar` (for `reduce_no_fence_dkv23_bar`,
  `reduce_no_fence_dkv4_bar`), the deallocation `compute_no_fence_dealloc` (for `compute_no_fence_dealloc_dq4`).
  Change 4: `no_dkv4_empty_wait`.

## GPU

The GPU runs every frontier, the pressure frontiers, `gpu_only` and the 16 benchmark rows
(`spec.benchmark_configs()`), each through the whole pipeline of four kernels, outputs and workspaces between red
zones. A backward frontier's pipeline runs the checker's top-k indices and lengths, with `out` and the LSE from the
source's reference forward on them. A row-statistics, conversion or sink-gradient frontier runs that kernel alone on
its checker inputs (the +inf LSE rows, the workspaces), its written argument between red zones; the conversion is
compared byte for byte. Several CTAs add into one dKV workspace row (the tokens whose top-k select that KV row) and into `d_sink[head]` (every 256-query block), in an order the hardware
chooses: two runs of the original differ there (local B200, the benchmark row d512 sq4096 t2048: 1882529 workspace
bytes, at most 5.8e-7 of the field's largest magnitude, 637 dKV bytes, one rounding step, 46 `d_sink` bytes, 7.1e-8;
d576 sq8192 t128: 1076581, 1.6e-7; 211; 30, 1.8e-7). Those fields are compared within the original's ordering spread
(frontier.py `gpu_same`: 2^-16 of the field's largest magnitude, dKV one rounding step of its type more); dQ, the
LSE/sum workspace and every red zone byte for byte.

## Known gaps

- The backward at the benchmark shapes' full grids (4096 and 8192 CTAs, up to 32 tiles each) is beyond the
  checker's 300 s limit; the large frontiers keep each shape's items (tiles per CTA, keys, geometry) with fewer
  queries, and the GPU runs every benchmark row.
