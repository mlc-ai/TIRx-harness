# cuDNN SM100 blk128 block-sparse attention backward migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the package module below. The public entry
(`tirx_kernels/ported/cudnn/bsa/block_sparse_attention_backward_sm100_blk128.py`) only prepares data and calls this
module's `get_kernel`, which returns the source's launches: the row statistics, the main backward and the dQ
conversion, and with more than one query group the dK and dV conversions. The program ports all of them.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/bsa/_block_sparse_attention_backward_sm100_blk128/kernel.py"
sha256 = "1f8158bf5cb9315f20d54547bde551f1ab78c52605480e9b0409fee77e01ec91"
```

The legacy port (since removed) annotated an older copy of this module. The two
kernel bodies differ only by the TIRx API renames (`If`/`Then` to `if_`/`then_`, `gptr` parameters to `Tensor`, the
`@txl.kernel` arguments to `device_entry`, the `reinterpret` argument order, `tvm_warp_activemask`) and formatting.
Its program is written in the retired Tile/boundary marker API, so the program is ported from the current source.

## Kernel

**Row statistics** (`preprocess`). A CTA of 8 warps per (128-query tile, head, batch); 8 (d 64) or 16 (d 128) lanes
per query. Each lane multiplies eight bf16 pairs of O and dO, the lanes of a query sum by butterfly shuffles, and
the first writes `sum(O dO)` to the workspace's sum plane and `LSE log2(e)` (0 for `-inf`) to its LSE plane; then
every thread zeroes its part of the tile's dQ accumulator rows. `griddepcontrol.wait` at the start and
`launch_dependents` before the zeroing; no launch sets programmatic stream serialization, so both are no-ops.

**Backward** (`bwd`). A CTA of 16 warps per (128-key block `task`, query group, head, batch): it visits the
query blocks of its group that attend its key block (the bucketed key-to-query CSR, `count` edges), one at a time.
`work` is `count > 0`.

- Warp 13 (load), per edge: `q_empty` then TMA K (first edge) and the edge's Q block into one of two Q stages
  (`q_full`, armed with `arrive.expect_tx` before the copies); `lse_empty` then a bulk copy of the edge's 128 scaled
  LSE values (`lse_full`, two stages with Q's state); `do_empty` then TMA V (first edge) and the edge's dO block
  (`do_full`); `sum_empty` then the row sums (`sum_full`). With work, a tail drains both Q and LSE stages and the dO
  and sum stage.
- Warp 12 (MMA) allocates 512 TMEM columns (S 0, dV 128, dP = dS = dQ at 128 + d, dK at 256 + d) and issues, with
  work: QK into S (`s_full`), dP (`dp_empty`, `dq_empty`; `dp_full`), and after `s_empty` dV from P in TMEM
  (releasing dO: `do_empty`). Per further edge: QK (`s_full`), after `ds_full` the previous edge's dK from dS in TMEM
  (releasing its Q stage: `q_empty`) and dQ from dS in shared memory (`dq_full`, `ds_empty`), dP (`dq_empty`,
  `dp_empty`; `dp_full`), and after `s_empty` dV (`do_empty`). After the last edge: an extra `s_full` commit,
  `dkdv_full` for dV, the last dK and `dkdv_full`, the last dQ (`dq_full`), `q_empty`, `ds_empty`. Every release is
  a `tcgen05.commit`. At the end: `relinquish_alloc_permit`, `bar.sync 5, 416` with the compute and reduce warps'
  `bar.arrive`, deallocation.
- Warps 4-11 (compute, two workgroups of 32 query columns): per edge, S and LSE to P (masked past the keys) in bf16
  back into S's TMEM columns (`bar.sync 3` around the stores), releasing S and the LSE stage; dP and the sums to dS
  in bf16 into TMEM and the swizzled `sdS` (`ds_empty` before the first store; `fence.proxy.async` and `bar.sync 3`
  before `ds_full`), releasing dP and the sums. With work, the dV and then the dK epilogue (`dkdv_full`, then
  `fence.proxy.async`): one query group stages the bf16 tile in the dO buffer (dV) or the Q stages (dK) and TMA-stores
  each workgroup's half (`bar.sync 1 + wg` of 128, then 160 with the storing warp's `bar.arrive`); several query
  groups stage 32 fp32 columns at a time there and bulk-reduce-add them into the workspace's dK/dV accumulator rows
  (`commit_group`, `wait_group.read 0` between stages). Without work and one query group, the task's dK and dV
  output rows are zeroed.
- Warps 0-3 (reduce), per edge: `dq_full`, load dQ, `dq_empty`; then 32-column chunks through two `sdQ` stages
  (`bar.sync 4, 128` around the shared stores, `wait_group.read 1` before a stage is reused) that warp 0's elected
  lane bulk-reduce-adds into the workspace's dQ accumulator rows. Finally `wait_group.read 0`.
- Warps 14-15 idle.

**Conversions** (`postprocess`). A CTA of 4 warps per (128 rows, head, batch): `cp.async` of the accumulator tile,
`bar.sync 0`, scaled to bf16 into a swizzled shared tile, `bar.sync 0`, stored per row. dQ and dK are scaled by the
softmax scale, dV by 1.

## Decomposition

| Task | Instance | Takes from the launch |
|---|---|---|
| `row_statistics` | the CTA | R its O, dO rows (layout views) and LSE rows; W its tile of the sum and LSE planes and its dQ accumulator rows |
| `backward` | every thread, before the roles | its two CSR offsets and its edges (R) |
| `mma` | warp 12, one per CTA | the dV and dK columns |
| `compute` | warps 4-11, one per CTA, until their last edge | |
| `reduce` | warps 0-3, one per CTA | the dQ staging `sdQ` (W) and its edges (R); per edge the dQ accumulator rows (ADD) |
| `load` | warp 13, one per CTA | K, V and the alias parts it fills (W), its edges (R); K's and V's boxes on the first edge, per edge the Q and dO boxes and the LSE and sum rows (R) |
| `epilogue` | the compute warps after their last edge, one per CTA | the alias parts no load fills (W); one query group, each workgroup's half of the dK/dV box (W, TMA store); several, each stage's dK/dV accumulator columns (ADD); without work, the task's dK and dV rows (W) |
| `convert` | the CTA | R its accumulator tile; W its output rows (layout view) and the shared tile |

| Link | Contract | Giver → taker | Memory |
|---|---|---|---|
| `q_full` | Mbarrier, target (TMA, `tx` the copies' bytes) | load warp → MMA warp | the Q stage, and K with the first edge |
| `q_empty` | Mbarrier, tcgen05 commit; init gives for both stages | MMA warp → load warp | the Q stage (less its alias part when no later fill follows) |
| `do_full` | Mbarrier, target (TMA) | load warp → MMA warp | the dO buffer, and V with the first edge |
| `do_empty` | Mbarrier, tcgen05 commit; init give | MMA warp → load warp | the dO buffer (none when no later fill follows) |
| `dkdv_full` | Mbarrier, tcgen05 commit (stage 0 after the last dV, stage 1 after the last dK) | MMA warp → epilogue | the dV columns and the dO alias part the loads filled (stage 0), the dK columns and the Q alias parts the loads filled (stage 1) |
| `lse_full`, `sum_full` | Mbarrier, target (bulk copy, `tx` 512) | load warp → compute warps | the LSE stage / sum buffer (W, read as R) |
| `lse_empty`, `sum_empty` | Mbarrier, 8 thread arrivals (lane 0 of each compute warp, after `bar.sync 3`); init gives | compute warps → load warp | the LSE stage / sum buffer |
| `s_full`, `dp_full` | Mbarrier, tcgen05 commit | MMA → compute | S, dP's 128 columns (the extra `s_full` commit after the last edge: nothing, no wait takes it) |
| `s_empty` | Mbarrier, 8 thread arrivals; init give | compute → MMA | S, with P in its first 64 columns |
| `dp_empty` | Mbarrier, 8 thread arrivals; init give | compute → MMA | dP's columns past dQ's on the init give only: the loop's arrivals order, and the columns travel with `ds_full` |
| `ds_full` | Mbarrier, 8 thread arrivals | compute → MMA | `sdS` and dP's columns with dS in TMEM (the last dQ overwrites them after `ds_full` alone) |
| `ds_empty` | Mbarrier, tcgen05 commit; init give | MMA → compute | `sdS` |
| `dq_full` / `dq_empty` | Mbarrier, tcgen05 commit / 4 thread arrivals; init give | MMA → reduce → MMA | dQ (the first `head_dim` of dP's columns) |
| `dkdv_empty` | Mbarrier, 8 thread arrivals; init gives without memory | epilogue → none | the dV, dK columns (the last use) |

No link has its giver and its taker in one instance (decomposition.md §1.3): each role is a Tile of its own. The
named barriers 3 and 4 stay inside `compute` and `reduce`, 1-2 inside `epilogue`. TMEM is allocated, published
(`bar.sync 5`) and deallocated outside the Tasks, as in `flash_attention4`. Barrier initialization stays outside the
Tasks.
The reductions into global memory (bulk reduce-adds) are ADD shares: CTAs of other key blocks (dQ) or query groups
(dK, dV) add into the same rows.

**The alias regions.** The epilogues stage dK in the Q stages and dV in the dO buffer, from their start: `epi`
bytes each, a whole Q stage and the dO buffer with one query group (`128 d 2` bytes), 32768 bytes with several (d 128:
Q stage 0 and the dO buffer; d 64: both Q stages, and the dO buffer and the unused 16 KiB after it).

- The load Tile takes from the launch the alias parts it fills: a Q stage's when the task has edge 0 or 1 of that
  stage, the dO buffer's when it has an edge; the epilogue takes the rest (a second Q stage with one edge, the 16 KiB
  after the dO buffer at d 64). `q_empty`'s init gives carry a stage less its alias part (stage 1 at d 128 or one
  group, nothing otherwise), `do_empty`'s nothing; a stage's first `q_empty` take (edge 0 or 1) and the first
  `do_empty` take take that, and the load's hold of the alias part completes the stage it gives to `q_full` /
  `do_full`.
- The MMA's `q_empty` release of edge `r` carries the whole stage when edge `r + 2` refills it (`r + 2 < count`),
  else the stage less its alias part; its `do_empty` release of edge `r` the dO buffer when `r + 1 < count`, else
  nothing. The alias parts thus stay with the MMA warp after the last fills. Its `dkdv_full` commits, after every
  MMA that reads them, give the dO alias (with dV) and the Q alias (with dK) to the epilogue, which takes them with
  its waits.
- The tail's takes are those last releases: the stages less their alias parts, and nothing of dO.

## Differences from the original

The links spell the source's own waits and commits. The row statistics and the conversions are the original with
Task markers. In the backward kernel:

1. **Arming order.** The load warp arms `q_full` and `do_full` with `arrive.expect_tx` (the edge's bytes, with K's
   or V's on the first) before the copies; a target give publishes the copies issued before it, so the program
   issues the `arrive.expect_tx` after them. The phase still completes only when the arrival and every byte have
   landed (the tx-count may go below zero meanwhile: PTX 9.3 9.7.14.16.3). The same for the LSE and sum bulk
   copies (`lse_full`, `sum_full`).
2. **TMEM fences after a synchronization.** PTX 9.3 9.7.17.6.4: after the synchronization that observes another
   thread's tcgen05 operations, "tcgen05.fence::after_thread_sync is needed" before the thread's own. The source has
   none. Added (`tcgen05.fence::after_thread_sync`): in the MMA warp after `s_empty` before each dV (it reads P from
   the S columns the compute warps stored), after `ds_full` before each dK (dS in TMEM), and after `dq_empty` and
   `dp_empty` before the loop's dP (it overwrites the columns the reduce warps loaded dQ from and the compute warps
   loaded dP from and stored dS into); in the compute warps after `s_full` and `dp_full` (before loading S and dP),
   after `bar.sync 3` before storing P (into S columns the other workgroup loaded), after the first `ds_empty` (before
   storing dS: into dP columns the other workgroup loaded, after the barrier) and after `dkdv_full`; in the reduce
   warps after `dq_full`. The first QK and dP need none (no other thread's tcgen05 access precedes them); the loop's
   QK follows the `s_empty` fence.
3. **TMEM fences before a synchronization.** The producer side of the same section: after `tcgen05.wait::ld` or
   `wait::st`, `tcgen05.fence::before_thread_sync` before the barrier or arrive that hands the columns on: in the
   compute warps before the `bar.sync 3` after the S loads, after the P stores (then `s_empty`) and after each dP
   load, after the dS stores (`dp_empty`) and after the epilogue's loads (`dkdv_empty`, then the deallocation's
   `bar.arrive 5`); in the reduce warps after the dQ loads (`dq_empty`).

4. **Proxy fence before an LSE refill.** The compute warps read an LSE stage with `ld.shared` (generic proxy); the
   load warp's next bulk copy into that stage (async proxy) is ordered after them only by `lse_empty`. PTX 9.3
   9.7.9.26.2: "Accessing the same memory location across multiple proxies needs a cross-proxy fence". The load warp's
   elected lane issues `fence.proxy.async.shared::cta` before each LSE copy (control `no_lse_proxy_fence`). The sum
   buffer needs none: the compute warps' `fence.proxy.async` before `bar.sync 3` (for dS) precedes `sum_empty`.

Each added fence has a control without it. With an `after_thread_sync` after each dP-load barrier as well, or one
before the deallocation, removing it left MK clean, so the program does not add them.

The generated CUDA also declares the layout views of `rows_of` (unused by the code) and differs only by the lines
above.

## Frontiers

A backward CTA's work is fixed by the launch: one (key block, query group, head, batch) task, its `count` edges in
order (no scheduler, no row loop). The edges turn the rings: two Q and LSE stages, one dO and sum stage, one stage
of each TMEM handoff (S, dP, dS, dQ), two `sdQ` stages per 32-column chunk. CTAs meet only in global memory: bulk
reduce-adds into the dQ accumulator rows (every key block's CTA) and, with several query groups, into the dK/dV
accumulator rows (ADD shares). The row statistics and the conversions are one tile a CTA (shuffles; `cp.async`,
`bar.sync 0`). MK checks one kernel of a frontier (`kernel`); the GPU runs the frontier's whole pipeline of three or
five kernels with the same arguments.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 the Q / LSE rings (two stages) and the one-stage dO, sum and TMEM handoffs over 5 edges a task; the `sdQ` stages over 4 chunks an edge | `d128_sq600_skv255_kv2` | small | `compute_no_fence_s`, `compute_no_fence_after_p_bar` (change 2), `compute_no_fence_s_empty`, `compute_no_fence_before_p_bar` (change 3), `no_q_empty_take`, `no_q_full_take` (TMA), `no_lse_full_wait`, `no_lse_empty_take` (bulk copy), `no_lse_proxy_fence` (change 4), `sdq_no_wait_group`, `reduce_no_store_barrier` (named barrier) |
| S2 tasks of no edge (zeroed dK/dV rows), of one edge; the second group's one-edge tasks (the second Q stage never loaded) | `b2_h2_d64_sq257_skv641_maxkv4_empty_bshd`, `b2_d64_sq449_skv300_kv2_bucket3` | small | `short_zero_rows` |
| S3 the first edge (K and V with Q and dO), the last fills (alias parts stay with the MMA warp), an 88-query tail, 255 keys, partial row-statistics and conversion tiles | `d128_sq600_skv255_kv2`, `prepare_*`, `convert_*` | small | `k_not_carried`, `mma_no_fence_last_dk` (repair), `q_release_keeps_no_alias`, `short_boxes`, `convert_short_rows`, `prepare_short_dq` |
| S4 dQ reduce-adds from two key blocks' CTAs; dK/dV reduce-adds from two query groups' CTAs | `d128_sq600_skv255_kv2`; `d128_sq600_skv255_kv2_bucket3`, `b2_d64_sq449_skv300_kv2_bucket3` | small | `short_dq_rows`, `short_dkdv_rows` |
| S5 epilogue: one query group (TMA stores from the Q stages and dO) / several (32-column fp32 stages, bulk reduce-adds), each at d 128 and d 64 | `d128_sq600_skv255_kv2`, `b2_h2_d64_sq257_skv641_maxkv4_empty_bshd` / `d128_sq600_skv255_kv2_bucket3`, `b2_d64_sq449_skv300_kv2_bucket3` | small | `no_dkdv_full_take`, `compute_no_fence_dkdv`, `compute_no_fence_dkdv_empty` (repairs) |
| S5 the kernels: row statistics, backward, the three conversions | `prepare_*`, the backward frontiers, `convert_dq_*`, `convert_dk_*`, `convert_dv_*` | small | `prepare_short_dq`, `convert_no_cp_async_wait`, `convert_short_rows` |
| S5 TMEM deallocation after every warp's last TMEM access | every backward frontier | small | `no_dealloc_barrier` |
| S6 schedule | none: the task is the CTA's index | unreachable | |
| S7 benchmark per-task depth: d 64 variable counts (p03, 512 CTAs); d 128, 32 edges a task (p12) | `large_p03_h8_d64_sq4097_skv8191_maxkv32_var` (176 s), `large_p12_h4_d128_sq8192_skv4096_kv16_bshd` (245 s) | large | |
| pressure | `pressure_p08_h1_d128_sq49153_skv8191_maxkv32_var_g2` (two groups, about 49 edges a task and group; 368 s recorded, 220 s alone), `pressure_prepare_p10_d128_sq524288` (58 s), `pressure_convert_dq_p10_d128_sq524288` (82 s) | pressure | |
| PDL | none: the row statistics' `griddepcontrol` is a no-op (no launch is programmatic) | | |

Small frontiers with the original's proxy defect carry the upstream verdicts on the original (`expected_verdicts`:
Racecheck error, Synccheck clean). On the empty-items frontier upstream does
not find it: it depends on the schedule. Cost: edges per task (2048, 4096, 8192 queries at p12's keys) and CTAs (1,
2, 4 heads).

- Each CTA of `d128_sq600_skv255_kv2` runs 5 edges (2 x 2 Q stages + 1); a one-CTA version (one key block) would
  add no situation, and this one also has the dQ reduce-adds of two CTAs (S4).
- Moved `large_p08_h1_d128_sq49153_skv8191_maxkv32_var_g2` (368 s recorded) to pressure, and the large row statistics
  and dQ conversion at p10 (one tile a CTA: no depth) to pressure as their kernels' benchmark rows.
- Removed `large_p00_d64_sq128_skv4096_kv16` and `large_p01_d128_sq512_skv4096_kv16` (one and two edges a task: the
  small frontiers are deeper), `large_p04_b2_h4_d128_sq4097_skv8191_maxkv32_empty` (empty tasks do no loop; d 128
  depth is p12's) and `large_convert_dk_p08_h4_d128_sq49153_skv8191` (one tile a CTA; `convert_dk_*` is small).
- `gpu_only`: the source's `spec.correctness_configs()` that, with the frontiers and the benchmark rows, take every
  value of every parameter and every pair of values of `head_dim`, `tensor_layout`, `block_count_mode`,
  `use_int64_kv_strides`, `preallocate_outputs` (`covering`), 10 of the 18 (was none).
- Controls 38 -> 24. Removed by class:
  `no_do_empty_take` (`no_q_empty_take`: an empty-side link wait of an S1 ring), `no_do_full_take` (`no_q_full_take`:
  TMA completion), `do_release_keeps_no_alias` and `short_alias` (`q_release_keeps_no_alias`: the alias parts after
  the last fills), `short_store_box`, `short_lse_rows`, `short_sum_rows`, `short_edges`, `short_offsets`
  (`short_boxes`: the backward's declared reads and stores). Added `no_lse_full_wait` (bulk-copy completion),
  `sdq_no_wait_group` (bulk `wait_group.read`), `reduce_no_store_barrier` (named barrier), `no_dealloc_barrier` (TMEM
  deallocation), `convert_no_cp_async_wait` (`cp.async`). Shuffles are warp-internal and have no control.
- Repair controls: one site per (situation, mechanism) of each change (17 -> 7 TMEM fences). Change 2 (after a
  synchronization): an mbarrier wait in the loop `compute_no_fence_s` (stands for `mma_no_fence_dk`, `mma_no_fence_dp`,
  `mma_no_fence_dv`, `compute_no_fence_dp`, `compute_no_fence_ds_empty`, `reduce_no_fence_dq`), the named barrier
  `compute_no_fence_after_p_bar`, the MMA's first and last edge outside the loop `mma_no_fence_last_dk` (for
  `mma_no_fence_first_dv`), the epilogue `compute_no_fence_dkdv`. Change 3 (before a synchronization): an mbarrier
  arrive `compute_no_fence_s_empty` (for `compute_no_fence_dp_empty`, `reduce_no_fence_dq_empty`), the named barrier
  `compute_no_fence_before_p_bar` (for `compute_no_fence_before_ds_bar`), the epilogue `compute_no_fence_dkdv_empty`.

## GPU

The GPU runs every frontier, the pressure frontiers, `gpu_only` and the 13 benchmark rows
(`spec.benchmark_configs()`). 64-bit K/V strides change only
the host's data. Several CTAs add into one dQ accumulator row (bulk reduce-adds from every key block's CTA) and, with
more than one query group, into one dK or dV accumulator row, in an order the hardware chooses. Two runs of the
original differ there: on local B200 runs, p02 differs in 5052225 dQ accumulator words (at most 2.3e-7 of the field's
largest magnitude) and 801 bf16 dQ outputs, p08 in 9443958 and 1283; with two query groups dK and dV do not differ
(two terms commute). Those fields are compared within the original's ordering spread (frontier.py `gpu_same`: 2^-16 of
the field's largest magnitude, the bound of fp32 reorderings of up to 2^8 terms, and one bf16 step more for the
outputs); everything else, the red zones included, byte for byte.

## Known gaps

- The longest items of the benchmark matrix run on the GPU only: p07 (192 edges a task, 256 CTAs), p09 to p11
  (256 to 512 edges a task and group, up to 16 query groups) and p08 at all four heads are beyond the checker's
  300 s limit (p08 at one head takes about 220 s unpinned; p12's 4096 edges 156 s). p03 and p12 (large), p08 at one
  head (pressure) and the cost series stand in for them in MK. MK's frontiers have at most two query groups; more groups change
  only how many CTAs add into one dK/dV accumulator row (ADD shares), which the GPU rows cover.
- `griddepcontrol` in the row statistics is a no-op: no launch sets programmatic stream serialization.
