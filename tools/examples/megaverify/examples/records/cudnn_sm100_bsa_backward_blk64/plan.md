# cuDNN SM100 blk64 block-sparse attention backward migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the package module below. The public entry
(`tirx_kernels/ported/cudnn/bsa/block_sparse_attention_backward_sm100_blk64.py`) only prepares data and calls this
module's `get_kernel`, which returns the source's three launches: the row statistics, the main backward and the
conversion. The program ports all three.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/bsa/_block_sparse_attention_backward_sm100_blk64/kernel.py"
sha256 = "f9d34c81637308b5aa905f640c75cbcf5fb64d96609d157185aeca319eb15377"
```

The legacy port (since removed) annotated an older copy of this module. The two
kernel bodies differ only by the TIRx API renames (`If`/`Then` to `if_`/`then_`, `gptr` parameters to `Tensor`, the
`@txl.kernel` arguments to `device_entry`, the `reinterpret` argument order, `tvm_warp_activemask`). Its program is
written in the retired Tile/boundary marker API, so the program is ported from the current source; the legacy
port's repair of the deallocation (below) is kept.

## Kernel

**Row statistics** (`sum_odo`). A CTA of 4 warps per (16-query tile, head, batch); 8 lanes per query. Each lane
multiplies 16 bf16 pairs of O and dO, the 8 lanes sum by butterfly shuffles, and lane 0 writes `-sum(O dO)` to the
workspace's sum plane and `-LSE log2(e)` to its LSE plane.

**Backward** (`bwd`). A CTA of 16 warps per (64-key block `task`, query group, head, batch): it visits the query
blocks of its group that attend its key block (the bucketed key-to-query CSR, `count` edges) two at a time; an odd
last pair's second block is the out-of-range sentinel `ceil(seqlen_q / 64)`. A CTA without edges does nothing.

- Warp 13 (load), per pair: `q_empty` then TMA K (first pair) and the pair's two Q blocks into one of two Q stages
  (`q_full`, armed with `arrive.expect_tx` and `expect_tx`); `lse_empty` then 32 lanes `cp.async` the pair's scaled
  LSE rows (`lse_full`, `cp.async.mbarrier.arrive.noinc`); `do_empty` then TMA V (first pair) and the pair's dO
  (`do_full`); `sum_empty` then the row sums (`sum_full`).
- Warp 12 (MMA) allocates 512 TMEM columns (dK 0, dV 64, dP and dQ 128, S 256) and issues, per pair, QK into S
  (`s_full`), then the previous pair's dS K into dQ (`ds_full`, `dp_empty`; `dq_full`) and dS^T Q into dK (releasing
  the previous Q stage and dS: `q_empty`, `ds_empty`), then dO V^T into dP (`dq_empty`, `do_full`; `dp_full`) and
  P^T dO into dV (`p_full`; `p_empty`, `do_empty`). After the last pair: `dkdv_full` for dV, the last dK and
  `dkdv_full`, the last dQ and `dq_full`. Every release is a `tcgen05.commit`.
- Warps 4-11 (compute, two warpgroups of 32 columns): per pair, S and LSE to P (masked by the block size) in bf16
  into `sP` (`p_full`, after `bar.sync 3` and `fence.proxy.async`), releasing S and the LSE; dP and the sums to dS
  into `sdS` (`ds_full`), releasing dP and the sums. At the end each loads dV, then dK, and `atom.add`s them into the
  workspace's dK/dV rows (`dkdv_empty` after each); after `bar.sync 4, 256` warp 8 deallocates the TMEM.
- Warps 0-3 (reduce), per pair: `dq_full`, load dQ (128 columns), `dq_empty`; then four 32-column chunks through two
  `sdQ` stages (`bar.sync 5, 128` around the shared stores, `wait_group.read 1` before a stage is reused) that warp
  0's elected lane TMA-reduce-adds into the workspace's dQ rows of both blocks. Finally `wait_group.read 0`.
- Warps 14-15 idle.

**Conversion** (`convert`). A CTA of 4 warps per (8 rows, head, batch): dQ and dK accumulators times the softmax
scale, dV unscaled, to bf16.

## Decomposition

| Task | Instance | Takes from the launch |
|---|---|---|
| `row_statistics` | the CTA | R its O, dO and LSE rows; W its rows of the sum and LSE planes |
| `backward` | every thread, before the roles | its two CSR offsets and its edges (R) |
| `mma` | warp 12, one per CTA | the dK and dV columns |
| `compute` | warps 4-11, one per CTA | at the end: the block size (R), the key block's dK and dV rows (ADD) |
| `reduce` | warps 0-3, one per CTA | the dQ staging `sdQ` (W) and its edges (R); per pair: both blocks' dQ rows (ADD) |
| `load` | warp 13, one per CTA | K and V (W) and its edges (R); per pair: the Q and dO boxes, with K's and V's on the first pair, and the LSE and sum rows (R) |
| `convert` | the CTA | R its rows of the three accumulators; W its dQ, dK and dV rows |

| Link | Contract | Giver → taker | Memory |
|---|---|---|---|
| `q_full` | Mbarrier, target (TMA, armed with `tx`) | load warp → MMA warp | the Q stage, and K with the first pair |
| `q_empty` | Mbarrier, tcgen05 commit; init gives for both stages | MMA warp → load warp | the Q stage |
| `do_full` | Mbarrier, target (TMA, armed with `tx`) | load warp → MMA warp | the dO buffer, and V with the first pair |
| `do_empty` | Mbarrier, tcgen05 commit; init give | MMA warp → load warp | the dO buffer |
| `lse_full`, `sum_full` | Mbarrier, cp.async completion (`noinc`, spelled `.shared::cta`) | load warp → compute warps | the LSE / sum buffer (W, read as R) |
| `lse_empty`, `sum_empty` | Mbarrier, 256 thread arrivals; init gives | compute warps → load warp | the LSE / sum buffer |
| `s_full`, `dp_full` | Mbarrier, tcgen05 commit | MMA → compute | S, dP |
| `s_empty` | Mbarrier, 256 thread arrivals; init give | compute → MMA | S |
| `dp_empty` | Mbarrier, 256 thread arrivals; init give | compute → MMA | dP on the init give only: the loop's arrivals order, and dP's columns travel with `ds_full` |
| `p_full`, `ds_full` | Mbarrier, 256 thread arrivals | compute → MMA | `sP`; `sdS` with dP's columns (the compute warps arrive after their dP loads; the last dQ overwrites them after `ds_full` alone) |
| `p_empty`, `ds_empty` | Mbarrier, tcgen05 commit; init gives | MMA → compute | `sP`, `sdS` |
| `dq_full` | Mbarrier, tcgen05 commit | MMA → reduce | dQ (columns 128-255, over dP's) |
| `dq_empty` | Mbarrier, 128 thread arrivals; init give | reduce → MMA | dQ; the init give the columns past dP's |
| `dkdv_full` | Mbarrier, tcgen05 commit | MMA → compute | dV (stage 0), dK (stage 1) |
| `dkdv_empty` | Mbarrier, 256 thread arrivals; init gives without memory | compute → none | dV, dK (the last use) |

No link has its giver and its taker in one instance (decomposition.md §1.3): each role is a Tile of its own. The
named barriers 3 and 5 stay inside `compute` and `reduce`. TMEM is allocated, published (`bar.sync 2`) and
deallocated outside the Tasks, as in `flash_attention4`. Barrier initialization stays outside the Tasks. The reductions into global memory (TMA reduce-add for dQ, `atom.add` for dK and
dV) are ADD shares: CTAs of other key blocks or query groups add into the same rows.

## Differences from the original

The links spell the source's own waits and commits. Four changes in the backward kernel; the row statistics and
the conversion are the original with Task markers.

1. **Arming order.** The load warp arms `q_full` and `do_full` with `arrive.expect_tx` (16384 bytes) and
   `expect_tx` (32768 on the first pair, else 16384) before the copies; a target give publishes the copies issued
   before it, so the program keeps the `expect_tx` (`mk.arm`) before the copies and issues the `arrive.expect_tx`
   after them. The phase still completes only when the arrival and every byte have landed.
2. **TMEM fences after a wait.** PTX 9.3 9.7.17.6.4: after the mbarrier wait that observes a `tcgen05.commit` or a
   peer's tcgen05 accesses, "tcgen05.fence::after_thread_sync is needed" before the thread's own tcgen05 accesses.
   The source has none. Added (`tcgen05.fence::after_thread_sync`): in the MMA warp before the loop's QK (after
   `s_empty`), dQ/dK (after `ds_full`, `dp_empty`), dP (after `dq_empty`, `do_full`) and the last dK (after
   `dkdv_empty`, `ds_full`); in the compute warps before loading S (after `s_full`, `lse_full`, `p_empty`), dP
   (after `sum_full`, `dp_full`, `ds_empty`) and dV/dK (after `dkdv_full`); in the reduce warps before loading dQ
   (after `dq_full`). The first QK, dP and dV, and every dV, need none: no tcgen05 access of another thread precedes
   them. Each added fence has a control without it.
3. **TMEM fences before an arrive.** The producer side of the same section: the compute warps'
   `tcgen05.wait::ld` before freeing S, dP and dV/dK is followed by `tcgen05.fence::before_thread_sync` before the
   `s_empty`, `dp_empty` and `dkdv_empty` arrives; the reduce warps' before `dq_empty`.
4. **Deallocation after the last dQ.** Warp 8 deallocates the TMEM after `bar.sync 4, 256` of the compute warps
   alone, which follows their dK commit but neither the last dQ MMA (issued after that commit) nor the reduce warps'
   load of it. PTX 9.3 9.7.17.5 (deallocation): "Before attempting to deallocate Tensor Memory, it suffices to ensure
   that there are no concurrent Tensor Memory accesses". The reduce warps now `bar.arrive 4, 384` after their pair
   loop (after their last `tcgen05.wait::ld` and fence), and the compute warps `bar.sync 4, 384`. The legacy port
   made the same repair.

## Frontiers

A backward CTA's work is fixed by the launch: one (key block, query group, head, batch) task, its `count` edges two at
a time (no scheduler). The pairs turn the rings: two Q stages, one stage of dO, LSE and sum (`cp.async` with
`cp.async.mbarrier.arrive.noinc`) and of each TMEM and shared handoff (S, P, dP, dS, dQ), two `sdQ` stages per
32-column chunk. CTAs meet only in global memory: TMA reduce-adds into the dQ rows (every key block's CTA) and
`atom.add` into the dK/dV rows (every query group's CTA). The row statistics and the conversion are one tile a CTA.
MK checks one kernel of a frontier (`kernel`); the GPU runs the frontier's whole pipeline of three kernels with the
same arguments.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 the Q ring (two stages) and the one-stage rings over 5 pairs a task; the `sdQ` stages over 4 chunks a pair | `h1_sq640_skv256_kv4` | small | `compute_no_fence_s` (change 2), `compute_no_fence_s_empty` (change 3), `no_q_empty_take`, `no_q_full_take` (TMA), `no_lse_full_wait` (`cp.async` arrive), `sdq_no_wait_group`, `reduce_no_store_barrier` (named barrier) |
| S2 tasks of no edge (no work), of one edge (one pair with the sentinel) | `h2_sq257_skv512_maxkv4_empty` | small | `empty_task_works` |
| S3 the first pair (K and V with Q and dO), an odd last pair (the sentinel block), a 33-query tail, 255 keys (masked key, dK/dV rows to 255), partial row-statistics and conversion tiles | `h1_sq640_skv256_kv4`, `b2_h2_sq545_skv255_kv4_nomask`, `prepare_b2_h2_sq65`, `convert_*` | small | `k_not_carried`, `mma_no_fence_last_dk` (repair), `odd_pair_reads_past_edges`, `short_q_box`, `prepare_short_sum`, `convert_short_rows` |
| S4 dQ TMA reduce-adds from four key blocks' CTAs; dK/dV `atom.add`s from three query groups' CTAs | `h1_sq640_skv256_kv4`; `b2_h1_sq449_skv511_kv4_bucket3` | small | `short_dq_rows`, `short_dkdv_rows` |
| S5 block sizes per batch / none (no mask); the kernels (row statistics, backward, conversion) | `b2_h1_sq449_skv511_kv4_bucket3` / `b2_h2_sq545_skv255_kv4_nomask`; `prepare_*`, the backward frontiers, `convert_*` | small | `prepare_short_sum`, `convert_short_rows` |
| S5 TMEM deallocation after the compute and reduce warps' last loads | every backward frontier | small | `dealloc_compute_only` (repair) |
| S6 schedule | none: the task is the CTA's index | unreachable | |
| S7 benchmark per-task depth: about 32 edges a task (p01, 256 CTAs) | `large_p01_h2_sq4097_skv8191_kv64` (81 s) | large | |
| pressure | `pressure_p02_b2_h8_sq4096_skv8191_kv32` (2048 CTAs of 16 edges, est. 330 s: four times p01's edges), `pressure_prepare_p09_h2_sq69633` (8 s), `pressure_convert_p09_h2_sq69633_skv8191` (19 s) | pressure | |

Small frontiers with the original's TMEM lifetime and proxy defects carry the upstream verdicts on the original
(`expected_verdicts`: Synccheck and Racecheck error). Cost: edges per task
(queries 1024, 2048, 4096 at p01's keys) and CTAs (1, 2, 4 heads at p01's shape).

- Each CTA of `h1_sq640_skv256_kv4` runs 5 pairs (2 x 2 Q stages + 1); a one-CTA version would add no situation, and
  this one also has the dQ reduce-adds of four CTAs (S4).
- Removed `large_p05_b2_h4_sq4097_skv8191_maxkv32_empty` (148 s): empty tasks do no loop, p01 is as deep. Moved the
  large row statistics and conversion at p09 (one tile a CTA: no depth) to pressure as their kernels' benchmark rows;
  added p02 (the largest fixed grid).
- `gpu_only`: the source's `spec.correctness_configs()` that, with the frontiers and the benchmark rows, take every
  value of every parameter and every pair of values of `tensor_layout`, `has_block_sizes`, `block_count_mode`,
  `use_int64_kv_strides` (`covering`), 13 of the 20 (was none).
- Controls 27 -> 20. Removed
  by class: `no_do_empty_take` (`no_q_empty_take`: an empty-side link wait of an S1 ring), `no_do_full_take`
  (`no_q_full_take`: TMA completion), `short_q_rows`, `short_edges` (`short_q_box`: the backward's declared reads).
  Moved `short_dkdv_rows` to the three-group frontier. Added `empty_task_works` (S2), `odd_pair_reads_past_edges`
  (S3), `no_lse_full_wait` (`cp.async` arrive), `sdq_no_wait_group` (bulk `wait_group.read`),
  `reduce_no_store_barrier` (named barrier). Shuffles are warp-internal and have no control.
- Repair controls: one site per (situation, mechanism) of each change (12 -> 5 TMEM fences).
  Change 2: an mbarrier wait in the loop `compute_no_fence_s` (stands for `mma_no_fence_qk`, `mma_no_fence_dq_dk`,
  `mma_no_fence_dp`, `compute_no_fence_dp`, `reduce_no_fence_dq`), the MMA's last dK after the loop
  `mma_no_fence_last_dk`, the epilogue `compute_no_fence_dkdv`. Change 3: an mbarrier arrive `compute_no_fence_s_empty`
  (for `compute_no_fence_dp_empty`, `reduce_no_fence_dq_empty`), the epilogue `compute_no_fence_dkdv_empty`. Change 4:
  `dealloc_compute_only`.

## GPU

The GPU runs every frontier, the pressure frontiers, `gpu_only` and the 12 benchmark rows
(`spec.benchmark_configs()`). `bshd` layouts and 64-bit K/V strides change only the host's data and TensorMaps, so
the GPU rows cover them. Several CTAs add into one dQ row (and, with more than one query group, one dK or dV row) in
an order the hardware chooses: two runs of the original differ there, so those fields are compared within the
original's ordering spread (frontier.py `gpu_same`), everything else byte for byte.

## Known gaps

- p09's first query group gives a task about 270 edges (256 CTAs of about 136 pairs, 8.5 times p01's work, which
  takes 77 s unpinned); its MK run had not finished after 30 minutes unpinned, beyond the 300 s limit, so the
  longest items run on the GPU only (p01's 32 edges a task and the cost series stand in for them in MK).
