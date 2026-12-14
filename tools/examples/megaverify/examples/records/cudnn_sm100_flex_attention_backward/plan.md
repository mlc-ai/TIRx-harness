# cuDNN SM100 Flex Attention backward migration plan

## Pinned original

`original.py` and `original_2cta.py` are byte-for-byte copies of the package modules below. The public entry
(`tirx_kernels/ported/cudnn/flex_attention/flex_attention_backward_sm100.py`) only prepares data and calls
`kernel.get_kernel`, which returns the one-CTA kernel, or, for D128/Dv128 and D192/Dv128, `kernel_2cta.get_kernel_2cta`'s
cooperative kernel. The two modules import each other relatively (`.kernel`, `.kernel_2cta`); `kernel.py` and
`kernel_2cta.py` here are those names, aliases of `original.py` and `original_2cta.py`.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/flex_attention/_flex_attention_backward_sm100/kernel.py"
sha256 = "60339b27201c7532aa12728da9e1889ac24096fe7f13a28f0ff5752926adac32"
source_2cta = "tirx_kernels/ported/cudnn/flex_attention/_flex_attention_backward_sm100/kernel_2cta.py"
sha256_2cta = "78c8576f70dcf81478b7be00a6dd2a446ea87a4810d2366583581d7810c344a1"
```

The legacy port (since removed) annotated an older copy of these modules. The
kernel bodies differ only by the TIRx API renames (`If`/`Then` to `if_`/`then_`, `gptr` parameters to `Tensor`, the
`@txl.kernel` arguments to `device_entry`, `reinterpret`'s argument order, `tvm_warp_activemask`). Its program is
written in the retired Tile/boundary marker API, so the program is ported from the current source.
`program.py` holds both kernels (`get_kernel` and `get_kernel_2cta`, so that one file carries every marker and
control); it imports the originals' helpers.

## Kernel

One CTA of 16 warps per (128-key block `task`, query head, batch) for the one-CTA kernel; a cluster of two CTAs
per (256-key pair, query head, batch) for the cooperative D128/D192 kernels, each CTA holding 128 keys. A task visits
the query blocks of the mask's K2Q plan that attend its keys (`count` edges: partial ones with per-thread mask
words, full ones). Benchmark shapes have closed plans (counts and query blocks as formulas of the task).

**One-CTA kernel.**
- Warp 13 (load), per edge: `q_empty`, then TMA K (first edge) and the edge's Q into one of two Q stages
  (`q_full`, `arrive.expect_tx`); `lse_empty`, then a bulk copy of the scaled LSE row (`lse_full`); `do_empty`,
  then TMA V (first edge) and dO (`do_full`); `sum_empty`, then the row sums (`sum_full`). At the end it drains
  `q_empty` (both stages) and `do_empty`.
- Warp 12 (MMA) allocates 512 TMEM columns (S/P 0, dV 128, dP/dS/dQ 128+Dv, dK 256+Dv) and issues per edge QK into
  S (`s_full`); the previous edge's dS^T Q into dK (`ds_full`; `q_empty`), its dS K into dQ (`dq_full`, `ds_empty`);
  dO V^T into dP (`dq_empty`, `dp_empty`; `dp_full`); P^T dO into dV (`s_empty`; `do_empty`). After the last edge:
  `dkdv_full` for dV, the last dK and `dkdv_full`, the last dQ (`dq_full`, `q_empty`, `ds_empty`). Every release is a
  `tcgen05.commit`. It deallocates after `bar.sync 5, 416` with the compute and reduce warps.
- Warps 4-11 (compute, two warpgroups): per edge S and the LSE to P (masked by the partial edge's words), P into
  S's TMEM columns (`bar.sync 3` between the warpgroups' loads and stores), `s_empty`, `lse_empty`; dP and the sums
  to dS, into dP's TMEM columns and `sdS` (`ds_empty` first), `dp_empty`, `sum_empty`, `ds_full`. At the end each
  loads dV, then dK, and writes them through a staging in the dO or Q buffer: TMA stores (exact-dimension MHA),
  vector stores (varlen MHA), or bulk reduce-adds into FP32 accumulators (GQA, padded dimensions); deterministic GQA
  orders the query heads with the dK/dV semaphores. A task without edges zero-fills its MHA outputs.
- Warps 0-3 (reduce), per edge: `dq_full`, load dQ, `dq_empty`; stage it through `sdQ` and bulk reduce-add it into
  the workspace's dQ rows (deterministic: in the plan's write order, by the dQ semaphores).

**Cooperative kernels.** The same roles in each CTA of the pair; only CTA 0's MMA warp issues the `cta_group::2`
MMAs, which read both CTAs' shared memory and write both CTAs' TMEM, and commit by multicast to both CTAs'
barriers. Each CTA's loader TMAs its halves of Q, Q^T, K, K^T, V, dO, dO^T into its own shared memory, completing on
CTA 0's barriers (CTA 0 arms them). D128 has separate Q^T and K^T rings; D192 alias Q^T to Q and dO^T to dO (two
epochs per edge on each one-stage ring). The compute warps of both CTAs arrive on CTA 0's `s_empty`, `dp_empty`,
`ds_full`, `dkdv_empty`, the reduce warps on `dq_empty`. dS is exchanged: each CTA keeps one 64-column half and
bulk-copies the other (`sdSx` staging) into the peer's `sdS` (`ds_full_cluster`); each CTA's relay warp (14)
forwards that completion to CTA 0 (`ds_leader_cluster`), which waits before dQ. D192's `sdSx` aliases the dQ
reduction staging (`dq_empty_cluster`). The epilogue stages dK/dV in the K and V buffers. Both MMA warps exchange
`tmem_dealloc_bar` before the pair deallocation.

## Decomposition

| Task | Instance | Takes from the launch |
|---|---|---|
| `backward` (one-CTA) | every thread, before the roles | the plan words (R) and the task's plan entries (query blocks, packed masks, write orders) |
| `mma`, `compute`, `reduce` (one-CTA) | warp 12; the compute warps until their last edge; warps 0-3; one per CTA each | the plan reads again (R); `mma` the dV and dK columns, `reduce` the dQ staging `sdQ`; per edge (reduce warps): the query block's dQ rows (ADD) |
| `load` (one-CTA) | warp 13, one per CTA | K, V, the Q stages and dO buffer it fills, the query blocks (R); per edge the Q and dO boxes, K's and V's with the first, the LSE and sum rows (R) |
| `epilogue` (one-CTA) | the compute warps after their last edge | the staging no load fills; the key block's dK/dV accumulator rows (ADD) or output rows (W) |
| `load`, `mma`, `compute`, `reduce`, `relay` (cooperative) | per role and CTA (item: the cluster's task); `mma` between the allocation's and the deallocation's `bar.sync 5` | `load`: its CTA's Q, K, V, dO and their transposes' buffers, the plan entries, per edge its boxes and LSE and sum rows (R); `mma` (CTA 0): both CTAs' Tensor Memory; `compute`: the dS half it writes in both CTAs, its exchange staging (D192: the start of the dQ staging), the plan entries, at the end its 128 keys of dK/dV (ADD or W); `reduce`: its dQ staging (D192: past the exchange staging), the plan entries, per edge the rank's half of the dQ rows (ADD); `relay`: none |

| Link | Contract | Giver → taker | Memory |
|---|---|---|---|
| `q_full`, `do_full` (+ `qt_full`, `kt_full` cooperative) | Mbarrier, target (TMA; armed by `mk.arm`) | each CTA's loader → MMA | the stage (cooperative: each CTA's own, the MMA takes both), K / V / K^T with the first fill |
| `q_empty`, `do_empty` (+ `qt_empty`, `kt_empty`) | Mbarrier, tcgen05 commit (cooperative: `cta_group::2`, multicast to both CTAs); init gives | MMA → loader | the stage, when a later edge refills it; the first cycle and the drain carry none (the Task holds the buffers from its start) |
| `dkdv_full` | Mbarrier, tcgen05 commit | MMA → compute | the epilogue's staging (one-CTA: in the dO and Q buffers; cooperative: in V and K, each warp the 32 rows it stores) |
| `ds_empty` (cooperative) | Mbarrier, `cta_group::2` commit, multicast; init give | MMA → compute | dS of both CTAs (each CTA's compute takes the half it writes, its own and the peer's by its bulk copy) and, in D128, the exchange staging `sdSx` |
| `ds_full` (cooperative) | Mbarrier on CTA 0's `ds_full`, `remote=0` | each compute warp of both CTAs (lane 0, after `bar.sync 3`) → MMA | the CTA's own dS half |
| `ds_exchange` (cooperative) | Mbarrier on the peer's `ds_full_cluster`, `remote=peer` | the sender lane's copy (target, its arming arrive) → the peer's relay warp | the rows the copy writes into the peer; the sender's `sdSx` |
| `ds_leader` (cooperative) | Mbarrier on CTA 0's `ds_leader_cluster`, `remote=0` | each CTA's relay warp → MMA | the rows the peer's copy wrote into the relay's CTA; the peer's `sdSx` the copy read |
| `dq_full` (cooperative) | Mbarrier, `cta_group::2` commit, multicast | MMA → reduce | dQ's columns; D192 also the start of the dQ staging (the `sdSx` it aliases) |
| `s_full`, `dp_full` (cooperative) | Mbarrier, `cta_group::2` commit, multicast | MMA → compute | S's columns; dP's columns |
| `s_empty`, `dp_empty`, `dq_empty` (cooperative) | Mbarrier on CTA 0's barrier, `remote=0`, lane 0 of each warp; init gives (D128 `s_empty`, `dp_empty`; both `dq_empty`) | compute, reduce → MMA | D192: S's upper half (384-448), P with dP/dS (320-512); D128: P (all of S on the first edge), dP/dS; dQ's columns |
| `lse_full`, `sum_full`, `lse_empty`, `sum_empty` | Mbarrier: `mk.arm`, the bulk copy and the arrive (target); 8 thread arrivals; init gives | each CTA's loader ↔ compute | the LSE / sum rows |
| `dq_free` (D192) | Mbarrier on `dq_empty_cluster`, lane 0 of each reduce warp; init give | reduce → compute | the exchange staging (the start of the dQ staging) |
| `s_full`, `dp_full`, `dq_full` (one-CTA) | Mbarrier, tcgen05 commit | MMA → compute, compute, reduce | S, dP's 128 columns, dQ (the first `tile_dim` of dP's columns) |
| `s_empty`, `dq_empty` (one-CTA) | Mbarrier, 8 / 4 thread arrivals; init gives | compute / reduce → MMA | S with P; dQ |
| `dp_empty` (one-CTA) | Mbarrier, 8 thread arrivals; init give | compute → MMA | dP's columns past dQ's on the init give only: the loop's arrivals order, and the columns travel with `ds_full` |
| `ds_full` / `ds_empty` (one-CTA) | Mbarrier, 8 thread arrivals / tcgen05 commit; init give | compute → MMA → compute | `sdS`; `ds_full` also dP's columns with dS in TMEM |
| `dkdv_empty` | Mbarrier, thread arrivals (cooperative: on CTA 0's, `remote=0`); init gives without memory | epilogue → none | the dV, dK columns (the last use) |
| `dq_order`, `dk/dv orders` (deterministic) | Counter on the semaphore words, host-zeroed (init gives at `(word, 0)`) | the previous writer of a word → the next | none: the reductions are ADD shares; the counter orders their issue |

No link has its giver and its taker in one instance (decomposition.md §1.3): in both kernels every role is a Task
of its own. In the one-CTA kernel TMEM is allocated, published and deallocated outside the Tasks, and the named
barriers stay inside `compute`, `reduce` and `epilogue`. In the cooperative kernel the TMEM hand-offs follow the
columns' reuse: in D128 S (0-128) goes to the compute warps, its upper half
comes back with the previous edge's dS release (`ds_full`, after the S loads) for the dQ MMA, P with `s_empty`; in
D192 S (320-448) overlaps dP (384-512) and dQ (416-512), so `s_empty` returns S's upper half right after the loads
and `dp_empty` P with dS. The two CTAs' barriers of
`ds_exchange` share a link:
tile e's handoff on CTA r's barrier is `2e + r`. The Q/dO
rings need links: their buffers are refilled by a TMA after the MMA's commit, and a commit does not carry the
committing thread's observations (here the previous TMA's completion) to the waiter; the give records them. The same
holds for the epilogue staging (TMA-written K/V/Q/dO, overwritten after `dkdv_full`) and for the exchanged dS and
its staging (rewritten after `ds_empty`, `dq_full`).

The deterministic semaphores order the issue of bulk reduce-adds into the same rows; each reduction is an atomic
add (an ADD share, as in the non-deterministic kernel), so the counters carry no memory. The source waits for
equality with its turn; the Counter take waits for `>=` it, the same value (no later writer can pass a waiting
one), and its release is the same `red.release.gpu.add`.

## Differences from the original

The links spell the source's waits, arrives and commits. The changes, in both kernels unless named:

1. **Arming order.** The loaders arm each TMA ring with one `arrive.expect_tx` before the copies. A target give
   publishes the copies issued before it, so the program keeps the arm at the source's place as `expect_tx`
   (`mk.arm`) and arrives (`mbarrier.arrive`) after the copies: one more instruction per fill, in the loader. The
   cooperative CTA 0 arrives, CTA 1 (whose copies complete on CTA 0's barrier) gives without an instruction, a
   branch on the rank after the copies.
2. **TMEM fences after a wait.** PTX 9.3 §9.7.17.6.4: after the synchronization that orders another thread's
   tcgen05 operations before one's own, "tcgen05.fence::after_thread_sync is needed". The source has none. Added
   where a thread accesses TMEM another thread accessed: the MMA warp before dV (after `s_empty`), dK (after
   `ds_full` / `dp_empty`), dP (after `dq_empty`, `dp_empty`), the cooperative QK (after `dq_empty`); the compute
   warps before loading S (after `s_full`), storing P (after the `bar.sync 3` between the warpgroups' S loads and P
   stores), loading dP (after `dp_full`), storing dS (after `bar.sync 3`, `ds_empty`), loading dK/dV (after
   `dkdv_full`); the reduce warps before loading dQ (after `dq_full`).
3. **TMEM fences before a release.** The producer side: `tcgen05.fence::before_thread_sync` after the compute warps'
   `tcgen05.wait::ld` / `wait::st` before `bar.sync 3`, `s_empty`, `dp_empty`, `dkdv_empty` (and so before the
   deallocation barrier), and after the reduce warps' `wait::ld` before `dq_empty`.
4. **Overwriting dS.** The compute warps store the next edge's dS (generic proxy) over the shared buffers the
   previous dQ MMA (and, cooperative, the dS exchange copy) read through the async proxy, ordered only by
   `ds_empty`. Kept as in the original, without a proxy fence: the checker does not report a generic write after an
   async-proxy read.
5. **The cooperative epilogue staging** (cooperative only). The compute warps stage dK and dV in the K and V
   buffers, which the MMAs read through the async proxy, after `dkdv_full` without a proxy fence (the one-CTA source
   has one there). Kept as in the original, as change 4.
6. **Cluster scope of the cross-CTA arrivals** (cooperative only). Both CTAs' compute and reduce warps arrive on
   CTA 0's `s_empty`, `dp_empty`, `ds_full`, `dq_empty` with `mbarrier.arrive.shared::cluster.b64`, the relay warps
   on CTA 0's `ds_leader_cluster`, each MMA warp on the peer's `tmem_dealloc_bar`; CTA 0's MMA (and each MMA warp
   for the deallocation) waits with an unqualified `try_wait.parity`. PTX 9.3 §9.7.14.16.16 (`mbarrier.arrive`):
   "If the `.sem` qualifier is absent, `.release` is assumed by default ... If the `.scope` qualifier is not
   specified then it defaults to `.cta`"; §8.7: operations are morally strong only if each "specifies a scope that
   includes the thread executing the other operation". So nothing orders CTA 1's accesses before CTA 0's. Kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).
7. **Deterministic orders.** The semaphore waits wait for `>=` their turn instead of `==` (the Counter contract;
   the same value is reached, no later writer can pass a waiting one) and drop the source's `-1` initialization of
   the polled value; the release is the same `red.release.gpu.global.add.s32`.

8. **The dS exchange** (cooperative only). The source routes each CTA's dS to CTA 0's MMA through CTA-scope arrivals
   from the other CTA (change 6): the compute warps' `ds_full`, and the relay warp's `ds_leader_cluster` after the
   peer's bulk copy into this CTA completed; through them and the MMA's `ds_empty` commit each CTA learns that its
   copy has read `sdSx` before it rewrites it. Kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope). The port keeps one
   difference: the sender lane's arming `arrive.expect_tx` follows its copy instead of preceding it, so the phase
   cannot complete before the copy's give. The tx-count may go negative meanwhile (PTX 9.3 §9.7.13.15.1, range
   `-(2^20-1)` to `2^20-1`).
9. **The warp joins before lane 0 returns Tensor Memory** (cooperative, port difference). After the warp's
   `tcgen05.wait::ld` / `wait::st`, lane 0 arrives on CTA 0's `s_empty`, `dp_empty` and (D128) `ds_full` for its
   warp; as in flash_attention_backward's change 4, MK requires the other lanes' accesses ordered before that
   release, and the source's own reduce warps join with `bar.warp.sync` before their `dq_empty` arrive. The same
   `bar.warp.sync` is added before the three.
10. **The LSE and sum arming** (cooperative): as change 1, `expect_tx` at the source's place (`mk.arm`) and an
   arrive after the bulk copy.

Nothing else differs; the arithmetic, the schedule and the source's own waits are the source's.

## Frontiers

A CTA's (or pair's) work is fixed by the launch: one key task and its edges in the plan's order (no scheduler; the
static schedules are the launch's index orders). The edges turn the rings: one-CTA two Q and LSE stages, one-stage
dO, sum and TMEM handoffs, two dK/dV stages and the `sdQ` stages; cooperative one-stage Q, Q^T, K^T, dO, LSE, sum
rings (two epochs an edge at D192) and the dS exchange. CTAs meet in global memory (dQ bulk reduce-adds from every
key task, dK/dV accumulators under GQA or padded dimensions; deterministic: the dQ and dK/dV semaphores) and, in the
cooperative kernels, in the cluster (`cta_group::2` MMAs, peer arrivals, the dS exchange).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 one-CTA: two Q stages over five edges a task, the one-stage rings, the `sdQ` stages | `d16_full_mha` (5 edges a task), `d64_causal_mha` (up to 4) | small | `g_mma_fence_dv`, `g_compute_fence_p` (change 2), `g_compute_fence_s_loaded`, `g_compute_fence_p_stored` (change 3), `g_no_q_empty_take` (commit), `g_no_q_full_take` (TMA), `g_no_lse_full_wait` (bulk copy), `g_dq_no_wait_group` (bulk `wait_group.read`) |
| S1 cooperative: the one-stage rings over five edges a pair, the dS exchange buffers | `c128_full_mha_q640_k256`, `c192_full_mha_q640_k256`; `c128_causal_mha`, `c192_causal_mha` | small | `c_compute_fence_s`, `c_compute_fence_p`, `c_mma_fence_dp_d192` (change 2), `c_compute_fence_s_loaded`, `c_compute_fence_p_stored` (change 3), `c_no_s_high_release` (S's upper half), `c_no_q_full_peer`, `c_no_exchange_take` |
| S2 a key task (pair) without edges: the zero fill; a one-query sample | `d64_causal_mha`, `c128_causal_mha`, `d8_dv24_varlen_det_gqa2_local`, `c128_varlen_det_gqa2` | small | `g_short_outputs` |
| S3 the first edge (K and V with Q), the epilogue staging after the last edge, query and key tails | `d64_causal_mha`, `c128_causal_mha`, `c192_varlen_mha_document` | small | `g_k_not_carried`, `g_mma_fence_last_dk` (repair), `g_no_staging`, `c_no_staging`, `c_no_dq_staging_d192`, `g_short_box`, `c_short_box` |
| S4 the cluster: peer arrivals and waits (the source's `.cta` scope, W-scope), the dS exchange | every cooperative frontier | small | |
| S4 dQ reduce-adds from several key tasks; dK/dV accumulators of several query heads (GQA) | every frontier; `d40_dv72_det_gqa2_mixed`, `c192_det_gqa2_mixed`, `c128_det_gqa2_mixed` | small | `g_short_dq_rows`, `c_short_kv_accumulators` |
| S5 deterministic orders (the dQ and dK/dV semaphores; the source's descending-K, head-major and plain varlen schedules) | `d40_dv72_det_gqa2_mixed`, `d8_dv24_varlen_det_gqa2_local`, `d64_dv32_varlen_mha_document`, `d32_varlen_det_mha_sink`, the `c*_det_*` and `c*_varlen_*` frontiers | small | none (below) |
| S5 epilogues: TMA stores (exact MHA), vector stores (varlen MHA), FP32 accumulators (GQA, padded); D8 to D128 one-CTA, D128 and D192 cooperative; zero-stride K/V heads | the small frontiers by their comments | small | `g_compute_fence_dkdv`, `g_compute_fence_dkdv_loaded`, `c_compute_fence_dkdv`, `c_compute_fence_dkdv_loaded` (repairs) |
| S6 schedule | none: every schedule is a fixed order of the launch index | unreachable | |
| S7 benchmark per-CTA work: p22 (one-CTA, 8192 keys), the one-CTA varlen and GQA schedules (p17, p33-p36), the cooperative coverage rows (p40-p47) | the 14 `large_*` (48-208 s recorded, 14 at once) | large | |
| pressure | `pressure_p33_d64_dv64_coverage1`, `pressure_p41_d128_dv128_coverage1`, `pressure_p45_d192_dv128_coverage1` (GQA 8:1 over 16385 keys at all eight heads, one per kernel; est. 350-420 s: twice the half-head rows) | pressure | |
| PDL | none: no `griddepcontrol` | | |

Large rows that took over 200 s (p17, p33-p35, p41, p43, p45-p47) run half their heads: fewer CTAs, each with the
benchmark's keys and queries (the same edges and ring wraps a CTA), the GQA ratio kept where there is one. Cost:
edges per task and CTAs of the one-CTA kernel at p22's keys, edges per pair of the cooperative kernel.

- Added `c128_full_mha_q640_k256` and `c192_full_mha_q640_k256` (S1): no cooperative frontier gave a pair more than
  three edges.
- Removed the large `p16`, `p18`, `p20`, `p24`, `p26` (one-CTA, fixed, not deterministic, MHA: p22's schedule; their
  masks and dimensions change which edges are partial and the epilogue, which the small frontiers take).
- Added the pressure rows: the heaviest checkable benchmark rows at all their heads. The 131072-token rows (p00-p15)
  stay GPU-only benchmark rows.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers and the benchmark rows, take every value of every
  parameter and every pair of values of `head_dim`, `dtype`, `deterministic`, `varlen`, `mask_type`,
  `mask_head_mode`, `zero_stride_kv_heads` (`covering`), 33 of the 289 (was none).
- Controls 61 -> 37. Removed by class: `g_no_do_empty_take`
  (`g_no_q_empty_take`: a commit-released stage refilled), `g_no_do_full_take` (`g_no_q_full_take`: TMA completion),
  `g_short_lse`, `g_short_masks` (`g_short_box`: the one-CTA kernel's declared reads), `c_short_dq_rows`
  (`g_short_dq_rows`: the dQ reduce-adds). Added `g_no_lse_full_wait` and `g_dq_no_wait_group`.
- No control for the deterministic semaphores (change 7): the orders they impose are among ADD shares, which MK does
  not order (Known gaps); removing a semaphore take leaves the adds commuting.
- Repair controls: one site per (kernel, situation, mechanism) of each change (one-CTA and cooperative kernels are
  separate situations). Change 2, one-CTA: an mbarrier wait `g_mma_fence_dv` (stands for `g_mma_fence_dk`,
  `g_mma_fence_dp`, `g_compute_fence_s`, `g_compute_fence_dp`, `g_compute_fence_ds`, `g_reduce_fence_dq`), the named
  barrier `g_compute_fence_p`, the last dK after the loop `g_mma_fence_last_dk`, the epilogue `g_compute_fence_dkdv`;
  cooperative: `c_compute_fence_s` (for `c_mma_fence_qk`, `c_mma_fence_dv`, `c_mma_fence_dk`, `c_compute_fence_dp`,
  `c_compute_fence_ds`, `c_reduce_fence_dq`), `c_compute_fence_p`, `c_compute_fence_dkdv`, D192's
  `c_mma_fence_dp_d192`. Change 3, one-CTA: before a named barrier `g_compute_fence_s_loaded` (for
  `g_compute_fence_dp_loaded`), before an arrive `g_compute_fence_p_stored` (for `g_compute_fence_ds_stored`,
  `g_reduce_fence_dq_loaded`), the epilogue `g_compute_fence_dkdv_loaded`; cooperative: `c_compute_fence_s_loaded`
  (for `c_compute_fence_dp_loaded`), `c_compute_fence_p_stored` (for `c_compute_fence_ds_stored`,
  `c_reduce_fence_dq_loaded`), `c_compute_fence_dkdv_loaded`.

## GPU

The GPU runs every frontier, the pressure frontiers, `gpu_only` and the 48 benchmark rows (`BENCH_CONFIGS`) against
the original on the same data (`data.prepare_data`: the cuDNN Frontend mask plan, forward and row statistics). On a
frontier the plan arrays the launch passes must equal those MK checked (frontier.py `_plan`, rebuilt on the CPU from
the mask); `gpu_inputs` raises otherwise and the case fails (`_check_planner`). Where
the original's own result depends on the order of floating-point additions from several CTAs (when not
deterministic: the dQ accumulator always, the dK/dV accumulators under GQA), two runs of the original differ, and the
program agrees within that spread (frontier.py `gpu_same`); everything else, the deterministic accumulators
included, byte for byte.

## Known gaps

- The 131072-token benchmark rows (p00-p15, the cooperative kernels' closed plans p00 causal and p06 Longformer and
  the task-major irregular grids) run on the GPU only: a cooperative task there visits up to 1024 query blocks.
- MK does not check the deterministic write order: the reductions are ADD shares (atomic adds), which commute, so
  removing a semaphore wait leaves MK clean. The GPU comparison checks the deterministic cases byte for byte.
  PTX does not guarantee that order either: a writer releases its semaphore after `cp.async.bulk.wait_group.read`,
  which waits only until the reductions "have completed: reading from the tensormap the reading from their source
  locations", not "Writing to their respective destination locations" (PTX 9.5 cp.async.bulk.wait_group), so the
  next writer's reductions may take effect before its own. The original's
  determinism rests on the hardware applying them in issue order, which PTX does not state.
