# VSA multishape forward migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/vsa/vsa_multishape.py"
sha256 = "b21f5af385ce266e4084cf6d8c196a9c1d062e154dbf87280c3c212bed113938"
```

The legacy port (since removed) annotated the PyPI 0.1.2.post1 copy with the old Tile/boundary
API. After the API renames (`txl.If`/`Then` to `if_`/`then_`, `Cast` to `cast`, the launch through `device_entry`,
`backend_config`) the kernel bodies are equal. Its program added no synchronization; it is not migrated: this port
starts from the current source.

## Kernel

The entry (`get_kernel`, `_get_executable`) returns one of two persistent factories, chosen by `_dispatch_shape`
from the shape and the SM count; each CTA (16 warps) runs tasks `cta, cta + num_ctas, ...` (one 128- or 64-row
query block of one head), and its roles loop over the same task sequence.

- `make_attention_kernel_blk128` (block 128; `complete_pairs` when top-k is even, `sid_fifo` when top-k >= 128,
  always a static shape). Warp 14 (load) TMA-loads the task's Q (`q_full`/`q_empty`, one stage) and its
  `n_iter` K and V blocks through a five-stage ring (`kv_full`, armed with `arrive.expect_tx`; `kv_empty`, by
  `tcgen05.commit`), K0, K1, then V(i), K(i+2), then the last two V. Warp 12 (MMA) allocates 512 TMEM columns
  and issues QK of stream `s = i & 1` into S columns `128 s` and PV into O columns `256 + 128 s`, reading P
  from the upper half of the other stream's S region (`64 + 128 (1 - s)`). Softmax warps 0-3 / 4-7 (stream 0 / 1)
  load S, compute P, store it in four fragments (`spo_empty` after three, `plast_full` after four), free S
  (`s_consumed`) and pass the rescale factor and the final statistics to correction warps 8-11 through
  `stats_smem` and named barriers `3 + 4 s + w` (`stats_empty` back). Before storing P a softmax warpgroup waits
  for its previous PV (`pv_done`) and for the peer stream's S load (`s_consumed`). The correction warps rescale
  O after `pv_done`, combine the two accumulators into `o_smem` after `oacc_full`, and hand it to warp 13
  (`oepi_full`), which TMA-stores it and frees it (`oepi_empty`). `bar.sync 2` (416 threads) publishes the TMEM
  address and orders the deallocation. Before the role dispatch warp 14 issues the first task's Q
  (`EARLY_ISSUE`).
- `make_attention_kernel_blk64` (block 64; `cross_alias`, `full_blocks` without block lengths,
  `complete_groups` when also top-k % 4 == 0, a static shape for the listed top-k values). Like blk128, with
  four 64-key blocks a stage (`tcgen05.mma.ws`, M = 64, N = 256): the K and V rings alias one 192 KiB region
  of six 32 KiB pieces (K stage `j` = pieces `2j, 2j + 1`, one per 64-column band; a V group = two pieces of two
  blocks each), `kv_full`/`kv_empty` per piece. Without `cross_alias`, P overwrites S in place and there is no
  `s_consumed`/`pv_done`. The correction warps write the output rows to global memory themselves after
  combining the two lane halves with the partner warp `c ^ 2` through `xchg` and named barriers `11 + (c & 1)`.

## Decomposition

One Task per role and CTA (item: the CTA; the softmax warps one per CTA and stream): the roles of a CTA run the
same task sequence, and the CTA keeps its shared memory and TMEM across tasks.

| Task | Instance | Takes from the launch |
|---|---|---|
| `mma` | warp 12 | both score stages' columns (blk64 with cross aliasing and one group: not U[1]), R the block lists (and lengths) |
| `softmax` | warps 0-3, 4-7, one per CTA and stream | R the block lists (and lengths) |
| `correction` | warps 8-11 | both accumulators (its lane quarter), blk64 `xchg`, R the block lists (and lengths); per task (blk64): each thread's 32 output words |
| `epilogue` | warp 13 (blk128) | R the block list; per task: W the output box |
| `load` | warp 14, one per CTA (with the early Q fill before `bar.sync 0`) | R the block lists (and lengths), Q's buffer with the early fill (its first fill has no `q_empty` wait); per task: R the Q box and each K/V box |

| Link | Contract | Giver → taker | Memory |
|---|---|---|---|
| `q_full` | Mbarrier, target (TMA, armed with `tx`, predicated on the issuing lane) | load warp → MMA warp | Q's buffer |
| `q_empty` | Mbarrier, tcgen05 commit | MMA warp → load warp | Q's buffer |
| `kv_full` | Mbarrier, target (TMA, `tx`, predicated) | load warp → MMA warp | the stage (blk128) or the piece (blk64) |
| `kv_empty` | Mbarrier, tcgen05 commit; init gives for the first cycle | MMA warp → load warp | the stage or the piece |
| `spo_full` | Mbarrier, tcgen05 commit | MMA → softmax | S[s] (blk64 without cross aliasing: with O[s] once a PV preceded the QK) |
| `spo_empty` | Mbarrier, 256 thread arrivals | softmax, correction → MMA | P's first three fragments; O[s] |
| `plast_full` | Mbarrier, 4 arrivals | softmax → MMA | P's last fragment (without cross aliasing the rest of S[s]); after a stream's last stage of a task also S[s]'s lower half L (with one blk64 group also its upper half U) |
| `s_consumed` | Mbarrier, 128 arrivals, four slots | softmax of stream s → MMA, the other stream's softmax | L (and U of stream 0's first stage) to the MMA; U, where the other stream's P goes, to its softmax |
| `pv_done` | Mbarrier, tcgen05 commit; init gives | MMA → correction, softmax | O[s]; the other stream's U before a stream's last P that reuses it (blk128 stream 1; blk64 stream 1 with an even, stream 0 with an odd group count) |
| `oacc_full` | Mbarrier, tcgen05 commit | MMA → correction | O[s] |
| statistics (named barriers `3 + 4 s + w`) | NamedBarrier, 64 threads | softmax warp → correction warp | the warp's statistics cells (blk64 without cross aliasing: with O[s] after the first stage) |
| `stats_empty` | Mbarrier, 128 arrivals; init gives | correction → softmax | the statistics cells |
| `oepi_full` / `oepi_empty` (blk128) | Mbarrier, 128 / 1 arrivals; init give | correction → epilogue → correction | `o_smem` |

No link has its giver and its taker in one instance (decomposition.md §1.3). S[s] is columns `[128 s, 128 s + 128)`,
its lower half L and upper half U; with cross aliasing stream s's P lives in the other stream's U; O[s] is columns
`[256 + 128 s, 384 + 128 s)`. The partner exchange (blk64, named barriers 11-12) stays inside `correction`. TMEM is
allocated, published and deallocated (`bar.sync 2`) outside the Tasks. Barrier initialization, the tensormap and
block-list prefetches stay outside the Tasks.

## Differences from the original

The links spell the source's own waits and commits (`bar.wait(stage, phase)`, `tcgen05.commit` predicated on the
MMA warp's elected lane, `arrive.expect_tx` predicated on the load warp's). Each repair below is tagged
`# Port (<site>)` in `program.py`; its control removes it (frontier.py, `no_<site>`).

1. **Arming order** (port difference). The load warp arms `q_full` and `kv_full` with `arrive.expect_tx` before
   the copies; a target give publishes the copies issued before it, so the program arms after them (the early Q
   issue included). The phase still completes only when both the arrival and the bytes have landed (the
   tx-count may go below zero meanwhile, PTX 9.3 9.7.14.16.3).
2. **TMEM fences after a wait** (defect of the original). PTX 9.3 9.7.17.6.4.2, after the mbarrier wait that
   observes a `tcgen05.commit`: "As `tcgen05.ld` is an asynchronous operation, the instruction
   `tcgen05.fence::after_thread_sync` is needed"; 9.7.17.6.3: the fences "compose with execution ordering
   instructions ... to establish an ordering between the `tcgen05` operations across threads", and
   9.7.17.6.4.3-4 show the consumer's fence after a wait on another thread's `tcgen05.ld`/`st`. The source has
   none. Added after: the softmax's `spo_full` wait (`s_full`: loading S), its `pv_done` and peer `s_consumed`
   waits (`p_wait`: storing P over the previous P and the peer's S); the MMA warp's `s_consumed` wait
   (`mma_s_free`: QK overwrites S), `spo_empty` waits (`mma_p`, `mma_p2`, `mma_p3`: PV reads P, accumulates
   into the rescaled O) and `plast_full` wait (`mma_plast`); the correction's `pv_done` wait (`corr_pv`; blk64
   without cross aliasing: the statistics barrier, below) and `oacc_full` waits (`corr_oacc`).
3. **TMEM fences before an arrive** (defect of the original). PTX 9.3 9.7.17.6.3: "An asynchronous `tcgen05`
   operation prior to a `tcgen05.fence::before_thread_sync` is ordered before all subsequent `tcgen05` and the
   execution ordering operations"; 9.7.17.6.4.4 shows it between the producer's completed `tcgen05.ld`/`st` and
   its arrive. Added before: the softmax's `s_consumed` arrive (`s_free`), `spo_empty` arrive (`p_publish`,
   `p_publish2`) and `plast_full` arrive (`p_last`); the correction's `spo_empty` arrive after a rescale
   (`corr_rescale`) and its item-end frees of O (`corr_free`; blk128 also the TMEM release `bar.arrive 2`).
4. **Load completion before freeing S** (defect of the original). blk64 without cross aliasing: the softmax loads
   all 128 S columns, overwrites the first 64 with P, and frees the region with `plast_full` (the next QK
   overwrites it) without `tcgen05.wait::ld`. PTX 9.3 9.7.17.6.4.4: "the producer threads that issue the
   asynchronous `tcgen05` instructions must explicitly wait for the instructions' completion before
   synchronizing with the consumer threads"; 9.7.17.6.4.5: "To enforce such memory orderings and avoiding
   anti-dependency hazards around `tcgen05.ld`, `tcgen05.wait::ld` must be used." Added before that arrive
   (`wait_ld`); the cross-aliased paths and blk128 wait already (before `s_consumed`).
5. **The relay fence** (port difference, MK only). blk64 without cross aliasing: the correction warps rescale O
   after the statistics barrier, without a wait of their own on the PV; the softmax observed the PV through
   `spo_full` (the QK commit tracks the earlier PV) and relays it with its statistics `bar.arrive`. MK orders
   TMEM across such a relay only through a `tcgen05.fence::before_thread_sync` in the relaying lane after its
   observation (`relay`, right after the `s_full` fence); the PTX text shows this composition (9.7.17.6.4.4,
   the composed example) without requiring it. With O[s] handed on by links (the score commit carries it to the softmax, the statistics barrier to the
   correction) the relay is a chain of handoffs and needs no fence; the fence is kept and has no control.

6. **Last P fragment after the arrive** (port difference, performance; blk64 without cross aliasing). The source's
   compiled softmax computes the fourth P fragment after its `spo_empty` arrive. With the `p_last` fence of change 3
   after the final `tcgen05.wait::st`, ptxas moves that fragment's exponentials (and the row sum) above the third
   fragment's store and the `spo_empty` arrive, and the PV starts later (`bsr_blk64_s1024_topk4`: 1.031 on KCoral,
   1.033-1.035 locally; every placement of the fence after the waits costs the same). As in
   `cudnn_sm100_bsa_forward_blk128` (its change 4), the program computes the fourth fragment's scaling FMAs after the
   arrive (`b64.pin_last`). The one-Task port made their offset depend on the arrive's returned state (a signed
   zero), which a link's arrive does not return, so ptxas may move them earlier again (the one-Task port measured
   locally `bsr_blk64_s1024_topk4` 1.004, `bsr_blk64_s1024_topk8` 0.987, `bsr_blk64_s2048_topk8` 1.004).

## Frontiers

A frontier is an entry configuration (`original._config`'s keys) and the SM count `_dispatch_shape` sizes the
grid for; the kernel is the one `_get_executable` builds for it (the dispatch's specialization, exponent emulation
mode and ptxas level). The persistent schedule is static (task `cta + k * num_ctas`): fewer SMs than tasks put
several tasks on every CTA, so the Q buffer (one stage), the K/V ring (five stages; blk64 six pieces), the S/P/O
regions, the statistics, the partner exchange and the output staging are reused across tasks. No memory changes
hands between CTAs.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 blk128: 4-8 tasks a CTA, the five-stage ring wrapping, two streams | `b128_s1024_h2_topk6_rescale_sm2`, `b128_s1024_topk3_sm2` | small | difference 1 `b128_kv_full_without_stage`; difference 2 `no_b128_s_full` (after a commit's wait), `no_b128_mma_p` (after waits on arrives), `no_b128_mma_s_free` (S released); difference 3 `no_b128_p_publish` (P forward), `no_b128_s_free` (S release); links `b128_no_kv_empty_take` (commit), `b128_no_kv_full_take` (TMA); raw `b128_sm_no_spo_full_wait`, `b128_mma_no_s_consumed_wait`, `b128_mma_no_spo_empty_wait` (waits), `b128_mma_no_spo_full_commit` (commit), `b128_sm_no_s_consumed_arrive` (arrive), `b128_sm_no_wait_ld` (wait::ld), `b128_sm_no_p_wait_st` (wait::st), `b128_corr_no_stats_sync` (named barrier); staging `b128_epi_no_oepi_full_wait`, `b128_corr_no_oepi_empty_wait`, `b128_epi_no_wait_group_read` (bulk wait_group.read), `b128_corr_no_proxy_fence` (proxy fence) |
| S1 blk64: 8-12 tasks a CTA, K and V aliasing the six pieces, cross aliasing or not | `b64_s1536_topk24_rescale_sm2`, `b64_s1024_topk12_rescale_sm2` | small | difference 2 `no_b64_s_full`, `no_b64_mma_p`, `no_b64_mma_p2` (P in place), `no_b64_mma_s_free`; difference 3 `no_b64_p_publish`, `no_b64_p_publish2`, `no_b64_s_free`; difference 4 `no_b64_wait_ld`; links `b64_no_kv_empty_take`, `b64_no_v_kv_empty_take` (a V group over K's pieces), `b64_no_k_kv_full_take`, `b64_half_piece`; raw `b64_sm_no_spo_full_wait`, `b64_mma_no_s_consumed_wait`, `b64_mma_no_spo_empty_wait_cross`, `b64_mma_no_spo_empty_wait`, `b64_mma_no_spo_full_commit`, `b64_sm_no_s_consumed_arrive`, `b64_sm_no_spo_empty_arrive` (the pinned arrive, change 6), `b64_sm_no_wait_ld`, `b64_sm_no_p_wait_st`, `b64_corr_no_stats_sync`, `b64_corr_no_exchange_sync`, `b64_corr_no_exchange_reuse_sync` (the partner exchange and its reuse) |
| S2 a fully masked stage (top-k 1), stream 1 idle (one group) | `b128_s256_topk1_sm1`, `b64_s256_topk4_sm2` | small | `b128_mma_no_oacc_full_commit`, `b64_mma_no_oacc_full_commit` |
| S3 the first cycle (init gives), a padded last stage or group (top-k 3, 9, 22, 129), block lengths (partial blocks), the task's end (O combined and freed, the output box) | `b128_s1024_topk3_sm2`, `b64_s1024_topk9_sm2`, the `lens` frontiers | small | `b128_no_kv_empty_init`, `b64_no_kv_empty_init`, `no_b128_corr_oacc`, `no_b128_corr_free`, `no_b64_corr_oacc`, `no_b64_corr_free` (differences 2, 3), `b64_mma_no_spo_full_commit` (padded group), `b128_corr_no_final_wait_ld`, `b64_corr_no_o_free_wait_ld`, `b128_no_o_smem`, `b128_short_kv_box`, `b128_short_o_box`, `b64_short_k_box`, `b64_short_out_words` |
| S4 cross-CTA | none: static schedule, no clusters, no memory between CTAs | | |
| S5 blk128 / blk64; complete pairs; cross aliasing; full blocks or lengths; complete groups; head-shared masks; rescales | one small frontier each (their comments) | small | rescale: `no_b128_corr_pv`, `no_b128_corr_rescale`, `no_b64_corr_pv`, `no_b64_corr_rescale`, `b128_corr_no_pv_done_wait`, `b128_corr_no_rescale_wait_st`, `b64_corr_no_pv_done_wait`, `b64_corr_no_rescale_wait_st` |
| S5 the block-id FIFO (top-k >= 128, in registers: no synchronization of its own), 128 and 129 blocks a task | `b128_s16384_topk128_fifo_sm16` (139 s recorded), `b128_s16512_topk129_fifo_sm16` (150 s) | large | |
| S6 schedule-dependent distribution | none: static | | |
| S7 the benchmark's per-CTA work (1-7 tasks a CTA, up to 156 blocks a task) | the small frontiers (more tasks a CTA), the FIFO frontiers (128-129 blocks a task) | small, large | |
| pressure | `pressure_bsr_blk64_s4096_topk48` (512 tasks of twelve groups; 103 s recorded as a large frontier), `pressure_pooled_blk128_s16384_topk64` (1024 tasks of 64 blocks; est. 470 s, twice the top-k 32 row's 236 s) | pressure | |
| PDL | none: no `griddepcontrol` | | |

- The FIFO frontiers small -> large (139 s and 150 s recorded; the smallest FIFO configuration is 128 tasks of 128
  blocks).
- Large benchmark rows on 148 SMs: removed `large_bsr_blk64_s1024_topk4`, `large_bsr_blk64_s1024_topk12`,
  `large_bsr_blk64_s2048_topk8`, `large_bsr_blk64_s2048_topk24` (one or two tasks a CTA: the small frontiers' CTAs
  run more), `large_pooled_blk128_s16384_topk13`, `large_pooled_blk128_s16384_topk32` (about seven tasks a CTA of
  13 and 32 blocks: the small frontiers and the FIFO frontiers reach more); `large_bsr_blk64_s4096_topk48` ->
  pressure; added `pressure_pooled_blk128_s16384_topk64`. The GPU still compares every row (benchmark).
- `gpu_only`: none (every configuration the original builds is a benchmark row).
- Controls 118 -> 68. Kept every repair's (one per class of its sites), every `Defect`'s, one per (situation,
  mechanism) of the source's own synchronization and of the links. Bound three to the S2/S3 frontiers
  (`b128_mma_no_oacc_full_commit` on top-k 1, `b64_mma_no_oacc_full_commit` on top-k 4, `b64_mma_no_spo_full_commit`
  on top-k 9). Removed by class: repairs `no_b128_p_wait`, `no_b64_p_wait` (`no_*_mma_s_free`: after a release's
  wait), `no_b128_mma_p2`, `no_b128_mma_plast`, `no_b64_mma_p3`, `no_b64_mma_plast` (`no_*_mma_p`), `no_b128_p_last`,
  `no_b64_p_last` (`no_*_p_publish`); raw waits `*_mma_no_plast_wait`, `b64_mma_no_spo_empty_wait_tail`
  (`*_mma_no_spo_empty_wait`), `*_sm_no_stats_empty_wait`, `*_sm_no_peer_s_consumed_wait`
  (`*_mma_no_s_consumed_wait`), `*_sm_no_pv_done_wait`, `*_corr_no_oacc_full_wait` (`*_sm_no_spo_full_wait`: a
  commit's wait); commits `*_mma_no_pv_done_commit` (`*_mma_no_spo_full_commit`); arrives `*_sm_no_spo_empty_arrive`
  (blk128), `b64_sm_no_spo_empty_arrive_cross`, `*_sm_no_plast_arrive`, `*_corr_no_spo_empty_arrive`,
  `*_corr_no_stats_empty_arrive`, `b128_corr_no_final_spo_empty_arrive`, `b64_corr_no_o_free_arrive`
  (`*_sm_no_s_consumed_arrive`), `b128_epi_no_oepi_empty_arrive`, `b128_corr_no_oepi_full_arrive` (the staging
  waits); wait::st `*_sm_no_last_wait_st`, `b64_sm_no_p_wait_st_cross` (`*_sm_no_p_wait_st`); named barriers
  `*_sm_no_stats_arrive`, `*_sm_no_final_stats_arrive`, `b64_corr_no_final_stats_sync` (`*_corr_no_stats_sync`),
  `b64_corr_no_stats_exchange_sync` (`b64_corr_no_exchange_sync`); links `b128_no_q_empty_take`,
  `b64_no_q_empty_take` (`*_no_kv_empty_take`: a commit's release), `b128_no_q_full_take`, `b64_no_q_full_take`,
  `b64_no_v_kv_full_take` (`*_no_k*_full_take`: TMA completion); boxes `b128_short_q_box` (`b128_short_kv_box`),
  `b64_short_q_box`, `b64_short_v_box` (`b64_short_k_box`).
- Repair controls: difference 1 `b128_kv_full_without_stage`; difference 2 blk128 `no_b128_s_full`,
  `no_b128_mma_p`, `no_b128_mma_s_free`, `no_b128_corr_pv`, `no_b128_corr_oacc`, blk64 `no_b64_s_full`,
  `no_b64_mma_p`, `no_b64_mma_p2`, `no_b64_mma_s_free`, `no_b64_corr_pv`, `no_b64_corr_oacc`; difference 3 blk128
  `no_b128_s_free`, `no_b128_p_publish`, `no_b128_corr_rescale`, `no_b128_corr_free`, blk64 `no_b64_s_free`,
  `no_b64_p_publish`, `no_b64_p_publish2`, `no_b64_corr_rescale`, `no_b64_corr_free`; difference 4
  `no_b64_wait_ld`; difference 6 (performance) `b64_sm_no_spo_empty_arrive` (the
  pinned arrive).

Cost: blk64 sequence length (1024, 2048, 4096 at top-k 8) and top-k (8, 24, 32 at 2048), blk128 sequence length
(4096, 8192, 16384 at top-k 13), eight heads, 148 SMs.

The GPU runs every frontier on its checker inputs (byte for byte against the original), and times the 14
benchmark rows the original builds.

## Known gaps

- **The original's blk64 dynamic-shape path does not build.** `make_attention_kernel_blk64(static_grid=None)`
  passes `LaunchConfig(grid="num_ctas")`, which the pinned tvm-tirx 0.1.0 rejects ("grid must be a scalar int
  expression"). The dispatch takes that path whenever there are block lengths or top-k is not 4, 8, 12, 24, 32
  or 48: four of the 18 benchmark rows (`bsr_blk64_s2048_topk16`, `bsr_blk64_s4096_topk16` and both FastWan
  rows) fail in the original itself and are not timed. The program keeps the source; the frontiers reach the
  same code (block lengths, padded groups, seven groups) through the factory's static shape of the dispatch's own
  task count and grid (`force_static`).
