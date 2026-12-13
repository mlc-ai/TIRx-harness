# cuDNN SM100 FlexAttention forward (head dim 256) migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the module below; the kernel imports only `tirx_kernels.tirx_lite` and
`tirx_kernels.runner` (no private helper).

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/flex_attention/forward_hd256_sm100.py"
sha256 = "b0db14439ced8addfc5b3282f362807e4a1fd048d0f58b165de154606bead69b"
```

The legacy port (since removed) annotated the 0.1.2.post1 copy in the
retired Tile/boundary API and was never accepted; its one repair that still applies is the output staging's extent
(below). The program is ported from the current source.

## Kernel

A cluster of `cta_group` CTAs (1 or 2) of 12 warps per work item: one logical query tile of `128 cta_group` rows of
one query head, `fwd_work_desc[task]` = (logical m, head, batch, valid rows). The grid is every item; a cluster that
finishes claims further items with CLC `try_cancel` (CTA 0's warp 10, multicast to the cluster). An item visits
`max(partial + full, 1)` 128-key blocks of its plan row (`mask_block_*` partial blocks with per-thread mask words in
`mask_payload`, then `full_block_*`), or analytic causal blocks (`causal_dense_cta1`, `causal_dense_plan`).

- Warp 9 (Q/K load): per item Q in two 128-column halves into the two Q stages (`q_empty`, `q_full`), per block K in
  two halves through a two-stage ring (`k_empty`, `k_full`). Warp 11 (V load): per block V in two 128-column halves
  through a two-stage ring. With `cta_group` 2 each CTA loads its own rows (Q 128 rows, K 64 keys, V 64 columns) and
  completes on CTA 0's barrier, which CTA 0's leader lane arms with both CTAs' bytes.
- Warp 8 (MMA, CTA 0 only): allocates 512 TMEM columns (`bar.sync 1, 288` with softmax and correction); per block
  `score_empty`, QK into score stage `s` (columns `128 s`), `k_empty` commits, `score_full` commit; from the second
  block on `p_full`, `o_empty`, PV of the previous block from P (columns `128 s .. +64`) into O (columns 256-511),
  `v_empty`, `o_full`, `p_empty` commits; after the blocks `q_empty` for both stages and the last PV. CTA 1's warp 8
  only walks the CLC responses. Teardown: relinquish, `bar.sync 1, 288`, with `cta_group` 2 the peer handshake
  (`tmem_dealloc_bar`), deallocation.
- Warps 0-3 (softmax), per block: `score_full`, load S, `wait::ld`, arrive `score_empty` (CTA 0's), mask, row
  maximum; `stats_empty`, store (old max, safe max) to columns `128 s + 64`, `wait::st`, `stats_full`; `p_empty`,
  exponentials, store P to columns `128 s .. +64`, `wait::st`, arrive `p_full` (CTA 0's), row sum. Per item:
  `sum_empty`, the row sum into `sum_smem`, `sum_full`; the LSE row.
- Warps 4-7 (correction), per item: the first block's statistics are released unread; per later block
  `stats_full`, load the statistics, `stats_empty`, `o_full`, rescale O in TMEM, `wait::st`, arrive `o_empty`
  (CTA 0's); then `sum_full`, the row sum, `sum_empty`, `o_full`, normalize O: fixed sequences stage each
  128-column half in `o_smem` (`bar.sync 2, 128`), warp 4's elected lane TMA-stores it and waits the read; varlen
  sequences store rows directly; `wait::ld`, arrive `o_empty`.
- Warp 10 (scheduler, CTA 0): `clc_empty` (every thread of the cluster), arm `clc_full` of each CTA (lane `r` arms
  CTA `r`), `try_cancel`. Every thread of every role reads its CTA's response after `clc_full`, `fence.proxy.async`,
  arrives on CTA 0's `clc_empty`.

## Decomposition

Precedents: `cudnn_sm100_bsa_forward_blk64` (a Task per role, the TMA rings and the S/P/O hand-offs as links
between them), `cudnn_sm100_flex_attention_backward` (the cooperative kernel: one Task per cluster, `scope="cluster"`,
rings with `domain="cluster"` and `cta_group=2, cta_mask=3` commits, CTA 1's TMA give without an instruction),
`flashmla_sparse_prefill_head128_small_topk_phase1` (the CLC walk as `clc_issue` and `clc_response` Tasks between a
role's items, each role re-entering one occurrence of its Task per item).

| Task | Instance | Takes from the launch |
|---|---|---|
| `mma`, `softmax`, `correction` | warp 8, warps 0-3, warps 4-7; one occurrence per CTA (`cta_group` 1) or per cluster (`cta_group` 2, `scope="cluster"`) each; each role enters it for its setup, for each item, and for its drain | at the start: the metadata arrays (R, every role), the score stages' P and statistics columns (MMA), the output staging (correction, fixed); per item: the LSE rows (W, softmax), each output half's box (W, warp 4, fixed) or each warp's 32 rows (W, correction, varlen) |
| `qk_load`, `v_load` | warp 9 (Q, K), warp 11 (V), occurrences as the roles' | at the start: the metadata arrays (R); per item: the Q halves and each block's K or V boxes (R) |
| `clc_issue` | CTA 0's warp 10, one occurrence per CTA, entered per CLC round | none (the response comes from `clc_empty`) |
| `clc_response` | every thread of a CTA, one occurrence per CTA, entered per CLC round and role | none |

| Link | Contract | Giver → taker | Memory |
|---|---|---|---|
| `q_full`, `k_full`, `v_full` | Mbarrier, target (TMA); `cta_group` 2: `domain="cluster"` | each CTA's loader → MMA | the stage (`cta_group` 2: each CTA its own, the MMA both) |
| `q_empty`, `k_empty`, `v_empty` | Mbarrier, tcgen05 commit (`cta_group` 2: `cta_group=2, cta_mask=3`); init gives | MMA → loaders | the stage (Q: R) |
| `clc_full` | Mbarrier `remote=lane`, target (`try_cancel`, 16 bytes) | `clc_issue` → `clc_response` | every CTA's response (lane 0's give; lane 1 arms CTA 1's barrier, no memory) |
| `clc_empty` | Mbarrier `remote=0`; init give | `clc_response` → `clc_issue` | the response |
| `score_full` | Mbarrier, tcgen05 commit (as the rings') | MMA → softmax | the score stage `S[s]` (`cta_group` 2: each CTA its own) |
| `score_empty` | Mbarrier `remote=0`, `128 cta_group` arrivals; init gives | softmax → MMA | `S[s]` less P's 64 columns and the 2 statistics columns, which the softmax writes after |
| `p_full` | Mbarrier `remote=0`, `128 cta_group` arrivals | softmax → MMA | P's columns, with the statistics columns of an item's first block (the correction warps do not read them) |
| `p_empty` | Mbarrier, tcgen05 commit; init gives | MMA → softmax | none (orders P's store after the previous PV) |
| `stats_full` | Mbarrier, 128 arrivals | softmax → correction | the statistics columns (none for an item's first block) |
| `stats_empty` | Mbarrier, 128 arrivals; init gives | correction → softmax | none |
| `o_full` | Mbarrier, tcgen05 commit (as the rings') | MMA → correction | O |
| `o_empty` | Mbarrier `remote=0`, `128 cta_group` arrivals; init give | correction → MMA | O, after a rescale with the statistics columns it read |
| `sum_full` / `sum_empty` | Mbarrier, 128 arrivals; init give | softmax → correction → softmax | `sum_smem` |

Ring ids are their stages (the hardware generation tells repeats apart). The MMA waits for each Q stage at every
block (the source); the item's first wait takes the stage, the later ones take no bytes (extent 0), and the item's
`q_empty` commit returns it. No link has its giver and its taker in one instance (decomposition.md §1.3): each role
is a Task of its own. `bar.sync 2` stays inside `correction`. TMEM is allocated, published (`bar.sync 1`) and
deallocated (with `cta_group` 2 after the two MMA warps' `tmem_dealloc_bar` handshake) outside the Tasks, as in
`flash_attention4`.

TMEM: score stage `s` is columns `[128 s, 128 s + 128)`: P in its first 64, the statistics in the next 2; O is columns
`[256, 512)`. A stage's statistics columns return to the MMA through the correction's `o_empty` after the rescale
that reads them, before the MMA's QK two blocks later overwrites them.

The CLC step is its own Task because every role reads the response.

## Differences from the original

The links spell the source's waits, arrives and commits (`_wait_directly`: the linked barriers wait with the
source's `mbarrier_wait(bar, phase)`).

1. **Arming order** (as `cudnn_sm100_bsa_forward_blk128` change 1). The loaders arm `q_full`, `k_full`, `v_full`,
   and warp 10 arms `clc_full`, before the copies or the `try_cancel`; a target give publishes the copies issued
   before it, so the program arms after them. The phase still completes only when both the arrival and the bytes
   have landed (the tx-count may go below zero meanwhile: its range is -(2^20 - 1) .. 2^20 - 1, PTX 9.3
   §9.7.14.16.3).
2. **TMEM fences** (defect; as the bsa forward ports' changes 2-3). The source has no tcgen05 fence. PTX 9.3
   §9.7.17.6.4: after the synchronization that orders another thread's tcgen05 accesses before one's own,
   "tcgen05.fence::after_thread_sync is needed"; the producer fences with `tcgen05.fence::before_thread_sync`
   before the synchronization. Added where no other chain of the protocol orders the accesses (the controls show
   each one needed):
   - MMA: `fence::after_thread_sync` after `p_full` and `o_empty`, before each PV (it reads P and accumulates into
     O the threads stored).
   - Softmax: `fence::after_thread_sync` after `score_full` (before loading S); `fence::before_thread_sync` after
     the `wait::st` of the statistics (before `stats_full`) and of P (before `p_full`).
   - Correction: `fence::after_thread_sync` after `stats_full` (before loading the statistics) and after each
     `o_full` (before the rescale and the final loads); `fence::before_thread_sync` before each `o_empty`.
   The other handoffs are already ordered by these: the QK over S (`score_empty`) follows the softmax's `p_full` of
   the same block in the MMA's program order; the statistics store (`stats_empty`) and the P store (`p_empty`)
   follow the next `score_full`, whose commit completes the earlier MMAs; the correction's statistics load is
   ordered before the next QK by its `o_empty`.
3. **Cluster scope of the cross-CTA arrivals** (`cta_group` 2; defect, not repaired; as `cudnn_sm100_flex_attention_backward`
   change 6 and `flashmla_sparse_prefill_head128_small_topk_phase1` change 1). CTA 1's softmax arrives on CTA 0's
   `score_empty` and `p_full`, its correction on `o_empty`, every thread on `clc_empty`, each MMA warp on the peer's
   `tmem_dealloc_bar`, with the default `.release.cta` (`mbarrier.arrive.shared::cluster.b64`); CTA 0 waits
   `.acquire.cta`. PTX 9.3 §8.7: operations are morally strong only if each "specifies a scope that includes the
   thread executing the other operation"; §8.7.1: conflicting operations not related in causality order and not
   morally strong are a data race. Kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).
4. **Output staging extent** (declaration only). `o_smem` is declared 128 x 256 elements at `so_offset`, 32768 bytes
   past the arena's end (NumSim rejects the declaration); the kernel uses its first 128 x 128, the program declares
   that. The generated code does not change.

## Frontiers

`checker_inputs` builds cuDNN Frontend's mask plan on the CPU (frontier.py `_plan`: the plan rows' partial blocks
with their mask words, full blocks, the sequence descriptors and the work queue in the planner's order). The GPU
run of every frontier checks that `create_mask_plan`'s arrays as the launch passes them equal these
(`_check_planner`; `gpu_inputs` raises otherwise and the case fails). The operands are random. `sms` is the SM count the checker
runs on: every frontier runs through CLC on fewer SMs than clusters, so a cluster runs several items.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 the two-stage K and V rings, both Q stages, the score, P, O, statistics and sum handoffs, the output staging and the CLC response reused across blocks and items | `cta1_fixed_mha_causal_sm1` (8 items on one CTA), `cta1_fixed_mha_causal`, `cta2_fixed_mha_causal` (8 items on one cluster), `cta1_fixed_gqa4_sink_local_fp16` | small | `no_score_fence`, `no_p_full_fence` (change 2), `no_score_full_wait` (commit), `no_stats_full_wait` (thread arrivals), `no_sum_full_wait`, `no_score_wait_ld`, `no_p_wait_st`, `k_full_without_k` (TMA), `k_empty_without_k` (commit), `no_staging_bulk_wait` (bulk `wait_group.read`), `no_staging_barrier` (named barrier), `no_staging_proxy_fence` (proxy fence) |
| S2 empty plan rows (one all `-inf` block an item), without LSE | `cta1_fixed_mha_empty_nolse`, `cta2_fixed_gqa4_empty_fp16_nolse` | small | `no_score_full_wait` |
| S3 the item's last PV and final normalization; tail tiles (a one-row tail, two CTAs off the analytic plan) | `cta1_fixed_mha_causal`, `cta1_fixed_gqa4_sink_local_fp16`, `cta2_fixed_mha_document_causal` | small | `no_final_fence`, `no_final_release_fence` (repairs), `short_out_box`, `short_k_box` |
| S4 the CTA pair: peer arrivals and waits (the source's `.cta` scope, W-scope), the deallocation handshake, CLC multicast | the `cta2_*` frontiers | small | `no_score_empty_wait` (peer arrivals) |
| S4 CLC: a cluster cancels other clusters' launch and takes their items | every frontier | small | `clc_full_without_response` (try_cancel completion), `clc_empty_without_response` (every thread's arrive), `no_clc_proxy_fence` |
| S5 the analytic causal plans / the general plan (partial and full blocks); fixed (TMA-stored output) / varlen (direct row stores); GQA 4 (ternary maximum, pipelined rescale), fp16; per-head masks; no LSE; the rescale path | the small frontiers by their comments | small | `no_rescale_fence`, `no_rescale_release_fence` (repairs), `no_rescale_o_full_wait` |
| S5 TMEM allocation before the softmax and correction warps read the mailbox | every frontier | small | `no_tmem_mailbox_barrier` |
| S6 the CLC schedule: every item on one CTA (one cluster) | `cta1_fixed_mha_causal_sm1`, the `cta2_*` frontiers (`sms` 2) | small | `clc_full_without_response`, `k_empty_without_k` |
| S7 benchmark per-cluster work (about 28 items a cluster): local (cta 1, 5 blocks an item), sink-local (cta 2, varlen GQA 4), document-causal (items of up to 64 blocks) | `large_local_bf16_cta1_fixed_mha_s3584_sm4` (25 s), `large_sink_local_fp16_cta2_varlen_gqa4_s4096_sm4` (41 s), `large_document_causal_bf16_cta1_fixed_h1_s16384_sm5` (145 s) | large | |
| pressure | `pressure_local_bf16_cta1_fixed_mha_lse` (the benchmark row at 131072 tokens on 148 SMs: 4096 items of 5 blocks, 4096 CTAs, about 28 items a CTA through CLC; est. 650-900 s: 37 x the large local frontier's 112 items, within the limit only if the NumSim floor is 180 s or more) | pressure | |
| PDL | none: no `griddepcontrol` | | |

Cost: items a CTA (local, 8 to 32), blocks an item (causal, one head), items a cluster (sink-local, two CTAs).

- Added `cta1_fixed_mha_causal_sm1` (S1, S6): the one-CTA frontiers ran on two SMs, four items a CTA.
- Real-budget backstop: `pressure_local_bf16_cta1_fixed_mha_lse`, the cheapest benchmark row (local mask) on the device's 148 SMs; every other frontier runs on 1-5 SMs. `sms` is the checker's SM count only: the GPU runs the same launch.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers and the benchmark rows, take every value of every
  parameter and every pair of values of `mask`, `cta_group_size`, `sequence_mode`, `dtype`, `per_head_mask`,
  `return_lse` (`covering`), 5 of the 9 (was none).
- Controls 47 -> 27. Removed by class: `no_p_full_wait`, `no_o_empty_wait`
  (`no_score_empty_wait`: CTA 0's wait for the pair's arrivals), `no_stats_empty_wait`, `no_sum_empty_wait`
  (`no_stats_full_wait`, `no_sum_full_wait`: thread-arrival handoffs), `no_p_empty_wait`, `no_final_o_full_wait`
  (`no_score_full_wait`: a commit's wait), `no_rescale_wait_st` (`no_p_wait_st`), `no_final_wait_ld`
  (`no_score_wait_ld`), `no_staging_reuse_barrier` (`no_staging_barrier`), `q_full_without_q`, `v_full_without_v`
  (`k_full_without_k`), `q_empty_without_q`, `v_empty_without_v` (`k_empty_without_k`), `short_lse`, `short_out_rows`
  (`short_out_box`, `short_k_box`: the declared global memory).
- Repair controls: one site per (situation, mechanism) of each change. Change 2: after a wait in the loop
  `no_score_fence` (stands for `no_pv_fence`, `no_stats_load_fence`), before an arrive in the loop `no_p_full_fence`
  (for `no_stats_full_fence`), after and before at the item's end `no_final_fence` (for `no_last_pv_fence`),
  `no_final_release_fence`, the rescale `no_rescale_fence`, `no_rescale_release_fence`.

## GPU

The GPU runs every frontier, `gpu_only` and the 128 benchmark rows (`BENCH_CONFIGS`, 131072 tokens) against the
original on the same data (`original.prepare_data`), both with the original's ptxas register-usage level.

## Known gaps

- The 131072-token rows other than the pressure row run on the GPU only (a causal item there visits 1024 blocks);
  the large frontiers keep their per-cluster work except the longest items of causal, document-causal, HSTU, tree
  and longformer masks.
- The contiguous full-block HSTU load order (`contiguous_full_hstu_fixed`) exists only at 131072 tokens; it changes
  the loaders' block indices, not their synchronization, and runs on the GPU only.
- Upstream Racecheck and Synccheck do not run on the varlen frontiers (NumSim rejects the Q/K/V TensorMaps' zero batch
  stride) and are incomplete on the marker-erased two-CTA program (no model of the
  `fence.release.sync_restrict` helper of the `shared=True` link, as in `flash_attention_backward`).
- Upstream Racecheck and Synccheck run on the small frontiers only.
