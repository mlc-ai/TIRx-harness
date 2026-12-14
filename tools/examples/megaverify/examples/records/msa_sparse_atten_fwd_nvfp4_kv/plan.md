# MSA sparse-attention forward over NVFP4 K/V: migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/msa/sparse_atten_fwd_nvfp4_kv.py"
sha256 = "077b4f190b6da0889df75e013ff895d671c7a4284d6e11c5585d988bd31c115d"
```

The legacy port (since removed) annotated the PyPI 0.1.2.post1 copy with the
old tile/boundary API; its tiles split every role per query group. This port starts from the current source and
follows the decomposition of the BF16/FP8 sibling (`msa_sparse_atten_fwd`), whose kernel this one shares except for
the K/V path. The legacy port's two repairs carry over: warp 15's `setmaxnreg` gated (difference 3) and the work
records' KV block completed in the inputs (Inputs).

## Kernel

One CTA of 16 warps per work item of the flat schedule; the grid is the schedule's capacity, and a CTA with
`block >= work_count` does no work. An item is one KV block (128 keys of one KV head) and a CSR run of
`count_raw` queries; its `qhead_per_kv` heads per query form 128-row Q tiles of `q_tokens_per_group = 128 /
qhead_per_kv` queries, `num_q_groups = ceil(count_raw / q_tokens_per_group)` groups. K and V arrive as packed E2M1
(64 bytes a key) with one E4M3 block scale per 16 elements (cuBLAS 128x4 layout) and an optional FP32 K tensor
scale; the softmax warpgroups dequantize them into BF16 or FP8 tiles, Q's dtype, which both MMAs read.

- Prologue: warp 0 prefetches the Q map and initializes the pipeline barriers (every lane), `fence.mbarrier_init`,
  `bar.sync 0`; thread 0 resolves the CSR row, the key length and the causal diagonal (a binary search), writes
  `s_row_meta` and `s_diag_q_count`, initializes `bar_k`, `bar_v`, `bar_k_tma`, `bar_v_tma` and arms the last two
  with `expect_tx` (8192 bytes); paged, warp 1's elected lane reads the item's page into `s_paged_kv_idx`;
  `fence.mbarrier_init`, `bar.sync 0`.
- Warps 8-11 (Q load), warp 12 (MMA), the softmax warpgroups' loop and epilogue: as in the sibling (its plan.md,
  Kernel), with one MMA kind for both GEMMs. FP8 Q with a K tensor scale multiplies S by it after the S load.
- Warps 13, 14 (KV load): one TMA of the packed K (warp 13) or V (warp 14) into `s_k_fp4`/`s_v_fp4`, completing
  `bar_k_tma`/`bar_v_tma`, each warp's elected lane then arriving on it; `bar.sync 10` (64 threads).
- Softmax warpgroup 0 (1) first dequantizes K (V): waits `bar_k_tma` (`bar_v_tma`), reads the packed bytes and the
  block scales (global), writes `s_k` (`s_v`), `fence.proxy.async`, `bar.sync 11` (12), its thread 0 arrives on
  `bar_k` (`bar_v`); then `bar.sync 8` with the MMA warp. The MMA warp waits `bar_k` before `QK(0)` and `bar_v`
  before the first PV.
- Warp 15 is idle.

## Decomposition

| Task | Instance | Takes from the launch |
|---|---|---|
| `metadata` | thread 0, one per CTA | R the CSR row pointers and query indices, the varlen bounds, `seqused_k`; W `s_row_meta`, `s_diag_q_count` |
| `page` | warp 1's elected lane, paged only, CTAs of the work list | R the page table; W `s_paged_kv_idx` |
| `attention` | every thread, one per CTA: the published metadata and each role's reads of it at its start; the softmax warpgroups' conversion of the staged K (warpgroup 0) and V (warpgroup 1) | W `s_k`, `s_v`; R the K and V block scales and the K tensor scale |
| `kv_arm` | thread 0 | none (arms `k_tma`/`v_tma` with `expect_tx`) |
| `q_load` | warps 8-11 | W `s_qidx_meta`, `s_q_load_m_idx`; R the split words; per group each token's Q rows (R) |
| `kv_load` | warps 13 (K) and 14 (V) | W its packed staging tile; R the item's packed K or V box |
| `mma` | warp 12, between the allocation's `bar.sync 8` and the deallocation's | W the 512 TMEM columns |
| `stats_free` | warpgroup `stage`, item `stage`: each epilogue's `bar_stats_empty` arrive | none |
| `softmax` | warpgroup `stage` after the conversion, item `stage` | W its halves of `s_scale` (and `s_scale_temp`), `s_split_idx`, `s_q_idx`; R the K tensor scale; per group the token's output rows (W) |

No memory changes hands between CTAs. The work-record reads, the barrier inits, both `fence.mbarrier_init`, the first
`bar.sync 0` and thread 0's `expect_tx` on the K/V barriers are Residual.

| Link | Contract | Giver → taker | Memory |
|---|---|---|---|
| `published` | NamedBarrier 0 (512, rendezvous): the second `bar.sync 0` | `metadata`, `page` → `attention` | the row metadata and the page (W → R) |
| `q_empty`, `q_full`, `s_full`, `s_empty`, `p_full`, `p_last_full`, `o_full`, `o_empty` | as in the sibling | as in the sibling | as in the sibling (S, P and O columns, the Q ring slots, the split words) |
| `k_tma`, `v_tma` | Mbarrier: thread 0's `mk.arm`; the copy and the lane's `arrive.release.cta` (target, `arrival_count=1`) | `kv_load` → `attention` (the converting warpgroup) | the packed staging tile |
| `k`, `v` | Mbarrier, the converting warpgroup's arrive (thread) | `attention` → `mma` | `s_k`, `s_v` |

No link has its giver and its taker in one instance (decomposition.md §1.3). `p_empty`, `p_last_empty` and
`stats_empty` (arrived in `stats_free`) are count-only links, as in the sibling; `bar_stats_full` and named barriers
9-14 stay raw inside their Tasks; the TMEM allocation, deallocation and `bar.sync 8` are Residual.

## Differences from the original

The links spell the source's own instructions (`bar.sync`, `mbarrier.arrive`, `tcgen05.commit`, `mbarrier.expect_tx`,
`arrive.expect_tx`). `_issue_pv` (with difference 1) and `_dequant_kv_fp4` (unchanged, so the controls reach its
synchronization) are copied into `program.py`; everything else is imported from the original. Changes:

1. **TMEM fences after a wait** (defect of the original), as in the sibling: PTX 9.3 §9.7.17.6.4.2-4, after the
   wait that observes a `tcgen05.commit` or another thread's `tcgen05.ld`/`st`, "`tcgen05.fence::after_thread_sync`
   is needed". Added after the softmax's `bar_s_full` wait, the MMA warp's `bar_p_full`/`bar_o_empty` waits (steady
   loop and drain) and its `bar_p_last_full` wait inside each PV, and the epilogue's `bar_o_full` wait. Not added
   (as in the sibling): after the softmax's `bar_p_empty` waits (the fence after `bar_s_full` already orders its P
   stores after `PV(g - 2)`: the commit of `QK(g)` tracks every earlier MMA of the thread, §9.7.17.12.1), and after
   the MMA's `bar_s_empty` wait (the fence after `bar_p_last_full` in `PV(qi - 2)`, issued just before, already
   orders `QK(qi)` after the softmax's S loads and P stores of group `qi - 2`).
2. **TMEM fences before an arrive** (defect of the original): the producer side of the same sections. Added before the
   softmax's `bar_p_full` and `bar_p_last_full` arrives and the epilogue's `bar_o_empty` arrive.
3. **Warp 15's `setmaxnreg` gated on `cta_valid_work`** (defect of the original). PTX 9.3 §9.7.20.5: "If a setmaxnreg
   instruction is not executed by all warps in the warpgroup, then the behavior is undefined."
4. **gather4: warp 8 lane 0's `bar_q_full` arrive after the gathers** (port difference, MK only), as in the sibling.
5. **`tcgen05.wait::ld` before S is handed back** (defect of the original). The softmax loads S with `tcgen05.ld` and
   consumes the registers without `tcgen05.wait::ld` (the sibling waits right after the load); QK(`qi + 2`) of the
   MMA warp rewrites those columns after the `bar_s_empty` wait. PTX 9.3 §9.7.17.6.4.4 (non-pipelined
   instructions, different thread): "the producer threads that issue the asynchronous tcgen05 instructions must
   explicitly wait for the instructions' completion before synchronizing with the consumer threads"
   (`tcgen05.ld; tcgen05.wait::ld; tcgen05.fence::before_thread_sync; mbarrier.arrive`); §9.7.17.6.4.5: a register
   dependency "does not imply any other form of ordering ... To enforce such memory orderings and avoiding
   anti-dependency hazards around tcgen05.ld, tcgen05.wait::ld must be used." Added after the first `wait::st`,
   before the `bar_p_full` fence and arrive: every S register is consumed by then, so the wait does not stall, and
   the fence orders the completed loads before the later `bar_s_empty` arrive.

## Frontiers

As in the sibling (its plan.md, Frontiers): not persistent, one item a CTA; the Q ring, S/O slots, P handoffs and
the 16-slot split-word ring per group; the packed K/V tiles loaded once and dequantized by the softmax warpgroups
(`bar_k_tma`/`bar_v_tma`, `fence.proxy.async`, `bar.sync 11/12`, `bar_k`/`bar_v`). `sms=1` sizes the schedule for
one SM; `items` keeps some work records (then one CTA past the work list).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 the Q ring, S/O slots and P handoffs over many groups; the split-word ring used a third time (34 groups) on TMA and gather4 | `tma_qh16_bf16_f32`, `gather4_qh4_item34` | small | `no_q_empty_take` (Q ring release, link), `no_q_full_take` (TMA completion and arrive), `s_full_without_split_words`, `s_empty_without_split_words`, `no_s_full_fence` (defect 1, after a commit), `no_pv_fence` (defect 1, after thread arrives), `no_p_full_fence` (defect 2, forward), `no_o_empty_fence` (defect 2, release), `no_s_load_wait` (defect 5, wait::ld), `gather4_arrive_first` (change 4); raw: `no_p_full_wait` (forward wait on arrives), `no_o_empty_wait` (release wait on arrives), `no_o_full_wait` (forward wait on a commit), `no_p_empty_wait` (release wait on a commit), `no_o_full_commit`, `no_p_empty_commit` (commits), `no_p_full_arrive`, `no_o_empty_arrive` (arrives), `no_p_store_wait` (wait::st), `no_o_load_wait` (wait::ld), `no_epilogue_decode_bar` (named barrier) |
| S2 CTAs past the work list (every frontier), an item of no queries | every frontier; `empty_item_qh16` | small | `ungated_idle_setmaxnreg` (defect 3), `mma_ignores_empty_item` |
| S3 the last groups (the MMA's drain), a partial last group, `seqused_k` trims, the prologue's publication, the dealloc | every frontier; `paged_seqused_varlen_qh8` | small | `no_drain_pv_fence` (defect 1), `no_dealloc_bar`, `no_published_take`, `short_output_rows`, `short_q_rows`, `short_k_box` |
| S4 cross-CTA | none: no memory changes hands between CTAs | | |
| S5 TMA Q (8, 16) and gather4 (1, 2, 4); BF16 Q (rolled dequantization, K tensor scale folded) and FP8 Q (pair dequantization, the scale on S); without a K tensor scale; partial dtypes; temperature; causal and not; paged; `seqused_k`; batches | one small frontier each (their comments) | small | staging: `no_kv_tma_wait` (TMA completion), `no_dequant_proxy_fence` (proxy fence), `no_kv_ready_arrive` (arrive); FP8 Q's rolled epilogue `no_o_load_wait_rolled`; gather4 `no_gather4_meta_bar` |
| S6 schedule-dependent distribution | none: a CTA runs one item (the item's length is S7) | | |
| S7 the benchmark's heaviest item: 333 groups (the 49152-query rows at `qhead_per_kv` 16) | `large_item333_qh16` (est. 35 s: 0.1 s a group) | large | |
| pressure | `pressure_varlen_b3_s4096_bf16q_qh8_t8` (148-SM schedule, 320 items; 250 s recorded as a large frontier), `pressure_qh1_s8192_bf16q_t16` (gather4 at `qhead_per_kv` 1, two KV heads; 107 s recorded) | pressure | |
| PDL | `griddepcontrol.launch_dependents` only, no wait: not a defect | | |

- `tma_qh16_bf16_f32`: 250 -> 270 queries over 384 keys (the sink's item 32 -> 34 groups). Added
  `gather4_qh4_item34` (no gather4 frontier had more than 7 groups).
- Added `large_item333_qh16` (S7). The old large frontiers ran the 148-SM schedules (items of at most 32 groups):
  `large_varlen_b3_s4096_bf16q_qh8_t8`, `large_qh1_s8192_bf16q_t16` -> pressure; removed `large_edge_b1_s1024_bf16q_t4`,
  `large_paged_edge_b1_s2048_fp8q_t4` (single-group items: every small frontier has them; the GPU still compares
  both rows).
- `gpu_only`: `covering` over `CONFIGS`, pairs over Q dtype, partial dtype, `qhead_per_kv`, paged, temperature and
  the K tensor scale: 7 configurations.
- Controls 57 -> 34. Added `mma_ignores_empty_item` (S2). Removed by class: `no_p_last_fence` (`no_pv_fence`),
  `no_o_full_fence` (`no_s_full_fence`), `no_p_last_full_fence` (`no_p_full_fence`), `no_k_tma_arrive`
  (`no_kv_ready_arrive`), `no_drain_p_full_wait`, `no_p_last_full_wait` (`no_p_full_wait`), `no_stats_empty_wait`
  (`no_o_empty_wait`), `no_p_last_empty_wait` (`no_p_empty_wait`), `no_p_last_empty_commit` (`no_p_empty_commit`),
  `no_p_last_store_wait` (`no_p_store_wait`), `no_p_last_full_arrive` (`no_p_full_arrive`), `no_stats_empty_arrive`
  (`no_o_empty_arrive`), `no_load_wg_meta_bar` (`no_epilogue_decode_bar`: a named barrier publishing shared words),
  `no_gather4_exit_bar` (`gather4_arrive_first`), `no_s_full_take` (`no_o_full_wait`, `s_full_without_split_words`),
  `no_s_empty_take` (`s_empty_without_split_words`). Removed as no sentinel (MK accepts each alone, another
  synchronization of the source covers it): `no_kv_load_bar`, `no_dequant_bar`, `no_k_ready_wait`,
  `no_v_ready_wait`, `no_stats_proxy_fence`, `no_epilogue_entry_bar`, `no_epilogue_exit_bar`,
  `no_load_wg_entry_bar`.
- Repair controls: defect 1 `no_s_full_fence` (after a commit), `no_pv_fence` (after thread arrives, steady),
  `no_drain_pv_fence` (drain); defect 2 `no_p_full_fence` (forward), `no_o_empty_fence` (release); defect 3
  `ungated_idle_setmaxnreg`; change 4 `gather4_arrive_first`; defect 5 `no_s_load_wait`.
- Cost: the edge row (`qhead_per_kv` 2, top-k 4) along its sequence length, 1024, 2048 and 4096 queries.
- GPU bench: the 14 benchmark rows (`BENCH_CONFIGS`).

## Inputs

The checker inputs are `original.prepare_data`'s, rebuilt in numpy on the CPU (the split-atomic module's CSR
builder, its work list, the frozen split slots; packed K/V bytes uniform over 0-255, block scales in E4M3 0x30-0x40,
the K tensor scale 0.75). The GPU runs each frontier on these same inputs, byte for byte, and the benchmark rows on
`original.prepare_data`. In both, the work records' sixth field, the item's KV block, is completed from the CSR row's
level-major coordinates: the split-atomic module's work-list stand-in writes zero there, while the forward reads it
as the KV block.

## Known gaps

- Upstream Racecheck and Synccheck stop on the original at warp 15's `setmaxnreg` (difference 3); on the
  marker-erased program at kernel exit, where `bar_k_tma`/`bar_v_tma` of a CTA past the work list, armed by thread
  0's `expect_tx` in the prologue, never complete. PTX does not require a phase to complete before the kernel exits,
  and MK accepts it (checker-design §3.8); the program keeps the source's prologue.
