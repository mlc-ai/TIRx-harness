# MSA sparse-attention forward migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/msa/sparse_atten_fwd.py"
sha256 = "66390d988e026fc1fcdafa4cbd7db90aa887c38924968fc3935b7c49f7d190af"
```

The legacy port (since removed) annotated the PyPI 0.1.2.post1 copy with the old
boundary/tile API. After normalizing the API renames (`txl.If`/`Then` to `if_`/`then_`, `gptr` parameters to
`Tensor`, the TMA pointer type, `host_prelude` to `prepare_host`, the launch through `device_entry`) the kernel
bodies are equal. The legacy program is not migrated mechanically: its tiles split every role per query group with
the old API's boundaries; this port starts from the current source.

## Kernel

One CTA of 16 warps per work item of the flat schedule; the grid is the schedule's capacity, and a CTA with
`block >= work_count` does no work. An item is one KV block (128 keys of one KV head) and a CSR run of
`count_raw` queries that attend it; its `qhead_per_kv` heads per query form 128-row Q tiles of
`q_tokens_per_group = 128 / qhead_per_kv` queries, `num_q_groups = ceil(count_raw / q_tokens_per_group)` groups.

- Prologue: every thread reads `work_count` and the item's six fields; thread 0 resolves the CSR row, the key
  length, the page and the causal diagonal (a binary search over the row's query indices), writes them to
  `s_row_meta`, `s_paged_kv_idx`, `s_diag_q_count`, initializes `bar_k`/`bar_v` (and `bar_k_tma`/`bar_v_tma`
  when K or V is staged) and arms the single-shot K/V barrier with `expect_tx`; warp 1 initializes the pipeline
  barriers; `fence.mbarrier_init`, `bar.sync 0`.
- Warps 8-11 (Q load): per group, warp 0 waits `bar_q_empty[slot]` and arms `bar_q_full[slot]`; `bar.sync 9`; the
  group's split words go to `s_qidx_meta` (16 slots) and, on the TMA path, the row indices to `s_q_load_m_idx`;
  `bar.sync 9`; warp 0 lane 0 arrives on `bar_q_full[slot]`; each warp's elected lane issues its TMA (qh 8, 16:
  one box of `qh` rows per token) or gather4 (qh 1, 2, 4: four rows a copy) loads. One more `bar_q_empty` wait and
  `arrive.expect_tx` past the end.
- Warps 13, 14 (KV load): one TMA of K (warp 13) and of V (warp 14) into `s_k`/`s_v`, or into the fp8 staging
  buffers, completing `bar_k`/`bar_v` (or `bar_k_tma`/`bar_v_tma`) with an arrive.
- Warp 12 (MMA): allocates 512 TMEM columns, `bar.sync 8` (288 threads) with the softmax warpgroups, waits K, issues
  `QK(0)`, `QK(1)`, waits V, then `PV(qi-2), QK(qi)` and drains the last two PVs. A QK writes S slot `qi & 1`
  (`bar_s_full` commit, `bar_q_empty` commit); a PV reads P from the high S columns and writes O slot
  `qi & 1` (`bar_o_full`, `bar_p_last_empty`, `bar_p_empty` commits), waiting `bar_p_full` before its first 3/4 and
  `bar_p_last_full` before its last quarter. Then relinquish, `bar.sync 8`, dealloc, `griddepcontrol.launch_dependents`.
- Softmax warpgroup `stage` (warps 0-3, 4-7) takes groups `qi = 2 i + stage`: dequantizes staged K (stage 0) or V
  (stage 1) first; waits `bar_s_full`, loads S, masks, computes the row maximum and exponentials, waits
  `bar_p_last_empty`/`bar_p_empty`, stores P in four pieces (`bar_p_full` after three, `bar_p_last_full` after the
  fourth), waits `bar_stats_empty`, writes the row sum and maximum to `s_scale`, arrives `bar_s_empty`; then the
  epilogue: waits `bar_o_full`, decodes the group's split words into `s_q_idx`/`s_split_idx`, `bar.sync 13+stage`,
  loads O, stores the scaled partial rows and the LSEs, `bar.sync 13+stage`, arrives `bar_stats_empty` and
  `bar_o_empty`. At the end `bar.sync 8`.
- Warp 15 is idle.

TMEM: S slot `s` at columns `128 s`, P over its high columns (`128 s + 64` for bf16 P, `+ 96` for fp8), O slot `o`
at `256 + 128 o`.

## Decomposition

| Task | Instance | Takes from the launch |
|---|---|---|
| `metadata` | thread 0, one per CTA | R the CSR row pointers and query indices, the varlen bounds, the page table, `seqused_k`; W `s_row_meta`, `s_diag_q_count`, `s_paged_kv_idx` |
| `attention` | every thread, one per CTA: the row metadata `bar.sync 0` publishes, and each role's reads of it at its start | none |
| `kv_arm` | thread 0 | none (arms `k`/`v` or `k_tma`/`v_tma` with `expect_tx`) |
| `q_load` | warps 8-11 | W `s_qidx_meta`, `s_q_load_m_idx`; R the split words; per group each token's Q rows (R, the issuing lane) |
| `kv_load` | the issuing lane of warps 13 (K) and 14 (V) | W its tile (`s_k`/`s_v`, or the fp8 staging); R the item's K or V box |
| `mma` | warp 12, between the allocation's `bar.sync 8` and the deallocation's | W the 512 TMEM columns |
| `stats_free` | warpgroup `stage`, item `stage`: each epilogue's `bar_stats_empty` arrive | none |
| `softmax` | warpgroup `stage`, item `stage` | W its halves of `s_scale` (and `s_scale_temp`), `s_split_idx`, `s_q_idx`; with fp8 staging, W `s_k` (stage 0) or `s_v` (stage 1), which it converts into; per group the token's output rows (W) |

The work item is the schedule's unit and a CTA runs exactly one; no memory changes hands between CTAs (every
`(split slot, query, head)` row has one writer). The prologue's work-record reads, the barrier inits,
`fence.mbarrier_init`, the TMEM allocation and deallocation and their `bar.sync 8` are Residual.

| Link | Contract | Giver → taker | Memory |
|---|---|---|---|
| `published` | NamedBarrier 0 (512, rendezvous): the source's `__syncthreads` after the inits | `metadata` → `attention` | the row metadata (W → R) |
| `q_empty` (`bar_q_empty`) | Mbarrier, tcgen05 commit after `QK(qi)` (handoff `qi`); init gives `-2`, `-1` | `mma` → `q_load`, group `g` takes `g - 2` | Q slot `qi % 2`; the split words of group `qi - 4` |
| `q_full` (`bar_q_full`) | Mbarrier: `mk.arm` (the source's `expect_tx`), warp 8 lane 0's arrive (thread), each TMA/gather box (target, no arrival) | `q_load` → `mma` (handoff `g`) | the boxes of Q slot `g % 2`; the split words of group `g` |
| `k`, `v` (`bar_k`, `bar_v`) | Mbarrier: thread 0's `mk.arm` in the prologue; the copies and the lane's `arrive.release.cta` (target, `arrival_count=1`), or with fp8 staging the converting warpgroup's arrive (thread) | `kv_load` or `softmax` → `mma` | `s_k`, `s_v` |
| `k_tma`, `v_tma` (fp8 staging) | Mbarrier, as `k` and `v` | `kv_load` → `softmax` 0 / 1 | the staging tile |
| `s_full` (`bar_s_full`) | Mbarrier, tcgen05 commit after `QK(g)` | `mma` → `softmax` `g % 2` | S slot `g % 2` (its 128 columns), the split words of group `g` |
| `p_full`, `p_last_full` | Mbarrier, 128 thread arrives | `softmax` → `mma` (the PV's first three quarters, its last) | P's first three pieces, its last piece |
| `s_empty` (`bar_s_empty`) | Mbarrier, 128 thread arrives; init gives `-2`, `-1` | `softmax` → `mma`, `QK(qi)` takes `qi - 2` | S's columns below P (from `qi = 2`), the split words of group `g - 2` |
| `o_full` (`bar_o_full`) | Mbarrier, tcgen05 commit after `PV(g)` | `mma` → `softmax` `g % 2` (its epilogue) | O slot `g % 2` |
| `o_empty` (`bar_o_empty`) | Mbarrier, 128 thread arrives; init gives `-2`, `-1` | `softmax` → `mma`, `PV(g)` takes `g - 2` | O slot `g % 2` (from `g = 2`) |
| `p_empty`, `p_last_empty` | Mbarrier, tcgen05 commit after `PV(g)`; init gives `-2`, `-1` | `mma` → `softmax`, group `g` takes `g - 2` | nothing |
| `stats_empty` (`bar_stats_empty`) | Mbarrier, 128 thread arrives; init gives `-2`, `-1` | `stats_free` → `softmax`, group `g` takes `g - 2` | nothing |

No link has its giver and its taker in one instance (decomposition.md §1.3). The split words of group `g`
(`s_qidx_meta` slot `g % 16`) are written by `q_load` and read by `softmax` (the causal mask, the epilogue's decode);
the source orders both directions only through the MMA warp, whose arrivals on `bar_s_full` and `bar_q_empty` are
`tcgen05.commit`s: MK carries a thread's history across a commit only for the memory a give names, so the words
travel with the links above, between instances. `p_empty` and `p_last_empty` (commits after `PV(g)`) carry
nothing: `s_full(g + 2)`, after the PV, hands the whole S slot back. `stats_empty` carries nothing either: the
epilogue's arrive is in `stats_free`, so that the warpgroup's wait two groups later takes another instance's give.
`bar_stats_full`, named barriers 9 (the load warpgroup), 10-12 (the staging conversion and the KV warps) and 13-14
(each epilogue) stay inside their Tasks, checked by happens-before; `bar.sync 8` orders the conversion before the first QK as well, but `k`/`v`
carry the tiles.

## Differences from the original

The links spell the source's own instructions (`bar.wait`, `mbarrier.arrive`, `tcgen05.commit`,
`mbarrier.expect_tx`, `arrive.expect_tx`). Changes:

1. **TMEM fences after a wait** (defect of the original). PTX 9.3 9.7.17.6.4.2-4: after the mbarrier wait that
   observes a `tcgen05.commit` or another thread's `tcgen05.ld`/`st`, "`tcgen05.fence::after_thread_sync` is
   needed" before the thread's own tcgen05 instruction. The source has none. Added: softmax after `bar_s_full`
   (before loading S); MMA after `bar_p_full`/`bar_o_empty` (before a PV, steady loop and drain) and after
   `bar_p_last_full` (inside the PV, before its last quarter); epilogue after `bar_o_full` (before loading O).
   Not added: after the softmax's `bar_p_empty` waits (the fence after `bar_s_full` already orders its P stores
   after `PV(g - 2)`: the commit of `QK(g)` tracks every earlier MMA of the thread, 9.7.17.12.1), and after the
   MMA's `bar_s_empty` wait (the fence after `bar_p_last_full` in `PV(qi - 2)`, issued just before, already orders
   `QK(qi)` after the softmax's S loads and P stores of group `qi - 2`).
2. **TMEM fences before an arrive** (defect of the original). Same section, the producer side: a thread's completed
   `tcgen05.st`/`ld` is ordered before its arrive only through `tcgen05.fence::before_thread_sync`. Added before
   the softmax's `bar_p_full` and `bar_p_last_full` arrives (the second also covers its later `bar_s_empty`
   arrive: 9.7.17.6.3, a fence orders the prior tcgen05 operations before all later synchronization), and before
   the epilogue's `bar_o_empty` arrive.
3. **Warp 15's `setmaxnreg` gated on `cta_valid_work`** (defect of the original). PTX 9.3 9.7.20.5 `setmaxnreg`:
   "If a setmaxnreg instruction is not executed by all warps in the warpgroup, then the behavior is undefined."
   In a CTA past the work list (the grid is the schedule's capacity, larger than its work count) warps 12-14 skip
   their `setmaxnreg` and warp 15 executes its own. The port gates it like the other three.
4. **gather4: warp 8 lane 0's `bar_q_full` arrive after the gathers** (port difference, MK only). The gathers read
   the group's split words after the source's arrive; the arrive hands them to the MMA warp, so it moves after
   the loop body's closing `bar.sync 9`. The phase still completes only when the gathers' bytes land.

## Frontiers

The kernel is not persistent: a CTA runs one work item, its groups through the Q ring (2 slots), the S and O slots
(2 each), the P handoffs and the 16-slot split-word ring; the K/V tiles are loaded once (`bar_k`, `bar_v`; staged FP8
dequantized by a softmax warpgroup). The schedule's capacity leaves CTAs past the work count. No memory changes
hands between CTAs. Frontiers with `sms=1` size the schedule for one SM (long items); `items` keeps some work
records (then one CTA past the work list), so the benchmark's heaviest item runs alone.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 the Q ring, S/O slots and P handoffs over many groups; the split-word ring used a third time (34 groups) on TMA and gather4 | `tma_qh16_bf16_f32`, `gather4_qh4_item34` | small | `no_q_empty_take` (commit), `no_q_full_take` (TMA completion and arrive), `s_full_without_split_words`, `s_empty_without_split_words` (the split words across the MMA warp), `no_s_full_fence` (defect 1, after a commit), `no_pv_fence` (defect 1, after thread arrives), `no_p_full_fence` (defect 2, forward), `no_o_empty_fence` (defect 2, a slot's release), `gather4_arrive_first` (change 4), `no_epilogue_split_barrier` (named barrier) |
| S2 CTAs past the work list (every frontier), an item of no queries | every frontier; `empty_item_fp8kv_qh16` | small | `ungated_idle_setmaxnreg` (defect 3), `mma_ignores_empty_item` |
| S3 the last groups (the MMA's drain of two PVs), a partial last group, `seqused_k` trims inside the last page, the prologue's publication | every frontier; `paged_seqused_varlen_qh8` | small | `no_drain_pv_fence` (defect 1), `short_output_rows`, `short_q_rows`, `short_k_box`, `no_published_take` (bar.sync 0) |
| S4 cross-CTA | none: no memory changes hands between CTAs | | |
| S5 TMA Q (`qhead_per_kv` 8, 16) and gather4 (1, 2, 4); dtype modes bf16, fp8, bf16 Q over fp8 K/V (both warpgroups dequantize), fp8 QK with bf16 PV (V staged); partial dtypes; temperature; causal and not; paged; `seqused_k`; batches | one small frontier each (their comments) | small | `no_dequant_proxy_fence` (the staged tile to the MMA's async proxy) |
| S6 schedule-dependent distribution | none: a CTA runs one item (the item's length is S7) | | |
| S7 the benchmark's heaviest item: 333 groups (the 49152-query rows at `qhead_per_kv` 16) | `large_item333_qh16` (est. 35 s: 0.1 s a group) | large | |
| pressure | `pressure_varlen_b3_s4096_qh8_t8` (148-SM schedule, 320 items; 209 s recorded as a large frontier), `pressure_qh1_s8192_bf16_t16` (gather4 at `qhead_per_kv` 1, two KV heads; 119 s recorded) | pressure | |
| PDL | `griddepcontrol.launch_dependents` only, no wait: not a defect | | |

- `tma_qh16_bf16_f32`: 250 -> 270 queries over 384 keys (the sink's item 32 -> 34 groups: the split-word ring used
  a third time). Added `gather4_qh4_item34` (gather4's rings used a third time; no gather4 frontier had more than 7
  groups).
- Added `large_item333_qh16` (S7). The old large frontiers ran the 148-SM schedules, whose items have at most 32
  groups: `large_varlen_b3_s4096_qh8_t8`, `large_qh1_s8192_bf16_t16` -> pressure; removed `large_edge_b1_s1024_bf16_t4`,
  `large_paged_edge_b1_s2048_bf16_t4` (single-group items: every small frontier has them; the GPU still compares
  both rows).
- `gpu_only`: `covering` over `CONFIGS`, pairs over dtype mode, partial dtype, `qhead_per_kv` (TMA or gather4),
  paged and temperature: 9 configurations.
- Controls 20 -> 18. Added `no_epilogue_split_barrier` (named barrier), `no_dequant_proxy_fence` (proxy fence, in
  the helper `_dequant_kv`: `helper_fault`), `mma_ignores_empty_item` (S2). Removed by class: `no_p_last_fence`
  (`no_pv_fence`: a fence after thread arrives, before a PV), `no_o_full_fence` (`no_s_full_fence`: a fence after
  a commit's wait), `no_p_last_full_fence` (`no_p_full_fence`: P published), `no_s_full_take`
  (`s_full_without_split_words`, `no_s_full_fence`), `no_s_empty_take` (`s_empty_without_split_words`).
- Repair controls: defect 1 `no_s_full_fence` (after a commit), `no_pv_fence` (after thread arrives, steady),
  `no_drain_pv_fence` (drain); defect 2 `no_p_full_fence` (forward), `no_o_empty_fence` (release); defect 3
  `ungated_idle_setmaxnreg`; change 4 `gather4_arrive_first`.
- Cost: the edge row (`qhead_per_kv` 2, top-k 4) along its sequence length, 1024, 2048 and 4096 queries.
- GPU bench: the 14 benchmark rows (`BENCH_CONFIGS`).

## Inputs

The checker inputs are `original.prepare_data`'s, rebuilt in numpy on the CPU (the split-atomic module's CSR
builder, its work list, the frozen split slots). The GPU runs each frontier on these same inputs, and the
benchmark rows on `original.prepare_data`. In both, the work records' sixth field, the item's KV block, is completed from the CSR row's
level-major coordinates: the split-atomic module's work-list stand-in writes zero there ("written by the
producer"), while the forward reads it as the KV block.

## Known gaps

- Upstream Racecheck and Synccheck stop on every frontier: on the original at warp 15's `setmaxnreg` (difference 3);
  on the marker-erased program at kernel exit, where `bar_k` (or `bar_k_tma`) of a CTA past the work list, armed by
  thread 0's `expect_tx` in the prologue, never completes. PTX does not require a phase to complete before the
  kernel exits, and MK accepts it (checker-design §3.8); the program keeps the source's prologue.
