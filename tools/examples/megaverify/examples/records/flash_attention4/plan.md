# FlashAttention-4 forward migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "14c672dbbf038dcaee001e1777ae888cf7b78277"
source = "tirx_kernels/ported/flashattention/flash_attention4.py"
sha256 = "0b12557696fe4eaa145764996ea482b66b4dd02602d3f0de795183408284c4a1"
```

The legacy port (since removed) ports an older release of the same kernel with the old marker API and rewritten
role loops; its kernel body equals this one up to API spelling. It is a reference for the regions only: the port
starts from this source.

## Kernel

FP16 attention forward, head dim 128, GQA, optional causal mask. A persistent CTA of 16 warps loops over tasks from
the scheduler (linear, or LPT when causal); a task is one (batch, KV head, M block) and covers two 128-row Q tiles
(`i_q` 0 and 1) against every KV block. On B200 the CTA works alone (`cta_group` 1); the two-CTA schedule is Thor's
(non-causal on `sm_110a`).
- Warp 13 (`load`) TMA-loads the task's two Q tiles into the two-stage Q ring (`q_full`, armed after the copies) and
  each KV block's K, then V, into the shared K/V ring (`kv_full`). K and V alias one ring of `KV_DEPTH` stages.
- Warp 12 (`mma`) issues per KV block, per `i_q`: QK into the score columns `S[i_q]` (`s_ready[i_q]` by commit), and,
  once softmax published P, PV from `P[i_q]` into the output columns `O[i_q]` in two parts (`p_o_rescale[i_q]`
  before the first, `p_ready_2[i_q]` before the second). It releases each KV stage (`kv_empty`, commit) and each Q
  stage (`q_empty`, commit) and, after the last block, commits `o_ready[i_q]`.
- Softmax warpgroup `i_q` (warps 0-3, 4-7) loads `S[i_q]`, computes the row maximum and exponentials, stores P
  (packed FP16) into the upper half of the same columns in two parts and arrives `p_o_rescale[i_q]` and
  `p_ready_2[i_q]`. It writes the rescale factor of each row to `sScale` and signals the correction warpgroup on a
  named barrier (statistics). When causal it also runs the epilogue.
- Correction warpgroup (warps 8-11) waits for the statistics, reads `sScale`, rescales `O[i_q]` in TMEM when needed
  and arrives `p_o_rescale[i_q]`; it releases `sScale` (`softmax_corr.empty`). When not causal it runs the epilogue:
  waits `o_ready[i_q]`, normalizes `O[i_q]` into the output staging `o_smem[i_q]` (`corr_epi.full`) and arrives
  `p_o_rescale[i_q]` for the next task's first PV.
- Warp 14 (`store`) TMA-stores each staged tile and releases the staging after its bulk group (`corr_epi.empty`).

TMEM (512 columns): `S[i_q]` columns `128 i_q .. +128`, `P[i_q]` the packed upper half `128 i_q + 64 .. +64`,
`O[i_q]` columns `256 + 128 i_q .. +128`.

## Decomposition

| Task | Instance | Takes / gives |
|---|---|---|
| `load_query` | warp 13, per (task, `i_q`) | `q_empty` (init) -> the Q stage; the Q box from the launch -> `q_full` (target, armed) |
| `load_key_value` | warp 13, per (task, block, K or V) | `kv_empty` (init) -> the stage; the box from the launch -> `kv_full` (target, armed) |
| `attention_mma` | warp 12, per task | `q_full` -> Q; `kv_full` -> K, V; `s_ready` (commit) gives `S[i_q]`; `p_o_rescale` -> `P[i_q]` part 1 and `O[i_q]`; `p_ready_2` -> part 2; `kv_empty`, `q_empty` (commit) give the stages back; `o_ready` (commit) gives `O[i_q]` |
| `softmax` | warpgroup `i_q`, per task | `s_ready` -> `S[i_q]` and `O[i_q]`; gives P part 1 on `p_o_rescale`, part 2 on `p_ready_2`; gives its `sScale` cells and `O[i_q]` to correction on the statistics barrier, takes the cells back on `softmax_corr.empty`; when causal, `o_ready` -> `O[i_q]`, `corr_epi.empty` -> `o_smem[i_q]` -> `corr_epi.full`, and `O[i_q]` back on `p_o_rescale` |
| `correction` | warpgroup 2, per task | the statistics barrier -> the cells and `O[i_q]`; gives `O[i_q]` on `p_o_rescale`, the cells on `softmax_corr.empty`; when not causal the epilogue as above |
| `store_output` | warp 14, per task | `corr_epi.full` -> `o_smem[i_q]` (R); the O box from the launch; `corr_epi.empty` after the bulk group |

`O[i_q]` reaches correction through softmax: `s_ready`'s commit covers every earlier PV, and softmax relays it on the
statistics barrier. Handoff ids are `barrier + barriers * phase`, the source's slot and phase.

## Differences from the original

The links spell the source's waits, arrives and commits (`s_ready` and `o_ready` are declared as `TCGen05Bar`, whose
arrive is the source's `tcgen05.commit`). Four changes:
1. **One `setmaxnreg` per warpgroup.** The source's roles sit inside one task loop, so each warpgroup executes its
   `setmaxnreg` once per task, with no synchronization between two of them. PTX 9.7.20.5 (`setmaxnreg`): "After
   executing a setmaxnreg instruction, all warps in the warpgroup must synchronize explicitly before executing
   subsequent setmaxnreg instructions." A CTA with two or more tasks violates it (the non-causal shapes with more
   tasks than CTAs, e.g. 1024 tasks on 148 CTAs at S 8192, 32 KV heads). Each role now loops over its own tasks
   inside its warpgroup, as upstream FA4's roles each run their own tile loop; the scheduler is per-thread state.
   A warpgroup barrier before each `setmaxnreg` instead costs 4% at S 8192, 32 KV heads (the store warp gates the
   next task's loads).
2. **`tcgen05.wait::ld` before Tensor Memory a thread loaded is overwritten.** PTX 9.7.17.6.4.5: "To enforce such
   memory orderings and avoiding anti-dependency hazards around tcgen05.ld, tcgen05.wait::ld must be used." The
   source has none: softmax returns S on `p_ready_2` and the next QK overwrites it; the correction warpgroup's
   rescale and both epilogues return O on `p_o_rescale` and the next PV overwrites it. Each now waits first (the
   rescale only when it rescales).
3. **`tcgen05.fence::before_thread_sync` before each thread arrival that hands Tensor Memory on** (the P publications
   on `p_o_rescale` and `p_ready_2`, the rescale's and the epilogues' `p_o_rescale`).
4. **`tcgen05.fence::after_thread_sync` after each wait that precedes tcgen05 accesses**: the takes of `s_ready`,
   `p_o_rescale`, `p_ready_2` and `o_ready` (emitted by their links), the correction warpgroup's rescale after the
   statistics barrier (O's PV reaches it through softmax). PTX 9.7.17.6.3: "The
   tcgen05.fence::before_thread_sync and tcgen05.fence::after_thread_sync composes with execution ordering
   instructions ... to establish an ordering between the tcgen05 operations across threads."

The store warp's elected lane takes the O box from the launch and returns it after its bulk group: the generated code
evaluates `elect.sync` twice more per task. Nothing else differs; the arithmetic is the source's.

## Frontiers

On B200 a CTA works alone (`cta_group` 1). Non-causal: min(148, tasks) persistent CTAs, each looping over every
148th task (linear scheduler). Causal: one CTA a task (LPT order). A task turns the two-stage Q ring and the output
staging once, the K/V ring twice a KV block, the score/P columns and the statistics cells once a block; Q, the
staging and O wrap only across tasks. CTAs share nothing. The `ctas` key sets the launch plan's CTA bound
(`MAX_CTAS`) while the kernel is built, to put several tasks on one CTA. The GPU runs each frontier's Q, K, V (the
checker's, `_qkv`): their values decide the correction's rescale.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 within a task: K/V ring (12 loads on 3 stages; causal 18 on 3, 6 on 2), score/P columns, statistics cells | `s768_h1_ctas1`, `s1088_h1_causal` | small | `no_kv_empty_take` (mbarrier wait), `no_q_full_take` (TMA completion), `no_p_wait_st` (`wait::st`), `no_score_wait_ld`, `no_p_fence`, `no_score_fence` (repairs) |
| S1, S6 across tasks: Q stages, output staging, O columns (three and four tasks on one CTA) | `s768_h1_ctas1`, `s256_h4kv1_ctas1` | small | `q_release_by_thread` (tcgen05.commit), `no_store_wait_group` (bulk `wait_group.read`), `no_epilogue_wait_ld`, `no_epilogue_fence`, `no_output_fence` (repairs) |
| S2 a causal task of one KV block (the MMA and correction loops run zero times); a Q tile past the sequence (empty box) | `s256_h4kv1_causal`; `s1088_h1_causal` | small | none: no special case, the same handoffs run with empty loops and boxes |
| S3 the last block's row sum (statistics barrier); partial Q, K/V and O boxes (8.5 blocks) | `s256_h4kv1_ctas1`; `s1088_h1_causal` | small | `stats_before_row_sum` (named barrier), `short_o_box` |
| S4 cross-CTA | none: no cluster or shared state on `sm_100a` (the two-CTA schedule is `sm_110a`'s) | unreachable | |
| S5 causal (epilogue on softmax, late Q release) and not; GQA 1 (pairwise statistics barrier) and 4; causal at three output and two K/V stages (<= 1024 tokens) and at two and three | `s768_h1_ctas1`, `s256_h4kv1_ctas1` (not causal); `s256_h4kv1_causal` (GQA 4, 3/2 stages), `s1088_h1_causal` (GQA 1, 2/3 stages) | small | `no_softmax_epilogue_proxy_fence` (proxy fence, causal); the correction's rescale (data-dependent, every block): `no_rescale_fence`, `no_rescale_wait_ld`, `no_rescale_return_fence` (repairs) |
| S7 benchmark per-CTA work: seven non-causal tasks of 64 blocks; a causal task of 64 blocks | `large_s8192_h1_ctas5` (est. 25 s), `large_s8192_h1_causal` (est. 15 s) | large | |
| pressure | `pressure_s8192_h32kv32` (1024 tasks on 148 CTAs, est. 550 s), `pressure_s8192_h32kv4_causal` (1024 CTAs, est. 300 s), `pressure_s1024_h32kv4_causal` (three-stage causal, est. 10 s) | pressure | |
| PDL | none: no `griddepcontrol` | | |

Estimates from the recorded cost (0.008-0.014 s a KV block of one task).

- Added `s768_h1_ctas1`, `s256_h4kv1_ctas1` (S1, S6: several tasks on one CTA), replacing `s256_h1`, `s512_h1`,
  `s256_h4kv1` (one task a CTA) and the large `large_s256_h150` (150 tasks on 148 CTAs: two CTAs ran a second task;
  upstream's report of change 1 moves to the `ctas` frontiers).
- Added `s1088_h1_causal` (S2, S3: partial and empty boxes; S5: causal at two output and three K/V stages, which no
  frontier took), replacing `s256_h1_causal`.
- Added the large `large_s8192_h1_ctas5`, `large_s8192_h1_causal` (S7) and the pressure rows.
- `gpu_only`: every `CONFIGS` row is a benchmark row, compared byte for byte before timing (`covering` chooses none).
- Not a frontier: non-causal with one KV block (128 tokens) and more tasks than CTAs. The source releases a Q stage
  only on the second-to-last block (`EARLY_Q_RELEASE`), so a CTA's second such task waits for a release that never
  comes (a hang on the GPU, in the original as in the port).
- Controls 6 -> 17. Kept every repair's; added three repair controls (below) and the sentinels
  `no_kv_empty_take`, `no_q_full_take`, `q_release_by_thread`, `no_p_wait_st`, `no_store_wait_group`,
  `stats_before_row_sum`, `no_softmax_epilogue_proxy_fence`. Removed none.
- Repair controls: one site per (situation, mechanism) of each change. Change 1 has none (the role loops are the
  repair; upstream reports the original on the `ctas` frontiers). Change 2: the loop `no_score_wait_ld`, the rescale
  `no_rescale_wait_ld`, the task's end `no_epilogue_wait_ld` (stands for the softmax epilogue's). Change 3: before
  an arrive in the loop `no_p_fence` (for the second P part), the rescale `no_rescale_return_fence`, the task's end
  `no_epilogue_fence` (for the softmax epilogue's). Change 4: after a wait in the loop `no_score_fence` (for the
  `p_o_rescale`, `p_ready_2` takes), after the statistics barrier `no_rescale_fence`, the task's end
  `no_output_fence` (for the softmax epilogue's `o_ready` take).
