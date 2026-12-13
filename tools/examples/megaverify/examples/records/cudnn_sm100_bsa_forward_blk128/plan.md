# cuDNN SM100 blk128 block-sparse attention forward migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/bsa/block_sparse_attention_forward_sm100_blk128.py"
sha256 = "2a03068e6511509a861bddb018a8a95b0e1d35c4ef9318f75b5a0828ad31b43a"
```

## Kernel

One CTA of 16 warps per work item `(query block, scheduled head, batch)`; a CTA that finishes claims further items
with CLC `try_cancel` (singleton clusters). Warp 14 TMA-loads the item's Q block (`q_full`/`q_empty`) and, for each
sparse block from the last to the first, its K and its V block through one ring of 4, 6 or 11 stages (d 128, 96,
64; `kv_full` armed with `arrive.expect_tx`, `kv_empty` by `tcgen05.commit`). Warp 12 issues QK into two score
stages and PV into two output accumulators in TMEM. Softmax warps 0-3 and 4-7 each own one score stage: they load
S, write P back into TMEM and pass the rescale factor, and at the end the row sum and maximum, to correction warps
8-11 through `stats_smem` and named barriers `3 + stage * 4 + warp` (64 threads). The correction warps rescale the
accumulators, combine the two at the end into `o_smem`, and write the LSE; warp 13 stores `o_smem` with TMA.
Warp 15 issues the CLC requests. Between items every thread passes `bar.sync 0` and reads the CLC response.

## Decomposition

| Task | Instance | Takes / gives |
|---|---|---|
| `load` | warp 14, per work item (with its CLC step) | the item's Q box and each K/V block from the launch; `q_empty` / `kv_empty` → the Q buffer / the stage → `q_full` / `kv_full` (target); `clc_full` → the response → `clc_empty` |
| `mma` | warp 12, one per CTA | both score stages from the launch; `q_full` / `kv_full` → `q_empty` / `kv_empty` (commit); the score, P and accumulator links below |
| `softmax` | warps 0-3, 4-7, one per CTA and score stage | the metadata from the launch; the links below |
| `correction` | warps 8-11, one per CTA | both accumulators from the launch, which its first `spo_empty` arrivals give the MMA; per item its LSE rows from the launch |
| `epilogue` | warp 13, one per CTA | per item its output box from the launch; `oepi_full` → `o_smem` → `oepi_empty` |
| `clc_request`, `clc_read` | warp 15, one per round each, alternately | `clc_empty` → the response → `clc_full` (target: `try_cancel`); `clc_full` → the response → `clc_empty` |
| `load_drain` | warp 14, one per CTA | every stage and the Q buffer back from `kv_empty` / `q_empty`; the source's last Q arm (`q_full`, no payload) |

| Link | Contract | Memory |
|---|---|---|
| `q_full`, `kv_full` | Mbarrier, target (TMA) | the Q buffer, the stage |
| `q_empty`, `kv_empty` | Mbarrier, tcgen05 commit | the Q buffer, the stage |
| `clc_full` | Mbarrier `remote=0`, target (`try_cancel`, 16 bytes) | the response (W from warp 15, R to every thread) |
| `clc_empty` | Mbarrier `remote=0`, every thread arrives | the response |
| `score_full` (`spo_full`) | Mbarrier, tcgen05 commit | MMA → softmax: `S[s]`, with `O[s]` once a PV preceded the QK (the commit covers it) |
| `p_first` (`spo_empty`) | Mbarrier, 256 thread arrivals | softmax → MMA: P's first three fragments; correction → MMA: `O[s]` (its first arrivals, after a rescale, at an item's end) |
| `p_last` (`plast_full`) | Mbarrier, 4 arrivals | softmax → MMA: the rest of `S[s]` |
| `stats` (named barriers `3 + 4 s + w`) | NamedBarrier, 64 threads, arrive / sync | softmax warp → correction warp: its rows of the statistics cells, with `O[s]` when the score commit carried it |
| `stats_free` (`stats_empty`) | Mbarrier, 128 arrivals; init gives | correction → softmax: the statistics cells |
| `output_full` (`oacc_full`) | Mbarrier, tcgen05 commit | MMA → correction: `O[s]` |
| `staged` / `staged_free` (`oepi_full` / `oepi_empty`) | Mbarrier, 128 / 32 arrivals; init give | correction → epilogue → correction: `o_smem` |

No link has its giver and its taker in one instance (decomposition.md §1.3). Warp 15 both writes the CLC response
and reads it, so it alternates two Tiles, numbered by its round `rnd` (a counter only the markers read).

TMEM: `S[s]` is columns `[128 s, 128 s + 128)`, P its upper 64 (the first three fragments `[64, 112)`), `O[s]`
columns `[256 + d s, 256 + d s + d)`, each in four lane quarters (one per warp of a role). `O[s]` goes MMA →
(`spo_full`) softmax → (`stats`) correction → (`spo_empty`) MMA, and at an item's end MMA → (`oacc_full`) correction
→ (`spo_empty`) MMA. TMEM is allocated, published (`bar.sync 2`) and deallocated outside the Tasks, as in
`flash_attention4`. Barrier initialization stays outside the Tasks.

## Differences from the original

The links spell the source's own waits, arrives and commits: the linked barriers' takes wait with the source's
`mbarrier_wait(bar, phase)` (`_wait_directly`). Warp 15's round counter `rnd` (above) is read only by the markers.
Four changes:

1. **Arming order.** The load warp arms `q_full` and `kv_full`, and warp 15 arms `clc_full` (lane 0), before the
   copies or the `try_cancel`; a target give publishes the copies issued before it, so the program arms after them
   (the `kv_full` arm keeps its `@tma_leader` predicate; `clc_full`'s moves into the electing branch). The phase
   still completes only when both the arrival and the bytes have landed (the tx-count may go below zero meanwhile:
   its range is -(2^20 - 1) .. 2^20 - 1, PTX 9.3 9.7.14.16.3).
2. **TMEM fences.** The source has no tcgen05 fence. PTX 9.3 9.7.17.6.4 ("tcgen05.fence::after_thread_sync is
   needed" after the commit's mbarrier wait; the producer waits for its tcgen05 operations, then
   `tcgen05.fence::before_thread_sync`, before synchronizing): after the waits on `spo_full` (softmax),
   `spo_empty` and `plast_full` (MMA), `oacc_full` and the statistics barrier before a rescale (correction), a
   `fence::after_thread_sync`; before the arrives on `spo_empty` and `plast_full` (softmax, after its `wait::st`)
   and on `spo_empty` (correction, after a rescale or the final loads), a `fence::before_thread_sync`. The softmax
   warps also fence before their statistics arrive, which the one-Task port needed for the relay of the PV's
   completion to the rescale; with `O[s]` handed on by links the relay is a chain of handoffs and needs none (as in
   blk64). The fence is kept.
3. **Load completion.** The softmax frees its score columns, and the correction warps the accumulators after the
   final combine, without `tcgen05.wait::ld` (PTX 9.3 9.7.17.6.4.5: "avoiding anti-dependency hazards around
   tcgen05.ld, tcgen05.wait::ld must be used"); the program waits before those arrives.
4. **Last P fragment after the arrive (d 96 and 128).** The source's compiled softmax computes the fourth P fragment
   after its `spo_empty` arrive. With the fence of change 2 before that arrive, ptxas moves the fragment's 26 `exp2`
   above it, and the MMA starts its PV later (d 96 fp16 GQA with empty items and no mask: 1.044 on KCoral). The
   program computes that fragment's scaling FMAs after the arrive; the one-Task port made their offset depend on the
   arrive's returned state (a signed zero), which a link's arrive does not return, so ptxas may move them earlier
   again. d 64 keeps the source's order: there the same change is 10-17% slower.

## Frontiers

A CTA runs work items until CLC finds none: per item, Q once and per sparse block a K and a V stage of the ring (4,
6 or 11 stages at d 128, 96, 64; an odd count runs one more, clamped, block), two score stages and two accumulators
in TMEM, the statistics through `stats_smem` and named barriers, the output staging and its TMA store, the LSE rows,
and between items `bar.sync 0` and the CLC response. `sms` is the SM count the checker runs on: fewer SMs than items
put several items on a CTA through CLC; the pressure rows run on the device's 148. The GPU runs each frontier's
checker inputs (Q, K, V and block metadata).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 the K/V ring over several items (20, 24 and 32 fills of 4, 6 and 11 stages), the Q buffer, score and accumulator stages, output staging and CLC response reused across items | `d128_mha_sq385_var_empty_clc_sm1`, `d96_mha_sq257_clc_sm1`, `d64_mha_sq385_clc_sm1`; two items a CTA: `d128_mha_sq257_clc_sm2_rescale`, `d128_mha_h2_b2_sq129_skv512_var_empty_clc_sm2` | small | `no_kv_full_take` (TMA), `no_kv_empty_take` (commit), `epi_no_wait_group` (bulk `wait_group.read`) |
| S1 the TMEM handoffs within an item (score stages, accumulators) | `d128_mha_sq257`, `d64_mqa_pack_var_empty` | small | `no_score_fence`, `no_score_free_fence`, `no_score_wait_ld`, `no_oacc_fence` (repairs), `no_o_smem_proxy_fence` (proxy fence), `no_dealloc_barrier` (named barrier, TMEM deallocation) |
| S2 empty items (zero output, LSE `-inf`), one after a full item on one CTA | `d64_mqa_pack_var_empty`, `d128_mha_h2_b2_sq129_skv512_var_empty_clc_sm2`, `d128_mha_sq385_var_empty_clc_sm1` | small | `empty_item_no_staging_wait` |
| S3 a one-row last query block (257 queries), odd block counts (one clamped extra block), the masked last key block | `d128_mha_sq257`, `d128_mha_sq257_clc_sm2_rescale` (1, 3, 4 blocks), `d128_mha_sq385_var_empty_clc_sm1` | small | `short_out` |
| S4 CLC: a CTA cancels other CTAs' launch and takes their items, along x, y and z | `d128_mha_h2_b2_sq129_skv512_var_empty_clc_sm2`, the `sm1` frontiers | small | `no_clc_full_take` |
| S5 head dimension 128 / 96 / 64 (ring of 4 / 6 / 11 stages); packed MQA / GQA; no block sizes; no LSE; fp16 | `d128_mha_sq257` / `d96_fp16_gqa_pack_nomask_nolse`, `d96_mha_sq257_clc_sm1` / `d64_mqa_pack_var_empty`, `d64_mha_sq385_clc_sm1`; `d64_mqa_pack_var_empty`, `d96_fp16_gqa_pack_nomask_nolse` | small | |
| S5 the rescale path (correction loads and stores the accumulators after a larger maximum) | `d128_mha_sq257_clc_sm2_rescale` | small | `no_stats_barrier` (named barrier) |
| S6 the CLC schedule: every item on one CTA | the `sm1` frontiers | small | `no_clc_full_take`, `no_kv_empty_take` |
| S7 benchmark per-CTA work: two items of 32 blocks a CTA | `large_d128_mqa_sq512_skv8192_kv32_sm16` (4 s) | large | |
| pressure | `pressure_p00_bf16_d64_mha`, `pressure_p03_bf16_d96_mha`, `pressure_p06_bf16_d128_mha` (256 items on 148 SMs, est. 35 s each: 8 x the large frontier's items) | pressure | |
| PDL | none: the kernel has no `griddepcontrol` | | |

- Added the three one-SM frontiers: no frontier put more than two items on a CTA, and only the d 128 ring wrapped
  (the d 96 and d 64 rings of 6 and 11 stages never did); `d128_mha_sq385_var_empty_clc_sm1` also runs an empty
  item between full ones on one CTA.
- `d128_mha_h2_b2_sq129_skv512_var_empty_clc_sm2` was never checked (no verdict recorded); kept (S4 along y and z).
- `gpu_only`: the original's `CONFIGS` that, with the frontiers and the benchmark rows, take every value of every
  parameter and every pair of values of `dtype`, `head_dim`, `has_block_sizes`, `block_count_mode`, `pack_gqa`,
  `return_lse`, `tensor_layout`, `use_int64_kv_strides` (`covering`), 9 configurations (was none).
- Controls 4 -> 14: added `no_score_free_fence` (the `before_thread_sync` defect had no control) and `no_oacc_fence`
  (changes 2 and 3 at another role), the K/V links, CLC (S4, S6), the output staging's `wait_group` (S1) and proxy
  fence, the statistics barrier (rescale), the empty item's staging wait (S2) and the deallocation barrier. Change 1
  (arming after the copies) is a spelling MK needs, not a repair: the original's order completes the same phase.
  Change 4 moves arithmetic only.
- Controls 14 -> 13 with the role Tasks: removed `no_relay_fence` (the relay is a chain of handoffs, change 2).

## MK changes

- `mk.give(..., completion="target", tx=..., pred=...)`: the source's predicated arming arrive.
- A predicated thread give on a `remote=` Mbarrier link of the default spelling emits the source's mapped, counted
  arrive (`MBarrier.arrive(stage, remote=, pred=, count=)`).
- MK: an instance holds one share of a vouched R handoff however many of its sites take it, as its gives to
  one occurrence release once (`inter.rs`).
