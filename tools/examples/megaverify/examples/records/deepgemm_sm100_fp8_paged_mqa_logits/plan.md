# DeepGEMM SM100 FP8 paged MQA logits migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/deepgemm/paged_mqa_logits_fp8.py"
sha256 = "20994af6e23dc902c916d85da25cf852ead33874aafd675805e5817effa949bb"
```

## Kernel

A persistent kernel of 12 warps per CTA over a schedule of tasks. A task is a query atom (one or two tokens) and one
256-key split of its paged context; each CTA runs the tasks between its two `schedule_meta` entries. Every role walks
the same task stream with its own copy of the scheduler.
- Warp 8 loads a query atom's Q and head weights into a three-stage ring when the atom changes (`q_full`, armed after
  the copies). The first stage is issued without a wait. It also loads math warpgroup 0's 128-key tile of each task:
  the tile's pages and scales go into that group's three-stage KV ring (`kv_full`).
- Warp 9 loads warpgroup 1's tile.
- Warps 10 and 11 each issue the FP8 MMA of one group's tile into that group's one-stage TMEM accumulator
  (`accum_full` by commit, `accum_empty` by lane 0 of each of the group's four warps).
- Math warpgroups 0-1 load their accumulator, reduce the weighted ReLU over heads, scale it by the tile's KV scales and
  store the logits rows. Lane 0 of each warp releases the KV stage (`kv_empty`, count 4). The previous atom's Q stage
  is released when the next atom starts (`q_empty`, lane 0 of each of the eight warps). The last atom's stage is
  never released.

The schedule, the context lengths and the varlen pairing are read before `griddepcontrol.wait`; they are declared
launch-available.

## Decomposition

| Task | Instance | Takes / gives |
|---|---|---|
| `load_query` | warp 8, per query atom | `q_empty` (the launch for the first stage) → the Q stage; the atom's Q and weight boxes from the launch → `q_full` (target) |
| `load_key_value` | warp 8 or 9, per (atom, split, group) | `kv_empty` → the group's KV stage; the tile's page boxes from the launch → `kv_full` (target) |
| `mma_query` | warp 10 or 11, per (atom, group) | on its first task `q_full` → Q (R); per task `kv_full` → the KV tile, `accum_empty` → the accumulator → `accum_full` (commit) with the KV tile, and with Q on the atom's last task on this CTA |
| `reduce_query` | a math warpgroup, per (atom, group) | `q_full` → the weights (R); per task the warp's columns of its logits rows from the launch, `kv_full` → each thread's scale, `accum_full` → the accumulator and KV tile (and Q, last) → `kv_empty` (each warp's scales), `accum_empty`; `q_empty` with the weights and Q when the next atom starts, or back to the launch after the final barrier |

| Link | Contract | Memory |
|---|---|---|
| `q_full`, `kv_full` | Mbarrier, target (TMA) | the stage |
| `q_empty`, `kv_empty` | Mbarrier, lane-0 arrive per warp | the stage |
| `accum_full` | Mbarrier, tcgen05 commit | the accumulator, the KV tile, Q on an atom's last task |
| `accum_empty` | Mbarrier, lane-0 arrive per warp | the accumulator |

An atom's instance spans several tasks and is entered once per task, between the scheduler's pumps. Handoff ids are
`barrier + barriers * phase`, where `barrier` indexes the group's stage. The initial Q stage comes from the launch
because the source does not wait for it; the other first-cycle slots are init gives.

## Differences from the original

The links spell the source's waits, arrives and commits. Three changes:
1. **KV stage release.** Lane 0 of each warp arrives on `kv_empty` after the warp's threads read their KV scales. Its
   arrive orders only its own prior accesses. The port adds `__syncwarp()` (`bar.warp.sync`, which orders memory among
   the warp's threads) before the arrive. The same barrier orders each thread's weight reads before the lane-0
   `q_empty` arrive of a later atom.
2. **Accumulator release.** Every lane fences with `tcgen05.fence::before_thread_sync` after its loads, but lane
   0's `accum_empty` arrive is ordered only after its own fence. The port adds `__syncwarp()` between the fences and
   the arrive. (Every lane arriving instead, with count 128, costs up to 14% at next_n 4 with 64 heads.)
3. **TMA overwrite.** The math threads read the KV scales and the weights through the generic proxy. The KV and Q
   loaders now issue `fence.proxy.async` after their empty wait, before the TMA overwrite of the stage (not on the first
   Q stage, which has no reader).

## Frontiers

Rings: Q 3 stages (an atom), KV 3 stages per math warpgroup (a 128-key tile of a task), the accumulator one stage per
warpgroup. A task is one atom's 256-key split. The schedule is DeepGEMM's metadata, an equal share of splits per CTA
from the context lengths: a CTA may start or end in the middle of a query, or have no task. The checker's and the
GPU's context lengths and schedule are the frontier's (`gpu_inputs` writes them over the original's; the GPU ran the
original's random lengths and its 148-SM schedule before). Every page of a batch's table is distinct; batches share
pages (read only). CTAs share no written memory.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 Q ring: 7 atoms on one CTA, released when the next atom starts | `deep_b7_n2` | small | `no_q_empty_wait`, `no_q_proxy_fence` (change 3) |
| S1 KV rings: 14 tasks a group | `deep_b7_n2` | small | `no_kv_warp_sync` (change 1), `no_kv_proxy_fence` (change 3) |
| S1 accumulator (one stage): 14 fills a group | `deep_b7_n2` | small | `no_accumulator_warp_sync` (change 2), `no_accumulator_fence`, `no_accum_full_wait` (commit), `no_load_wait`, `no_dealloc_barrier` |
| S2 CTAs without a task; a tile past the context (page 0) | `one_page_sm4` (3 idle CTAs, warpgroup 1's tile past 40 keys) | small | `idle_cta_returns_q` |
| S3 partial last split and tile (contexts 512 ... 272); a one-token atom's overhanging Q box | `deep_b7_n2`; `next3_h32_d64_bf16` | small | `short_logits`; `no_q_full_wait` (TMA completion) |
| S4 cross-CTA | none: no CTA waits for another; 2-4 CTAs in `one_page_sm4`, `sm2_split_query` | | |
| S5 atom of 1 / 2 tokens / odd next_n (padded last atom) / varlen pairs; 32 / 64 heads; head dim 32 / 64 / 128; page size 32 / 64 | `one_page_sm4`, `sm2_split_query` / `deep_b7_n2` / `next3_h32_d64_bf16` / `varlen_pairs_d128`; `next3_h32_d64_bf16`; the dims across the small frontiers; `varlen_pairs_d128` | small | `no_q_full_wait` (odd next_n) |
| S6 the schedule: one CTA takes every task; a CTA's share starts and ends in the middle of a query | every 1-CTA frontier; `sm2_split_query` | small | `split_end_keeps_q` |
| S7 benchmark depth: 3 atoms x 35 splits on one CTA (target verify at batch 16, 1280 pages: 104 splits a CTA) | `large_n6_ctx8960_sm1` (est. 1 s: the previous large frontier's 64 splits took 0.4 s) | large | |
| pressure | `pressure_b16_n6_mp1280_h64` (15360 splits on 148 CTAs), `pressure_b16_n1_mp2048_h64` (8192 splits, one-token atoms) | pressure | |

Upstream racecheck reports the original's KV scale race (change 1) on every frontier with 4 or more tasks on a CTA
(`expected_verdicts`).

- Removed `b1_split1` (one task: no situation), `b4_q_ring_wrap` and `pages16_kv_ring_wrap` (reused stage 0 of one
  ring each; replaced by `deep_b7_n2`), `one_page` (replaced by `one_page_sm4`, which adds the idle CTAs),
  `large_b8_next2_sm8` (8 splits a CTA; replaced by the benchmark's depth on one CTA).
- Changed `sm2_split_query`: batch 2 gave each CTA a whole query (no shared query); batch 3 splits batch 1 between
  the CTAs.
- Kept `next3_h32_d64_bf16`, `varlen_pairs_d128`; added the large and pressure frontiers.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value and
  every pair of next_n, head count and context pattern (`covering`), 8 configurations.
- Controls 6 -> 13: added `no_q_empty_wait`, `no_accum_full_wait`, `no_load_wait`, `no_dealloc_barrier`,
  `idle_cta_returns_q`, `split_end_keeps_q`, `no_q_full_wait`; all moved to the frontier of their situation. Not
  controlled: `kv_empty`'s and `accum_empty`'s waits and the source's acquire fences (`no_q_empty_wait`,
  `no_accumulator_fence` stand for them), named barrier 9 (the allocation), `griddepcontrol.wait`.
- Repair controls: change 1 `no_kv_warp_sync`; change 2 `no_accumulator_warp_sync`; change 3 `no_kv_proxy_fence`
  (KV ring), `no_q_proxy_fence` (Q ring).
