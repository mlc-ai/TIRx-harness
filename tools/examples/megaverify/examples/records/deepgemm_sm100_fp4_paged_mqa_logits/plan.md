# DeepGEMM SM100 FP4 paged MQA logits migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/deepgemm/paged_mqa_logits_fp4.py"
sha256 = "43b677c29f4fb121e748507d7f5d0b2212caf8957f8bf49c2b214085c7e8d8f7"
```

## Kernel

The schedule and roles of the FP8 paged kernel (`deepgemm_sm100_fp8_paged_mqa_logits/plan.md`), with FP4 operands
and block-scaled MMAs:
- Warp 8 loads a query atom's FP4 Q, both groups' copies of its packed UE8M0 scales and the head weights
  (`q_full`, armed after the copies). The first stage is issued without a wait. It also loads math warpgroup 0's
  KV tile and its scales; warp 9 loads warpgroup 1's.
- UMMA warp `g` (10 or 11) serves group `g`. On a new atom it transposes its copy of the Q scales in place, fences
  the generic stores with `fence.proxy.async`, and copies them into its TMEM scale columns with `tcgen05.cp`. Per
  task it does the same with the tile's KV scales. It then issues the block-scaled MMAs into a TMEM stage and commits
  both `tmem_full` and the KV stage's `kv_empty`.
- Math warpgroup `g` reads the atom's weights and loads each task's accumulator. All 128 threads fence and arrive on
  `tmem_empty` after the last row's load, then reduce and store the logits. All 256 math threads arrive on
  `q_empty` when the next atom starts. The last atom's stage is never released.

The schedule, the context lengths and the varlen pairing are read before `griddepcontrol.wait`; they are declared
launch-available.

## Decomposition

| Task | Instance | Takes / gives |
|---|---|---|
| `load_query` | warp 8, per query atom | `q_empty` (the launch for the first stage) → the Q stage; the atom's Q, scale and weight boxes from the launch → `q_full` (target) |
| `load_key_value` | warp 8 or 9, per (atom, split, group) | `kv_empty` → the group's KV stage; the tile's page boxes from the launch → `kv_full` (target) |
| `mma_query` | warp 10 or 11, per CTA | the group's scale columns and the schedule from the launch; per atom `q_full` → Q (R) and the group's Q scales; per task `kv_full` → the KV stage, `tmem_empty` → the accumulator → `tmem_full` (commit), with Q and the Q scales on the atom's last task on this CTA, and `kv_empty` (commit) |
| `reduce_query` | a math warpgroup, per (atom, group) | `q_full` → the weights (R); per task the warp's columns of its logits rows from the launch, `tmem_full` → the accumulator (and Q, last) → `tmem_empty`; `q_empty` with the weights and Q when the next atom starts, or back to the launch after the final barrier |

| Link | Contract | Memory |
|---|---|---|
| `q_full`, `kv_full` | Mbarrier, target (TMA) | the stage |
| `q_empty` | Mbarrier, thread arrives | the stage |
| `kv_empty` | Mbarrier, tcgen05 commit | the group's KV stage |
| `tmem_full` | Mbarrier, tcgen05 commit | the accumulator; Q and the group's Q scales on an atom's last task |
| `tmem_empty` | Mbarrier, thread arrives | the accumulator |

The MMA warp is one Task per CTA because its TMEM scale columns persist across atoms. Each copy into them follows the
MMAs that read them in PTX's tcgen05 pipeline order (an MMA's A and scale reads precede a later `tcgen05.cp` of the
same warp, PTX ISA 9.5 9.7.18.6.2). Handoff ids are `barrier + barriers * phase`.

## Differences from the original

The links spell the source's waits, arrives and commits. One change: the math threads read the weights through the
generic proxy, and the next Q TMA overwrites them. The Q loader now issues `fence.proxy.async` after its `q_empty`
wait, before the copies (not on the first stage, which has no reader).

## Frontiers

Rings: Q 3 stages (an atom), KV 8 stages per math warpgroup (head dim 128 only: the shared-memory budget always gives
eight), TMEM 2 stages per warpgroup, 1 when the atom has two tokens of 64 heads (the columns exceed 512). A task is one
atom's 256-key split. The schedule is DeepGEMM's metadata, as in the FP8 paged kernel: a CTA may start or end in the
middle of a query, or have no task. The checker's and the GPU's context lengths and schedule are the frontier's
(`gpu_inputs` writes them over the original's; the GPU ran the original's random lengths and its 148-SM schedule
before).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 Q ring: 7 atoms on one CTA | `deep_b7_step40` | small | `no_q_proxy_fence` (the change), `no_q_empty_wait` |
| S1 KV rings: 21 tasks a group; the in-place scale transposes before `tcgen05.cp` | `deep_b7_step40` | small | `no_kv_empty_wait` (commit), `no_scale_proxy_fence`, `no_transpose_warp_sync` |
| S1 TMEM ring: 2 stages x 21 fills; 1 stage x 6 fills | `deep_b7_step40`; `n2_h64_tmem1` | small | `no_accumulator_fence`, `no_load_wait`, `no_dealloc_barrier` |
| S2 CTAs without a task; a tile past the context (page 0) | `one_page_sm4` | small | `idle_cta_returns_q` |
| S3 partial last split (contexts 768 ... 528); a one-token atom's overhanging Q box | `deep_b7_step40`; `next3_h32_bf16` | small | `short_logits`; `no_q_full_wait` (TMA completion) |
| S4 cross-CTA | none: no CTA waits for another | | |
| S5 atom of 1 / 2 tokens / odd next_n / varlen pairs; 32 / 64 heads (TMEM stages); page size 32 / 64 | `deep_b7_step40` / `n2_h64_tmem1` / `next3_h32_bf16` / `varlen_pairs_d128`; `next3_h32_bf16`, `n2_h64_tmem1`; `varlen_pairs_d128` | small | `no_accumulator_fence` (one TMEM stage) |
| S6 the schedule: one CTA takes every task; a CTA's share starts and ends in the middle of a query | the 1-CTA frontiers; `sm2_split_query` | small | `split_end_keeps_q` |
| S7 benchmark depth | the benchmark (16 queries of at most 8192 keys on 148 SMs) gives a CTA at most 4 tasks; `deep_b7_step40` is deeper: no large frontier | | |
| pressure | `pressure_b16_mp128_ps64`, `pressure_b16_mp128_ps32_bf16` (every key: 512 and 256 splits on 148 CTAs) | pressure | |

The Q scales' TMEM columns are rewritten per atom after the MMAs that read them by the tcgen05 pipeline order of the
issuing warp (no instruction to remove: no control).

- Removed `b1_split1` (one task), `b4_q_ring_wrap` and `pages40_kv_ring_wrap` (stage 0 of the Q ring reused; 10 of 8
  KV stages; replaced by `deep_b7_step40`), `one_page` (replaced by `one_page_sm4`, which adds the idle CTAs),
  `large_b8_next2_sm8` (8 tasks a CTA; its one-stage TMEM ring now in `n2_h64_tmem1`; deeper than the benchmark's
  per-CTA work).
- Changed `sm2_split_query`: batch 2 gave each CTA a whole query; batch 3 splits batch 1 between the CTAs.
- Added `deep_b7_step40`, `n2_h64_tmem1`, `one_page_sm4`, the pressure frontiers. Kept `next3_h32_bf16`,
  `varlen_pairs_d128`.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value and
  every pair of page size and page count (`covering`), 5 configurations.
- Controls 4 -> 12: added `no_q_empty_wait`, `no_kv_empty_wait`, `no_transpose_warp_sync`, `no_load_wait`,
  `no_dealloc_barrier`, `no_q_full_wait`, `idle_cta_returns_q`, `split_end_keeps_q`; all moved to the frontier of
  their situation. Not controlled: the Q scales' proxy fence and transpose (`no_scale_proxy_fence`,
  `no_transpose_warp_sync` stand for them on the KV scales), `tmem_full`'s wait and the source's acquire fences
  (`no_kv_empty_wait`, `no_accumulator_fence`), the allocation's `cta_sync`, `griddepcontrol.wait`.
- Repair controls: the change (the Q loader's proxy fence) `no_q_proxy_fence`.
