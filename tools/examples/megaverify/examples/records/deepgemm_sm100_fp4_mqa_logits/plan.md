# DeepGEMM SM100 FP4 MQA logits migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/deepgemm/mqa_logits_fp4.py"
sha256 = "2bcfc57057326b60a26e514e21430d1dcf0ee5f77555fc82248996ae6f197e38"
```

## Kernel

A persistent kernel of 12 warps per CTA over query blocks (`block_q = 128 / num_heads` queries; CTA `i` takes blocks
`i, i + num_sms, ...`).
- Warp 8 TMA-loads a block's FP4 Q, its packed UE8M0 scales and the head weights into a three-stage ring. `q_full`
  is armed after the copies; `q_empty` counts the 256 math threads and the MMA warp's 32 lanes.
- Warp 9 loads each scheduled KV block of 256 keys and its scales into a ten-stage ring (`kv_full`).
- Warp 11 transposes each KV block's scales into a staging buffer and arrives on `sf_ready`.
- Warp 10 transposes the block's Q scales itself and copies them into TMEM with `tcgen05.cp`. It first waits for the
  previous block's last commit, which still reads those columns. Per KV block it copies the KV scales into TMEM,
  then issues one block-scaled FP4 MMA per math warpgroup into a three-stage TMEM ring (`tmem_full` by commit,
  `tmem_empty` by the warpgroup's 128 threads), and commits `kv_empty`.
- Math warpgroups 0-1 load their accumulator, reduce the weighted ReLU over heads and store FP32 or BF16 logits.

Every thread waits `griddepcontrol.wait` before any global access; nothing is declared launch-available.

## Decomposition

| Task | Instance | Takes / gives |
|---|---|---|
| `load_query` | warp 8, per query block | `q_empty` → the Q stage; the block's Q, scale and weight boxes from the launch → `q_full` (target) |
| `load_key_value` | warp 9, per (query block, KV block) | `kv_empty` → the KV stage; the KV and scale boxes from the launch → `kv_full` (target) |
| `transpose_key_scales` | warp 11, per (query block, KV block) | `kv_full` → the scales and their staging → `sf_ready` |
| `mma_query` | warp 10, per CTA | the scale TMEM columns and the schedule from the launch; per query block `q_full` → Q, its scales (R) and their staging; per KV block `kv_full` → KV, `sf_ready` → the scales; per warpgroup `tmem_empty` → the accumulator → `tmem_full` (commit), with Q and the staged Q scales on the block's last MMA; `kv_empty` (commit) with the KV stage; `q_empty` with the Q scales (Q and staging only when the block has no KV block) |
| `sfq_wait` | warp 10, per CTA | per query block after the first with keys: `tmem_full` of the previous block's last commit (count-only) |
| `reduce_query` | both math warpgroups, per query block | the block's logits rows from the launch; `q_full` → the weights (R); per KV block `tmem_full` → the accumulator (and Q, last) → `tmem_empty`; `q_empty` with the weights (and Q) |

| Link | Contract | Memory |
|---|---|---|
| `q_full`, `kv_full` | Mbarrier, target (TMA) | the stage |
| `q_empty` | Mbarrier, thread arrives | the stage |
| `kv_empty` | Mbarrier, tcgen05 commit | the stage |
| `sf_ready` | Mbarrier, one elected arrive | the KV scales and their staging |
| `tmem_full` | Mbarrier, tcgen05 commit | the accumulator; Q and the staged Q scales on a block's last MMA |
| `tmem_empty` | Mbarrier, thread arrives | the accumulator |

Handoff ids are `stage + stages * phase`. The MMA warp is one Task per CTA because the scale TMEM columns persist
across query blocks. Its own wait for the previous block's last `tmem_full` takes nothing; it orders the next scale
copy after the MMAs that read the columns. The MMA warp's Q reads are asynchronous: Q goes back through the math
threads that observed the block's last commit. Allocation, the final named barrier and deallocation stay outside the
Tasks.

## Differences from the original

The links spell the source's waits, arrives and commits. Three changes:
1. The TMEM hand-offs had no tcgen05 fence. `tmem_full`/`tmem_empty` takes fence with
   `tcgen05.fence::after_thread_sync`, and the math threads fence with `tcgen05.fence::before_thread_sync` before
   their `tmem_empty` arrive (PTX 9.3 9.7.17.6.4).
2. A query block without KV blocks skips the Q-scale `tcgen05.cp`. Without the skip, no commit tracks that copy, and
   `q_empty` would release the staging while the copy still reads it (fault `unconditional_sfq_copy`).
3. With compressed logits, a row's store follows the next row's TMEM loads. The fence of change 1 makes the
   `tmem_empty` arrive wait for the last row's loads. ptxas then issues that arrive right after the loads, and the
   previous row's reduction stalls behind it. The arrive is a release and stays after the previous row's store, so
   the reduction runs while the loads complete. The source's compiled code arrives before its last load completes;
   in the source order the port is 7-8% slower on the compressed benchmark cases, and in this order 7% faster. A
   dense store has no range guard. ptxas moves it, with the arrive, after the last row's reduction, which is slower
   than the source order, so dense logits keep the source order.

## Frontiers

Rings: Q 3 stages (a query block of `128 / num_heads` queries with its scales and weights), KV 10 stages (256 keys,
their scales and the transposed scales), TMEM 3 stages (a KV block fills two, one per math warpgroup); the Q scales'
TMEM columns are rewritten every query block after the previous block's last commit. The schedule is static and
persistent (CTA `i` takes query blocks `i, i + num_sms, ...`); a query block's KV blocks follow from its queries' key
ranges. `rows` sets the key ranges, the checker's and the GPU's (`gpu_inputs` writes them over the original's): every
key, no key in the even query blocks, or the original's causal schedule. CTAs share no memory but the read-only
inputs.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 Q ring: 7 query blocks on one CTA; the Q-scale staging rewritten after `tcgen05.cp` | `q14_kv768_deep` | small | `no_q_empty_wait` |
| S1 KV ring and transposed scales: 21 KV blocks | `q14_kv768_deep` | small | `no_kv_empty_wait` (commit), `no_scale_proxy_fence`, `no_transpose_warp_sync` |
| S1 the Q scales' TMEM columns across query blocks | `q14_kv768_deep` | small | `no_sfq_tmem_wait` |
| S1 TMEM ring: 42 fills; the loads complete before the release | `q14_kv768_deep` | small | `no_accumulator_fence`, `tmem_full_no_fence`, `tmem_empty_no_fence` (change 1), `no_load_wait`, `no_dealloc_barrier` |
| S2 query blocks without keys between blocks with keys: the MMA warp returns their Q stage, copies no Q scales and waits for the last commit again | `q8_empty_even` | small | `unconditional_sfq_copy` (change 2), `empty_q_not_returned` |
| S3 partial last query block and KV block (overhanging boxes) | `tail_q7_kv300_sm2` | small | `no_kv_full_wait` (TMA completion), `short_logits` |
| S4 cross-CTA | none: no CTA waits for another; two CTAs in `tail_q7_kv300_sm2` | | |
| S5 compressed logits (change 3's release order) / dense; BF16 logits | `compressed_kv1024` (8 TMEM fills) / the others; `bf16` | small | `no_accumulator_fence` |
| S6 run-time distribution | none: the schedule is static | | |
| S7 benchmark depth: 14 query blocks of 32 KV blocks on one CTA | `large_q28_kv8192_sm1` (est. 2 s: the previous large frontier's 512 KV blocks took 2.0 s) | large | |
| pressure | `pressure_s4096_skv8192_f32_dense_nocp`, `pressure_s4096_skv8192_bf16_compressed_nocp` (2048 query blocks on 148 CTAs; the two release orders) | pressure | |

Unreachable: 32 heads (the program's and the original's TMEM loads take 32 columns; neither traces); head dim 128
only (`validate`).

- Removed `q2_kv256` (no situation), `q8_ring_wrap` and `kv3072_ring_wrap` (reused stage 0 of the Q ring and two
  KV stages only; replaced by `q14_kv768_deep`), `empty_rows` (every block empty: no commit before an empty block;
  replaced by `q8_empty_even`, which keeps the upstream racecheck error), `compressed` (one KV block, no TMEM reuse;
  replaced by `compressed_kv1024`), `large_q64_kv4096_sm8` (4 query blocks a CTA; replaced by the benchmark's 14 on
  one CTA).
- Added `tail_q7_kv300_sm2` (no frontier had a partial block), the large and pressure frontiers. `bf16` kept.
- The GPU runs each frontier's key ranges (before: the original's causal ranges, not the checker's).
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value and
  every pair of queries, keys, schedule and logits layout (`covering`), 4 configurations.
- Controls 5 -> 14 (now `faults`, the shared mutant builder): added `tmem_full_no_fence`, `tmem_empty_no_fence`,
  `empty_q_not_returned`, `no_q_empty_wait`, `no_kv_empty_wait`, `no_transpose_warp_sync`, `no_sfq_tmem_wait`,
  `no_load_wait`, `no_dealloc_barrier`, `no_kv_full_wait`. Not controlled: the weights' and the transpose's
  first proxy fences (`no_scale_proxy_fence` stands for them), `sf_ready`'s wait
  (`no_transpose_warp_sync`), the allocation's `cta_sync`, `griddepcontrol.wait`.
- Repair controls: change 1 `no_accumulator_fence` (release), `tmem_full_no_fence`, `tmem_empty_no_fence` (acquire,
  math and MMA side); change 2 `unconditional_sfq_copy`. Change 3 places the release
  for speed; the source order is also correct: no control.
