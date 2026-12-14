# DeepGEMM SM100 FP8 MQA logits migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/deepgemm/mqa_logits_fp8.py"
sha256 = "ae767f53b2ffb5b88e3497e8fb9967f2238aba84dcebc8750bdb3de664031d82"
```

## Kernel

A persistent kernel of 12 warps per CTA over query blocks (`block_q = 128 / num_heads` queries; CTA `i` takes blocks
`i, i + num_sms, ...`). Warp 8 TMA-loads a block's Q and head weights into a three-stage ring (`q_full` armed after
the copies, `q_empty` counting the 256 math threads and the MMA warp); warp 9 loads each scheduled KV block of 256
keys and its scales into a five-stage ring (`kv_full`, `kv_empty` by the math threads); warp 10 issues, per KV block,
one FP8 MMA per math warpgroup (half the keys each) into a three-stage TMEM ring (`tmem_full` by commit,
`tmem_empty` by the warpgroup's 128 threads). Math warpgroups 0-1 load their accumulator, reduce the weighted ReLU
over heads, scale by the KV scale and store FP32 or BF16 logits. Every thread waits `griddepcontrol.wait` after the
TMEM allocation and before any global access: the launch has programmatic stream serialization, and nothing is
declared launch-available.

## Decomposition

| Task | Instance | Takes / gives |
|---|---|---|
| `load_query` | warp 8, per query block | `q_empty` → the Q and weights stage; the block's Q and weights boxes from the launch → `q_full` (target) |
| `load_key_value` | warp 9, per (query block, KV block) | `kv_empty` → the KV and scales stage; the KV and scales boxes from the launch → `kv_full` (target) |
| `mma_query` | warp 10, per query block | `q_full` → Q (R); per KV block `kv_full` → the KV stage; per warpgroup `tmem_empty` → the accumulator → `tmem_full` (commit) with the warpgroup's KV half, and with Q on the block's last MMA; `q_empty` (Q only when the block has no KV block) |
| `reduce_query` | both math warpgroups, per query block | the block's logits rows from the launch; `q_full` → the weights (R); per KV block `kv_full` → each thread's scale, `tmem_full` → the accumulator and KV half (and Q, last) → `kv_empty`, `tmem_empty`; `q_empty` with the weights (and Q) |

| Link | Contract | Memory |
|---|---|---|
| `q_full`, `kv_full` | Mbarrier, target (TMA) | the stage |
| `q_empty`, `kv_empty` | Mbarrier, thread arrives | the stage |
| `tmem_full` | Mbarrier, tcgen05 commit | the accumulator, the KV half, Q on a block's last MMA |
| `tmem_empty` | Mbarrier, thread arrives | the accumulator |

Handoff ids are `stage + stages * phase`: the give and the take of one barrier generation name the same id, and an id
always falls to the same math warpgroup. The MMA warp's Q reads are asynchronous: Q goes back through the math
threads that observed the block's last commit, not through the MMA warp's own `q_empty` arrive. Allocation, the
final named barrier and deallocation stay outside the Tasks.

## Differences from the original

The links spell the source's waits, arrives and commits; the source already arms its TMA barriers after the copies.
One change: the TMEM hand-offs had no tcgen05 fence. `tmem_full`/`tmem_empty` takes fence with
`tcgen05.fence::after_thread_sync`, and the math threads fence with `tcgen05.fence::before_thread_sync` before their
`tmem_empty` arrive (PTX 9.3 9.7.17.6.4: "tcgen05.fence::after_thread_sync is needed" after the commit's wait; the
producer side waits for its loads and fences before synchronizing).

## Frontiers

Rings: Q 3 stages (a query block of `128 / num_heads` queries), KV 5 stages (256 keys), TMEM 3 stages (a KV block
fills two, one per math warpgroup). The schedule is static and persistent (CTA `i` takes query blocks `i, i +
num_sms, ...`); a query block's KV blocks follow from its queries' key ranges. `rows` sets the key ranges, the
checker's and the GPU's (`gpu_inputs` writes them over the original's): every key, no key in the even query blocks,
or the original's causal schedule. CTAs share no memory but the read-only inputs.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 Q ring: 7 query blocks on one CTA | `q14_kv512_deep` | small | `no_q_empty_wait` |
| S1 KV ring: 14 KV blocks | `q14_kv512_deep` | small | `no_scale_proxy_fence` (proxy fence) |
| S1 TMEM ring: 28 fills; the loads complete before the release | `q14_kv512_deep` | small | `no_accumulator_fence`, `tmem_full_no_fence`, `tmem_empty_no_fence` (repair), `no_tmem_full_wait` (commit), `no_load_wait`; `no_dealloc_barrier` (the last loads before dealloc) |
| S2 query blocks without keys: the MMA warp returns their Q stage, a later block reuses it | `q8_empty_even` | small | `empty_q_not_returned` |
| S3 partial last query block and KV block (overhanging boxes) | `tail_q7_kv300_sm2` | small | `no_kv_full_wait` (TMA completion), `short_logits` |
| S4 cross-CTA | none: no CTA waits for another; two CTAs in `tail_q7_kv300_sm2` | | |
| S5 32 / 64 heads, head dim 32 / 64 / 128 | `h32_d64_bf16`, `d128_compressed`, the others (64 heads, dim 32) | small | |
| S6 run-time distribution | none: the schedule is static | | |
| S7 benchmark depth: 14 query blocks of 32 KV blocks on one CTA | `large_q28_kv8192_d128_sm1` (est. 3 s: the previous large frontier's 512 KV blocks took 3.0 s) | large | |
| pressure | `pressure_s4096_skv8192_f32_dense_nocp` (2048 query blocks on 148 CTAs) | pressure | |

The logits dtype and compressed logits change only the stores: no frontier of their own.

- Removed `q2_kv256` (no situation), `q8_ring_wrap` and `kv1536_ring_wrap` (reused stage 0 only; replaced by
  `q14_kv512_deep`), `empty_rows` (all blocks empty, no reuse after an empty block; replaced by `q8_empty_even`),
  `large_q64_kv4096_d128_sm8` (4 query blocks a CTA; replaced by the benchmark's 14 on one CTA).
- Added `q14_kv512_deep`, `q8_empty_even`, `tail_q7_kv300_sm2` (no frontier had a partial block), the large and
  pressure frontiers. `h32_d64_bf16`, `d128_compressed` kept.
- The GPU runs each frontier's key ranges (before: the original's causal ranges, not the checker's).
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value and
  every pair of queries, keys and schedule (`covering`), 4 configurations.
- Controls 3 -> 11: added `tmem_full_no_fence`, `tmem_empty_no_fence` (the repair's acquire fences),
  `no_q_empty_wait`, `no_tmem_full_wait`, `no_load_wait`, `no_dealloc_barrier`, `empty_q_not_returned`,
  `no_kv_full_wait`. Not controlled: the weights' proxy fence (`no_scale_proxy_fence` stands for it), the
  allocation's `cta_sync`, `griddepcontrol.wait`.
- Repair controls: the one change (TMEM hand-off fences) `no_accumulator_fence` (release), `tmem_full_no_fence`,
  `tmem_empty_no_fence` (acquire, math and MMA side).
