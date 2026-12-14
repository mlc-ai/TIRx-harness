# cuDNN SM100 projection GEMM with RoPE and MXFP8 outputs (bf16 input) migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/proj_rope_mxfp8/gemm_proj_rope_mxfp8_bf16in.py"
sha256 = "0f202eeedadf54a3a12d41d8a0efb3955daabe49f30bd1ec61bfc158ad3e593c"
```

## Kernel

A persistent kernel of 14 warps per CTA over (128-token tile, head) work items: warp 13 TMA-loads x and w into a
four-stage ring (`ab_full`, armed with `arrive.expect_tx`), warp 12 issues the 128 x 192 bf16 MMAs into one of two
TMEM accumulators (`ab_empty` and `acc_full` by `tcgen05.commit`), and warps 0-11 are the epilogue: warps 0-3 wait
`acc_full`, load their 32 TMEM lanes, store them as bf16 to the shared `sACC` tile and arrive on `acc_empty`; after
`bar.sync 1, 384` the twelve warps apply RoPE to the last 64 columns and store row- and column-scaled MXFP8 outputs
and their scales; a second `bar.sync 1, 384` frees `sACC`. Every wait is the source's `_wait_plain`
(`mbarrier.try_wait.parity.shared.b64` with a 10M-tick hint).

## Decomposition

| Task | Instance | Takes / gives |
|---|---|---|
| `load` | TMA warp, per (work ordinal, K tile) | `ab_empty` → the stage; the x and w TMA boxes from the launch → `ab_full` (target, 40960 bytes) |
| `mma` | MMA warp, per work ordinal | `acc_empty` → per K tile `ab_full` / `ab_empty` (commit) → `acc_full` (commit) |
| `epilogue` | the twelve epilogue warps, the CTA's whole work loop | `sACC` from the launch; per ordinal: warps 0-3 `acc_full` → their TMEM lanes → `acc_empty`; the tile's cos and sin rows and its outputs and scales from the launch |

| Link | Contract | Memory |
|---|---|---|
| `ab_full` | Mbarrier, target, `spelling="plain"` | the A and B stage |
| `ab_empty` | Mbarrier, tcgen05 commit | the stage |
| `acc_full` | Mbarrier, tcgen05 commit | the accumulator |
| `acc_empty` | Mbarrier, four warps arrive | each warp's 32 TMEM lanes |

The `sACC` hand-off between epilogue warps and its reuse stay inside the epilogue Task (`bar.sync 1, 384`).
The barrier initialization, TMEM allocation, final drains and TMEM release stay outside the Tasks, as the source
writes them.

## Differences from the original

The links spell the source's own waits, arrives and commits. Three changes:

1. **Arming order.** The TMA warp arms `ab_full` (`arrive.expect_tx`) before it issues the stage's copies; a target
   give publishes the copies issued before it, so the program arms after the copies. The phase still completes only
   when both the arrival and the bytes have landed (the tx-count may go below zero meanwhile: its range is -(2^20 - 1) .. 2^20 - 1, PTX 9.3 9.7.14.16.3).
2. **Accumulator handoff.** No tcgen05 fence around the accumulator's thread synchronization: the MMA warp's
   `tcgen05.mma` after its `acc_empty` wait, and the epilogue's `tcgen05.ld` before its `acc_empty` arrive, are not
   ordered with the other side (PTX 9.3 9.7.17.6.4.4). `acc_full`/`acc_empty` are Tensor Memory links: the takes fence
   with `tcgen05.fence::after_thread_sync`, and the epilogue lanes fence with `tcgen05.fence::before_thread_sync`, then `warp_sync` before the elected
   lane arrives.
3. **Accumulator loads.** The epilogue returns the accumulator without `tcgen05.wait::ld` (PTX 9.3 9.7.17.6.4.5); the
   program waits before the arrive.

Changes 2 and 3 are the cuDNN dense GEMM port's changes 3 and 4.

## Frontiers

The specialization fixes k_dim 1536 and 128 heads; tokens are a multiple of 128, so every tile is whole. The schedule
is static: CTA `i` takes items `i, i + ctas, ...` with `ctas = min(items, _MAX_ACTIVE_CLUSTERS)` (148). The `ctas`
key sets that count while the kernel is built. 128 tokens are the fewest items (128); every frontier checks the same
total work, so fewer CTAs cost nothing and reuse more.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 input ring: 24 K tiles an item on 4 stages | every frontier | small | `no_ab_empty_wait`, `no_ab_full_wait` (TMA completion), `arm_before_copies` (change 1) |
| S1 accumulator ring and sACC: 4-5 items a CTA on 2 stages | `t128_w_out_in_false_ctas26`, `t128_w_out_in_true_ctas26` | small | `no_acc_fence`, `no_fence_warp_sync` (change 2), `no_load_wait` (change 3), `no_acc_empty_wait`, `no_acc_wait`, `no_sacc_free_barrier` |
| sACC hand-off between the epilogue warps (`bar.sync 1, 384`) | every frontier | small | `no_sacc_barrier` |
| S2 empty work | none: every item is a whole tile, and no CTA is idle (`ctas <= items`) | unreachable | |
| S3 tails | none: tokens are a multiple of 128, k_dim and heads fixed | unreachable | |
| S4 cross-CTA | none: CTAs share nothing (no cluster) | unreachable | |
| S5 w layout (out, in) / (in, out): one or three B copies a stage | `t128_w_out_in_true_ctas26` / `t128_w_out_in_false_ctas26` | small | `arm_before_copies` (three copies) |
| S6 static schedule: items looped over fewer CTAs | the `ctas26` frontiers, `t128_w_out_in_false_ctas4` | small, large | (the S1 controls) |
| S7 benchmark per-CTA work: 32 items a CTA (the benchmark's most is 28: 4096 tokens) | `t128_w_out_in_false_ctas4` (est. 12 s: the 128-token frontier's total work) | large | |
| pressure | `pressure_t4096_k1536_h128_w_out_in_false` (28 items a CTA; est. 370 s), `pressure_t2048_k1536_h128_w_out_in_true` (est. 180 s): 32 and 16 x the 128-token work | pressure | |

- Changed the two 128-token frontiers from 128 CTAs of one item (no accumulator stage reused) to 26 CTAs of 4-5
  items. Removed the large `t384_w_out_in_false` (CTA 0 took 3 items): `t128_w_out_in_false_ctas4` takes 32.
- Added the pressure frontiers. `gpu_only`: the original's `CONFIGS` that, with the frontiers, pressure and benchmark
  rows, take every value and every pair of tokens and layout (`covering`): the two 256-token configurations.
- Controls 3 -> 10: added `arm_before_copies` (change 1 undone), `no_acc_fence`, `no_load_wait` (the defects'
  controls), `no_ab_empty_wait`, `no_acc_empty_wait`, `no_sacc_free_barrier` (S1), `no_ab_full_wait` (TMA
  completion). `no_fence_warp_sync` moved from `t384_w_out_in_false` to `t128_w_out_in_false_ctas26`. The take-side
  `tcgen05.fence::after_thread_sync` of change 2 has no control of its own: `no_acc_fence` stands for the change's
  fences.
- Not controlled: the TMA and MMA warps' final drain waits, the TMEM allocation barrier (`bar.sync 2, 416`).
- Cost: 128, 256 and 384 tokens (unchanged).
