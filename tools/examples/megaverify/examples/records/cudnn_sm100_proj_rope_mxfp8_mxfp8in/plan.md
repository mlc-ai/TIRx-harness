# cuDNN SM100 projection GEMM with RoPE and MXFP8 outputs (MXFP8 input) migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/proj_rope_mxfp8/gemm_proj_rope_mxfp8_mxfp8in.py"
sha256 = "722335562c928d3cf8ca0622746ac1194ad3e77bb69de80f626aed40b3e600cf"
```

## Kernel

A persistent kernel of 14 warps per CTA over (128-token tile, head) work items. Warp 13 fills a three-stage ring per
128-wide K tile: its 32 lanes load the tile's x and w scale factors from global memory and store them to the stage's
scale-factor tiles, then `bar.warp.sync` and `fence.proxy.async`; an elected lane arms `ab_full`
(`arrive.expect_tx`) and TMA-loads the x and w codes. Warp 12 copies the stage's scale factors into fixed TMEM columns
(`tcgen05.cp`) and issues the block-scaled MXFP8 MMAs into one of two TMEM accumulators (`ab_empty` and `acc_full` by
`tcgen05.commit`), and warps 0-11 are the epilogue: warps 0-3 wait
`acc_full`, load their 32 TMEM lanes, store them as bf16 to the shared `sACC` tile and arrive on `acc_empty`; after
`bar.sync 1, 384` the twelve warps apply RoPE to the last 64 columns and store row- and column-scaled MXFP8 outputs
and their scales; a second `bar.sync 1, 384` frees `sACC`. Every wait is the source's `_wait_plain`
(`mbarrier.try_wait.parity.shared.b64` with a 10M-tick hint).

## Decomposition

| Task | Instance | Takes / gives |
|---|---|---|
| `load` | TMA warp, per (work ordinal, K tile) | `ab_empty` → the stage (codes and scale factors); the x and w TMA boxes and both scale tensors from the launch → `ab_full` (target, 40960 bytes, after the lanes' scale-factor stores) |
| `mma` | MMA warp, its whole loop | the scale-factor TMEM columns from the launch; per ordinal `acc_empty` → per K tile `ab_full` / `ab_empty` (commit) → `acc_full` (commit) |
| `epilogue` | the twelve epilogue warps, the CTA's whole work loop | `sACC` from the launch; per ordinal: warps 0-3 `acc_full` → their TMEM lanes → `acc_empty`; the tile's cos and sin rows and its outputs and scales from the launch |

| Link | Contract | Memory |
|---|---|---|
| `ab_full` | Mbarrier, target, `spelling="plain"` | the A and B stage and its scale-factor tiles |
| `ab_empty` | Mbarrier, tcgen05 commit | the stage |
| `acc_full` | Mbarrier, tcgen05 commit | the accumulator |
| `acc_empty` | Mbarrier, four warps arrive | each warp's 32 TMEM lanes |

The `sACC` hand-off between epilogue warps and its reuse stay inside the epilogue Task (`bar.sync 1, 384`). The MMA
warp's `tcgen05.cp` of every K tile rewrites the scale-factor TMEM columns the earlier MMAs read; their order is the
tcgen05 pipeline of one thread, so the MMA Task spans the loop and holds those columns.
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

Changes 2 and 3 are the cuDNN dense GEMM port's changes 3 and 4; all three are the bf16-input port's.

## Frontiers

The specialization fixes k_dim 1536 and 128 heads; tokens are a multiple of 128, so every tile is whole. The schedule
is static: CTA `i` takes items `i, i + ctas, ...` with `ctas = min(items, _MAX_ACTIVE_CLUSTERS)` (148). The `ctas`
key sets that count while the kernel is built: the same total work on fewer CTAs, each reusing more.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 input ring: 12 K tiles an item on 3 stages (codes by TMA, scale factors by the lanes' `st.shared` for `tcgen05.cp`) | every frontier | small | `no_ab_empty_wait`, `no_ab_full_wait` (TMA completion), `no_sf_proxy_fence`, `no_sf_warp_sync`, `arm_before_copies` (change 1) |
| S1 accumulator ring and sACC: 4-5 items a CTA on 2 stages | `t128_ctas26` | small | `no_acc_fence`, `no_fence_warp_sync` (change 2), `no_load_wait` (change 3), `no_acc_empty_wait`, `no_acc_wait`, `no_sacc_free_barrier` |
| sACC hand-off between the epilogue warps (`bar.sync 1, 384`) | every frontier | small | `no_sacc_barrier` |
| S2 empty work | none: every item is a whole tile, and no CTA is idle (`ctas <= items`) | unreachable | |
| S3 tails | none: tokens are a multiple of 128, k_dim and heads fixed | unreachable | |
| S4 cross-CTA | none: CTAs share nothing (no cluster) | unreachable | |
| S5 TMEM loads x32 (fewer than 2048 tokens) / x8 (from 2048) | `t128_ctas26` / `t2048_ctas74` | small / large | `no_load_wait` |
| S6 static schedule: items looped over fewer CTAs | `t128_ctas26`, `t2048_ctas74` | small, large | (the S1 controls) |
| S7 benchmark per-CTA work: 28 items a CTA (4096 tokens on 148 CTAs) | `t2048_ctas74` (est. 80 s: the old `t2048`'s total work) | large | |
| pressure | `pressure_t4096_k1536_h128` (est. 160 s), `pressure_t2048_k1536_h128` (80 s): the benchmark rows | pressure | |

- Changed `t128` from 128 CTAs of one item (no accumulator stage reused) to 26 CTAs of 4-5 items, and the large
  `t2048` from 148 CTAs (13-14 items) to 74 CTAs (27-28 items, the benchmark's 4096-token per-CTA work).
- Added the pressure frontiers. `gpu_only`: the original's `CONFIGS` that, with the frontiers, pressure and benchmark
  rows, take every value of every parameter (`covering`): the 256-token configuration.
- Controls 3 -> 12: added `arm_before_copies` (change 1 undone), `no_acc_fence`, `no_load_wait` (the defects'
  controls), `no_ab_empty_wait`, `no_acc_empty_wait`, `no_sacc_free_barrier`,
  `no_ab_full_wait` (TMA completion), `no_sf_proxy_fence`, `no_sf_warp_sync` (the scale factors' proxy fence and
  warp sync). `no_fence_warp_sync` moved from `t2048` to `t128_ctas26`. The take-side
  `tcgen05.fence::after_thread_sync` of change 2 has no control of its own: `no_acc_fence` stands for the change's
  fences.
- Not controlled: the TMA and MMA warps' final drain waits, the TMEM allocation barrier (`bar.sync 2, 416`), the
  MMA warp's `tcgen05.cp` before its MMAs (one thread's tcgen05 pipeline).
- Cost: 128 and 256 tokens (unchanged).
