# FP16/BF16 GEMM migration plan

## Pinned original

This migration starts from the standalone `tirx-kernels` source below.
`original.py` is a byte-for-byte snapshot.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "14c672dbbf038dcaee001e1777ae888cf7b78277"
source = "tirx_kernels/gemm/fp16_bf16_gemm.py"
sha256 = "19f1b88f92e4bd3d5f7c968f9ab03e1b5efa32de5bfd2b33931e8448760d4c8e"
```

The accepted decomposition in `examples/gemm/plan.md` remains the reference.
This is a migration to standalone TIRx and the task/link/link-contract API, not
a new kernel decomposition.

## Review of the new original

The pinned original retains the two-CTA CLC cluster, FP32 tcgen05 accumulation,
overlap and no-overlap epilogues, tensor-map host prelude, pipeline depths,
register scopes, descriptors, launch attributes, and group-major tile order of
the accepted source.  Its source-facing API is the current `tirx_lite` API:
`device_entry(LaunchConfig(...))`, `Tensor` parameters, lowercase control
builders, value-first casts, and propagated `backend_config`.

The CLC workers are initialized from `blockIdx.x // 2`.  Loader and writeback
therefore use `worker.init(bx // 2)`.  The original MMA worker can use `reset()`
because it never reads coordinates; the migrated program initializes it too,
because its source-permission markers name the staged tile.  Replacing these
initializations with `reset()` is valid only for cluster zero and is rejected by
the 148-CTA frontier.

## Inherited task and link plan

| Task | Item and participants | Handoffs |
|---|---|---|
| `load` | scheduled tile, coordinates, CTA; elected loader lane | launch A/B reads; `smem_empty` to `smem_full` for each K stage |
| `mma` | scheduled tile and MMA warp; elected lane on CTA 0 | staged A/B from `smem_full`, return through `smem_empty`; `tmem_empty` to `tmem_full` |
| `store` | global output tile and consumer warpgroup | launch output/staging writes; `tmem_full` to `tmem_empty`; drain TMA stores before return |
| `schedule` | response round and CTA; elected scheduler lane | CTA 0: `sched_fin` to `sched_arr` (try_cancel writes both CTAs' response) |
| `schedule_read` | response round and CTA; elected scheduler lane | `sched_arr` to `sched_fin`: each CTA's scheduler reads its own copy (a give and its take belong to different Tiles) |
| `ld_schedule`, `mma_schedule`, `wb_schedule` | response round and reader | `sched_arr` to `sched_fin`; a warpgroup's reads precede its first lane's return at the source's `warpgroup_sync`, a barrier inside the Task |

The device links use the closed `Mbarrier` and `NamedBarrier` link contracts.  Their logical
rounds preserve the source ring arithmetic.  The launch link has grid domain,
so output rounds use the global output tile derived from
`(m_idx, n_idx, cbx, wg)`, not a per-CTA sequence number.

The previously accepted synchronization repairs are retained:

- CLC response-buffer reuse is declared: `sched_arr` and `sched_fin` are
  `Mbarrier` links at the source's `.cta` scope (CTA 1's return to CTA 0 is
  accepted with a warning, W-scope). CTA 0 takes the final reader release
  before it exits.
- TMEM handoffs declare `cta_group=2` and use tcgen05 before/after fences; the
  pair's `.cta` scope is kept (W-scope).
- The overlap teardown joins peer TMEM readers before collective deallocation;
  the no-overlap teardown retains its cluster barrier.
- Every output tile drains its bulk-store group before output and epilogue
  staging permissions return to the launch.

Task/link markers erase before GPU lowering.  Only the accepted synchronization
repairs may differ from the pinned original's generated code.

## Frontiers

The configuration follows N (`GEMM_CONFIGS`): N 1024 overlaps the epilogue (cta_n 64, 5 stages, 2 staging tiles, two
TMEM slots), N 2048 overlaps it with cta_n 256 and 4 staging tiles, any other N does not (two consumer warpgroups,
8 staging tiles, 4 stages). Tiles are scheduled dynamically: every cluster is launched and claims queued tiles with
CLC `try_cancel`; the checker's `num_sm` bounds how many are resident. Shapes that do not divide the tile read zeros
past the extents and drop the overhanging output rows.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 A/B ring (4-5 stages): 40-96 K blocks on one cluster | `overlap_clc_sms2`, `no_overlap_clc_sms2`, `overlap_n2048_sms2` | small | `no_smem_empty_wait`, `no_smem_full_wait` (TMA completion) |
| S1 TMEM slots (2 overlapped, 1 per consumer otherwise): 8-16 tiles | the same | small | `remove_overlap_before_fence`, `tmem_empty_without_tcgen`, `tmem_full_no_fence` (repairs), `remove_overlap_ld_wait` |
| S1 staging tiles (2, 4, 8): 32-128 stores | the same | small | `no_staging_read_wait`, `no_store_proxy_fence` |
| S1 the CLC response buffer: one response a tile, returned by every reader to CTA 0 | the same | small | `no_clc_response_wait` |
| S2 the last `try_cancel` (no tile: the readers stop; CTA 0 takes the final returns before it exits) | every frontier | small | `remove_final_scheduler_wait` (repair) |
| S3 partial M, N, K tiles | `tail_no_overlap_sms2`, `tail_overlap_sms2` | small | `no_smem_full_wait` |
| S4 the CTA pair: `cta_group::2` commits, CTA 1's `tmem_empty` arrival, the teardown handshake, the split cluster barrier after the init; the response multicast to both CTAs | every frontier; 74 clusters: `grid148_sms148` | small | `remove_tmem_teardown` (repair), `no_cluster_init_wait`, `no_clc_response_wait` |
| S5 overlapped (N 1024 / 2048) or not | `overlap_clc_sms2`, `overlap_n2048_sms2`, `tail_overlap_sms2` / `no_overlap_clc_sms2`, `tail_no_overlap_sms2`, `grid148_sms148` | small | `remove_overlap_ld_wait` |
| S6 CLC: one resident cluster claims every tile; 74 clusters start from their own coordinates | the `sms2` frontiers; `grid148_sms148` | small | `reset_clc_workers` |
| S7 benchmark depth: 64 K blocks a tile (4096^3), 16 tiles on one cluster | `no_overlap_n4096_k4096_sms2` (est. 30 s: 13 x `no_overlap_clc_sms2`'s K blocks) | large | |
| pressure | `pressure_bf16_4096x4096x4096` (128 tiles on 74 resident clusters, `num_sm=148`), `pressure_fp16_1024x1024x1024` (overlapped, 64 tiles) | pressure | |

- Added `overlap_n2048_sms2` (the N 2048 configuration was in no frontier), `tail_no_overlap_sms2` and
  `tail_overlap_sms2` (no frontier had a partial tile; K a multiple of 64, which the cta_k 128 configuration
  requires: its 3D tensor maps span `K // 64` blocks of 64 columns, so K 712 lost columns 704..711), the large `no_overlap_n4096_k4096_sms2` and the pressure
  frontiers.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value and
  every pair of dtype and N (`covering`), 8 configurations (the GPU cases were the frontiers).
- Controls 7 -> 16: added `tmem_empty_cta_scope`, `teardown_cta_scope`, `tmem_full_no_fence` (the defects without a
  control), `no_smem_empty_wait`, `no_staging_read_wait` (S1), `no_smem_full_wait` (TMA completion, S3),
  `no_store_proxy_fence` (proxy fence), `no_clc_response_wait` (CLC completion), `no_cluster_init_wait` (cluster
  barrier).
- Not controlled: the D staging named barriers (`warpgroup_sync(wg + 10)`) and the CLC relay barrier (the staging
  read wait and the response wait stand for their rings), the no-overlap teardown `cluster_sync`.

## Acceptance sequence

The structured matrices and faults live in `frontier.py`; the generic runner is
`python -m mvtools.example`.

```bash
python -m mvtools.example check gemm; python -m mvtools.example faults gemm
```

1. Verify the pinned snapshot and the two representative structural cases.
2. Check overlap and no-overlap with `num_sm=2`, forcing one resident cluster
   to reuse CLC responses for multiple tiles.
3. Check the real 148-CTA launch with `num_sm=148`, which exercises 74 initial
   cluster coordinates and detects CTA-local launch-round aliases.
4. Run MK, upstream Racecheck, and upstream Synccheck in isolated processes,
   with a 100 s hard limit per cell; repeat three times for checker timing.
5. Inject the inherited CLC, TMEM, teardown, and CTA-lifetime faults and require
   the expected MK diagnostics.
6. Compare generated CUDA/SASS for representative overlap/no-overlap cases.
7. Run the correctness and paired performance selections on the GPU.

The GPU adapter is the frontier's `EXAMPLE`.
