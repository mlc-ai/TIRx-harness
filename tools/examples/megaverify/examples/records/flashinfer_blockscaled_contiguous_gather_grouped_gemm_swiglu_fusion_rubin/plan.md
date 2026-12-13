# FlashInfer SM107 gathered grouped FP4 GEMM migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/fused_moe/blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin.py"
sha256 = "e6691604653c90b0a361399a28b8b3b95ceb2eb7098e0d4ca84f2de75a3cc9ec"
```

The port retains the complete production SM107 kernel: gathered FP4 activations, grouped block-scaled GEMM,
fused SwiGLU, per-16-element E4M3 scales, and packed FP4 output.  It preserves the 20 source warps, eight-stage
A/B/scale rings, four-stage transformed-scale ring, two-stage accumulator/work rings, nine shared output
stages, 332,800-byte shared allocation, and 576-column TMEM allocation.

## Decomposition

This migration carries forward the accepted decomposition in
`examples/blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin` and updates it to the current
TIRx-lite and `mk.link`/`mk.task` APIs.  Source `Pipeline` helpers are expanded into barrier objects at identical
pool offsets so each physical generation can be linked explicitly.

The scheduler owns each 5-word work record.  Gather tasks own their exact swizzled shared stripes and only the
valid routed global bytes.  Four transform warps move scale rows from shared memory to TMEM.  MMA owns one
A/B/SFB stage, one transformed-scale stage, private SFB TMEM, and the active accumulator.  Epilogue tasks own
their accumulator row, shared C stage, output TensorMap rectangle, and exact four-byte scale result.  Pending
CP-async, TMA, TCGen05, and bulk-store histories remain attached to the matching source handoffs.

The per-expert `alpha` load is isolated as a per-lane task immediately before the collective epilogue task,
matching the established grouped-GEMM decomposition.  This lets every thread return its own read loan instead
of making 128 lanes compete to return one collective task's permission; `alpha` is read-only and the move is
across marker-only handoffs, so its value and all dependent arithmetic are unchanged.

## Approved source repairs

The source ends with `cp.async.bulk.wait_group.read 0`.  That instruction completes only bulk-store source
reads; it does not complete the global writes before kernel exit.  The port uses full `wait_group 0` in the same
issuing warp.

The source also transfers transformed scales and accumulators between warps through mbarriers after synchronous
TCGen stores/loads, but omits the required `tcgen05.fence::before_thread_sync` on the giving lanes.  The modern
TMEM links emit the matching `after_thread_sync` after each take; the port adds the two giver-side fences, the
scales' after the existing `wait::st`.  The source has no `wait::ld` before the accumulator release; the port adds
it with the fence ahead of the epilogue barrier, so every warp's loads complete before the elected thread
arrives (the M1024 frontier reuses an accumulator stage).  Deleting either fence and restoring the read-only bulk
wait are required fault controls.  Arithmetic, descriptor layouts, routing, and all other synchronization remain unchanged; the
only physical scheduling move is the read-only `alpha` load described above.

## Acceptance scope

Structural cases cover K/N multistage loops, ragged and empty-edge routing, nine-expert materialized gather
addresses, persistent-grid balancing, and PDL.  Checker and cost cases use `use_pdl=False`, matching the legacy
checker-compatible source specialization, except `k_multistage_pdl` (the original's own configuration).  The full seven-case correctness matrix and 51 production profiles
remain pending SM107 GPU cases.

## Frontiers

Per CTA (one CTA a cluster, 20 warps): the scheduler warp publishes each work tile into two record slots
(`tile_full` / `tile_empty`), the gather warps fill eight A stages with `cp.async` (`a_full`: the noinc arrival;
`a_empty`: the MMA's commit), the TMA warp eight B and SFB stages, the scale warps eight SFA stages, four transform
warps four transformed-scale TMEM stages (`tcgen05.st`, `wait::st`, fence), the MMA warp two accumulator stages
(`acc_full`: commit; `acc_empty`: the epilogue after `wait::ld`, fence and a 128-thread barrier), and the epilogue
nine output stages (proxy fence, named barrier, one bulk store a tile, `wait_group.read 8`); the two 128-thread barriers are
inside the tile's epilogue Task, checked by happens-before (one instance: no link gives and takes there). With PDL the kernel
waits on `griddepcontrol.wait` before its first global read. The schedule is static: CTA `i` takes tiles `i, i +
grid, ...` with `grid = min(work tiles, sms)`, `sms` the count `hardware_num_sms` returns (216 offline); the `sms`
key sets it while the kernel is built (`sms = 1`: every tile on one CTA). No synchronization crosses CTAs. The
device-budget backstop is the two pressure rows at sm_107a's 216 SMs, the budget of
the device this kernel is built for, not the B200's 148.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 A, B, SFA stages (8): 24-72 K tiles a CTA | `one_cta_routing_tail_16_tiles`, `one_cta_empty_edges_12_tiles`, `one_cta_materialized_gather_72_tiles` | small | `no_a_empty_wait`, `no_gather_proxy_fence` |
| S1 transformed-scale stages (4) | the same | small | `missing_scale_tmem_fence` (repair 2), `no_sfa_t_empty_wait` |
| S1 accumulator stages (2): 12-72 tiles | the same | small | `missing_accumulator_tmem_fence`, `no_accumulator_load_wait` (repair 3), `no_acc_empty_wait` |
| S1 work-record slots (2) | the same | small | `no_tile_empty_wait` |
| S1 output stages (9): 12-72 stores | the same | small | `staging_ring_one_short`, `no_staging_barrier`, `no_store_proxy_fence` |
| S2 empty experts (experts 0 and 7 of 8) | `one_cta_empty_edges_12_tiles` | small | (no synchronization of its own; `no_tile_empty_wait` there) |
| S3 tail tiles (129 rows an expert: a 1-row tile; 172 rows) | `one_cta_routing_tail_16_tiles`, `one_cta_empty_edges_12_tiles` | small | (the S1 controls) |
| S4 | unreachable: one CTA a cluster, no cross-CTA synchronization | | |
| S5 materialized gather addresses (9 experts of 8 tiles) | `one_cta_materialized_gather_72_tiles`, `large_one_cta_materialized_72_tiles_k1024` | small, large | `no_a_empty_wait`, `no_a_full_wait`, `no_gather_proxy_fence` there |
| S5 PDL | `k_multistage_pdl` (6 CTAs) | small | `no_pdl_wait` |
| S6 static stride: every tile on one CTA | the `one_cta_*` | small | (the S1 controls) |
| S7 benchmark per-CTA work: 11 tiles of 28 K tiles (216 SMs: `bench_g72_*`, `bench_g36_*`, `bench_g9_m910`); the materialized gather's 72 tiles of 4 | `large_one_cta_11_tiles_k7168`, `large_one_cta_materialized_72_tiles_k1024` (est. 10-20 s each: 37 ms a tile K step, from `large_bench_g4_m512`) | large | |
| pressure | `pressure_bench_g4_m512_*` (216 CTAs of 3 tiles; 534 s unpinned: was large, over its limit), `pressure_bench_g9_m910_*` (210 CTAs of 11, the materialized gather; est. 2400 s) | pressure | |
| completion mechanisms: TMA (B), `cp.async` noinc (A), commit (accumulator); the final store wait | every frontier | small | `no_b_full_wait`, `no_a_full_wait`, `no_acc_full_wait`, `restore_source_bulk_read_wait` (repair 1) |

- Removed `tiny_single_check`, `k_multistage_check`, `routing_tail_check` (one tile a CTA: no stage reused): the
  `one_cta_*` frontiers take their shapes' situations with every ring turning.
- Added `one_cta_routing_tail_16_tiles`, `one_cta_empty_edges_12_tiles`, `one_cta_materialized_gather_72_tiles`
  (the `sms` key: the SM count the launch plan reads), `k_multistage_pdl` (no frontier had PDL), the two large.
- Moved `large_bench_g4_m512` to pressure (534 s), removed `large_bench_g4_m1024` (1203 s; the same per-CTA work
  class at 5 tiles), added `pressure_bench_g9_m910`.
- `gpu_only`: the `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value of every
  parameter and every pair of routing and PDL (`covering`): `tiny_single`, `n_multitile`, `routing_tail`,
  `empty_edge_experts`. The bench rows are all GPU cases.
- Controls 6 -> 16. Removed `missing_scheduler_route_take`, `missing_a_source_take`, `missing_output_take` (a
  removed launch take: permission coverage, no synchronization). Added `no_accumulator_load_wait` (repair 3's
  `wait::ld` had no control), the S1 waits of each ring's writer (`no_a_empty_wait`, `no_sfa_t_empty_wait`,
  `no_acc_empty_wait`, `no_tile_empty_wait`), the completion mechanisms (`no_a_full_wait`, `no_b_full_wait`,
  `no_acc_full_wait`), `no_gather_proxy_fence`, the output stages (`staging_ring_one_short`, `no_staging_barrier`,
  `no_store_proxy_fence`), `no_pdl_wait`.
- Repair controls: repair 1 (final full bulk wait) `restore_source_bulk_read_wait`; repair 2 (transformed-scale
  giver fence) `missing_scale_tmem_fence`; repair 3 (accumulator release) `missing_accumulator_tmem_fence`,
  `no_accumulator_load_wait`. The per-lane `alpha` load changes no synchronization: no control.
- Not controlled: `b_empty` (B's writer is TMA, as A's refill is ordered by the same commit: `no_a_empty_wait`
  stands for it), `sfa_full` / `sfa_empty` (the scale gather's `cp.async`: `no_a_full_wait`, `no_a_empty_wait`),
  the proxy fence before a `cp.async` refill (`no_gather_proxy_fence` stands for the gather's fences), the
  setup barriers and the producers' final drains.
