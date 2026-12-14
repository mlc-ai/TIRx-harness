# Persistent block-scaled GEMM with an AMAX reduction: migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the standalone source.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/amax/dense_blockscaled_gemm_persistent_amax.py"
sha256 = "600092ac5654472bbaec67bd55234987a2f61e9275c48a428cafc1ce55888a02"
```

`examples/cudnn_sm100_dense_blockscaled_gemm_persistent_amax` (PyPI 0.1.2.post1) is the accepted port. Its
decomposition is the reference; this is a migration to the standalone source and the task/link API.

## Review of the new original

Against the PyPI source the pinned one renames the tirx-lite control builders, threads `backend_config` through
the factory, prepares the host TensorMaps in `prepare_host` and declares the launch with `txl.device_entry`; the
kernel's roles, rings, cluster geometry, tiles and epilogue are unchanged. The defects the accepted port repaired
are still present (lines 1620–1636).

## Computation and execution structure

Block-scaled GEMM of FP4/FP8 inputs with per-block scale factors, written in the selected output format, with an
atomic maximum of the accumulator's absolute value into `amax`. Six warps per persistent CTA: four epilogue warps,
one MMA warp, one TMA warp. Tiles are 128 rows (`cta_group::1`) in clusters of up to 4x4 CTAs with multicast. The MMA
warp copies SFA and SFB into Tensor Memory before the block-scaled MMAs. One or two accumulator slots.

## Tasks and links

| Task | Instance | Takes / gives |
|---|---|---|
| `load_inputs` | TMA warp, per work ordinal and K block | `ab_empty` → TMA (with multicast pieces) → `ab_full` (target, tx); input windows from the launch |
| `mma_output` | MMA warp, the CTA's whole work loop | scale columns from the launch; per ordinal `acc_empty` → per K block `ab_full`, scale copies, MMAs, `ab_empty` (commit) → `acc_full` (commit) |
| `store_amax` | four epilogue warps, the CTA's whole output loop | per ordinal `acc_full` → TMEM loads, output stores, AMAX → `acc_empty`; the staging (with the AMAX scratch) and output windows until the final full bulk wait |

| Link | Contract | Giver to taker | Memory |
|---|---|---|---|
| `ab_full` | Mbarrier, TMA completion, cluster domain | load_inputs to mma_output | the multicast shared input pieces |
| `ab_empty` | Mbarrier, commit to the source consumer mask | mma_output to load_inputs | the input stage |
| `acc_full` | Mbarrier, commit | mma_output to store_amax | the accumulator slot and, with the last ordinal, the scale columns |
| `acc_empty` | Mbarrier | store_amax to mma_output | four warp row ranges |
| launch | — | | inputs, outputs, staging, scale columns, AMAX |

The input windows are read-only: `load_inputs` keeps them to the end of the launch. Only the lane that reduces into
`amax` holds it, around its `atom.max`; the AMAX scratch is part of the epilogue's staging. The epilogue's final
full wait and the barrier after it run inside the epilogue task, which then returns the outputs and the staging. As
in the accepted port, each take waits with its contract's wait loop and byte arming follows the TMA loads.

## Synchronization changes

The original is incorrect in three places (PTX ISA 9.5); each change needs a failure witness and costs at most 1%:

1. **Store completion.** The epilogue's last bulk wait is `wait_group.read 0`, after the closing barrier: nothing
   completes the output stores' global writes. The port issues a full `wait_group 0` before that barrier.
2. **Accumulator loads.** The epilogue returns the accumulator without `tcgen05.wait::ld` (9.7.18.6.4.5).
3. **Accumulator handoff.** No tcgen05 fence around the accumulator's thread synchronization. `acc_full` and
   `acc_empty` are Tensor Memory links: each take fences after its wait, every epilogue lane fences its loads
   before the epilogue barrier and the elected lane arrives.

## Frontiers

Per CTA: the TMA warp fills `ab_stages` input stages (`ab_full`: TMA completion; `ab_empty`: the MMA's commit,
multicast to the CTAs that share the stage, `cluster_m + cluster_n - 1` arrivals), the MMA warp fills `acc_stages`
accumulator stages (`acc_full`: commit; `acc_empty`: four epilogue warps, tcgen05 fences and `wait::ld`), and the
epilogue stores through `c_stages` staging stages (generic-to-async proxy fence, named barrier, bulk
`wait_group.read c_stages - 1`; with an fp8 output, two staging stages, an even subtile count and more than 16
items a cluster the stage is the subtile's parity, otherwise a counter), and reduces AMAX through a shared scratch.
Clusters meet once, after the barrier init. The schedule is static: cluster `i` takes items `i, i + clusters, ...`
with `clusters = min(work, _MAX_ACTIVE_CLUSTERS[cluster size])` (148 SMs). The `clusters` key sets that count while
the kernel is built: `clusters = 1` puts every item on one CTA (cluster).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 input ring (6, 6, 4, 5 stages: 17, 18, 9, 15 K blocks a CTA) | `one_cta_f4_e4_derived_17_items`, `one_cta_e4_bf16_l2_6_items`, `one_cluster_f4_e4_n256_c1x2_3_items`, `one_cluster_e4_f32_c4x4_5_items` | small | `no_ab_empty_wait` |
| S1 accumulator ring (2 stages: 17, 6, 5 items; 1 stage at N 256: 3 items) | the same | small | `no_load_wait`, `no_acc_fence` (repairs), `no_acc_empty_wait` |
| S1 output staging ring (2 derived: 68 stores; 3 counter: 24, 20; 2 counter: 24) | the same | small | `staging_ring_one_short`, `no_store_proxy_fence` |
| S2 cluster CTAs past M or N (empty boxes, the CTA still loads, multicasts and arrives) | the 256^3 `pair_*` whose cluster exceeds the tile grid (c1x2 at N 256, c1x4, c2x4, c4x1, c4x2, c4x4) | small | `ab_empty_one_consumer`, `no_cluster_init_wait` (on `pair_*_c4x4`) |
| S3 partial M, N and K tiles, batch 2 | the 4 `tail_*` | small | `no_ab_full_wait`, `final_read_wait` (repair) |
| S4 multicast input stages and their consumer arrivals, the cluster barrier after the init | `one_cluster_f4_e4_n256_c1x2_3_items`, `one_cluster_e4_f32_c4x4_5_items`, the clustered `pair_*` | small | `ab_empty_one_consumer`, `no_cluster_init_wait` |
| S5 tile N 128 / 256 (2 / 1 accumulator stages), every cluster shape up to 4x4, input / output dtypes and majors (ring depths, store paths) | the 11 performance-covering `pair_*` (the original's `_performance_representatives`), the tails | small | |
| S5 derived staging stage (fp8 output, past 16 items a cluster) | `one_cta_f4_e4_derived_17_items`, `large_f4_e4_derived_56_items_k8192` | small, large | `derived_stage_one_slot` |
| S5 AMAX scratch (the four warp maxima, every item) | every frontier | small | `no_amax_scratch_barrier` |
| S6 static schedule: every item on one CTA (cluster) | the `one_*` frontiers | small | (the S1 controls) |
| S7 benchmark per-CTA work: 56 items of 32 / 64 K blocks (8192^3, batch 2, c1x1); 10 items of 32 on a 4x4 cluster (4096^3) | `large_f4_e4_derived_56_items_k8192`, `large_e4_bf16_56_items_k8192`, `large_e4_f32_c4x4_10_items_k4096` (est. 2 s, 4 s, 8 s: from `large_2048_*`) | large | |
| pressure | `pressure_perf00_*` (148 CTAs, 7 items), `pressure_perf01_*` (74 pairs, N 256), `pressure_perf08_*` (7 4x4 clusters): 4096^3 (est. 40 s, 15 s, 70 s: 8 x `large_2048_*`) | pressure | |
| store completion at the end | every frontier | small | `final_read_wait` (repair) |

- Removed `persistent-149-work`, `persistent-297-work`, `persistent-149-work-n256` (148 CTAs; CTA 0 reused an
  accumulator stage once, the input and staging rings barely): the `one_*` frontiers turn every ring at least twice
  on one CTA or cluster.
- Removed the six `large_{1024,2048}_*` (148 CTAs of 1-3 items): the large tier is the benchmark's per-CTA work on
  one CTA (cluster); the benchmark shapes themselves are pressure.
- Added the four `one_*` frontiers (the derived staging stage was in no frontier), the three large and the three
  pressure frontiers.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value of
  every parameter and every pair of values of its mode keys (`covering`), 44 configurations (the GPU cases were the
  frontiers).
- Controls 3 -> 12: added `no_ab_empty_wait`, `no_acc_empty_wait`, `staging_ring_one_short` (S1),
  `derived_stage_one_slot`, `no_amax_scratch_barrier` (S5), `no_ab_full_wait` (TMA completion, S3),
  `no_store_proxy_fence` (proxy fence), `ab_empty_one_consumer`,
  `no_cluster_init_wait` (S4, S2). The repairs' controls moved from `persistent-*` to the `one_*` frontiers.
- The take-side `tcgen05.fence::after_thread_sync` of change 3 has no control of its own: `no_acc_fence`
  stands for the change's tcgen05 fences.
- Not controlled: the TMA warp's and MMA warp's final drain waits (the producer CTA outlives its peers' last
  arrivals), the TMEM allocation barrier.

## Acceptance sequence

```bash
python -m mvtools.example check cudnn_sm100_dense_blockscaled_gemm_persistent_amax; python -m mvtools.example faults cudnn_sm100_dense_blockscaled_gemm_persistent_amax
```

1. Snapshot hash; marker erasure equals the original except the changes above.
2. Frontiers clean under MK; record upstream verdicts on the original and on the marker-erased program.
3. Faults reported.
4. GPU (local B200): every GPU case (frontiers, pressure, `gpu_only`) and 4096³ `BENCH_CONFIGS` case byte-identical to the original (outputs start
   at 0xA5); paired timing within 1%.
5. Checker cost model on the large tier.
