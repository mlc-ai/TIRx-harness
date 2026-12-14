# Persistent block-scaled GEMM with the dSReLU backward epilogue: migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the standalone source.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/dsrelu/dense_blockscaled_gemm_persistent_dsrelu_quant.py"
sha256 = "821a3f85fec62fe3f2d8679c0160fa258e43459f42a89e340c994ea46f38a6e4"
```

`examples/cudnn_sm100_dense_blockscaled_gemm_persistent_dsrelu_quant` (PyPI 0.1.2.post1) is the accepted port. Its
decomposition is the reference; this is a migration to the standalone source and the task/link API.

## Review of the new original

Against the PyPI source the pinned one renames the tirx-lite control builders, threads `backend_config` through
the factory, prepares the host TensorMaps in `prepare_host` and declares the launch with `txl.device_entry`; the
kernel's roles, rings, cluster geometry, tiles and epilogue are unchanged. The defects the accepted port repaired
are still present (lines 1960–1968, 1985–1995).

## Computation and execution structure

`acc = alpha * scaled(A B)`; `D = 2 * max(acc, 0) * C * prob(row)`; `dprob(row) += sum max(acc, 0)^2 * C` with
floating-point atomics; optionally the maximum of `|D|` into `amax`. Six warps per persistent CTA: four epilogue
warps, one MMA warp, one TMA warp that also loads C. 256-row tiles use CTA pairs inside clusters of up to 16 CTAs.
The MMA warp copies SFA and SFB into Tensor Memory before the block-scaled MMAs. One accumulator slot at N = 256,
two otherwise; C and D staging have their own slots.

## Tasks and links

| Task | Instance | Takes / gives |
|---|---|---|
| `load_inputs` | TMA warp, per work ordinal and K block | `ab_empty` → TMA (with multicast pieces) → `ab_full` (target, tx); input windows from the launch |
| `load_c` | TMA warp, per work ordinal and subtile | `c_empty` → TMA → `c_full` (target, tx); the C window from the launch |
| `mma_output` | MMA warp of the pair leader, the CTA's whole work loop | scale columns from the launch; per ordinal `acc_empty` → per K block `ab_full`, scale copies, MMAs, `ab_empty` (commit) → `acc_full` (commit) |
| `dsrelu_output` | four epilogue warps, the CTA's whole output loop | per ordinal `acc_full`, per subtile `c_full` → `c_empty`; TMEM loads, D stores, dprob atomics, AMAX → `acc_empty`; each warp its 32 `prob`/`dprob` rows; the D staging and AMAX scratch until the final full bulk wait |

| Link | Contract | Giver to taker | Memory |
|---|---|---|---|
| `ab_full` | Mbarrier, pair-leader completion, cluster domain | load_inputs to mma_output | the multicast shared input pieces |
| `ab_empty` | Mbarrier, `cta_group` commit to the source consumer mask | mma_output to load_inputs | the input stage |
| `acc_full` | Mbarrier, `cta_group` commit to the pair mask | mma_output to dsrelu_output | the accumulator slot and, with the last ordinal, the scale columns |
| `acc_empty` | Mbarrier | dsrelu_output to mma_output | four warp row ranges per CTA |
| `c_full`, `c_empty` | Mbarrier, TMA completion; four warp arrivals | load_c to dsrelu_output and back | one C staging slot |
| launch | — | | inputs, outputs, staging, scale columns, probability rows, AMAX |

The A/B and C windows are read-only: `load_inputs` and `load_c` keep them to the end of the launch. Only the lane
that reduces into `amax` holds it, around its `atom.max`. The AMAX scratch is the epilogue's work space, like its
staging: taken with the first ordinal, ordered by the epilogue's barriers, returned at the end. The epilogue's
final full wait and the barrier after it run inside the epilogue task, which then returns the outputs and the
staging. As in the accepted port, each take waits with its contract's wait loop, byte arming follows the TMA
loads, and the commit links name `cta_group`.

## Synchronization changes

The original is incorrect in four places (PTX ISA 9.5); each change needs a failure witness and costs at most 1%:

1. **Store completion.** The epilogue's last bulk wait is `wait_group.read 0`, after the closing barrier: nothing
   completes the D stores' global writes. The port issues a full `wait_group 0` before that barrier.
2. **Accumulator loads.** The epilogue returns the accumulator without `tcgen05.wait::ld` (9.7.18.6.4.5).
3. **Accumulator handoff.** No tcgen05 fence around the accumulator's thread synchronization, and with CTA pairs
   CTA 1's epilogue arrives on CTA 0's `acc_empty` at CTA scope. `acc_full`/`acc_empty` are Tensor Memory links:
   fences on both sides; the pair's `.cta` scope is kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).
4. **TMEM deallocation.** The `cta_group::2` deallocation handshake is CTA-scope across the pair; kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).

## Frontiers

Per CTA (a CTA pair with 256-row tiles, `cta_group::2`): the TMA warp fills `ab_stages` input stages (`ab_full`:
TMA completion; `ab_empty`: the MMA's commit, multicast to the stage's consumers, `cluster_n + cluster_m / pair - 1`
arrivals), the MMA warp (CTA 0 of a pair) fills `acc_stages` accumulator stages (`acc_full`: commit; `acc_empty`:
the epilogue warps of both CTAs), the C warp loads C subtiles through two stages (`c_full`:
TMA completion; `c_empty`: four warps after a proxy fence and a warp sync), the epilogue stores D through two
staging stages (proxy fence, named barrier, `wait_group.read 1`) and reduces AMAX through a shared scratch. With AMAX
and two accumulator stages the four warps join before the accumulator's release, otherwise each warp alone. Clusters
meet once after the barrier init; a pair's TMEM deallocation waits for the peer. The schedule is static: cluster
`i` takes items `i, i + clusters, ...` with `clusters = min(work, _MAX_ACTIVE_CLUSTERS[cluster size])`; the `clusters`
key sets that count while the kernel is built (`clusters = 1`: every item on one CTA, pair or cluster).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 input ring (5, 6, 5, 5 stages: 12, 18, 18, 12 K blocks a CTA) | `one_pair_t256x256_4_items`, `one_pair_t256x128_6_items`, `one_cta_t128x128_6_items`, `one_cluster_cta2_4x4_4_items` | small | `no_ab_empty_wait` |
| S1 accumulator ring (1 stage: 4 items; 2 stages: 6 items) | the same | small | `no_load_wait`, `no_acc_fence` (repairs), `no_acc_empty_wait` |
| S1 C input ring and D staging ring (2 stages each: 24-32 subtiles a CTA) | the same | small | `no_c_empty_wait`, `no_c_release_proxy_fence`, `no_c_release_warp_sync`, `staging_ring_one_short`, `no_store_proxy_fence` |
| S2 cluster CTAs past M or N (empty boxes; the CTA still loads, multicasts and arrives) | `cluster_cta1_{1x2,1x4,2x4,4x1,4x2,4x4}`, `cluster_cta2_{2x4,4x1,4x2,4x4}` (256^2) | small | `ab_empty_one_consumer`, `no_cluster_init_wait` (on `cluster_cta1_4x4`) |
| S3 partial M, N and K tiles (272, 208, 544) | `tail_mnk`, `tail_cta1_n64`, `tail_cta2_n192` | small | `no_ab_full_wait`, `no_c_full_wait`, `final_read_wait` (repair) |
| S4 CTA pairs: the pair's commits, CTA 1's `acc_empty` arrival on CTA 0, the TMEM deallocation handshake | `one_pair_*`, `anchor`, every `cluster_cta2_*` | small | `commit_cta_group_1` |
| S4 multicast input stages and their consumer arrivals, the cluster barrier after the init | `one_cluster_cta2_4x4_4_items`, the clustered released configurations | small | `ab_empty_one_consumer`, `no_cluster_init_wait` |
| S5 tiles (128 / 256 rows; 64, 128, 192, 256 columns: 1 or 2 accumulator stages, 2-8 input stages), every cluster shape, AMAX on / off, C and D dtypes, fp8 majors | the 28 released configurations kept (`_KEPT`) | small | |
| S5 the accumulator release joined over four warps (AMAX, two stages) or per warp | `one_pair_t256x128_6_items`, `one_cta_t128x128_6_items` / `one_pair_t256x256_4_items`, `no_amax_fp4` | small | `no_amax_scratch_barrier`, `no_acc_fence` |
| S6 static schedule: every item on one CTA (pair, cluster) | the `one_*` frontiers | small | (the S1 controls) |
| S7 benchmark per-CTA work: 56 items of 32 K blocks a pair (t256x128, 8192^3, batch 2), 28 items (t256x256), 10 items of 16 on a 4x4 cluster (4096^3, batch 2) | `large_pair_t256x128_56_items_k8192`, `large_pair_t256x256_28_items_k8192`, `large_cluster_cta1_4x4_10_items_k4096` (est. 8 s, 4 s, 6 s: from `large_2048_*`) | large | |
| pressure | `pressure_anchor_m4096_n4096_k4096_l1` (the timed shape), `pressure_cover18_*_persistent_cta1` (148 CTAs, 14 items), `pressure_cover14_*_cluster_cta1_4x4` (4096^3; est. 20 s, 70 s, 35 s: from `large_2048_*`) | pressure | |
| no AMAX with two accumulator stages | none: the original verifies no such specialization (`_verified_structure`) | unreachable | |

- Removed `l1`, `fp4_e4v16`, `fp4_e8v32`, `c_bf16_d_f32`, `c_f16_d_bf16` (batch, scale-factor dtype and vector, and
  C / D combinations whose values other frontiers take: no different synchronization), `persistent_cta1`,
  `persistent_cta2` and the five `persistent-*` (148 CTAs; CTA 0 reused an accumulator stage at most once): the
  `one_*` frontiers turn every ring at least twice.
- Removed the six `large_{1024,2048}_*` (148 CTAs of 1-3 items): the large tier is the benchmark's per-CTA work on one
  pair or cluster; the benchmark shapes themselves are pressure.
- Added the four `one_*` frontiers, the three large and the three pressure frontiers.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value of
  every parameter and every pair of values of its structure keys (`covering`), 4 configurations.
- Controls 5 -> 18: added `cta_scope_dealloc_handshake` (the original's CTA-scope handshake: the repair of change 4
  had no control), `no_ab_empty_wait`, `no_acc_empty_wait`, `no_c_empty_wait`, `staging_ring_one_short` (S1),
  `no_c_release_proxy_fence`, `no_store_proxy_fence` (proxy fences), `no_c_release_warp_sync` (warp sync),
  `no_ab_full_wait`, `no_c_full_wait` (TMA completion, S3), `no_amax_scratch_barrier` (S5), `ab_empty_one_consumer`, `no_cluster_init_wait` (S4, S2). The repairs' controls
  moved from `anchor` and `persistent-*` to the `one_*` frontiers.
- The take-side `tcgen05.fence::after_thread_sync` of change 3 has no control of its own: `no_acc_fence`
  stands for the change's tcgen05 fences.
- Not controlled: the TMA and C warps' and the MMA warp's final drain waits, the TMEM allocation barrier, the dprob
  and AMAX atomics (launch permissions only).

## Acceptance sequence

```bash
python -m mvtools.example check cudnn_sm100_dense_blockscaled_gemm_persistent_dsrelu_quant; python -m mvtools.example faults cudnn_sm100_dense_blockscaled_gemm_persistent_dsrelu_quant
```

1. Snapshot hash; marker erasure equals the original except the changes above.
2. Frontiers clean under MK; record upstream verdicts on the original and on the marker-erased program.
3. Faults reported.
4. GPU (local B200): every GPU case (frontiers, pressure, `gpu_only`) and 4096³ `BENCH_CONFIGS` case: D and AMAX byte-identical to the original,
   dprob within the original's tolerance (floating-point atomics); paired timing within 1%.
5. Checker cost model on the large tier.
