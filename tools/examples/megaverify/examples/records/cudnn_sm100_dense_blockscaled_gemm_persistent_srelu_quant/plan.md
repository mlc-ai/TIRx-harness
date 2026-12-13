# Persistent block-scaled GEMM with squared ReLU: migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the standalone source.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/srelu/dense_blockscaled_gemm_persistent_srelu_quant.py"
sha256 = "8dbf4d1b46ba481efbb67a261857ea73d91a3f5dbfb01d4f7e6eea625b52b497"
```

`examples/cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant` (PyPI 0.1.2.post1) is the accepted port. Its
decomposition is the reference; this is a migration to the standalone source and the task/link API.

## Review of the new original

Against the PyPI source the pinned one renames the tirx-lite control builders, threads `backend_config` through
the factory, prepares the host TensorMaps in `prepare_host` and declares the launch with `txl.device_entry`; the
kernel's roles, rings, cluster geometry, tiles and epilogue are unchanged. The defects the accepted port repaired
are still present (lines 2887–2888, 2970–2980, 3005–3009).

## Computation and execution structure

`C = alpha * scaled(A B)`, then `D = max(C, 0)^2 * prob(row)`, with C converted independently of the FP32 values used
for D, and an atomic maximum of `|D|` into `amax`. Six warps per persistent CTA: four epilogue warps, one MMA warp,
one TMA warp. 256-row tiles use CTA pairs inside clusters of up to 16 CTAs with TMA multicast. The MMA warp copies
SFA and SFB from shared memory into Tensor Memory (`tcgen05.cp`) before the block-scaled MMAs that read them. AB
depth follows the source shared-memory heuristic; one accumulator slot at N = 256, two otherwise; C and D staging
have two slots each.

## Tasks and links

| Task | Instance | Takes / gives |
|---|---|---|
| `load_inputs` | TMA warp, per work ordinal and K block | `ab_empty` → TMA (with multicast pieces) → `ab_full` (target, tx); input windows from the launch |
| `mma_output` | MMA warp of the pair leader, the CTA's whole work loop | scale columns from the launch; per ordinal `acc_empty` → per K block `ab_full`, scale copies, MMAs, `ab_empty` (commit) → `acc_full` (commit) |
| `srelu_output` | four epilogue warps, the CTA's whole output loop | per ordinal `acc_full` → TMEM loads, C and D stores, AMAX → `acc_empty`; each lane its probability row; the staging rings and output windows until the final full bulk wait |

| Link | Contract | Giver to taker | Memory |
|---|---|---|---|
| `ab_full` | Mbarrier, pair-leader completion, cluster domain | load_inputs to mma_output | the multicast shared input pieces |
| `ab_empty` | Mbarrier, `cta_group` commit to the source consumer mask | mma_output to load_inputs | the input stage |
| `acc_full` | Mbarrier, `cta_group` commit to the pair mask | mma_output to srelu_output | the accumulator slot and, with the last ordinal, the scale columns |
| `acc_empty` | Mbarrier | srelu_output to mma_output | four warp row ranges per CTA |
| launch | — | | inputs, outputs, staging, scale columns, probability rows, AMAX |

The input windows are read-only: `load_inputs` keeps them to the end of the launch. Only the lane that reduces into
`amax` holds it, around its `red.global.max`. The epilogue's final full wait and the barrier after it run inside
the epilogue task, which then returns the outputs and the staging. As in the accepted port, each take waits with
its contract's wait loop (the original's speculative `try_wait` before a wait loop becomes that loop), and byte
arming follows the TMA loads. The commit links name `cta_group`, the group of the MMAs and copies their commits
track.

## Synchronization changes

The original is incorrect in four places (PTX ISA 9.5); each change needs a failure witness and costs at most 1%:

1. **Store completion.** The epilogue's last bulk waits are `wait_group.read 0`, after the closing barrier: nothing
   completes the C and D stores' global writes. The port issues a full `wait_group 0` before that barrier.
2. **Accumulator loads.** The epilogue returns the accumulator without `tcgen05.wait::ld` (9.7.18.6.4.5).
3. **Accumulator handoff.** No tcgen05 fence around the accumulator's thread synchronization, and with CTA pairs
   CTA 1's epilogue arrives on CTA 0's `acc_empty` at CTA scope. `acc_full`/`acc_empty` are Tensor Memory links:
   fences on both sides; the pair's `.cta` scope is kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).
4. **TMEM deallocation.** The `cta_group::2` deallocation handshake is CTA-scope across the pair; kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).

The probability load is guarded by `row < M`. The original loads `prob` for every row of every tile, up to
`m_tiles * cta_m` rows per batch: past the buffer (padded to a multiple of 128 rows per batch) when a cluster spans
more than 128 rows and M is not a multiple of that span (upstream Racecheck: out-of-bounds load).

## Frontiers

Per CTA (a CTA pair with 256-row tiles, `cta_group::2`): the TMA warp fills `ab_stages` input stages (`ab_full`:
TMA completion; `ab_empty`: the MMA's commit, multicast to the stage's consumers, `cluster_n + cluster_m / pair - 1`
arrivals), the MMA warp (CTA 0 of a pair) fills `acc_stages` accumulator stages (`acc_full`: commit; `acc_empty`:
the epilogue warps of both CTAs), the epilogue stores C and then D through two staging
stages each (proxy fence, named barrier, `wait_group.read 1`; the two streams' bulk groups interleave) and reduces
AMAX through a shared scratch. Clusters meet once after the barrier init; a pair's TMEM deallocation waits for the
peer. The schedule is static: cluster `i` takes items `i, i + clusters, ...` with `clusters = min(work,
_MAX_ACTIVE_CLUSTERS[cluster size])`; the `clusters` key sets that count while the kernel is built (`clusters = 1`:
every item on one CTA, pair or cluster).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 input ring (5, 6, 5, 5 stages: 12, 18, 18, 12 K blocks a CTA) | `one_pair_t256x256_4_items`, `one_pair_t256x128_6_items`, `one_cta_t128x128_6_items`, `one_cluster_cta2_4x4_4_items` | small | `no_ab_empty_wait` |
| S1 accumulator ring (1 stage: 4 items; 2 stages: 6 items) | the same | small | `no_load_wait`, `no_acc_fence` (repairs), `no_acc_empty_wait` |
| S1 C and D staging rings (2 stages each: 24-32 subtiles a CTA) | the same | small | `no_staging_read_waits`, `no_store_proxy_fence` |
| S2 cluster CTAs past M or N (empty boxes; the CTA still loads, multicasts and arrives) | `source_cluster_cta1_{1x2,1x4,2x4,4x1,4x2,4x4}`, `source_cluster_cta2_{2x4,4x1,4x2,4x4}` (256^2) | small | `ab_empty_one_consumer`, `no_cluster_init_wait` (on `source_cluster_cta1_4x4`) |
| S3 partial M, N and K tiles (272, 208, 544); probability rows past M | `source_tail_mnk_l2`, `source_tail_cta1_n64`, `source_tail_cta2_n192`; `source_cluster_cta2_4x*` | small | `no_ab_full_wait`, `final_read_wait`, `prob_unguarded` (repairs) |
| S4 CTA pairs: the pair's commits, CTA 1's `acc_empty` arrival on CTA 0, the TMEM deallocation handshake | `one_pair_*`, `source_anchor`, every `source_cluster_cta2_*` | small | `commit_cta_group_1` |
| S4 multicast input stages and their consumer arrivals, the cluster barrier after the init | `one_cluster_cta2_4x4_4_items`, the clustered released configurations | small | `ab_empty_one_consumer`, `no_cluster_init_wait` |
| S5 tiles (128 / 256 rows; 64, 128, 192, 256 columns: 1 or 2 accumulator stages, 3-8 input stages), every cluster shape, C and D dtypes, fp8 majors | the 28 released configurations kept (`_KEPT`) | small | |
| S5 AMAX scratch (always on) | every frontier | small | `no_amax_scratch_barrier` |
| S6 static schedule: every item on one CTA (pair, cluster) | the `one_*` frontiers | small | (the S1 controls) |
| S7 benchmark per-CTA work: 111 items of 32 K blocks (t128x64 on a CTA, t256x64 on a pair: 8192^3, batch 2); 5 items of 16 on a 4x4 cluster (4096^3) | `large_cta_t128x64_111_items_k8192`, `large_pair_t256x64_111_items_k8192`, `large_cluster_cta1_4x4_5_items_k4096` (est. 6 s, 6 s, 3 s: from `large_2048_*`) | large | |
| pressure | `pressure_perf03_*` (t256x256 pairs), `pressure_perf18_*` (4x4 clusters), `pressure_perf22_*` (t256x64 pairs, 14 items): the timed 4096^3 rows (est. 15 s, 25 s, 55 s: from `large_2048_*`) | pressure | |

- Removed `source_batch_l1`, `source_c_float32`, `source_c_float8_e4m3fn`, `source_d_float16`, `source_d_float32`,
  `source_input_float4_*` (2), `source_vector_f32_false` (batch, scale-factor and C / D values other frontiers take;
  `vector_f32` is byte-identical PTX), `source_tail_k`, `source_tail_m`, `source_tail_n` (`source_tail_mnk_l2` has
  all three), `source_persistent_cta1`, `source_persistent_cta2` and the five `persistent-*` (148 CTAs; CTA 0 reused
  an accumulator stage at most once): the `one_*` frontiers turn every ring at least twice.
- Removed the six `large_{1024,2048}_*` (148 CTAs of 1-2 items): the large tier is the benchmark's per-CTA work on
  one CTA, pair or cluster; the benchmark shapes themselves are pressure.
- Added the four `one_*` frontiers, the three large and the three pressure frontiers.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value of
  every parameter and every pair of values of its mode keys (`covering`), 6 configurations.
- Controls 6 -> 16: added `cta_scope_dealloc_handshake` (the original's CTA-scope handshake: the repair of change 4
  had no control), `no_ab_empty_wait`, `no_acc_empty_wait`, `no_staging_read_waits` (S1; one stream's read wait
  alone is covered by the other's), `no_ab_full_wait` (TMA completion, S3),
  `no_store_proxy_fence` (proxy fence), `no_amax_scratch_barrier` (named barrier), `ab_empty_one_consumer`,
  `no_cluster_init_wait` (S4, S2). The repairs' controls moved from `source_anchor` and `persistent-*` to the
  `one_*` frontiers.
- The take-side `tcgen05.fence::after_thread_sync` of change 3 has no control of its own: `no_acc_fence`
  stands for the change's tcgen05 fences.
- Not controlled: the TMA warp's and MMA warp's final drain waits, the TMEM allocation barrier, the AMAX reduction
  (launch permissions only).

## Acceptance sequence

```bash
python -m mvtools.example check cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant; python -m mvtools.example faults cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant
```

1. Snapshot hash; marker erasure equals the original except the changes above.
2. Frontiers clean under MK; record upstream verdicts on the original.
3. Faults reported.
4. GPU (local B200): every GPU case (frontiers, pressure, `gpu_only`) and 4096³ `BENCH_CONFIGS` case byte-identical to the original; paired timing
   within 1%.
5. Checker cost model on the large tier.
