# Persistent block-scaled GEMM with interleaved SwiGLU and quantized output: migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the standalone source.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/swiglu/dense_blockscaled_gemm_persistent_swiglu_interleaved_quant.py"
sha256 = "706bd6775a7a3687a8d147df784c88a85658326075b8d24a5f23872eedde8565"
```

`examples/cudnn_sm100_dense_blockscaled_gemm_persistent_swiglu_interleaved_quant` (PyPI 0.1.2.post1) is the accepted port. Its
decomposition is the reference; this is a migration to the standalone source and the task/link API.

## Review of the new original

Against the PyPI source the pinned one renames the tirx-lite control builders, threads `backend_config` through
the factory, prepares the host TensorMaps in `prepare_host` and declares the launch with `txl.device_entry`; the
kernel's roles, rings, cluster geometry, tiles and epilogue are unchanged. The defects the accepted port repaired
are still present (lines 2348–2356, 2373–2384).

## Computation and execution structure

Block-scaled GEMM `alpha * scaled(A B)` written as the interleaved up/gate product AB12; SwiGLU of each adjacent
32-column pair written as C; source specializations also reduce the maximum of `|C|` into `amax` or produce per-row
block scales SFC with `norm_const`. Six warps per persistent CTA: four epilogue warps, one MMA warp, one TMA warp.
256-row tiles use CTA pairs inside clusters of up to 16 CTAs with multicast. The MMA warp copies SFA and SFB into
Tensor Memory before the block-scaled MMAs. One or two accumulator slots; AB12 and C staging have their own slots.

## Tasks and links

| Task | Instance | Takes / gives |
|---|---|---|
| `load_inputs` | TMA warp, per work ordinal and K block | `ab_empty` → TMA (with multicast pieces) → `ab_full` (target, tx); input windows from the launch |
| `load_quantization_norm` | each epilogue lane, once | `norm_const` from the launch and back |
| `mma_output` | MMA warp of the pair leader, the CTA's whole work loop | scale columns from the launch; per ordinal `acc_empty` → per K block `ab_full`, scale copies, MMAs, `ab_empty` (commit) → `acc_full` (commit) |
| `swiglu_output` | four epilogue warps, the CTA's whole output loop | per ordinal `acc_full` → TMEM loads, AB12 and C stores, SFC rows, AMAX → `acc_empty`; the staging (with the AMAX scratch) and output windows until the final full bulk wait |

| Link | Contract | Giver to taker | Memory |
|---|---|---|---|
| `ab_full` | Mbarrier, pair-leader completion, cluster domain | load_inputs to mma_output | the multicast shared input pieces |
| `ab_empty` | Mbarrier, `cta_group` commit to the source consumer mask | mma_output to load_inputs | the input stage |
| `acc_full` | Mbarrier, `cta_group` commit to the pair mask | mma_output to swiglu_output | the accumulator slot and, with the last ordinal, the scale columns |
| `acc_empty` | Mbarrier | swiglu_output to mma_output | four warp row ranges per CTA |
| launch | — | | inputs, outputs, staging, scale columns, SFC rows, `norm_const`, AMAX |

The input windows are read-only: `load_inputs` keeps them to the end of the launch. Only the lane that reduces into
`amax` holds it, around its `atom.max`; the AMAX scratch is part of the epilogue's staging. The epilogue's
final full wait and the barrier after it run inside the epilogue task, which then returns the outputs and the
staging. As in the accepted port, each take waits with its contract's wait loop, byte arming follows the TMA
loads, and the commit links name `cta_group`.

## Synchronization changes

The original is incorrect in four places (PTX ISA 9.5); each change needs a failure witness and costs at most 1%:

1. **Store completion.** The epilogue's last bulk wait is `wait_group.read 0`, after the closing barrier: nothing
   completes the AB12 and C stores' global writes. The port issues a full `wait_group 0` before that barrier.
2. **Accumulator loads.** The epilogue returns the accumulator without `tcgen05.wait::ld` (9.7.18.6.4.5).
3. **Accumulator handoff.** No tcgen05 fence around the accumulator's thread synchronization, and with CTA pairs
   CTA 1's epilogue arrives on CTA 0's `acc_empty` at CTA scope. `acc_full`/`acc_empty` are Tensor Memory links:
   fences on both sides; the pair's `.cta` scope is kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).
4. **TMEM deallocation.** The `cta_group::2` deallocation handshake is CTA-scope across the pair; kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).

## Frontiers

Per CTA (a CTA pair with 256-row tiles, `cta_group::2`): the TMA warp fills `ab_stages` input stages (`ab_full`:
TMA completion; `ab_empty`: the MMA's commit, multicast to the stage's consumers), the MMA warp (CTA 0 of a pair)
fills `acc_stages` accumulator stages (`acc_full`: commit; `acc_empty`: the epilogue warps of both CTAs, cluster
scope in a pair), the epilogue stores AB12 through four staging stages and C through `tile_n / 64` (proxy fence,
named barrier, `wait_group.read`; the two streams' bulk groups interleave), writes SFC directly (fp8 C) or reduces
AMAX through a shared scratch (fp4 input, bf16 C; the four warps then join before the accumulator's release).
Clusters meet once after the barrier init; a pair's TMEM deallocation waits for the peer. The schedule is static:
cluster `i` takes items `i, i + clusters, ...` with `clusters = min(work, _MAX_ACTIVE_CLUSTERS[cluster size])`; the
`clusters` key sets that count while the kernel is built (`clusters = 1`: every item on one CTA, pair or cluster).
Tiles of 64 and 192 columns refuse more than one item a CTA.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 input ring (4, 2, 5, 5 stages: 12, 6, 24, 30 K blocks a CTA) | `one_cta_t128x128_amax_6_items`, `one_pair_t256x256_sfc_3_items`, `one_pair_t256x128_6_items`, `one_cluster_c4x4_5_items` | small | `no_ab_empty_wait` |
| S1 accumulator ring (2 stages: 6, 6, 5 items; 1 stage: 3 items) | the same | small | `no_load_wait`, `no_acc_fence` (repairs), `no_acc_empty_wait` |
| S1 AB12 (4 stages) and C (2 or 4 stages) staging rings: 12 stores each a CTA | the same | small | `no_staging_read_waits`, `no_store_proxy_fence` |
| S2 cluster CTAs past M and N (empty boxes; the CTA still loads, multicasts and arrives) | `c4x4_past_m_n` | small | `ab_empty_one_consumer`, `no_cluster_init_wait` |
| S3 partial M, N and K tiles (272, 320, 320; K 320 at fp4) | `tail_output_*`, `tail_k_*`, `amax_*`, `sfc_*` | small | `no_ab_full_wait`, `final_read_wait` (repair) |
| S4 CTA pairs: the pair's commits, CTA 1's `acc_empty` arrival on CTA 0, the TMEM deallocation handshake | `one_pair_*`, every released `t256x*` | small | `commit_cta_group_1` |
| S4 multicast input stages and their consumer arrivals, the cluster barrier after the init | `one_cluster_c4x4_5_items`, `c4x4_past_m_n`, the clustered released configurations | small | `ab_empty_one_consumer`, `no_cluster_init_wait` |
| S5 tile, cluster, input ring depth and K tile, staging depth, majors, AB12 and C widths; tile x cluster x SFC x AMAX pairwise | the 7 extra released cases and 24 pairwise ones (`covering` over `_synchronization`) | small | |
| S5 SFC epilogue (fp8 C: the unrolled pair loop, direct SFC stores) / AMAX (scratch, joined release) / neither | `one_pair_t256x256_sfc_3_items` / `one_cta_t128x128_amax_6_items` / `one_pair_t256x128_6_items` | small | `no_amax_scratch_barrier` |
| S6 static schedule: every item on one CTA (pair, cluster) | the `one_*` frontiers | small | (the S1 controls) |
| S7 benchmark per-CTA work: 56 items of 64 K blocks (t128x128, 8192^3, batch 2), 28 items of 32 on a pair (t256x256, SFC), 5 items of 16 on a 4x4 cluster (4096^3) | `large_cta_t128x128_56_items_k8192`, `large_pair_t256x256_sfc_28_items_k8192`, `large_cluster_c4x4_5_items_k4096` (est. 5 s, 4 s, 3 s: from `large_2048_*`) | large | |
| pressure | `pressure_perf00_*` (148 CTAs of 7 items), `pressure_perf01_*` (pairs, SFC), `pressure_perf10_*` (4x4 clusters): the timed 4096^3 rows (est. 45 s, 15 s, 20 s: from `large_2048_*`) | pressure | |
| more than one item a CTA with 64 or 192 columns | none: the original refuses it (`tile-N 64/192 is unsafe`) | unreachable | |

- Removed 27 of the 51 pairwise released configurations: each takes only values (dtypes, scale vectors, batch,
  `vector_f32`) or tile / cluster combinations that the 24 kept and the extra cases take.
- Removed `persistent-128-149-rows`, `persistent-256-76-rows`, `persistent-128-297-rows-n128`,
  `persistent-pair-223-rows-n128` (148 CTAs; CTA 0 reused an accumulator stage at most once): the `one_*` frontiers
  turn every ring at least twice.
- Removed the six `large_{1024,2048}_*` (148 CTAs of 1-3 items): the large tier is the benchmark's per-CTA work on one
  CTA, pair or cluster; the benchmark shapes themselves are pressure.
- Added `c4x4_past_m_n` (no frontier had CTAs past M or N), the four `one_*` frontiers, the three large and the three
  pressure frontiers.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value of
  every parameter and every pair of values of its mode keys (`covering`), 21 configurations.
- Controls 5 -> 14: added `cta_scope_dealloc_handshake` (the original's CTA-scope handshake: the repair of change 4
  had no control), `no_ab_empty_wait`, `no_acc_empty_wait`, `no_staging_read_waits` (S1; one stream's read wait
  alone is covered by the other's), `no_ab_full_wait` (TMA completion, S3),
  `no_store_proxy_fence` (proxy fence), `no_amax_scratch_barrier` (named barrier, S5),
  `ab_empty_one_consumer`, `no_cluster_init_wait` (S4, S2). The repairs' controls moved from `persistent-*` and the
  released cases to the `one_*` frontiers.
- The take-side `tcgen05.fence::after_thread_sync` of change 3 has no control of its own: `no_acc_fence`
  stands for the change's tcgen05 fences.
- Not controlled: the TMA warp's and MMA warp's final drain waits, the TMEM allocation barrier, the SFC stores and
  the AMAX reduction (launch permissions only).

## Acceptance sequence

```bash
python -m mvtools.example check cudnn_sm100_dense_blockscaled_gemm_persistent_swiglu_interleaved_quant; python -m mvtools.example faults cudnn_sm100_dense_blockscaled_gemm_persistent_swiglu_interleaved_quant
```

1. Snapshot hash; marker erasure equals the original except the changes above.
2. Frontiers clean under MK; record upstream verdicts on the original and on the marker-erased program.
3. Faults reported.
4. GPU (local B200): every GPU case (frontiers, pressure, `gpu_only`) and 4096³ `BENCH_CONFIGS` case byte-identical to the original (outputs start
   at 0xA5); paired timing within 1%.
5. Checker cost model on the large tier.
