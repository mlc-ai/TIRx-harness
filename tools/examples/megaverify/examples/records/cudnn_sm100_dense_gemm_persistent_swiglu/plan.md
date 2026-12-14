# Persistent dense GEMM with interleaved SwiGLU: migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the standalone source.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/swiglu/dense_gemm_persistent_swiglu.py"
sha256 = "8e40eb80ac377d94bdc50a6c3fcea0f81c3ce5c0773734c891e41608afc943c8"
```

`examples/cudnn_sm100_dense_gemm_persistent_swiglu` (PyPI 0.1.2.post1) is the accepted port. Its decomposition is
the reference; this is a migration to the standalone source and the task/link API.

## Review of the new original

Against the PyPI source the pinned one renames the tirx-lite control builders (`If`/`Then`/`While` to
`if_`/`then_`/`while_`) and threads `backend_config` through the factory; the kernel's structure, roles, rings,
cluster geometry, tiles and epilogue are unchanged. The defects the accepted port repaired are still present:
the C staging slot `(previous_subtiles + subtile // 2) & 1` and `wait_group.read 3` (lines 1459, 1491), the final
`wait_group.read 0` (line 1530), no `tcgen05.wait::ld` or tcgen05 fence on the accumulator, and CTA-scope
`acc_empty` and `tmem_dealloc` handshakes across a CTA pair (lines 1498, 1522–1526).

## Computation and execution structure

Batched dense GEMM `A · B` scaled by `alpha`, writing the AB12 intermediate and the interleaved SwiGLU output C.
Six warps per CTA: four epilogue warps, one MMA warp, one TMA warp. A persistent static scheduler assigns output
tiles; M = 256 tiles use CTA pairs inside clusters of up to 16 CTAs, with TMA multicast along the cluster's M/N axes.
Input stages follow the source's shared-memory heuristic; two TMEM accumulator slots; four AB12 and two C staging
slots.

## Tasks and links

| Task | Instance | Takes / gives |
|---|---|---|
| `load_inputs` | TMA warp, per work ordinal and K block | `ab_empty` → TMA (with multicast pieces) → `ab_full` (target, tx); input windows from the launch |
| `mma_output` | MMA warp, per output ordinal | `acc_empty` → per K block `ab_full` / `ab_empty` (commit) → `acc_full` (commit) |
| `swiglu_output` | four epilogue warps, the CTA's whole output loop | per ordinal `acc_full` → TMEM loads → `acc_empty`; the staging ring and every output window until the final full bulk wait, then the launch |

| Link | Contract | Giver to taker | Memory |
|---|---|---|---|
| `ab_full` | Mbarrier, pair-leader completion | load_inputs to mma_output | the multicast shared input pieces |
| `ab_empty` | Mbarrier, tcgen05 commit to the source consumer mask | mma_output to load_inputs | the input stage |
| `acc_full` | Mbarrier, commit to the pair mask | mma_output to swiglu_output | one accumulator in each CTA of the pair |
| `acc_empty` | Mbarrier, pair leader | swiglu_output to mma_output | four warp row ranges per CTA |
| launch | — | | inputs, outputs, staging |

As in the accepted port, each take waits with its contract's wait loop: the original's speculative `try_wait`
before a wait loop becomes that loop. With CTA pairs the commit links name `cta_group=2`, the group of the MMAs
their commits track.

The epilogue task spans the output loop because its staging ring is reused with bulk reads in flight and only the
final full wait completes the stores: that wait, and the barrier after it, run inside the task, which then returns
the outputs and the ring. The input windows are read-only: `load_inputs` keeps them to the end of the
launch (the accepted port returned them from the MMA warp, which a launch return by other threads no longer
allows).

## Synchronization changes

The original is incorrect in five places (PTX ISA 9.5); each change needs a failure witness and costs at most 1%:

1. **C staging slot.** Each epilogue step stores two AB12 slots and one C slot in one bulk group. The C slot is
   numbered by subtile, not by step, so with an odd number of steps per tile a tile's last step and the next tile's
   first step use the same slot; and `wait_group.read 3` leaves up to three groups reading staging. A step can
   rewrite a C slot an earlier store still reads (upstream Racecheck reports it). The port numbers C slots by the
   global step, `((previous_subtiles + subtile) // 2) & 1`, and waits with `wait_group.read 1`.
2. **Store completion.** The last bulk wait is `wait_group.read 0`, after the closing barrier: nothing completes the
   stores' global writes. The port issues a full `wait_group 0` before that barrier.
3. **Accumulator loads.** The epilogue returns the accumulator without `tcgen05.wait::ld` (9.7.18.6.4.5).
4. **Accumulator handoff.** No tcgen05 fence around the accumulator's thread synchronization, and with CTA pairs
   CTA 1's epilogue arrives on CTA 0's `acc_empty` at CTA scope (`.release.cta`/`.acquire.cta` do not contain both
   threads). `acc_full`/`acc_empty` are Tensor Memory links: fences on both sides; the pair's `.cta` scope is kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).
5. **TMEM deallocation.** The `cta_group::2` deallocation handshake on `tmem_dealloc` is also CTA-scope across the
   pair; kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).

## Frontiers

Per CTA (a CTA pair with 256-row tiles, `cta_group::2`): the TMA warp fills `ab_stages` input stages (`ab_full`:
TMA completion; `ab_empty`: the MMA's commit, multicast to the stage's consumers), the MMA warp (CTA 0 of a pair)
fills two accumulator stages (`acc_full`: commit; `acc_empty`: the epilogue warps of both CTAs), and each epilogue step (two subtiles) stages two AB12 slots of four and one C slot of two, then one bulk group
(proxy fence, named barrier, `wait_group.read 1`). Clusters meet after the barrier init; a pair's TMEM deallocation
waits for the peer. The schedule is static: cluster `i` takes items `i, i + clusters, ...` with `clusters =
min(work, _MAX_ACTIVE_CLUSTERS[cluster size])`; the `clusters` key sets that count while the kernel is built
(`clusters = 1`: every item on one CTA, pair or cluster).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 input ring (7, 7, 6 stages: 18, 18, 15 K blocks a CTA) | `one_cta_t128x64_6_items`, `one_pair_t256x128_6_items`, `one_cluster_c4x4_5_items` | small | `no_ab_empty_wait` |
| S1 accumulator ring (2 stages: 6, 6, 5 items) | the same | small | `no_load_wait`, `no_acc_fence` (repairs), `no_acc_empty_wait` |
| S1 staging slots (6 / 12 steps on 2 C and 4 AB12 slots; one step a tile at N 64: the C slot alternates across tiles) | `one_cta_t128x64_6_items`, `one_pair_t256x128_6_items` | small | `c_slot_by_subtile`, `read_wait_3` (repairs), `no_store_proxy_fence` |
| S2 cluster CTAs past M or N (empty boxes; the CTA still loads, multicasts and arrives) | the `pair_*` with 16x1, 8x2, 2x8, 4x4, 8x1 clusters (256^2) | small | `ab_empty_one_consumer`, `no_cluster_init_wait` (on `pair_*_c16x1`) |
| S3 partial M, N and K tiles, batch 2 | the 5 `tail_*`, N 256 with 192-column tiles | small | `no_ab_full_wait`, `final_read_wait` (repair) |
| S4 CTA pairs: the pair's commits, CTA 1's `acc_empty` arrival on CTA 0, the TMEM deallocation handshake | `one_pair_t256x128_6_items`, every `t256x*` | small | `commit_cta_group_1` |
| S4 multicast input stages and their consumer arrivals, the cluster barriers of the setup | `one_cluster_c4x4_5_items`, the clustered `pair_*` | small | `ab_empty_one_consumer`, `no_cluster_init_wait` |
| S5 dtypes (K tile, ring depth), majors, tiles, clusters up to 16 | the 20 branch-covering `pair_*` (the original's `_performance_tokens` cover) | small | |
| S6 static schedule: every item on one CTA (pair, cluster) | the `one_*` frontiers | small | (the S1 controls) |
| S7 benchmark per-CTA work: 56 items of 128 K blocks (bf16 t128x128, 8192^3, batch 2), 28 items of 256 on a tf32 pair (t256x256), 7 items of 32 on a 16x1 cluster (4096^3) | `large_cta_t128x128_56_items_k8192`, `large_pair_t256x256_28_items_k8192`, `large_cluster_c16x1_7_items_k4096` (est. 7 s, 7 s, 19 s: from `large_m2048_*`) | large | |
| pressure | `pressure_perf00_*` (148 CTAs of 7 items), `pressure_perf01_*` (16x1 clusters), `pressure_perf02_*` (tf32 pairs): the timed 4096^3 rows (est. 65 s, 120 s, 35 s: from `large_m2048_*`) | pressure | |

- Removed `persistent-149-work-on-148-ctas`, `persistent-297-work-on-148-ctas`, `persistent-pair-223-work-on-74-pairs`
  (148 CTAs; CTA 0 reused an accumulator stage at most once) and `bf16-pair-cluster{2x1,2x2,4x1}` (pair clusters the
  `pair_*` modes take): the `one_*` frontiers turn every ring at least twice.
- Removed the six `large_m{1024,2048}_*` (148 CTAs of 1-2 items): the large tier is the benchmark's per-CTA work on
  one CTA, pair or cluster; the benchmark shapes themselves are pressure.
- Added the three `one_*` frontiers, the three large and the three pressure frontiers.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value of
  every parameter and every pair of values of its mode keys (`covering`), 60 of the 75 (the GPU cases were the frontiers).
- Controls 7 -> 14: added `cta_scope_dealloc_handshake` (the original's CTA-scope handshake: the repair of change 5
  had no control), `no_ab_empty_wait`, `no_acc_empty_wait` (S1), `no_ab_full_wait` (TMA completion, S3),
  `no_store_proxy_fence` (proxy fence), `ab_empty_one_consumer`,
  `no_cluster_init_wait` (S4, S2). The repairs' controls moved from `persistent-*` and `bf16-pair-cluster2x1` to the
  `one_*` frontiers.
- The take-side `tcgen05.fence::after_thread_sync` of change 4 has no control of its own: `no_acc_fence`
  stands for the change's tcgen05 fences.
- Not controlled: the TMA warp's and MMA warp's final drain waits, the TMEM allocation barrier, the first two cluster
  barriers of the setup (the last one orders every initialization).

## Acceptance sequence

```bash
python -m mvtools.example check cudnn_sm100_dense_gemm_persistent_swiglu; python -m mvtools.example faults cudnn_sm100_dense_gemm_persistent_swiglu
```

1. Snapshot hash; marker erasure equals the original except the five changes.
2. Frontiers clean under MK; record upstream verdicts on the original.
3. Faults reported.
4. GPU (local B200; KCoral's toolchain does not match): every GPU case (frontiers, pressure, `gpu_only`) and `BENCH_CONFIGS` case byte-identical to
   the original and within its own tolerance gate; paired timing within 1%.
5. Checker cost model: full and count-only runs over output tiles and K, as for msa_decode_multishape.
