# DeepGEMM SM100 FP8/FP4 1D1D GEMM migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the shared kernel below; `spec.py` re-exports the names it imports from its
sibling module. The five public entries (`fp8_gemm_1d1d`, `fp8_bmm`, `m_grouped_fp8_gemm_contiguous`,
`m_grouped_fp8_gemm_masked`, `k_grouped_fp8_gemm_contiguous`) only build a `GemmSpec` and call this kernel; the
frontiers specialize it through each of them.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/deepgemm/_sm100_fp8_fp4_gemm_1d1d/kernel.py"
sha256 = "12d94ff03f191550383145542ce4c52e12e05faf8fd782978c9f436200264340"
```

The earlier port (`examples/deepgemm_sm100_fp8_gemm_1d1d`) annotated an older copy of the same kernel; its kernel
body equals this one after the API renames. Its decomposition is kept; its added sequence counters, its branches
around the elected commits and its own arrive spellings are not (the program adds no instruction but the repair).

## Kernel

Persistent: one CTA per SM, in clusters of `cta_group` (2 on every release configuration). Warp 0 loads (one
elected lane: TMA of A, B and the scale factors into a `stages`-deep shared ring), warp 1 issues the MMAs (leader CTA
only, one elected lane, instructions predicated rather than branched), warp 2 transposes the scale factors in
shared memory, warps 4-7 store the output (Tensor Memory to a two-stage shared ring to TMA stores). Every role
walks the same persistent schedule with its own cursors. Five barrier rings:

| Ring | Arrive | Wait |
|---|---|---|
| `full` | the loader's `arrive.expect_tx`, completed by the TMAs | transposer |
| `with_sf` | each transposer lane, on CTA 0's copy (`mapa` + `mbarrier.arrive.b64`) | MMA |
| `empty` | the MMA's predicated `tcgen05.commit`, multicast to the pair | loader |
| `tmem_full` | the MMA's predicated commit on the last K block, multicast | epilogue |
| `tmem_empty` | each epilogue lane, on CTA 0's copy | MMA; once more before teardown with pairs |

## Decomposition

| Task | Item | Takes | Gives |
|---|---|---|---|
| `load` | (item, K block) | `empty` W of the stage (A, B, SFA, SFB); launch R of the four TMA boxes, clipped to the tensors | `full` (target, the source's byte count) |
| `transpose` | (item, K block) | `full` W of the stage | `with_sf` (each lane) |
| `mma` | the CTA, re-entered per item | launch W of the fixed scale columns (whole launch); `tmem_empty` W of the accumulator slot (both CTAs); `with_sf` R of each stage (both CTAs) | `empty` W of the stage (commit, `pred=` elected); `tmem_full` W of the slot (commit, `pred=` elected and last K block); launch the scale columns |
| `drain_accumulator` | the CTA (pairs only) | `tmem_empty` W of the last slot | launch |
| `epilogue` | the CTA, re-entered per item (all four warps) | launch W of the output ring (kept); `tmem_full` R of its CTA's slot; launch W (ADD when accumulating) of each store box, clipped (kept) | `tmem_empty` W (each lane) |

- **Ids.** A ring's handoff id is its stage. The loader cannot name the previous occupant of a stage by sequence
  number without a counter the source does not have (grouped-K items differ in K blocks); the hardware generation
  the wait completes tells repeated ids apart.
- **Inputs.** The TMA source boxes stay with the loading task until the launch ends: the inputs are read-only and
  the transposer does not know the boxes.
- **Output ring.** The epilogue is one task per CTA: the ring's reuse is ordered inside it by the source's bulk
  waits and named barriers. Its last stores are not waited on, so the ring and the stores stay with it.
- **Predicated gives.** `pred=` keeps the source's predicated commit (and its constant-true arrive predicate); only
  the lanes whose predicate holds give.

## Differences from the original

The two repairs below, nothing else: the markers erase to the original's instructions (`wait_hint` keeps its
`try_wait` hint; `spelling="mapa_generic"` keeps its remote arrive).

## Defect of the original: CTA-scope handoffs across the pair

With CTA pairs, CTA 1's transposer arrives on CTA 0's `with_sf` copy with `mbarrier.arrive.b64` (release at CTA
scope by default) and CTA 0's MMA waits with `try_wait.parity.acquire.cta`; CTA 1's epilogue does the same on
`tmem_empty`. PTX ISA 9.3 §8.7: a release and an acquire synchronize only when morally strong, which requires each
one's scope to contain the other's thread; a CTA scope in CTA 1 does not contain CTA 0's MMA thread. So nothing orders
CTA 1's transposed scale-factor stores before the UTCCP copies CTA 0 issues from them (a data race, §8.7.1), and
CTA 1's accumulator loads before CTA 0's next MMAs into the same columns. DeepGEMM's source
(`sm100_fp8_fp4_gemm_1d1d.cuh`, `arrive(0u)`) arrives the same way.

Kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).

## Defect of the original: unordered scale-factor copies with an effective M

Swap-AB with the prefix-sum M layout and no zero padding narrows the MMA's N to the block's effective M on a group's
last block. The MMAs of that item then read only the scale-factor chunks below it, but the MMA thread still copies
every SFA chunk (`tcgen05.cp`). A chunk no MMA reads has no successor in PTX's pipeline table (9.7.18.6.2: `cp`
orders before an MMA reading its columns; `cp -> cp` is not a pair), and the thread observes the completion of its
earlier work only `stages` K blocks late; so that copy and the next item's copy into the same columns are two
unordered writes (§8.7.1). If the older copy landed last, the next item's MMAs would read stale scale factors.
DeepGEMM's source copies the same way. The frontier `mcontig_g2_m129_psum` reaches it.

Repair, for those configurations only (`use_effective_m`): a chunk's copy is predicated also on
`chunk * 128 < effective M`. A chunk that is not copied is not read, so values do not change; every copy is then
followed by an MMA reading its columns.

## Frontiers

Rings: the K-block ring (`num_stages`, 4-11 by geometry), the two accumulators, the two TMA store stages. The
schedule is static and persistent (block `it * num_sms + cta`); the shapes and the grouped layouts (the checker's and
the GPU's: `gpu_inputs` writes a masked frontier's rows over the entry's draw) set the items. The geometry (tiles,
stages, swap-AB, pairs) is the entry's choice for the frontier's shape and SM count; every SM count is even.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 K-block ring: 20-40 K blocks a CTA (2 x stages + 1 = 11-23) | `dense_deep_pair`, `dense_deep_swap`, `dense_deep_single_acc` | small | `no_empty_wait` (commit, pair and single), `no_transpose_reuse_fence` (proxy fence), `no_transpose_warp_sync` |
| S1 accumulators: 5-10 items a CTA | the same | small | `no_tmem_full_wait` (commit), `no_accumulator_release_fence`, `no_load_wait` (both epilogue forms) |
| S1 TMA store stages | the same | small | `no_store_read_wait` (bulk wait), `no_store_proxy_fence`, `no_store_barrier` (named barrier) |
| S2 empty groups (masked rows 0; an empty K group): the items after them | `masked_e128_0_129`, `kgroup_gran128_al128_empty` | small | `no_full_wait` |
| S3 partial M, N tiles and boxes; tiny and partial groups; K tails | `dense_m200_n96_k640_sm4`; `masked_e20_1_31`, the `mcontig_g2_m129` family; `kgroup_gran32_al160_psum_short`, `kgroup_gran128_al224_psum` | small | `no_full_wait` (TMA completion of clipped boxes) |
| S4 CTA pairs: CTA 1's arrives on CTA 0's `with_sf` / `tmem_empty`, multicast commits, the teardown cluster barrier; two clusters | `dense_deep_pair`, `dense_deep_swap`; `dense_m200_n96_k640_sm4` | small | `no_teardown_cluster_barrier` |
| S5 entries (scheduler), swap-AB, pair / single, FP4 B, MN-major, FP32 output, accumulation, prefix-sum layout and zero padding (effective M) | every small frontier; `mcontig_g2_m129_psum` / `_psum_zp` | small | `copy_unread_scale_chunks` (repair 2, on `_psum`; with zero padding its branch is not traced) |
| S6 the run-time item count of the grouped layouts on one cluster | the grouped frontiers (2 CTAs) | small | |
| S7 benchmark depth on one cluster: 7 items of 128 K blocks (dense N 7168, K 16384); 49 items of 56 K blocks (M-grouped 4 x 8192, N 6144, K 7168) | `dense_large_m256_n1568_k16384` (est. 25 s), `mcontig_large_g4_m2688_n256_k7168` (est. 90 s); both from the small frontiers' 11-16 ms a K block of an item | large | |
| pressure | `pressure_dense_m4096_n7168_k2048` (1024 items on 74 clusters), `pressure_masked_g6_m1024_n4096_k2048` (the entry's masked counts) | pressure | |

S2 has no synchronization of its own: the shared scheduler skips an empty group (every role walks the same schedule);
the controls show MK reaches the rings after it.

- Removed `dense_m256_n128_k512` (one item a CTA), `dense_m512_n256_k2048` and `dense_swap_m32_n256_k1024` (3 and 2
  items a CTA, the accumulators not reused; replaced by `dense_deep_pair` and `dense_deep_swap`), the large
  `large_dense_n7168_acc` and `large_dense_m240_n8192` (the 148-SM release geometry at 148 CTAs: no verdict within
  300 s, gaps.md; and the GPU ran M 4096, not their checked rows). The release geometry stays for the cost series.
- Added the three deep frontiers, the large frontiers on one cluster (the benchmark's own geometry at 2 SMs) and the
  pressure frontiers. The other frontiers are kept.
- The GPU runs a masked frontier's rows (before: the entry's random counts, so `masked_e128_0_129`'s empty group was
  not run).
- `gpu_only`: each entry's `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value and every
  pair of FP4 B, accumulation and B major (dense), layout, zero padding and FP4 B (M-grouped contiguous), granularity,
  layout, empty and short groups (K-grouped) (`covering`), 8 configurations.
- Controls 3 -> 14 (now `faults`, the shared mutant builder): added `no_empty_wait`, `no_transpose_reuse_fence`,
  `no_transpose_warp_sync`, `no_tmem_full_wait`, `no_accumulator_release_fence`, `no_load_wait`, `no_store_read_wait`,
  `no_store_proxy_fence`, `no_store_barrier`, `no_full_wait`, `no_teardown_cluster_barrier`. Not controlled: the MMA's
  `tmem_empty` and `with_sf` waits and acquire fences (the scope controls and `no_accumulator_release_fence` stand
  for them), the transposer's fences after its stores (`no_transpose_reuse_fence`), the 2-CTA accumulator drain and
  the allocation's cluster barrier (`no_teardown_cluster_barrier`), `griddepcontrol.wait`.
- Repair controls: repair 2 (effective M) `copy_unread_scale_chunks`.
