# DeepGEMM SM100 TF32 HC prenorm GEMM migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/deepgemm/tf32_hc_prenorm_gemm.py"
sha256 = "3d3497bd7adaf3de178f0f5b7a564f475aec0dfe45f6ecb3e672206d8ae41bc7"
```

The accepted source under `examples/deepgemm_sm100_tf32_hc_prenorm_gemm` is the same device algorithm before
the pinned frontend migration. Normalizing `device_entry`, tensor/pointer annotations, conditionals, swizzle
enums, pointer-offset types, warp intrinsics, and compile APIs leaves the kernel arithmetic, instructions, loop
structure, and resource geometry unchanged. The new port mechanically migrates that accepted decomposition onto
the pinned declaration and backend configuration.

## Computation and source execution

Each 256-thread CTA owns one `(M block, K split)` output. Warp 0 loads BF16 A and TF32 B through TMA into a
multi-stage shared ring. Warps 4--7 read A, cast it into a two-stage TMEM ring, and accumulate per-row square
sums. Warp 1 issues TF32 UMMA and releases both input rings. Warps 0--3 read the completed D accumulator, stage
disjoint rows in shared memory, and let warp 0 issue the TMA output store. Both the short-K `x1` and long-K `x8`
TMEM deposit paths, split placement, tensor-map coordinates, launch geometry, and pipeline cursors are preserved.

## Decomposition

The source's five barrier arrays become Mbarrier links with their original storage, counts, phases, and leader.
The output warpgroup's existing 128-thread `bar.sync 0` becomes a rendezvous NamedBarrier link. The empty shared
and cast rings are initialized at source phase 1.

| Task | Item | Takes | Gives |
|---|---|---|---|
| `load_inputs` | K stage `s` | one exact A/B shared-ring slot from `smem_empty`; tensor-map A/B rectangles from launch | the same shared slot and source rectangles through target-completed `smem_full` |
| `cast_inputs` | K stage `s` | A/B readiness and completed TMA source reads from `smem_full`; one physical cast-TMEM slot from `cast_empty` | source rectangles back to launch; cast TMEM plus carried A/B readiness through 128-arrival `cast_full` |
| `mma_output` | `(M block, split)` | every cast/shared input stage from `cast_full`; the D TMEM accumulator from launch | cast and shared rings through tcgen05-completed empty links; completed D through `output_ready` |
| `stage_output` | source epilogue warp | that warp's physical D TMEM rows from `output_ready`; its disjoint shared-output rows | TMEM rows to launch and shared rows through `output_staged`, after source wait.ld, warp sync, and proxy fence |
| `store_output` | CTA output | the complete shared-output tile from `output_staged` after the source 128-thread barrier; exact clipped D tensor-map rectangle | terminal asynchronous TMA store ownership retained until launch completion |
| `store_square_sums` | cast warp | exact valid global square-sum cells | the cells to launch after the source stores |

The cast TMEM ring names the four real 16-row physical partitions of `.16x256b`. The D accumulator includes all
rows loaded by the source raw `x4` epilogue operations, including unused upper-half registers, partitioned among
the four epilogue warps. Global map ranges use the source coordinates with descriptor-boundary clipping; split D
maps retain rank three. No whole-launch permission hides a ring transition.

## Source synchronization classification

| Source construct | Classification |
|---|---|
| tensor-map prefetch, allocation, initialization, CTA sync | residual lifecycle |
| shared empty wait / TMA expected-byte arrival | `smem_empty` take / target-completed `smem_full` give carrying both destination slots and asynchronous source reads |
| shared full wait | `smem_full` take by `cast_inputs`, which returns the now-completed source reads to launch |
| cast-empty wait / first TMEM store | `cast_empty` take followed by the upstream after-thread-sync fence |
| ldmatrix, conversion, packed square FMA, tcgen05.st/wait.st | task-internal cast work |
| 128 thread cast-full arrivals | `cast_full` give |
| final cast TMEM store / cast-full arrival | the upstream before-thread-sync fence followed by `cast_full` give |
| cast full wait and elected UMMA | `cast_full` take by `mma_output`, followed by the upstream after-thread-sync fence |
| tcgen05 input commits | `cast_empty` and `smem_empty` gives |
| final tcgen05 commit | `output_ready` give |
| output-ready waits and TMEM loads | per-warp `stage_output` takes followed by the upstream after-thread-sync fence |
| shared stores, wait.ld, warp sync, proxy fence, 128-thread barrier | `output_staged` give/take on the native `bar.sync 0` rendezvous |
| elected TMA output store and bulk commit | terminal `store_output`; source and destination ownership remains live through launch completion |
| relinquish, allocator-slot load, deallocation | residual lifecycle |
| square shuffle and stores | `store_square_sums` |

## Defects of the original

The pinned TIRx source also dropped four TCGEN thread-proxy fences present in DeepGEMM: after the MMA warp's
cast-full wait, after the epilogue warps' output-ready wait, after the cast warps' cast-empty wait, and before
their cast-full arrival. A TMEM access transferred through an mbarrier needs `tcgen05.fence::after_thread_sync`
after the wait, and TMEM stores published through the thread proxy need `tcgen05.fence::before_thread_sync`
before arrival. The port restores the four instructions at the exact upstream sites. Separate controls remove
each class so MK must reject the affected frontier.

Both the pinned TIRx source and pinned DeepGEMM source also let warp 1 deallocate Tensor Memory after the output
warpgroup barrier without first publishing every epilogue lane's completed `tcgen05.ld` through
`tcgen05.fence::before_thread_sync`. The port inserts that fence immediately before the existing 128-thread
barrier; no arithmetic or movement changes. A control removes it so MK must reject the TMEM lifetime.

When the shared input ring wraps, cast warps read A through the generic shared proxy and the loader later
overwrites the slot through the async TMA proxy. The source's cast-full arrival and downstream tcgen05 completion
do not bridge those proxies. The pinned DeepGEMM source at commit
[`559d79fb`](https://github.com/deepseek-ai/DeepGEMM/blob/559d79fb6994a58b8a15b4b93bf13ccc16edf247/deep_gemm/include/deep_gemm/impls/sm100_tf32_hc_prenorm_gemm.cuh)
has the same sequence: `ldmatrix`, TMEM stores, `tcgen05_before_thread_sync`, and cast-full arrival, with no
`fence_view_async_shared` before a later TMA reuse.

The port adds `fence.proxy.async.shared::cta` in the loader, after a reused slot's empty wait and before its TMA,
whenever the specialization can wrap the shared ring (PTX 8.6: a proxy fence on the synchronization path between
the generic reads and the async write). The old port put it before every cast-full arrival, in each cast warp's
loop, which cost 9-11% on KCoral; once per reused slot in the single loader thread costs nothing measurable.
Arithmetic and data movement stay unchanged. Structural cases that wrap declare the repair. Racecheck must reject the original and accept the
erased repaired port, and a control removing the fence must make MK reject the wrap frontier.

## Programmatic dependent launch

The pinned source always launches with programmatic stream serialization and unconditionally executes
`griddepcontrol.wait`. `program.py` exposes `enable_pdl` (default true, as the source). MK checks the source's
specialization for this kernel alone (TIRx-harness tools/docs/megaverify/checker-design.md §3.17): every thread waits before its first global access, so
nothing is declared launch-available; one small frontier, a structural case against the unchanged original and the
`missing_pdl_wait` control cover it. The other acceptance and cost cases use `enable_pdl=False`, compared with a
transient two-line no-PDL specialization of the snapshot (`original.py` stays byte-for-byte unchanged). GPU
comparison uses the source's specialization on both sides.

## Frontiers

Each CTA owns one (M block, K split); nothing is persistent and no CTA waits for another. A CTA's K blocks go through
the 12-stage shared ring (block N 32 for N 24 and 32) and the two-stage cast ring; a split takes one more K block
while the remainder lasts. Up to 16 K blocks a CTA the cast warps deposit with `.x1`, above with `.x8`; the loader's
proxy fence exists only when the shared ring can wrap.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 shared ring: 26 K blocks on one CTA (2 x 12 + 1); 16 wrap it once | `deep_x8_check`; `wrap_x1_check`, `multi_m_split_check`, `block_n32_check` | small | `missing_smem_empty_take` (commit), `missing_shared_proxy_fence` (repair) |
| S1 cast ring (2 stages) | `deep_x8_check` | small | `missing_cast_empty_take` (commit), `missing_cast_empty_after_thread_sync`, `missing_cast_before_thread_sync` (repair) |
| the cast-to-MMA and output handoffs (first use) | `no_wrap_x1_check` | small | `missing_cast_full_take` (thread arrives), `missing_after_thread_sync`, `missing_output_ready_take` (commit), `missing_output_after_thread_sync` (repair), `missing_output_load_wait`, `missing_output_staged_take` (named barrier), `missing_output_before_thread_sync` (repair, dealloc) |
| S2 empty work | unreachable: M >= 1, and the host's split rule leaves at least 4 K blocks a split | | |
| S3 partial M blocks (65, 137 rows), the remainder split, the N 24 output box clipped | `split_tail_check`, `multi_m_split_check`, the N 24 frontiers | small | `missing_smem_full_take` (TMA completion) |
| S4 cross-CTA, S6 run-time distribution | none: independent CTAs, a static grid | | |
| S5 `.x1` / `.x8`, wrap or not, one split / several (rank-3 output), N 24 / 32, PDL | `no_wrap_x1_check` / `deep_x8_check`; `no_wrap_x1_check` / `wrap_x1_check`; `multi_m_split_check`, `split_tail_check`; `block_n32_check`; `no_wrap_x1_check_pdl` | small | `missing_pdl_wait` |
| S7 benchmark depth: 448 K blocks on one CTA (the M 8192, K 28672 row's per-CTA work) | `large_m13_n24_k28672_s1` (est. 6 s: 22 x the 20 K blocks the previous `wrap_x8_check` checked in 0.26 s) | large | |
| pressure | `pressure_m64_n24_k28672_s112` (112 CTAs of 4 K blocks, `.x1`), `pressure_m8192_n24_k28672_s1` (128 CTAs of 448 K blocks) | pressure | |

- Removed `short_k_x1_check` and `short_k_x1_check_pdl` (one K block: no situation `no_wrap_x1_check` lacks; the PDL
  frontier is now `no_wrap_x1_check_pdl`), `wrap_x8_check` (20 K blocks: one wrap; replaced by `deep_x8_check`).
- Moved the large `large_m64_n24_k28672_s112` and `large_m576_n24_k16384_s16` (full production grids of 4 and 16 K
  blocks a CTA: no per-CTA depth) out: the first is now a pressure frontier, the second is dropped (neither the
  heaviest per-CTA row nor the largest grid). Added `deep_x8_check`, `large_m13_n24_k28672_s1` (an original test
  configuration) and `pressure_m8192_n24_k28672_s1`.
- Real-budget backstop: both pressure rows (112 and 128 CTAs, all resident at once as on 148 SMs). `num_sms` does
  not shape the launch (grid = splits x M blocks); the pressure rows now take the original's default 148 (was 2).
- `gpu_only`: the original's test matrix configurations that, with the frontiers, pressure and benchmark rows, take
  every value and every pair of K and split count (`covering`), 2 configurations.
- Controls 11 -> 14: added `missing_output_after_thread_sync`, `missing_cast_empty_after_thread_sync` (the two
  defects without a control), `missing_output_load_wait` (wait::ld); moved `missing_smem_empty_take` and
  `missing_cast_empty_take` to the ring-reuse frontier, `missing_smem_full_take` to the partial-box frontier. Not
  controlled: `tcgen05.wait::st` before the cast arrival
  (`missing_cast_before_thread_sync` stands for it), the epilogue warp sync, the allocation's `cta_sync`.
- Repair controls: the TMEM fences `missing_after_thread_sync` (MMA), `missing_output_after_thread_sync` (epilogue),
  `missing_cast_empty_after_thread_sync`, `missing_cast_before_thread_sync` (cast warps); the dealloc fence
  `missing_output_before_thread_sync`; the loader's proxy fence `missing_shared_proxy_fence`.
