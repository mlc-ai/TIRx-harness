# MoE block-scaled grouped GEMM with dGLU and dBias: port plan

## Pinned original

`original.py` is a byte-for-byte copy of the public entry below. The kernel it builds lives in the private package
`_moe_blockscaled_grouped_gemm_dglu_dbias/` (`kernel.py`, `spec.py`, `data.py`, `__init__.py`), copied byte for byte
from the same revision; `original.py` imports it relatively, so the original runs from these copies.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/dglu/moe_blockscaled_grouped_gemm_dglu_dbias.py"
sha256 = "434567c6f1669a2d476e7e091ab63613d4d7f509ec3a9b7815ca0df9d749bdac"
```

| Copy | sha256 |
|---|---|
| `_moe_blockscaled_grouped_gemm_dglu_dbias/kernel.py` | `2ad34c61d37e20f44ab36c6c64276777e98618c3e615fac9141d3b77314163bd` |
| `_moe_blockscaled_grouped_gemm_dglu_dbias/spec.py` | `604134e21756d8f319e69f081c660e03cafd5ce1e4e0e460d87412e6c6757f25` |
| `_moe_blockscaled_grouped_gemm_dglu_dbias/data.py` | `3614ba2846a91070c6f28219869b5d950978be797604ce90c66ab1509d4fdb54` |
| `_moe_blockscaled_grouped_gemm_dglu_dbias/__init__.py` | `0da2eaa184a46a9394106f63129170e60c19e78e704822c677855d869827a01a` |

The legacy port (since removed) ported the PyPI 0.1.2.post1 copy with the old
boundary API. Its `spec.py` and `data.py` equal the pinned ones; its `kernel.py` differs only by the API renames
(`If/Then/While` to `if_/then_/while_`, `gptr` to `Tensor`, `alloc_buffer` to `alloc_tensor`, `host_prelude` to
`prepare_host`, `device_entry` with `backend_config`, `cluster_cta_id`) and line wrapping. The program is written
from the pinned source with the task/link API and the decomposition of the non-blockscaled sibling
(`cudnn_sm100_moe_grouped_gemm_dglu_dbias`), whose roles, rings and scheduler this kernel shares. `program.py`
imports the original's helpers from the copied `kernel.py` and contains only the kernel factory and `get_kernel`.

## Kernel

Per expert, over its 256-aligned row range: `alpha^2 dequant(A, SFA) dequant(B, SFB)^T` (`tcgen05.mma` of kind
`mxf4nvf4` or `mxf8f6f4` with block scales, FP32 in Tensor Memory), the dSwiGLU, dGeGLU or dSiTU-GLU backward against
the interleaved pre-activation `C`, the gradient `D` in `C`'s 32-column interleaving, optionally `dprob` per row
(`red.global.add.f32`), `dbias` per expert column (`red.global.add.noftz.bf16x2`), `amax` per expert
(`red.global.max.s32`), and with FP8 operands, E8M0 scales and FP8 output the row- and column-quantized `D`, `D_col`
and their scale factors `SFD_row`, `SFD_col` (plain `st.global`). Persistent clusters
(`grid = (cluster_m, cluster_n, max active clusters)`); a 256-row tile uses `cta_group::2` MMAs on a CTA pair. A and
SFA multicast along the cluster's N extent, B along the M extent the pair halved, SFB along the whole M extent. Eight
warps per CTA:

| Warps | Role |
|---|---|
| 0-3 | epilogue: TMEM loads, C from shared, dGLU, quantization, D staging and TMA stores, SFD stores, dbias column sums, amax, dprob |
| 4 | MMA (leader CTA of a pair only; elected lane): per K tile `tcgen05.cp` of SFA and SFB into TMEM, four block-scaled MMAs |
| 5 | A/B/SFA/SFB TMA (elected lane) |
| 6 | C TMA (elected lane) |
| 7 | scheduler: static stride or dynamic global ticket (leader CTA claims, `st.async` broadcast to the cluster) |

The tile is always 256 columns wide (`spec.valid_mode`), so there is one accumulator stage (`num_acc_stage = 1`) over
two TMEM regions of 256 columns, at column 0 and at `overlap = 256 - S`, where `S` (48) is the scale-factor columns at
the end of Tensor Memory. The regions share `[overlap, 256)`. Records alternate between them (the MMA's producer phase
selects one); the epilogue walks the subtiles of a record in region 0 backwards and of a record in region 1 forwards,
so that it reads the shared columns first, and it releases the accumulator stage after subtile
`iter_acc_early_release = ceil(S / 32) - 1` (1), not after the record.

The scheduler publishes each work record (expert, m tile, n tile, k tiles) into a two-slot shared ring `sInfo` that
the seven other warps read; expert `-1` ends every role. Rings: `ab` (`num_ab_stage`; A, B, SFA and SFB of a K tile
together), `acc` (one stage), `c` (2 or 4), `tile` (2), and the bulk-group D staging (2 slots, and 2 more for `D_col`).
The optional helper launch (discrete weights or the dynamic scheduler) writes one B and one SFB TensorMap image per
expert into the workspace and resets the ticket counter.

## Synchronization of the original

| Construct | Class |
|---|---|
| barrier inits, `fence.mbarrier_init`, cluster arrive/wait, TMEM alloc, `bar.sync 3` (TMEM address) | Residual (setup) |
| reads of `padded_offsets`, `alpha`, `beta`, `prob`, `norm_const` (never written) | Residual: read-only launch inputs |
| scheduler's linear walk, dynamic ticket `atom.add`, `sched_pipe` broadcast and its waits | Residual (scheduler; its slot release repaired, below) |
| `tile_pipe.empty` wait, record store, `bar.sync 4`, 32 arrivals on `tile_pipe.full` | take of `info_empty`; give of `info_full` |
| `tile_pipe.full` wait, record loads, 224 arrivals on `tile_pipe.empty` | take of `info_full`; give of `info_empty` |
| `ab_pipe.empty` wait (and its look-ahead `try_wait`) | take of `ab_empty` |
| leader's `arrive.expect_tx` on `ab_pipe.full`, then the A, B, SFA, SFB TMAs | target give of `ab_full` (arming, then payload) |
| `ab_pipe.full` wait (and look-ahead), `tcgen05.cp` and MMAs, `tcgen05.commit` to `ab_pipe.empty` | take of `ab_full`; tcgen05 give of `ab_empty` |
| `acc_pipe.empty` wait, `tcgen05.commit` to `acc_pipe.full` | take of `acc_empty`; tcgen05 give of `acc_full` |
| `c_pipe.empty` wait, `arrive.expect_tx` on `c_pipe.full`, C TMA | take of `c_empty`; target give of `c_full` |
| `acc_pipe.full` wait; at the early-release subtile `tcgen05.wait::ld`, elected lane's `mapa` + arrive on the pair leader's `acc_pipe.empty` | take of `acc_full`; give of `acc_empty` |
| `c_pipe.full` wait; `fence.proxy.async`, `__syncwarp`, lane 0 arrive on `c_pipe.empty` | take of `c_full`; give of `c_empty` |
| D staging `wait_group.read 0`, `bar.sync 2`, `fence.proxy.async`, dbias transposes and partial sums, amax `bar.sync 2` | epilogue-internal |
| producers' final drains, TMEM relinquish, `bar.sync 2`, pair dealloc handshake, dealloc, final `wait_group.read 0` | Residual teardown (the handshake repaired, below) |
| helper: template reads, image writes; counter reset | helper tasks over launch permissions |

## Tasks and links

| Task | Item | Takes | Gives |
|---|---|---|---|
| `publish_work` | record `n`, scheduler warp | `info_empty` W of slot | `info_full` (32 arrivals) |
| `receive_work` | (`n`, warp), each consumer warp | `info_full` R of slot | `info_empty` (one arrival per thread) |
| `load_inputs` | (`n`, K tile), TMA warp | `ab_empty` W of the pieces its copies write (A, B, SFA, SFB, in every destination CTA); launch R of the A, B, SFA and SFB boxes (with discrete weights the expert's two descriptor images), kept: the copies read them | `ab_full`: the leader arms `ab_stage_bytes * atom_thr` before the copies, the payload after them |
| `mma_output` | 0, MMA warp of the pair leader, entered per record | launch W of the scale-factor columns (once, before the first record: every K tile's `tcgen05.cp` rewrites them; they stay with the task); per record `acc_empty` W of the record's region in both CTAs; per K tile `ab_full` R of the stage in both CTAs | per K tile `ab_empty` (commit to `ab_consumer_mask`); per record `acc_full` W of the region (commit to `acc_producer_mask`) |
| `load_c` | (`n`, subtile, half), C warp | `c_empty` W of the slot; launch R of the C box, kept | `c_full`: armed `c_stage_bytes` before the copy, payload after |
| `dglu_output` | the CTA's epilogue (item 0), entered per record and again for the record's amax and `dprob` reductions after the next record is received | launch W of `sD`, `sD_col`, `sDbias`, `sAmax` and of its warp's rows of `[256, 256 + overlap)` (first entry); per record `acc_full` R of its warp's rows of the record's region, launch W of the D and `D_col` boxes and of the tile's `SFD_row` and `SFD_col` atoms, ADD of the thread's `dprob` row, the expert's dbias columns and amax pair; per C half `c_full` R of its warp's rows | per C half `c_empty` (lane 0) W of its warp's rows; at the early-release subtile `acc_empty` (elected lane) W of its warp's rows of the *next* record's region. Outputs, scale factors and staging stay with the task (no wait completes the stores' or the reductions' writes) |
| `publish_weight_descriptors` | expert, helper (discrete) | launch R of the two expert pointers and the two template images, W of the expert's two 64-byte images | the same, to the launch |
| `reset_schedule_counter` | helper (dynamic), elected lane of block 0 | launch W of the counter | the same |

| Link | Contract | Resource |
|---|---|---|
| `info_full`, `info_empty` | Mbarrier, `wait_hint="none"` | `tile_pipe.full`, `tile_pipe.empty` |
| `ab_full` | Mbarrier, `wait_hint="none"`, cluster domain with clusters | `ab_pipe.full` |
| `ab_empty` | Mbarrier, `cta_group=atom_thr`, `cta_mask=ab_consumer_mask` with clusters | `ab_pipe.empty` |
| `acc_full` | Mbarrier, `cta_group=atom_thr`, `cta_mask=acc_producer_mask` with clusters | `acc_pipe.full` |
| `acc_empty` | Mbarrier, `remote=pair_leader` | `acc_pipe.empty` |
| `c_full`, `c_empty` | Mbarrier, `wait_hint="none"` | `c_pipe.full`, `c_pipe.empty` |
| launch | | inputs, outputs, staging, the scale-factor columns, the second region's unshared columns |

- **Overlapping accumulator.** Write `R0 = [0, 256)`, `R1 = [overlap, overlap + 256)`, `O = R0 ∩ R1`. The launch's
  init give of `acc_empty` is `R0`. Record `n` (region `R(n mod 2)`) is released at its early-release subtile as the
  whole region of record `n + 1`: the shared columns `O` it has just read, and the unshared rest, which the epilogue
  read in record `n - 1` after that record's release (for record 0, taken from the launch). One give is one
  synchronization: every epilogue lane's `tcgen05.wait::ld` before the release covers its loads of both records. The
  epilogue keeps the unshared columns of record `n` until record `n + 1`'s release; after the last record they stay
  with it. No region is held for the whole launch except the last one's.
- **Ids.** A ring's handoff id is its stage; takes pass the source's `(stage, phase)`. The first cycles of every
  empty ring are the launch's init gives, written after the barrier inits. Task items count records with a register
  counter per role (`n`), used by the markers only.
- **Waits.** Every link waits as the source does (`wait_hint="none"`: `try_wait.parity.acquire.cta` without a
  suspend hint), except the repaired pair links below.
- **Ordered launches.** A frontier whose specialization has the helper is checked as the ordered launch sequence
  (helper, main) over one memory (`mk.check.check_sequence`); the main kernel's descriptor reads take the helper's
  actual image bytes.

## Differences from the original

1. The look-ahead `try_wait` probes before the `ab_pipe.empty` and `ab_pipe.full` waits are dropped: each take is
   its contract's wait loop (the same `try_wait.parity.acquire.cta` without a hint, one more poll when the probe
   would have succeeded).
2. Markers only otherwise: the arming arrives, commits, arrives and waits are the contracts' spellings of the
   source's instructions (same operands; an explicit arrival count of 1). Register counters of records exist for the
   task items only and are dead in the generated code, and so is the empty pair-leader test around the launch take
   of the scale-factor columns.
3. The repairs below. Arithmetic, indexing, statement order and the schedule are the original's.

## Defects of the original

1. **Accumulator release.** At the early-release subtile every epilogue lane executes `tcgen05.wait::ld`, but no
   lane executes `tcgen05.fence::before_thread_sync` before the elected lane's arrive on `acc_pipe.empty` (PTX
   9.7.17.6.4.4, "non-pipelined instructions, different thread": `tcgen05.ld; tcgen05.wait::ld;
   tcgen05.fence::before_thread_sync; mbarrier.arrive.relaxed.cluster`), and no `fence::after_thread_sync` follows
   the `acc_pipe.full` and `acc_pipe.empty` waits (same section). Each lane's fence must precede the one arrive of
   its warp, hence the `__syncwarp` of the repair. With CTA pairs CTA 1 arrives with `.release.cta` on
   CTA 0's barrier and CTA 0 waits `.acquire.cta`: neither scope contains both threads (8.7). Repair: each epilogue
   lane `fence::before_thread_sync; __syncwarp` after its `wait::ld`, before the elected arrive;
   a `fence::after_thread_sync` follows each `acc_full`/`acc_empty` take; the pair's `.cta` scope is kept (W-scope).
2. **TMEM deallocation handshake.** The pair's `mbarrier.arrive.shared::cluster` (`.release.cta`) on the peer's
   `tmem_dealloc` and the `.acquire.cta` wait do not synchronize across CTAs (8.7) before the collective
   `tcgen05.dealloc.cta_group::2` (9.7.17.7.1). Kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).
3. **Helper-written TensorMaps.** With discrete weights the main kernel's TMAs read the B and SFB descriptors the
   helper wrote with generic stores. PTX 8.9.4: the tensormap proxy "is not acquired from generic-proxy at CUDA
   Kernel start and must therefore be acquired explicitly using `fence.proxy.tensormap::generic.acquire`". Repair: the
   TMA warp's lanes execute `fence.proxy.tensormap::generic.acquire.gpu [descriptor], 128` on both images once per
   record.
4. **Dynamic scheduler slot release.** With clusters, every CTA's scheduler warp reads the ticket the leader
   `st.async`-ed into its `sched_broadcast` slot, then arrives on the leader's `sched_pipe.empty` with
   `mbarrier.arrive.shared::cluster.b64` (`.release.cta`); the leader waits `.acquire.cta` before the next `st.async`
   into the same slots (8.7). Kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).
5. **Scheduler teardown.** After the last claim the peers arrive once more on the leader's `sched_pipe.empty`, and
   nothing waits for those arrivals: the leader CTA may exit first (PTX 2.2.2: "the executing CTA has to make sure
   that ... the peer CTA hasn't exited before completing the shared memory operation"). Repair: the leader's
   scheduler warp waits for that last phase before it exits. On a cluster that is one CTA pair the TMEM deallocation
   handshake already orders the peer's last arrive before the leader's exit; on any other cluster nothing does.
6. **TMEM deallocation after the last record.** The accumulator is released mid-record, so the loads of the last
   record's remaining subtiles are followed by no `tcgen05.wait::ld` and no `tcgen05.fence::before_thread_sync`
   before the epilogue's closing `bar.sync 2` and warp 0's `tcgen05.dealloc` (PTX 9.7.17.6.4.5: "to enforce such
   memory orderings and avoiding anti-dependency hazards around `tcgen05.ld`, `tcgen05.wait::ld` must be used";
   9.7.17.7.1, for `cta_group::2`: the warps "must synchronize Tensor Memory accesses before attempting to
   collectively deallocate"). Repair: every epilogue lane `tcgen05.wait::ld; tcgen05.fence::before_thread_sync`
   once, before that barrier.

The cuDNN Frontend source the original ports (`grouped/dglu/moe_blockscaled_grouped_gemm_dglu_dbias.py`) has the
same code at defects 1 and 6: `fence_view_async_tmem_load()` then `elect_one(): acc_pipeline.consumer_release(...)`,
and `tmem.relinquish_alloc_permit(); epilog_sync_barrier.arrive_and_wait(); tmem.free(...)`.

## Frontiers

Per CTA: the scheduler warp publishes each record into two slots (`info_full`, `info_empty`), the TMA warp fills
`num_ab_stage` (2-5) stages of A, B, SFA and SFB (`ab_full`: TMA completion, multicast with clusters; `ab_empty`: the
MMA's commit to `cluster_n + cluster_m / atom - 1` consumers), the MMA warp fills the one accumulator stage over two
regions that alternate by record (`acc_full`: commit; `acc_empty`: the epilogue's early release, both CTAs of a
pair), the C warp fills 2 or 4 C slots, the epilogue stages D (and `D_col` with an FP8 output) in two bulk groups
and reduces dbias (transpose barriers) and amax (a four-warp scratch and barrier). The dynamic scheduler claims
tickets with a global atomic; on a cluster the leader broadcasts each one with `st.async` and the peers release the
slot. The helper launch (discrete weights or the dynamic scheduler) writes the B and SFB descriptor images and resets
the ticket. The grid is `MAX_ACTIVE_CLUSTERS[cluster size]` persistent clusters; the `clusters` key sets that count
while the kernels are built (`clusters = 1`: every record on one cluster, CTA or pair).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 record slots (2): 6-8 records a CTA | `one_cta_static_fp4_t128_8_records`, `one_pair_static_fp8_6_records`, `one_cta_dynamic_fp8_8_records`, `one_pair_dynamic_discrete_ragged_6_records` | small | `no_info_empty_wait` |
| S1 the accumulator's two regions, each in both walk directions | the same | small | `no_release_fence`, `no_release_warp_sync`, `no_fence_after_acc_full` (repair 1), `no_release_load_wait`, `no_acc_empty_wait` |
| S1 AB stages (2-4: 16-48 K tiles a CTA), C slots, D / D_col staging | the six `one_*` | small | `no_ab_empty_wait`, `no_c_empty_wait`, `no_c_proxy_fence`, `no_staging_read_wait`, `no_staging_barrier`, `no_store_proxy_fence` |
| S2 CTAs past N (1x4: cluster tile N 1024 > 512, 2x4 pairs) | `one_cluster_dynamic_c1x4_4_records`, `pair_*_t256x256_c2x4_bpav` | small | `ab_empty_one_consumer` |
| S2 an empty expert in the walk | `tail_e4_t1024_*_e4_*_c2x1_bpv` (256, 0, 512, 256) | small | (no synchronization of its own) |
| S3 a partial N box (N 320) with K 2048; ragged expert rows (96, 320) | `tail_e4_t1024_n320_k2048_*`, `one_pair_dynamic_discrete_ragged_6_records` | small | `no_ab_full_wait` |
| S3 8 experts (more than the scheduler caches) | `tail_e8_t2048_*` | small | |
| S4 CTA pairs: commits to both CTAs, CTA 1's early release, the TMEM deallocation handshake | `one_pair_static_fp8_6_records`, `one_cluster_static_discrete_pair_c2x2_4_records` | small | `commit_cta_group_1`, (repair 1) |
| S4 multicast stages and their consumer arrivals, the cluster barrier after the init | `one_cluster_static_discrete_pair_c2x2_4_records`, `one_cluster_dynamic_c1x4_4_records` (and every clustered frontier) | small | `ab_empty_one_consumer`, `no_cluster_init_wait` |
| S4, S6 the dynamic ticket broadcast: slot release (pair and 1x4), the leader's last wait (1x4) | `one_cluster_dynamic_c1x4_4_records`, `one_pair_dynamic_discrete_ragged_6_records` | small | `no_sched_tail` (repair 5) |
| S5 discrete weights: the helper-written B and SFB descriptors, static and dynamic | `one_cluster_static_discrete_pair_c2x2_4_records`, `one_pair_dynamic_discrete_ragged_6_records`, the three `pair_*` | small | `no_b_tensormap_acquire` (repair 3) |
| S5 dbias (transpose barriers), amax (scratch barrier) | `one_cta_static_fp4_t128_8_records` (and every frontier with them) | small | `no_dbias_transpose_barrier`, `no_amax_scratch_barrier` |
| S5 the last record's TMEM loads before the deallocation | every frontier | small | `no_teardown_tmem_fence` (repair 6) |
| S5 A/B and scale formats, C / D dtypes, B major, cluster, C ring depth; weight mode x scheduler x atom x A/B format | the three `pair_*` (`covering` over these keys with the `one_*`) | small | |
| S6 dynamic ticket on one CTA, on a 1x4 cluster, on a pair: every record there | `one_cta_dynamic_fp8_8_records`, `one_cluster_dynamic_c1x4_4_records`, `one_pair_dynamic_discrete_ragged_6_records` | small | `no_info_full_wait` |
| S6 static stride: every record on one CTA, pair, cluster | the static `one_*` | small | (the S1 controls) |
| S7 benchmark per-CTA work at the heaviest shape (8 x 4096 rows, N 4096, K 7168): 28 records of 56 K tiles on a headline pair and on a discrete FP8 CTA, 35 of 28 on a dynamic FP4 2x4 cluster | `large_one_pair_headline_28_records_k7168`, `large_one_cta_discrete_28_records_k7168`, `large_one_cluster_dynamic_c2x4_35_records_k7168` (est. 20-40 s, 10-25 s, 60-120 s: from `perf00_e4`, `perf05_e4`, `perf10_e4` per CTA record) | large | |
| pressure | `pressure_perf00_e8_t16384_*` (74 pairs of 14 records of 64 K tiles), `pressure_perf05_e4_*` (148 CTAs), `pressure_perf10_e4_*` (15 dynamic 2x4 clusters) (est. 300-600 s, 70 s, 60 s) | pressure | |
| commit completion of the accumulator | every frontier | small | `no_acc_full_wait` |

- Small frontiers from `CONFIGS`: `covering` over the synchronization view (weight mode, scheduler, atom, cluster,
  A/B and scale formats, C / D dtypes, B major, dbias, amax, C ring depth; pairs among weight mode, scheduler, atom
  and A/B format), with the `one_*` as covered: 3 of the 52; plus three tails (S2, S3).
- Removed from the frontiers the other 46 `CONFIGS` (one record a CTA; modes the kept ones take; `act`,
  `vectorized_f32`, `with_prob`, `discrete_col_sfd` and the activation knobs change only values).
- `persistent_*` -> `one_*`: the dynamic one-CTA case on one CTA (was 2), the pair with 6 records (was 4),
  `static_discrete_pair_c2x2` at the original's K 512 (31.8 s at K 1024 was over the small limit),
  `static_discrete_mcast_c2x4` dropped (70 s; its 2x4 multicast is in the `pair_*_c2x4` mode, its discrete weights
  in the c2x2 pair).
- Moved the six large frontiers (`perf00/01/02/05/10_e4`, `sweep00_e4_t4096`: 2-4 records a CTA) out of the large
  tier; `perf05_e4`, `perf10_e4` to pressure with `perf00_e8_t16384`; added the three large frontiers.
- `gpu_only`: the `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value of every
  parameter and every pair of the four synchronization keys (`covering`): 4.
- Controls 27 -> 26. Added `ab_empty_one_consumer`, `no_cluster_init_wait` (S4, S2), `no_dbias_transpose_barrier`,
  `no_amax_scratch_barrier` (S5: no control had them). Removed (represented by): `no_fence_after_acc_empty`
  (`no_fence_after_acc_full`), `no_sfb_tensormap_acquire` (`no_b_tensormap_acquire`: the same fence on the other
  descriptor), `no_c_release_warp_sync` (`no_release_warp_sync`), `no_c_full_wait` (`no_ab_full_wait`: TMA
  completion), `no_dealloc_wait` (`dealloc_cta_scope`: the same handshake).
- Repair controls: change 1 (accumulator release) `no_release_fence`, `no_release_warp_sync`,
  `no_fence_after_acc_full`; change 3 `no_b_tensormap_acquire`;
  change 5 `no_sched_tail`; change 6 `no_teardown_tmem_fence`. Difference 1 (look-ahead
  probes dropped) changes no ordering: no control.
- Not controlled: the producers' final drain waits, the TMEM allocation barrier, the first cluster arrive of the
  setup, the dynamic ticket's atomic (Residual).

## GPU comparison

`D_row`, `D_col`, `SFD_row`, `SFD_col` and `amax` (a maximum, independent of order) are compared byte for byte.
`dprob` and `dbias` are sums of `red.global.add` from several CTAs (one per N tile for a `dprob` row, one per M
tile for a `dbias` column), in hardware order. Where an element receives at most two contributions (0 + a + b, every
`CONFIGS` shape and most persistent ones) the sum does not depend on the order and is compared byte for byte. Where
it receives more, the original against itself differs by the reordering of its rounded adds: on the local B200,
five runs each of the original and of the port on `perf00/01/02/05_e4` differ from the original's first run by at
most 2 FP32 ulps of the largest `dprob` (0.0625 of 5.2e5) and 1 BF16 ulp of the largest `dbias` (2048 of 2.8e5),
the port no more than the original. Those cases are compared within relative 1e-4 of the largest `dprob` and within
the original's own `dbias` tolerance (`data._dbias_tolerance`).

## Known gaps

- The upstream checkers run one launch: on the discrete-weight frontiers (helper, then main) they are not run, and
  defect 3 is reported by MK only. Where they run (persistent t128, pair and dynamic 1x4 frontiers) they are clean on
  the original and on the marker-erased program: they model neither the tcgen05 fences, nor mbarrier scopes, nor
  deallocation and exit order, so defects 1, 2, 4, 5 and 6 are reported by MK only.
