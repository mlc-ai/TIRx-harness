# MoE grouped GEMM with dGLU and dBias: port plan

## Pinned original

`original.py` is a byte-for-byte copy of the public entry below. The kernel it builds lives in the private package
`_moe_grouped_gemm_dglu_dbias/` (`kernel.py`, `spec.py`, `data.py`, `__init__.py`), copied byte for byte from the
same revision; `original.py` imports it relatively, so the original runs from these copies.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/dglu/moe_grouped_gemm_dglu_dbias.py"
sha256 = "96e1278304b8b1c5652492cc715a6ab9d8ade2c95460335b03b2ec3c9ea84a8b"
```

| Copy | sha256 |
|---|---|
| `_moe_grouped_gemm_dglu_dbias/kernel.py` | `dbd9b741e955addaa282bef1db660c59d328a3ff470c59b2b5b1a6a4a5a82d11` |
| `_moe_grouped_gemm_dglu_dbias/spec.py` | `925b1359a3a7d3fe9381e607b7e61ed03b624762e80188d43673a61cb5fcbee8` |
| `_moe_grouped_gemm_dglu_dbias/data.py` | `3844b57e40c638ea798da4a43bec33faa626f0d9105718169a1a47bc2fd754e9` |
| `_moe_grouped_gemm_dglu_dbias/__init__.py` | `0da2eaa184a46a9394106f63129170e60c19e78e704822c677855d869827a01a` |

The legacy port (since removed) ported the PyPI 0.1.2.post1 copy with the old
boundary/tile API. After the API renames (`If/Then/While` to `if_/then_/while_`, `gptr` to `Tensor`, value-first
`reinterpret`, `device_entry` with `backend_config`, `cluster_cta_id`) the kernel bodies are equal (AST comparison
of every function). Its decomposition is kept; the program is written from the new source with the task/link API.
`program.py` imports the original's helpers and constants from the copied `kernel.py` and contains only the
kernel factory and `get_kernel`.

## Kernel

Per expert, over its 256-aligned row range: `alpha^2 A B^T` (BF16 `tcgen05.mma.kind::f16`, FP32 in Tensor
Memory), the dSwiGLU or dGeGLU backward against the interleaved pre-activation `C`, the gradient `D` in `C`'s
32-column interleaving, `dprob` per row (`red.global.add.f32`) and optionally `dbias` per expert column
(`red.global.add.noftz.bf16x2`). Persistent clusters (`grid = (cluster_m, cluster_n, max active clusters)`);
a 256-row tile uses `cta_group::2` MMAs on a CTA pair; A multicasts along the cluster's N extent, B along its M
extent. Eight warps per CTA:

| Warps | Role |
|---|---|
| 0-3 | epilogue: TMEM loads, C from shared, dGLU, D staging and TMA stores, dbias column sums, dprob |
| 4 | MMA (leader CTA of a pair only; elected lane) |
| 5 | A/B TMA (elected lane) |
| 6 | C TMA (elected lane) |
| 7 | scheduler: static stride or dynamic global ticket (leader CTA claims, `st.async` broadcast to the cluster) |

The scheduler publishes each work record (expert, m tile, n tile, k tiles) into a two-slot shared ring `sInfo`
that the seven other warps read; expert `-1` ends every role. Rings: `ab` (`num_ab_stage`), `acc` (2 TMEM stages),
`c` (2 or 4), `tile` (2), and the bulk-group D staging (2 slots). The optional helper launch (discrete weights or
the dynamic scheduler) writes one B TensorMap image per expert into the workspace and resets the ticket counter.

## Synchronization of the original

| Construct | Class |
|---|---|
| barrier inits, `fence.mbarrier_init`, cluster arrive/wait, TMEM alloc, `bar.sync 3` (TMEM address) | Residual (setup) |
| reads of `padded_offsets`, `alpha`, `beta`, `prob` (never written) | Residual: read-only launch inputs |
| scheduler's linear walk, dynamic ticket `atom.add`, `sched_pipe` broadcast and its waits | Residual (scheduler; its slot release repaired, below) |
| `tile_pipe.empty` wait, record store, `bar.sync 4`, 32 arrivals on `tile_pipe.full` | take of `info_empty`; give of `info_full` |
| `tile_pipe.full` wait, record loads, 224 arrivals on `tile_pipe.empty` | take of `info_full`; give of `info_empty` |
| `ab_pipe.empty` wait (and its look-ahead `try_wait`) | take of `ab_empty` |
| leader's `arrive.expect_tx` on `ab_pipe.full`, then the A/B TMAs | target give of `ab_full` (arming, then payload) |
| `ab_pipe.full` wait (and look-ahead), `tcgen05.commit` to `ab_pipe.empty` | take of `ab_full`; tcgen05 give of `ab_empty` |
| `acc_pipe.empty` wait, `tcgen05.commit` to `acc_pipe.full` | take of `acc_empty`; tcgen05 give of `acc_full` |
| `c_pipe.empty` wait, `arrive.expect_tx` on `c_pipe.full`, C TMA | take of `c_empty`; target give of `c_full` |
| `acc_pipe.full` wait; elected lane's `mapa` + arrive on the pair leader's `acc_pipe.empty` | take of `acc_full`; give of `acc_empty` |
| `c_pipe.full` wait; `fence.proxy.async`, `__syncwarp`, lane 0 arrive on `c_pipe.empty` | take of `c_full`; give of `c_empty` |
| D staging `wait_group.read 0`, `bar.sync 2`, `fence.proxy.async`, dbias transposes and partial sums | epilogue-internal |
| producers' final drains, TMEM relinquish, `bar.sync 2`, pair dealloc handshake, dealloc, final `wait_group.read 0` | Residual teardown (the handshake repaired, below) |
| helper: template read, image write; counter reset | helper tasks over launch permissions |

## Tasks and links

| Task | Item | Takes | Gives |
|---|---|---|---|
| `publish_work` | record `n`, scheduler warp | `info_empty` W of slot | `info_full` (32 arrivals) |
| `receive_work` | (`n`, warp), each consumer warp | `info_full` R of slot | `info_empty` (one arrival per thread) |
| `load_inputs` | (`n`, K tile), TMA warp | `ab_empty` W of the pieces its copies write (in every destination CTA); launch R of the A and B boxes (and with discrete weights the expert's descriptor image), kept: the copies read them | `ab_full`: the leader arms `ab_expect_tx_bytes` before the copies, the payload after them |
| `mma_output` | `n`, MMA warp of the pair leader | `acc_empty` W of the accumulator in both CTAs; per K tile `ab_full` R of the stage in both CTAs | per K tile `ab_empty` (commit to `ab_consumer_mask`); `acc_full` (commit to `acc_producer_mask`) |
| `load_c` | (`n`, subtile, half), C warp | `c_empty` W of the slot; launch R of the C box, kept | `c_full`: armed `c_stage_bytes` before the copy, payload after |
| `dglu_output` | the CTA's epilogue (item 0), entered per record and again for the record's `dprob` reduction after the next record is received | launch W of `sD` and `sDbias` (first entry); per record `acc_full` R of its warp's TMEM rows, launch W of the D box, ADD of the expert's dbias columns and of the thread's `dprob` row, per C half `c_full` R of its warp's rows | per C half `c_empty` (lane 0) W of its warp's rows; per record `acc_empty` (elected lane) W of its warp's TMEM rows. D, dbias, dprob and the staging stay with the task (no wait completes the stores' or the reductions' writes) |
| `publish_weight_descriptor` | expert, helper (discrete) | launch R of the expert pointer and the template image, W of the expert's 64-byte image | the same, to the launch |
| `reset_schedule_counter` | helper (dynamic), elected lane of block 0 | launch W of the counter | the same |

| Link | Contract | Resource |
|---|---|---|
| `info_full`, `info_empty` | Mbarrier, `wait_hint="none"` | `tile_pipe.full`, `tile_pipe.empty` |
| `ab_full` | Mbarrier, `wait_hint="none"`, cluster domain with clusters | `ab_pipe.full` |
| `ab_empty` | Mbarrier, `cta_group=atom_thr`, `cta_mask=ab_consumer_mask` with clusters | `ab_pipe.empty` |
| `acc_full` | Mbarrier, `cta_group=atom_thr`, `cta_mask=acc_producer_mask` with clusters | `acc_pipe.full` |
| `acc_empty` | Mbarrier, `remote=pair_leader` | `acc_pipe.empty` |
| `c_full`, `c_empty` | Mbarrier, `wait_hint="none"` | `c_pipe.full`, `c_pipe.empty` |
| launch | | inputs, outputs, staging |

- **Ids.** A ring's handoff id is its stage; takes pass the source's `(stage, phase)`. The first cycles of every
  empty ring are the launch's init gives, written after the barrier inits. Task items count records with a
  register counter per role (`n`), used by the markers only.
- **Waits.** Every link waits as the source does (`wait_hint="none"`: `try_wait.parity.acquire.cta` without a
  suspend hint), except the repaired pair links below.
- **Ordered launches.** A frontier whose specialization has the helper is checked as the ordered launch sequence
  (helper, main) over one memory (`mk.check.check_sequence`); the main kernel's descriptor reads take the helper's
  actual image bytes.

## Differences from the original

1. The look-ahead `try_wait` probes before `ab_pipe.empty` and `ab_pipe.full` waits are dropped: each take is its
   contract's wait loop (the same `try_wait.parity.acquire.cta` without a hint, one more poll when the probe would
   have succeeded).
2. Markers only otherwise: the arming arrives, commits, arrives and waits are the contracts' spellings of the
   source's instructions (same operands; an explicit arrival count of 1). Register counters of records exist
   for the task items only and are dead in the generated code.
3. The repairs below. Arithmetic, indexing, statement order and the schedule are the original's.

## Defects of the original

1. **Accumulator release.** The epilogue's elected lane arrives on `acc_pipe.empty` with no `tcgen05.wait::ld`
   (PTX 9.7.17.8.5: the loads are asynchronous) and no `tcgen05.fence::before_thread_sync`; no
   `fence::after_thread_sync` follows the `acc_pipe.full` and `acc_pipe.empty` waits (9.7.17.6.4.4). With CTA
   pairs CTA 1 arrives with `.release.cta` on CTA 0's barrier and CTA 0 waits `.acquire.cta`: neither scope
   contains both threads (8.7). Repair: each epilogue lane `wait::ld; fence::before_thread_sync; __syncwarp`
   before the elected arrive; a `fence::after_thread_sync` follows each `acc_full`/`acc_empty` take; the pair's
   `.cta` scope is kept (W-scope).
2. **TMEM deallocation handshake.** The pair's `mbarrier.arrive.shared::cluster` (`.release.cta`) on the peer's
   `tmem_dealloc` and the `.acquire.cta` wait do not synchronize across CTAs (8.7) before the collective
   `tcgen05.dealloc.cta_group::2` (9.7.17.7.1). Repair: `.relaxed.cluster` arrive and wait, after the lanes' fences.
3. **Helper-written TensorMap.** With discrete weights the main kernel's TMA reads the B descriptor the helper
   wrote with generic stores. PTX 8.9.4: the tensormap proxy "is not acquired from generic-proxy at CUDA Kernel
   start and must therefore be acquired explicitly using `fence.proxy.tensormap::generic.acquire`". Repair: the TMA
   warp's lanes execute `fence.proxy.tensormap::generic.acquire.gpu [descriptor], 128` once per record.
4. **Dynamic scheduler slot release.** With clusters, every CTA's scheduler warp reads the ticket the leader
   `st.async`-ed into its `sched_broadcast` slot, then arrives on the leader's `sched_pipe.empty` with
   `mbarrier.arrive.shared::cluster.b64` (`.release.cta`); the leader waits `.acquire.cta` before the next
   `st.async` into the same slots. The pair does not synchronize across CTAs (8.7), so a peer's slot read and the
   next write are unordered. Kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).
5. **Scheduler teardown.** After the last claim the peers arrive once more on the leader's `sched_pipe.empty`, and
   nothing waits for those arrivals: the leader CTA may exit first. PTX 2.2.2: "the executing CTA has to make sure
   that ... the peer CTA hasn't exited before completing the shared memory operation". Repair: the leader's
   scheduler warp waits for that last phase before it exits (the producer tail the other rings already have).

## Frontiers

Per CTA: the scheduler warp publishes each record into two slots (`info_full`: 32 arrivals; `info_empty`: 224), the
TMA warp fills `num_ab_stage` (3-8) AB stages (`ab_full`: TMA completion, multicast with clusters; `ab_empty`: the
MMA's commit to `cluster_n + cluster_m / atom - 1` consumers), the MMA warp fills two accumulator stages
(`acc_full`: commit; `acc_empty`: the four epilogue warps of both CTAs of a pair), the C warp fills 2 or 4 C slots
(`c_full`: TMA completion; `c_empty`: proxy fence, warp sync, one arrival a warp), the epilogue stages D in two bulk
groups (`wait_group.read`, named barrier, proxy fence) and transposes dbias through a named barrier. The dynamic
scheduler claims tickets with a global atomic; on a cluster the leader broadcasts each ticket with `st.async` and the
peers release the slot. The helper launch (discrete weights or the dynamic scheduler) writes the B descriptor
images and resets the ticket. The grid is `MAX_ACTIVE_CLUSTERS[cluster size]` persistent clusters; the `clusters`
key sets that count while the kernels are built (`clusters = 1`: every record on one cluster, CTA or pair).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 record slots (2): 5-12 records a CTA | the seven `one_*` | small | `no_info_empty_wait` |
| S1 AB stages (3-5): 40-96 K tiles a CTA | the same | small | `no_ab_empty_wait` |
| S1 accumulator stages (2) | the same | small | `no_load_wait`, `no_release_fence`, `no_release_warp_sync`, `no_fence_after_acc_full` (repair 1), `no_acc_empty_wait` |
| S1 C slots (2 / 4: 4-12 subtile halves a record) | the same | small | `no_c_empty_wait`, `no_c_proxy_fence` |
| S1 D staging (two bulk groups, every subtile) | the same | small | `no_staging_read_wait`, `no_staging_barrier`, `no_store_proxy_fence` |
| S2 CTAs past N (cluster tile N 1024-4096 > 512; they load, multicast and arrive) | `one_cluster_static_c2x4_5_records`, `one_cluster_*_pair_c2x4_*`, `one_cluster_dynamic_c1x8_*`, `pair02_*_c2x8`, `pair07_*_c1x16` | small | `ab_empty_one_consumer`, `no_cluster_init_wait` |
| S2 an empty expert in the walk (no record) | `tail01_*` | small | (no synchronization of its own) |
| S3 a partial N box (N 320; tile N 96, 160, 192, 224) with 32 K tiles | `tail02_*`, `tilen02`, `tilen04`, `tilen06`, `one_cta_dynamic_t128x192_*` | small | `no_ab_full_wait` |
| S3 8 experts (more than the scheduler caches) | `tail03_*` | small | |
| S4 CTA pairs: the commits to both CTAs, CTA 1's `acc_empty` arrival, the TMEM deallocation handshake | `one_pair_static_t256x256_6_records`, `one_cluster_*_pair_c2x4_*` | small | `commit_cta_group_1`, (repair 1) |
| S4 multicast AB stages and their consumer arrivals, the cluster barrier after the init | `one_cluster_static_c2x4_5_records` (and every clustered frontier) | small | `ab_empty_one_consumer`, `no_cluster_init_wait` |
| S4, S6 the dynamic ticket broadcast on a cluster: slot release, the leader's last wait | `one_cluster_dynamic_c1x8_8_records`, `one_cluster_dynamic_discrete_pair_c2x4_5_records` | small | `no_sched_tail` (repair 5) |
| S5 discrete weights: the helper-written descriptor (tensormap proxy), static and dynamic | `one_cluster_static_discrete_pair_c2x4_5_records`, `one_cluster_dynamic_discrete_pair_c2x4_5_records`, `pair02`, `pair05`, `pair07`, `tilen01` | small | `no_tensormap_acquire` (repair 3) |
| S5 dbias (the transpose barrier) | every frontier with dbias | small | `no_dbias_transpose_barrier` |
| S5 tile, cluster, C / D dtypes, B major, C ring depth (2 / 4), every weight mode x scheduler | `pair02`, `pair05`, `pair07`, `tilen00`-`tilen04`, `tilen06` (`covering` over these keys with the `one_*`) | small | |
| S6 dynamic ticket on one CTA, on one cluster: every record there | `one_cta_dynamic_t128x192_12_records`, `one_cluster_dynamic_*` | small | `no_info_full_wait` |
| S6 static stride: every record on one cluster | the static `one_*` | small | (the S1 controls) |
| S7 benchmark per-CTA work at the heaviest shape (8 x 4096 rows, N 4096, K 7168): 112 records of 112 K tiles on a 128x64 CTA, 28 on a headline pair, 34 on a dynamic 1x8 cluster | `large_one_cta_t128x64_112_records_k7168`, `large_one_pair_t256x256_28_records_k7168`, `large_one_cluster_dynamic_c1x8_34_records_k7168` (est. 10-25 s, 5-15 s, 50-100 s: from `perf03_e4`, `perf08_e4` per K tile) | large | |
| pressure | `pressure_perf00_e8_t16384_*` (74 pairs of 14 records of 128 K tiles), `pressure_perf03_e4_*` (148 CTAs of 7), `pressure_perf01_e4_*` (7 dynamic 2x8 clusters) (est. 360 s, 24-69 s, 35-92 s) | pressure | |
| TMA completion; commit completion | every frontier | small | `no_ab_full_wait`, `no_acc_full_wait` |

- Small frontiers from `CONFIGS`: `covering` over the synchronization view (weight mode, scheduler, tile, cluster,
  C / D dtypes, B major, dbias, C ring depth; pairs of weight mode and scheduler, which together decide the helper
  launch), with the `one_*` frontiers as covered: 9 of the 42; plus `tail01`, `tail02`, `tail03` (S2, S3).
- Removed from the frontiers the other 30 `CONFIGS` (1-2 records a CTA, modes the kept ones take): `pair00`,
  `pair01`, `pair03`, `pair04`, `pair06`, `pair08`-`pair27`, `tail00`, `tail04`, `tail05`, `tilen05`, `knob00`
  (`act`, `vectorized_f32`, `linear_offset` change only values).
- Replaced the eight `persistent_*` (2-4 clusters of 4 records: the record slots and accumulator stages turned
  twice) by the seven `one_*` on one cluster (5-12 records); `dynamic_discrete_c2x1` dropped (the c2x4 dynamic
  discrete pair takes its scheduler, weight mode and multicast).
- Moved `perf00_e4`, `perf02_e4`, `perf08_e4` out of the large tier (2-3 records a CTA; bench rows on the GPU), and
  `perf01_e4`, `perf03_e4` to pressure; added `perf00_e8_t16384` as pressure and the three large frontiers.
- `gpu_only`: the `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value of every
  parameter and every pair of weight mode and scheduler (`covering`): `tail00`, `tail04`, `knob00`.
- Controls 26 -> 24. Added `ab_empty_one_consumer`, `no_cluster_init_wait` (S4, S2). Removed (represented by):
  `no_fence_after_acc_empty` (`no_fence_after_acc_full`: the same change's acquire fence), `no_c_release_warp_sync`
  (`no_release_warp_sync`: warp sync before an elected release), `no_c_full_wait` (`no_ab_full_wait`: TMA
  completion), `no_dealloc_wait` (`dealloc_cta_scope`: the same handshake). The controls moved from the
  `persistent_*` frontiers to the `one_*`; `no_info_full_wait` to the one-CTA dynamic frontier, `no_ab_full_wait`
  to the N tail.
- Repair controls: change 1 (accumulator release) `no_load_wait`, `no_release_fence`, `no_release_warp_sync`,
  `no_fence_after_acc_full`; change 3 `no_tensormap_acquire`;
  change 5 `no_sched_tail`. Difference 1 (look-ahead probes dropped) changes no
  ordering: no control.
- Not controlled: the producers' final drain waits, the TMEM allocation barrier (`bar.sync 3`), the first cluster
  arrive of the setup, the dynamic ticket's atomic (Residual).

## Known gaps

- The upstream checkers run one launch: on the discrete-weight frontiers (helper, then main) they are not run, and
  defect 3 is reported by MK only.
