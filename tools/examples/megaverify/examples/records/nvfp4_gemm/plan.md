# NVFP4 GEMM: port plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/gemm/nvfp4_gemm.py"
sha256 = "ce7e7b019dda3bc30e80968b0989b14839a3946a167427d9c3ae86ad2c707092"
```

The legacy port (since removed) ported the PyPI 0.1.2.post1 copy with the old boundary/tile API. After the API renames
(`If/Then` to `if_/then_`, value-first casts, `device_entry`, `Tensor`/`Ptr(TensorMap)` parameters,
`backend_config`) the kernel bodies are equal, except that the block-scaled instruction descriptor no longer takes
the scale-factor TMEM addresses. Its decomposition and its repair are kept; the program is written from the new
source with the task/link API.

## Kernel

Block-scaled FP4 GEMM, `D = alpha * A B^T` in BF16, E4M3 scale factors per 16 K elements, FP32 accumulation in
Tensor Memory. Persistent clusters of two CTAs (`cta_group::2` MMAs, M = 256 per cluster tile), scheduled by
`ClusterPersistentScheduler2D`; every role walks the same tile sequence and counts it in `tile_count`. Per CTA:

| Warp | Role |
|---|---|
| 0 | MMA, on the pair leader only, one elected lane: scale copies (`tcgen05.cp`) and MMAs |
| 1 | idle |
| 2 | A/B TMA, one elected lane |
| 3 | scale TMA, one elected lane |
| 4-7 | epilogue: TMEM loads, `alpha` scaling, BF16 `stmatrix` into a `WB_PIPE_DEPTH` ring, TMA stores |

Rings: `smem_pipe.empty` (`PIPE_DEPTH` stages, the MMA's commit multicast to both CTAs; both producer warps wait on
it), `tile_full_bar` and `scale_full_bar` (on the leader CTA: the leader's producer arms the bytes of both CTAs, both
CTAs' TMAs complete on it), `tmem_pipe.full` (commit multicast to both CTAs) and `tmem_pipe.empty` (one arrival per
CTA, from the epilogue's first thread, on the leader's copy; one stage). `smem_pipe.full` is allocated and
initialized but unused.

Configurations (`TIRX_CONFIGS`, else `_DEFAULTS`): `CTA_N` 64 (`SFB_N` = 128: the leader multicasts one scale-B
tile) or 128 (each CTA multicasts its half); `OVERLAP_EPI` (a load per output chunk) or not (all loads first);
`EPI_TILE` 16, 32 or 64; `PIPE_DEPTH` 4 or 5; `TMEM_PIPE_DEPTH` 1 everywhere.

## Synchronization of the original

| Construct | Class |
|---|---|
| barrier inits, `fence.mbarrier_init`, TMEM alloc, `barrier.cluster`, relinquish | Residual (setup) |
| `ld.global.nc` of `alpha` by every thread | Residual: read-only launch input |
| `smem_pipe.empty` wait (TMA and scale warps) | take of `smem_free` |
| `tile_full_bar` / `scale_full_bar` arm (leader) and TMA completion (both CTAs) | target give of `tile_full` / `scale_full` |
| `scale_full_bar` / `tile_full_bar` waits (MMA) | takes of `scale_full`, `tile_full` |
| `smem_pipe.empty.arrive` (commit, multicast) | tcgen05 give of `smem_free` |
| `tmem_pipe.empty` wait (MMA) | take of `tmem_empty` |
| `tmem_pipe.full.arrive` (commit, multicast) | tcgen05 give of `tmem_full` |
| `tmem_pipe.full` wait (epilogue) | take of `tmem_full` |
| `tmem_pipe.empty.arrive` (epilogue first thread, to the leader) | thread give of `tmem_empty` |
| `tcgen05.wait::ld`, `bulk.wait_group.read`, `warpgroup_sync(1)`, `fence.proxy.async` | epilogue-internal |
| `next_tile` | Residual control between items |
| final `bulk.wait_group.read 0`, `tmem_finished` handshake, dealloc | epilogue-internal wait; Residual teardown (its arrive repaired, below) |

## Tasks and links

| Task | Item | Takes | Gives |
|---|---|---|---|
| `load` | (`tile_count`, K tile), elected lane of warp 2 | `smem_free` W of its CTA's A and B stage; launch R of the A and B boxes (kept to the end: the copies read them) | `tile_full` (target; the leader arms `A_BYTES + B_BYTES`) |
| `scale` | (`tile_count`, K tile), elected lane of warp 3 | `smem_free` W of its CTA's SFA stage and of the SFB rows its multicast writes in both CTAs; launch R of the boxes (kept) | `scale_full` (target; the leader arms `SFA_BYTES + SFB_BYTES`) |
| `mma` | the CTA, re-entered per item; leader CTA | launch W of the scale columns (both CTAs); per item `tmem_empty` W of the accumulator (both CTAs); per K tile `scale_full`, `tile_full` R of the stage (both CTAs) | per K tile `smem_free` (commit) W of the stage; per item `tmem_full` (commit) W of the accumulator; at the end the scale columns to the launch |
| `epilogue` | the CTA, re-entered per item; warps 4-7 | launch W of the output ring (returned after the final read wait and barrier); per item `tmem_full` R of its CTA's accumulator; per chunk launch W of the stored output box (kept: no wait completes the stores' writes) | per item `tmem_empty` W of its CTA's accumulator |

| Link | Contract | Resource |
|---|---|---|
| `smem_free` | Mbarrier, `cta_group=2`, `cta_mask=pair_mask` | `smem_pipe.empty` |
| `tile_full`, `scale_full` | Mbarrier, `remote=pair_leader_rank` | `tile_full_bar`, `scale_full_bar` |
| `tmem_full` | Mbarrier, `cta_group=2`, `cta_mask=pair_mask` | `tmem_pipe.full` |
| `tmem_empty` | Mbarrier, `remote=pair_leader_rank` | `tmem_pipe.empty` |
| launch | | inputs, output, output ring, scale columns |

- **Ids.** A ring's handoff id is its stage (`tma_cur`, `mma_smem`, `mma_tmem`, `epi_cur`); the take passes the
  source's `(stage, phase)`. The first cycles of `smem_free` and `tmem_empty` are the launch's init gives.
- **Two producers on one empty ring.** The TMA and scale warps wait on the same `smem_pipe.empty` phase; each takes
  the part it writes. The MMA's commit returns the whole stage of both CTAs.
- **Scale columns.** The MMA thread rewrites the scale TMEM columns every K tile; its `cp` and `mma` order through
  the tcgen05 pipeline, so the columns stay with the one MMA task of the CTA.
- **Output.** The epilogue reuses its output ring through its own `bulk.wait_group.read` and `warpgroup_sync(1)`,
  so the ring stays inside the one epilogue task of the CTA. Its stores' global writes are never waited on in the
  kernel; their boxes stay with the task until the launch ends.

## Differences from the original

1. The link contracts emit their own spelling of each arrive and wait (same PTX semantics): the leader's arming
   `mapa.shared::cluster.u64` + generic `mbarrier.arrive.expect_tx.b64` becomes the contract's
   `mapa.shared::cluster.u32` + `mbarrier.arrive.expect_tx.shared::cluster.b64`; the waits are the contract's.
2. The arming arrive of `tile_full_bar` and `scale_full_bar` follows the TMA issues instead of preceding them: a give
   follows the accesses it publishes. The phase still needs that arrival, so it cannot complete earlier; the byte
   count is unchanged.
3. The two repairs below. Nothing else changes: arithmetic, indexing, statement order and the schedule are the
   original's.

## Defect of the original: the accumulator's release

`TMEM_PIPE_DEPTH` is 1, so the MMA of a CTA pair's next tile writes the same TMEM columns the epilogues are reading.
The release is `tmem_pipe.empty.arrive` by the first epilogue thread of each CTA on the leader's barrier, and the MMA
thread waits on it. PTX ISA 9.3 §9.7.17.6.3-4 orders a `tcgen05.ld` before another thread's `tcgen05.mma` only
through `tcgen05.wait::ld`, `tcgen05.fence::before_thread_sync`, a thread synchronization, and
`tcgen05.fence::after_thread_sync` (§9.7.17.6.4.4: `ld; wait::ld; fence::before_thread_sync;
mbarrier.arrive.relaxed.cluster` | `mbarrier.try_wait.relaxed.cluster; fence::after_thread_sync; mma`).

- **Other warps' loads.** With `OVERLAP_EPI` the arrive follows only warp 4's own `tcgen05.wait::ld`; without it,
  it precedes the `warpgroup_sync(1)` that joins warps 5-7. `tcgen05.wait::ld` waits for the executing thread's
  loads only (§9.7.17.8.5 `tcgen05.wait`), so warps 5-7 may still be loading when the MMA overwrites the accumulator.
- **No fences.** No `fence::before_thread_sync` precedes the release, and no `fence::after_thread_sync` follows the
  MMA's `tmem_pipe.empty` wait or the epilogue's `tmem_pipe.full` wait (§9.7.17.6.4.4, both examples).
- **Scope.** CTA 1's arrive is `mbarrier.arrive.b64` (`.release.cta`) and the MMA's wait `.acquire.cta`. Neither
  scope contains the other CTA's thread, so the two are not morally strong and do not synchronize (§8.7).

Repair: every epilogue thread fences its loads (`fence::before_thread_sync`) right before the next existing
`warpgroup_sync(1)` after its last `wait::ld` (overlap: the first barrier of the last chunk's store; non-overlap: the
barrier right after the arrive's old place); after that barrier the first thread fences (`after_thread_sync`,
`before_thread_sync`, the relay of the composed example in §9.7.17.6.4.4) and arrives; `tmem_empty` is a
TMEM link (`after_thread_sync` after the wait) at the source's `.cta` scope (W-scope); the epilogue's `tmem_full` take fences `after_thread_sync`. No barrier is added.

## Defect of the original: the teardown handshake

Before the pair's collective `tcgen05.dealloc.cta_group::2`, each CTA's warp 4 arrives on the peer's
`tmem_finished` with `mbarrier.arrive.b64` (`.release.cta`) and waits on its own with `.acquire.cluster`. PTX
§9.7.17.7.1 (`tcgen05.dealloc`): with `.cta_group::2` "issuing warp and peer CTA warp must synchronize Tensor Memory
accesses before attempting to collectively deallocate". The CTA-scope arrive does not contain the waiting thread of
the other CTA, so it does not synchronize with that wait (§8.7). Kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).

## Upstream checkers

Racecheck reports the accumulator race on the original at every small frontier; Synccheck reports a `tmem_pipe.full`
wait overtaken by the next generation on the non-overlap frontiers (warp 4 releases before warps 5-7 have waited).
On the marker-erased program both are clean. Removing one piece of the repair from the erased program: the release
at the original's place and the missing `before_thread_sync` are reported by Racecheck (and the first by Synccheck);
the relay's fences and the MMA's `after_thread_sync` are needed for Racecheck's composition; the CTA scope, the
epilogue's `after_thread_sync` and the teardown scope are reported by MK only.

## Frontiers

A frontier borrows a tuned shape's configuration (`like`) and its CTA count (`sms`) through the original's own table.
Shapes divide the tiles (M by 256, N by 256, K by 256), so there are no tails. The grid is `SM_COUNT` CTAs whatever
the tile count: clusters past the last tile only set up and tear down.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 smem ring (4-5 stages): 24-48 K tiles a cluster | every small frontier but `default_sms8_idle` | small | `no_ab_free_wait`, `no_tile_full_wait` (TMA completion) |
| S1 accumulator (one TMEM stage): 3-8 tiles a cluster | the same | small | `release_at_source_overlap`, `release_at_source_no_overlap`, `no_release_fence_overlap`, `no_release_fence_no_overlap`, `no_fence_after_tmem_full` |
| S1 epilogue staging ring (`WB_PIPE_DEPTH` 2): 8-32 stores a CTA | the same | small | `no_ring_read_wait`, `no_staging_barrier`, `no_store_proxy_fence` |
| S2 clusters without a tile | `default_sms8_idle` | small | `no_teardown_wait` |
| S3 tails | none: the original requires whole tiles (M, N, K divisible by 256) | unreachable | |
| S4 the CTA pair: multicast commits, the leader-armed loads, CTA 1's `tmem_empty` arrival, the teardown handshake, the cluster barrier after the init | every frontier | small | `no_teardown_wait`, `no_cluster_init_barrier` |
| S5 CTA_N 64 (leader multicasts scale B) / 128; overlapped epilogue or not; EPI_TILE 16 / 32 / 64; 4 or 5 stages; L2 groups | `like1024_sms2`, `like2048_sms2`, `like4096_sms2`, `like8192_sms4`, `like16384_sms4`, `default_sms2` | small | the overlap / no-overlap pairs of the accumulator controls |
| S6 the persistent 2D scheduler: one cluster; two clusters (L2 group order); 5 clusters, 12 tiles (uneven) | the `sms2` frontiers; `like8192_sms4`, `like16384_sms4`; `like1024_sms10_uneven` | small | |
| S7 benchmark per-cluster work: 14 tiles of 32 K tiles (8192^3), 56 of 64 (16384^3) | `4096x4096x4096`, `8192x8192x8192` (7.6 s, 38 s), `like16384_sms2_56_tiles` (one cluster; est. 4 s: 16384^3 / 74) | large | |
| pressure | `pressure_16384x16384x16384` (MK 275-325 s) | pressure | |

- Changed `like8192_sms4` and `like16384_sms4` from N 512 (two tiles a cluster: the accumulator used twice) to N
  768 (three tiles a cluster).
- Added `default_sms8_idle` (clusters without a tile), the large `like16384_sms2_56_tiles` and the pressure 16384^3.
- Removed the large `1024x1024x1024` and `2048x2048x2048` (one tile a cluster: `like1024_sms2` and `like2048_sms2`
  run their configurations with reuse); they stay GPU cases (`gpu_only = covering(...)` over `CONFIGS`, which also
  are the benchmark rows).
- Controls 16 -> 14: added `no_cluster_init_barrier` (cluster barrier); removed `no_fence_after_tmem_empty`
  (represented by `no_fence_after_tmem_full`: the same after-fence of the same repair), `no_scale_free_wait`
  (represented by `no_ab_free_wait`: the other producer's wait on the same ring) and `no_scale_full_wait`
  (represented by `no_tile_full_wait`: the same TMA-completion wait on the other operand). `no_teardown_wait` also on
  `default_sms8_idle`.
- **Cost**: M = N = K = 1024, 2048, 4096, 8192 with their own configurations (unchanged).

## Known gaps

None.
