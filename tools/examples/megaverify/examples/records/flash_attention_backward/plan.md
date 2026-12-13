# FlashAttention backward SM100 (two-CTA) migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the package module below: the preprocess, the two-CTA core and the output
cast, the pipeline `setup` launches.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashattention/flash_attention_backward.py"
sha256 = "18c1f2fccbc2a76f2c6f2bf36feecff31e3a1f3830a4e6676afdb5fdfecad661"
```

The legacy port (since removed) annotated an older copy of this module; the kernel
bodies differ only by TIRx API renames. Its program is in the retired Tile/boundary API, so this port starts from the
current source.

## Kernel

FP16 attention backward, head dim 128, causal or not. Three launches:

- **Preprocess**: a CTA of 8 warps per (128 rows, head, batch); 16 lanes per row form `dPsum = sum(O dO)` with
  width-16 shuffles and clear the row's fp32 dQ accumulator; 128 threads convert LSE to base 2.
- **Core**: a cluster of two CTAs per (256-row KV tile, head), 16 warps each, visiting every 128-row Q tile (from the
  diagonal when causal). Warp 13 (TMA) loads K, V, K^T once and per Q tile Q, Q^T, dO, dO^T (`cta_group::2` copies of
  both CTAs onto the leader's barriers `tma_kv`, `tma_q`, `tma_qcol`, `tma_a`), and LSE and dPsum (CTA-local bulk
  copies, `tma_lse`, `tma_dpsum`). Warp 12 of the leader issues the `cta_group::2` MMAs per Q tile: A S = K Q^T into
  Tensor Memory columns 0-127, B dP = V dO^T (256-383), C dV += P^T dO (128-255; P packed in 0-63), D dK += dS Q
  (384-511), E dQ = dS^T K (64-127, the upper half of S), released by `tcgen05.commit` multicast to both CTAs
  (`mma2wg0_s`, `mma2wg0_dp`, `mma2wg0_dq`, `q_consumed`, `buf_a_consumed`, `qcol_consumed`, `ds_exch_consumed`,
  `dv_done`, `dk_done`). Warps 4-11 (two warpgroups of 64 columns) load S, form P into Tensor Memory (`strip_ready`;
  `s_tmem_consumed` once the upper half is loaded), load dP, form dS into Tensor Memory (`wg02mma_tmem`) and into
  shared memory: their own rows of `dS_exch`, and `dS_send`, which one lane copies into the peer's `dS_exch` (the
  peer's `ds_exch_mbar`); warp 14 relays that completion to the leader (`wg02mma`). At the end they store dV and dK
  through shared memory aliasing V and K. Warps 0-3 load dQ (`dq_tmem_free`) and TMA-reduce-add it into the fp32
  accumulator through a four-slot staging ring. The MMA warps deallocate after `bar.sync 5, 416` and a pair handshake
  (`tmem_dealloc_mbar`).
- **Cast**: a CTA of 8 warps per 1024 four-element groups scales and transposes the accumulator into dQ (the Thor
  cast, `sm_110a` only, stages a 128-row tile through shared memory).

## Decomposition

| Task | Instance | Takes from the launch |
|---|---|---|
| `row_statistics` | the preprocess CTA | R its 128 rows of O, dO and LSE; W its rows of dPsum, LSE2 and the dQ accumulator |
| `tma` | warp 13 of one core CTA | its K, V and K^T (W); per Q tile the Q, Q^T, dO, dO^T boxes and the LSE, dPsum rows (R) |
| `mma` | warp 12 of one core CTA, after the allocation's `bar.sync 5` and before the deallocation's | the leader: both CTAs' Tensor Memory (W) |
| `relay` | warp 14 of one core CTA | none |
| `compute` | warps 4-11 of one core CTA, between the `bar.sync 5` of the allocation and the `bar.arrive 5` of the deallocation | the dV and dK boxes (W) |
| `dq_reduce` | warps 0-3 of one core CTA, as `compute` | its dQ staging (W); per tile the CTA's 64 dQ accumulator rows (ADD) |
| `cast_query_gradient` | the cast CTA | W its dQ rows; each lane R the four source vectors it reads (Thor: the tile, its staging and rows) |

The core tasks are one per role and CTA, so no link has its giver and its taker in one instance (decomposition.md
§1.3): every barrier the source shares between roles or CTAs is a link. The source's own synchronization inside a
role (named barriers 8, 11 and 12, the dQ staging ring, the epilogue) stays as it is, checked by happens-before
within the task. The TMEM allocation, `bar.sync 5`/`bar.arrive 5` and the deallocation are outside the tasks: no
task accesses the mailbox.

| Link | Barrier | Giver -> taker | Memory |
|---|---|---|---|
| `q_full`, `do_full`, `qcol_full`, `kv_full` | `tma_q`, `tma_a`, `tma_qcol`, `tma_kv` (leader's), `domain="cluster"` | each CTA's TMA copies (a target give without an instruction), CTA 0's `arrive.expect_tx` (a target give with tx) -> leader MMA | both CTAs' Q, dO and dO^T, Q^T, K, V and K^T |
| `q_empty`, `do_empty`, `qcol_empty` | `q_consumed`, `buf_a_consumed`, `qcol_consumed`, commit multicast; init give | MMA A, C, D -> each CTA's TMA warp | each CTA's buffer |
| `s_full`, `dp_full`, `dq_full`, `dv_full`, `dk_full` | `mma2wg0_s`, `mma2wg0_dp`, `mma2wg0_dq`, `dv_done`, `dk_done`, commit multicast | MMA -> each CTA's compute warps (reducer for dQ) | S, dP, dQ columns of the warp's lanes; dV and dK with V and K (the epilogue's staging) |
| `p_full`, `ds_tmem_full`, `s_free`, `dq_free` | `strip_ready`, `wg02mma_tmem`, `s_tmem_consumed`, `dq_tmem_free` (leader's), `remote=0`; `dq_free` init give | each CTA's compute / reducer warps -> MMA C, D, E, A | P (all of S on the first tile), dP and dS, the upper half of S, dQ |
| `ds_full` | the receiver's `ds_exch_mbar`, `remote=peer` | sender lane (arming arrive: its own rows) and its copy (target) -> the receiver's relay warp | the sender's own rows, the peer rows the copy writes, the sender's `dS_send` |
| `ds_relay` | `wg02mma` (leader's, count 2), `remote=0` | each CTA's relay warp -> MMA E | what the relay's `ds_full` received: the peer's own rows, the rows its copy wrote here, its `dS_send` |
| `ds_empty` | `ds_exch_consumed`, commit multicast; init give | MMA E -> each CTA's compute warps | its rows of both CTAs' `dS_exch`, its `dS_send` |
| `lse_full`, `dpsum_full` | `tma_lse`, `tma_dpsum` (the CTA's), target (bulk copy, `tx` the bytes) | TMA warp -> compute warps | `sLSE`, `sDPsum` (W, read as R) |
| `lse_empty`, `dpsum_empty` | `lse_consumed`, `dpsum_consumed` (the CTA's), 8 thread arrivals; init gives | compute warps -> TMA warp | `sLSE`, `sDPsum` |

Ids are the source's slot 0 and its phases. The leader's MMA takes both CTAs' Tensor Memory from the launch: no
thread touches it before the first MMA. Merging the pair's two tasks would need a cluster-scope task, which MK does not
support for these handoffs yet (Known gaps).

## Differences from the original

The links spell the source's waits, arrives and commits. `q_consumed`, `buf_a_consumed`, `qcol_consumed` and
`ds_exch_consumed` are declared `TCGen05Bar`: the same mbarrier, whose arrive is the source's multicast commit. Seven
changes; 1 repairs defects of the original (frontier.py `defects`), 2, 3 and 6 are kept as in the original
(W-scope), 5 as in the original, 4 and 7 are port differences:

1. **Tensor Memory fences.** The source has no `tcgen05.fence`. PTX ISA 9.3 §9.7.17.6.4.2: after the wait that
   observes a `tcgen05.commit`, "the instruction `tcgen05.fence::after_thread_sync` is needed" before the thread's
   `tcgen05.ld`; §9.7.17.6.3: the fences "compose with execution ordering instructions ... to establish an ordering
   between the tcgen05 operations across threads". Added `tcgen05.fence::after_thread_sync` after each Tensor Memory
   take (written after the Tensor Memory links' takes: the compute warps' S, dP, dV, dK; the reducer's dQ; the MMA's P, dS,
   upper-S and dQ releases) and after the two compute barriers (`bar.sync 8`) that let one warpgroup store over the
   other's loads (P over S, dS over dP); `tcgen05.fence::before_thread_sync` after the compute warps' `wait::ld` of S
   and dP and `wait::st` of P and dS, after the reducer's `wait::ld` of dQ, and before the compute warps'
   `bar.arrive 5` that precedes the deallocation.
2. **The leader-bound Tensor Memory handoffs.** Both CTAs' warps arrive on the leader's
   `strip_ready`, `wg02mma_tmem`, `s_tmem_consumed`, `dq_tmem_free` with `mbarrier.arrive.shared::cluster.b64` and the
   MMA waits `try_wait.parity.acquire.cta`. PTX 9.3 §9.7.14.16.16 (`mbarrier.arrive`): "If the `.scope` qualifier is
   not specified then it defaults to `.cta`"; §9.7.14.16.19 the same for `try_wait`; §8.7: two operations are morally
   strong only if "each operation is strong and specifies a scope that includes the thread executing the other
   operation"; §8.7.1: conflicting accesses neither in causality order nor morally strong are a data race. So nothing
   orders CTA 1's P and dS stores and S and dQ loads with the leader's MMAs. Kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).
3. **The dS exchange.** Each relay arrives on the leader's `wg02mma` at CTA scope
   (`mbarrier.arrive.shared::cluster`; the MMA waits acquire.cta). Through CTA 1's relay the leader's dQ MMA receives
   CTA 0's own `dS_exch` rows (generic stores) and the rows CTA 0's copy wrote into CTA 1, and CTA 0 learns that its
   copy has read `dS_send` before rewriting it (PTX 9.3 §9.7.9.26.1: "modifying the source memory location ... before
   the asynchronous operation completes, exhibits undefined behavior"); by change 2's text that cross-CTA pair does
   not synchronize. Kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).
4. **The warp joins before an elected lane's arrive** (port difference). After `tcgen05.wait::ld` of S and
   `wait::st` of dS, lane 0 / the elected lane arrives on `s_tmem_consumed` / `wg02mma_tmem` for its warp. PTX 9.3
   §9.7.17.8.5: the wait blocks "until all prior `tcgen05.ld` operations issued by the executing thread have
   completed", and `.sync` makes the thread "wait until all threads in the warp execute the same" wait; the text does
   not say whether that orders the other lanes' accesses before the arriving lane's release. MK requires a
   synchronization there; the source's own reducer joins with `__syncwarp` before its `dq_tmem_free` arrive, and the
   same `__syncwarp` is added before the other two.
5. **The epilogue's stores over K and V.** The compute warps stage dV and dK with generic stores over V and K,
   which the MMAs read through the async proxy, ordered only by `dv_done` / `dk_done`. Kept as in the original,
   without a proxy fence: the checker does not report a generic write after an async-proxy read.
6. **The deallocation's pair handshake.** Each MMA warp arrives on the peer's `tmem_dealloc_mbar`
   (`.shared::cluster`, CTA scope) and waits on its own before the `cta_group::2` deallocation. PTX 9.3 §9.7.17.7.1:
   "If `.cta_group::2` is specified, issuing warp and peer CTA warp must synchronize Tensor Memory accesses before
   attempting to collectively deallocate"; by change 2's text the CTA-scope pair does not synchronize them. Kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).
7. **Arming order of the LSE and dPsum copies** (port difference). The source arms `tma_lse` / `tma_dpsum` with
   `arrive.expect_tx` before the bulk copy; a target give publishes the copies issued before it, so the program
   issues the `arrive.expect_tx` after the copy. The phase still completes only when the arrival and every byte
   have landed (the tx-count may go below zero meanwhile: PTX 9.3 9.7.14.16.3).

The preprocess and the cast are the original with task markers.

## Frontiers

The core is not persistent: a cluster owns one 256-row KV tile and visits its Q tiles (from the diagonal when
causal); every per-tile stream is single-stage, so it wraps once a Q tile, and the dQ staging ring (4 slots, 8 stages
a tile) wraps within a tile. The pair meets through the leader's barriers, the dS exchange and the deallocation
handshake; clusters meet in the dQ accumulator (TMA reduce-adds of every KV tile). The preprocess and the cast run
one CTA per block of rows with no handoff between CTAs. `seq_len` is a multiple of 256 (the source raises otherwise).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 the single-stage streams over four Q tiles, the Tensor Memory aliases, the dQ staging ring | `s512_h1` | small | `no_q_empty` (commit), `no_q_full` (TMA), `no_lse_full_wait` (bulk copy), `no_lse_empty_wait`, `no_s_full`, `no_p_full` (mbarrier waits), `no_p_store_barrier` (named barrier), `no_s_wait_ld`, `no_p_wait_st`, `no_reduce_store_barrier`, `no_reduce_store_proxy_fence`, `no_reduce_slot_wait` (bulk `wait_group.read`); change 1: `no_fence_after_s_full`, `no_fence_after_p_full`, `no_fence_after_s_loads_barrier`, `no_fence_before_s_free`, `no_fence_before_p_full`; change 4: `no_warp_sync_s_free` |
| S2 a cluster whose Q loop runs one trip (two Q tiles) | `b2_h2_s256`, `s512_h1_causal` (cluster 1) | small | none: no special case |
| S3 the first tile (K, V, K^T once), the epilogue after the last tile, the deallocation; other heads' and batches' boxes | `s512_h1`; `b2_h2_s256` | small | `no_fence_after_dv_dk_full`, `no_fence_after_last_dq_free`, `no_fence_before_dealloc` (change 1), `no_epilogue_proxy_fence` (change 5), `no_epilogue_store_barrier`, `no_epilogue_store_proxy_fence`, `short_dkdv_box`, `short_q_box` |
| S4 the pair: leader-bound handoffs (the source's `.cta` scope, W-scope), the dS exchange, the deallocation handshake | every core frontier | small | `no_ds_full` (the peer copy's completion), `no_ds_relay`, `no_exchange_barrier` |
| S4 clusters: dQ reduce-adds of two KV tiles into one row | `s512_h1`, `s512_h1_causal` | small | `short_dq_rows` |
| S5 causal (the first Q tile at the diagonal, masked tiles) and not; the three kernels | `s512_h1_causal`; `preprocess_b2_h2_s256` (rows, other heads), `cast_b2_h3_s256` (CTAs straddling rows and 128-row blocks) | small | none for causal: it changes the first tile and the mask, not the synchronization; `preprocess_short_dq_rows`, `cast_short_rows` |
| S6 schedule | none: a cluster's KV tile is its launch index | unreachable | |
| S7 the benchmark's per-cluster work: 64 Q tiles | `large_b1_h1_s8192` (167 s recorded) | large | |
| pressure | `pressure_b1_s2048_h16_causal` (128 clusters, 147 s recorded as a large frontier), `pressure_b1_s4096_h16_causal` (256 clusters, est. 560 s), `pressure_preprocess_b4_s8192_h16` (28 s recorded), `pressure_cast_b4_s8192_h16` (122 s recorded) | pressure | |
| PDL | none: no `griddepcontrol` | | |

- Removed `b2_h2_s256_causal`: causal changes no synchronization, and other heads' and batches' boxes are
  `b2_h2_s256`'s.
- Moved `large_b1_h16_s2048_causal` (a benchmark row at its shape; 16 Q tiles a cluster, fewer than
  `large_b1_h1_s8192`'s 64), `large_preprocess_b4_h16_s8192` and `large_cast_b4_h16_s8192` (their per-CTA work is
  the small frontiers') to pressure; added `pressure_b1_s4096_h16_causal`. The S 8192 rows at 16 heads (est. 1400 s
  and more) stay GPU-only benchmark rows.
- `gpu_only`: every `CONFIGS` row is a benchmark row (`covering` chooses none).
- The `sm_110a` (Thor) paths of the preprocess and the cast are not checked (no Thor frontier, Known gaps).
- Controls 76 -> 38. Kept every repair's representative and every control a `Defect` names. Removed by class:
  `no_do_full`, `no_qcol_full`, `no_kv_full` (`no_q_full`: TMA completion on a leader barrier); `no_do_empty`,
  `no_qcol_empty`, `no_ds_empty` (`no_q_empty`: a commit-released buffer refilled); `no_dp_full`, `no_dq_full`,
  `no_dv_dk_full` (`no_s_full`: a commit-arrived wait before loads); `no_ds_tmem_full`, `no_s_free`, `no_dq_free`,
  `no_last_dq_free` (`no_p_full`: the MMA's thread-arrived waits); `no_dpsum_full_wait`, `no_dpsum_empty_wait`
  (`no_lse_full_wait`, `no_lse_empty_wait`); `no_lse_release_barrier`, `no_ds_store_barrier`
  (`no_p_store_barrier`: `bar.sync 8` in the loop); `no_exchange_reuse_proxy_fence`
  (`no_reduce_store_proxy_fence`: generic stores before an async-proxy read in the loop); `no_dp_wait_ld`,
  `no_dq_wait_ld`, `no_epilogue_wait_ld` (`no_s_wait_ld`); `no_ds_wait_st` (`no_p_wait_st`);
  `no_reduce_reuse_barrier` (`no_reduce_store_barrier`: the reducer's warpgroup barrier); `short_lse_rows`
  (`short_q_box`: the TMA warp's declared reads).
- Repair controls: one site per (situation, mechanism) of each change. Change 1: after a commit-arrived wait in the
  loop `no_fence_after_s_full` (stands for `no_fence_after_dp_full`, `no_fence_after_dq_full`), after the MMA's
  cluster-scope waits `no_fence_after_p_full` (for `no_fence_after_ds_tmem_full`, `no_fence_after_dq_free`,
  `no_fence_after_s_free`), after the named barrier `no_fence_after_s_loads_barrier` (for
  `no_fence_after_dp_loads_barrier`), after the loop `no_fence_after_last_dq_free`, the epilogue
  `no_fence_after_dv_dk_full`; before a release of loads `no_fence_before_s_free` (for `no_fence_before_dp_release`,
  `no_fence_before_dq_free`), before a release of stores `no_fence_before_p_full` (for
  `no_fence_before_ds_tmem_full`), the deallocation `no_fence_before_dealloc`. Change 4: `no_warp_sync_s_free` (for
  `no_warp_sync_ds_tmem_full`).

## GPU

The GPU runs every frontier, the pressure frontiers and the 7 benchmark rows (`CONFIGS`), each case as the whole
pipeline, on inputs whose O and LSE come from an fp32 reference forward. The dQ accumulator receives a TMA reduce-add
from every KV tile's cluster in an order the hardware chooses: two runs of the original differ there, so dQ and its
accumulator are compared within the original's ordering spread (frontier.py `gpu_same`), everything else byte for
byte.

## Known gaps

- A cluster-scope task (`mk.task(..., scope="cluster")`) does not receive CTA 1's target gives on a leader barrier (the
  take reports CTA 1's bytes as held, not given); the port uses one task per CTA.
- The Thor (`sm_110a`) paths of the preprocess and the cast are not checked (no `sm_110a` frontier).

## Cost of the changes

KCoral, the 7 `CONFIGS` rows (the original as the variant: geometric mean 1.003, maximum 1.009).
