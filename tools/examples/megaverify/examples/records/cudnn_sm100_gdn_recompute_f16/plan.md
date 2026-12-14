# cuDNN SM100 GDN FP16/BF16 state recompute port plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/linear_attention/gdn_recompute_f16.py"
sha256 = "12b79e3fdea6430aedbe34b434f7ea68f301b0c9833a6eccea328202129ce821"
```

The original imports one helper module of the same revision, host code only (the cuDNN reference launch's work rows):
`tirx_kernels/ported/cudnn/linear_attention/_frost.py`, sha256
`b2991100e3fdd78fd701b54f4d6d61ec33e4865ccc4def1f08c6760d9692212a`. No device code comes from it, so it is not
copied; `original.py` imports it from the installed package of the pinned revision.

The legacy port (since removed) annotated an older copy (PyPI 0.1.2.post1) with the retired
Tile/boundary API. Its markers do not exist in the current API, so the program is not migrated. Of its repairs, the
elected issuer of the checkpoint store, the `__syncwarp`s before the elected `SCHED_DONE` and `CKPT_READY` arrives and
the final-state `tcgen05.wait::ld` still apply and are kept (changes 3, 7, 9, 10 below).

## Kernel

The template is [cudnn_sm100_gdn_prefill_f16](../cudnn_sm100_gdn_prefill_f16/plan.md), the same family and engine.
This kernel re-runs the prefill's state recurrence to regenerate the per-chunk checkpoint series (and optionally the
final state); the query and output paths are absent. Compared with the prefill source:

- **Prologue.** Two descriptor arrays and the checkpoint array (K, V, checkpoints; warps 0, 1, 2), each warp's
  elected lane loading its base image inside its publication. The order pass resets four scheduler cells (both
  consumers' ticket rings) whether or not the dynamic scheduler runs, and is skipped with `run_order=False` (the host
  passes ordered rows). `uniform_generated_order` (8 warps, direct path) is the sm_110a build only.
- **TMA warp.** One K box per chunk (two 8 KB channel halves of the member's box, `KQ_READY` armed with 16384
  bytes) instead of K and Q; V one chunk later as in the prefill.
- **MMA warp.** The fused KK only (its M=128 spans both member boxes of the stage, of which this chunk's TMA wrote
  one; half of each accumulator stage is never read). GEMM 3 (K·S), GEMM 5 (U), GEMM 7 (state); no GEMM 4 or 6.
- **CG0.** The KK epilogue and the pair inverse only; the KK warps of a stage wait `CG0_ACC_READY`, load their 64
  lanes, `tcgen05.wait::ld` and arrive `CG0_ACC_DONE` themselves (64 arrivals). No A epilogue.
- **CG1.** No Q·S or O epilogue: after `U_ACC_READY` it arrives `V_DONE`, loads U and publishes only the decayed U
  (`DECAY_U_READY`). It holds STATE_INP and Y between chunks. The checkpoint is staged after the `STATE_INP_READY`
  arrive from the restage registers; without an initial state the zero checkpoint of a row's first chunk.
- **Epilogue.** Checkpoint stores only (one box per checkpoint chunk, two 4-D halves); every lane issues them and
  arrives `CKPT_DONE` (count 32) after `wait_group.read`.

Main kernel: 12 warps, `min(num_sms, rows)` persistent CTAs, 191488 bytes of shared memory, 512 TMEM columns. TMEM
columns: STATE 0-127, STATE_INP 128-191, CG0 192-319 (two stages), CG1 320-383 (K·S, then U), Y 384-415, DECAY_U
416-447. Shared memory: barriers 0-383, the TMEM mailbox 384, the ticket ring 400, cumsumlog / cumprod / beta rings
(3 × 256 B) at 512 / 1280 / 2048, the checkpoint staging 3072 (32 KB, checkpoint builds), the K ring (4 stages of 32
KB, 3 with checkpoints), the T_inv ring (3 × 8 KB), the V ring (2 × 16 KB).

GEMMs of chunk `c` (single elected issuer):

| GEMM | Waits | A (TMEM) × B (shared) → D (TMEM) | Commits |
|---|---|---|---|
| fused KK (chunk `c + 2`) | `CG0_ACC_DONE`, `KQ_READY` | K stage × member box → CG0 stage | `CG0_ACC_READY` |
| 3 (state) | `STATE_INP_READY` | STATE_INP × K → CG1 | `K_STATE_READY` |
| 5 | `T_INV_READY`, `Y_INP_READY` | Y × T_inv → CG1 | `U_ACC_READY`, `T_INV_DONE` |
| 7 | `DECAY_U_READY` | DECAY_U × K^T → STATE (accumulate with state) | `STATE_ACC_READY`, `KQ_DONE` |

"State" chunks are every chunk with `use_initial_state`, otherwise every chunk but the first of a row; with
`use_initial_state` the MMA warp commits an empty `STATE_ACC_READY` before chunk 0 and CG1 seeds STATE first.

## Synchronization of the original

As the prefill's (its plan's table), without the A, O, `O_ACC_READY`, `O_SCALE_DONE`, `U_INP_READY`,
`O_FINAL_READY` and O-staging barriers: the prologue's `__syncthreads` are internal to `order_work`; its descriptor
writes and release fences belong to `publish_descriptors`; barrier init, TMEM allocation and `bar.sync 1`, the
scheduler (`SCHED_READY`/`SCHED_DONE`, the ticket), the per-row tensormap acquires, the producers' final drains and
`TMEM_DONE` are Residual; `STATE_SCALE_DONE` is a link with no bytes (CG1's gives, taken by its next task and the MMA warp); `bar.sync 2` / `bar.sync 4`, shuffles,
`mma.sync`, `ldmatrix`/`stmatrix` are internal to the CG0 / CG1 tasks; the epilogue's bulk commit and
`wait_group.read` are internal to its store task; every other mbarrier is a link.

## Decomposition

Tasks (item `(tile, chunk)` unless stated; `tile` is the work-row index):

| Task | Role | Instance |
|---|---|---|
| `publish_descriptors` | prologue warp `a` (0-2), elected lane | item `a`: the template load and the publication |
| `order_work` | prologue, all threads (`run_order`) | item 0: scheduler cells, work count, ordering, work rows |
| `load_k`, `load_v` | TMA warp | per chunk |
| `produce_gate`, `produce_beta` | gate/beta warp | per chunk |
| `kk_pair` | CG0 | `(tile, pair)` |
| `mma` | MMA warp | per chunk; entered for the fused KK of the chunk (two chunks earlier) and for its GEMMs 3-5 and 7 |
| `seed_state` | CG1 | `tile` (`use_initial_state`) |
| `cg1_chunk` | CG1 | per chunk |
| `store_final_state` | CG1 | `tile`, after the chunks |
| `copy_final_state` | CG1 | `tile`, a row of no chunks (`store_final_state`) |
| `store_chunk` | epilogue | per chunk (checkpoint builds): the checkpoint store of the chunk |

Links (every one `Mbarrier` on the source's barrier word, `wait_hint` = the source's 10^7 ticks; id = stage, takes
at the source's `(stage, phase)`):

| Link | Giver → taker | Memory |
|---|---|---|
| `kq_ready` | `load_k` (arming give with `tx`=16384 at the `arrive.expect_tx`, payload give after the 2 copies) → `mma` (fused entry) | K stage (32 KB: the box written and the box the M=128 operand also reads) W → R |
| `kq_done` | `mma` (commit after GEMM 7) → `load_k`; init gives | K stage |
| `v_ready`, `v_done` | `load_v` → `cg1_chunk` (128 arrivals) → `load_v`; init gives | V stage |
| `gate_ready`, `gate_done` | `produce_gate` (32 arrivals) → `kk_pair` (cumsumlog R) and `cg1_chunk` (both arrays R) → 256 arrivals; init gives | gate stage |
| `beta_ready`, `beta_done` | `produce_beta` (32 arrivals, or `cp_async`) → `kk_pair` → 128 arrivals; init gives | beta stage |
| `cg0_acc_ready` (`tmem`) | `mma` fused (commit) → `kk_pair`, the KK warps of the stage | CG0 stage (all 128 lanes; the warps load their 64) |
| `cg0_acc_done` (`tmem`) | `kk_pair`, the same warps (64 arrivals) → `mma` fused; init gives | CG0 stage |
| `t_inv_ready`, `t_inv_done` | `kk_pair` (128 arrivals) → `mma` (commit after GEMM 5); init gives | T_inv stage |
| `state_inp_ready` (`tmem`) | `cg1_chunk` → `mma` | STATE_INP (W → R) |
| `k_state_ready` (`tmem`) | `mma` (commit after GEMM 3) → `cg1_chunk` | CG1 (W → R), STATE_INP back |
| `y_inp_ready` (`tmem`) | `cg1_chunk` → `mma` | Y (W → R); CG1 back in state chunks |
| `u_acc_ready` (`tmem`) | `mma` (commit after GEMM 5) → `cg1_chunk` | CG1 (W → R), Y back |
| `decay_u_ready` (`tmem`) | `cg1_chunk` → `mma` | DECAY_U (W → R), STATE, CG1 back |
| `state_acc_ready` (`tmem`) | `mma` (commit after GEMM 7; the empty commit before chunk 0 hands nothing) → `cg1_chunk` of the next chunk, or `store_final_state` | STATE, DECAY_U back |
| `ckpt_ready`, `ckpt_done` | `cg1_chunk` (state or zero tile; one elected lane per warp, 4 arrivals) → `store_chunk` (32 arrivals after `wait_group.read`); init give | checkpoint staging |
| launch | | everything below |

TMEM a role keeps between its items goes back to the launch at the end of the item and is taken again by the same
threads at the start of the next: CG1 keeps STATE_INP and Y between chunks, and STATE and DECAY_U between rows
(from `state_acc_ready` after the last chunk to `decay_u_ready` of the next row's first chunk); the MMA warp keeps CG1
between chunks (from `decay_u_ready` to GEMM 3 or 5 of the next chunk). A CG1 thread reads and writes its warp's 32
lanes; its takes and gives name its warp's quadrant.

Inside `kk_pair` the two warps of a pair half wait for their own stage only (`CG0_ACC_READY`, `T_INV_DONE`); every
warp then writes both inverse tiles, ordered by the inverse's `bar.sync 2`, as in the source.

Global memory: the K and V boxes (R, through the row's descriptor) and the descriptor images (R) are taken by the load
tasks and kept (the copies read them after the issue); gate and beta rows (R) likewise by the producers; the
checkpoint boxes (W) by the store tasks, kept (the bulk stores run until the launch ends); the initial state (R) and
final state (W) of the row's (sequence, head) by the CG1 tasks that read or store them, kept. The prologue's tasks
keep the work rows, work count, scheduler cells and descriptor slots they write; the main launch reads them (Residual
for the work rows, count and ticket; R through the descriptors).

Checks of decomposition.md §1.3: as the prefill's. Every task is a role's item; every link is one source barrier and
every take/give stands at the source's wait/arrive/commit; ids are the source's stages.

## Differences from the original

The links spell the source's own waits (`try_wait.parity.acquire.cta` with the 10^7 hint), arrives
(`mbarrier.arrive.shared.b64` without a count), `arrive.expect_tx`, predicated commits and
`cp.async.mbarrier.arrive.noinc` (spelled `.shared::cta`). The barrier words and the TMEM mailbox are named through
shared views at the source's byte offsets (no instruction). The work-row, gate, beta, state and box pieces are
marker-only. Numbering follows the prefill's plan; changes the prefill has but this kernel does not (its A-tile and
QSTATE sites) are absent.

1. **TMEM fences after a wait** (defect). `tcgen05.fence::after_thread_sync` after every wait that observes a
   `tcgen05.commit` or another thread's `tcgen05.ld/st` (after the Tensor Memory links' takes): CG0 after `CG0_ACC_READY`;
   CG1 after `STATE_ACC_READY`, `K_STATE_READY`, `U_ACC_READY`; the MMA warp after `CG0_ACC_DONE`,
   `STATE_INP_READY`, `Y_INP_READY`, `DECAY_U_READY`. PTX 9.7.17.6.4.2: "As tcgen05.ld is an asynchronous operation,
   the instruction tcgen05.fence::after_thread_sync is needed"; 9.7.17.6.4.4 the same after waiting a peer's
   `tcgen05.ld`.
2. **CG0's accumulator release** (defect). The KK warps `tcgen05.wait::ld` (the source has it) and then arrive
   `CG0_ACC_DONE` without `tcgen05.fence::before_thread_sync`. Repaired: the fence between the wait and the arrive.
   9.7.17.6.4.4: `tcgen05.ld; tcgen05.wait::ld; tcgen05.fence::before_thread_sync` precede the synchronization.
3. **CG1's TMEM releases** (defect). `tcgen05.fence::before_thread_sync` before the `STATE_INP_READY`,
   `Y_INP_READY`, `DECAY_U_READY` and `TMEM_DONE` arrives; `tcgen05.wait::ld` before `Y_INP_READY` (the K·S loads,
   whose columns GEMM 5 rewrites) and `DECAY_U_READY` (the U loads, rewritten by the next GEMM 3/5); `wait::ld;
   fence::before_thread_sync` after the final-state loads (STATE is rewritten by the next row's GEMM 7 and freed after
   `TMEM_DONE`). Same sections as 2.
4. **Proxy fences** (defect). GEMM 5 reads the T_inv tile through the async proxy (`tcgen05.mma`, PTX 9.7.17.6.5);
   CG0's KK warps rewrite it with `stmatrix` after `T_INV_DONE`. CG1 reads V with `ldmatrix`, and the next TMA load
   rewrites the stage after `V_DONE`. 9.7.9.26.2: "Accessing the same memory location across multiple proxies needs a
   cross-proxy fence". Repaired: `fence.proxy.async.shared::cta` in CG1 before its `Y_INP_READY` arrive (the
   prefill's placement: no memory access of the lane pending). The T_inv tile is kept as in the original: the checker
   does not report a generic write after an async-proxy read.
5. (The prefill's fence before CG1's end-of-chunk return to the launch is not needed: CG1 loads none of the TMEM it
   keeps between chunks, STATE_INP and Y.)
6. **Port difference: `STATE_SCALE_DONE` generations**, as the prefill's change 6: CG1 waits the previous generation
   after each `STATE_ACC_READY` wait.
7. **Scheduler slot release** (defect, prefill change 7): `__syncwarp()` before the elected `SCHED_DONE` arrive.
8. **`STATE_ACC_READY` two phases ahead** (defect, prefill change 8): with an initial state the MMA warp waits the last
   `STATE_SCALE_DONE` generation of the previous row before the row's empty commit.
9. **Checkpoint staging release** (defect, prefill change 9): `__syncwarp()` before the elected `CKPT_READY` arrive
   (zero tile and state tile).
10. **Checkpoint store issuer** (defect, new). The epilogue's 32 lanes each issue both checkpoint bulk stores through
    the sequence's descriptor; only the elected lane executed `fence.proxy.tensormap::generic.acquire`. PTX 8.9.4:
    the tensormap proxy "is not acquired from generic-proxy at CUDA Kernel start and must therefore be acquired
    explicitly using fence.proxy.tensormap::generic.acquire"; the descriptors are written by the prologue launch. The
    32 copies also write the same bytes, unordered. Repaired: the stores are predicated on the elected lane (the
    prefill source's own spelling, `pred=elect`); every lane still commits, waits and arrives.

## Frontiers

Each frontier is an entry configuration of the original (`get_kernel`'s config: lengths, heads, `num_sms`, the
options; `sm_100a`). The main kernel is persistent: `min(num_sms, rows)` CTAs walk the rows by `tile += grid` or the
dynamic ticket. Rings: K (4 stages; 3 with checkpoints), gate, beta, T_inv (3), V (2), CG0 accumulators (2), the
ticket slots (2); one-stage TMEM handoffs and checkpoint staging. A one-CTA frontier gives every ring at least
2 x stages + 1 uses.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 every ring and TMEM handoff reused across chunks and rows (16 chunks, 4 rows on one CTA, no checkpoints: the 4-stage K ring) | `ring_wrap_one_cta` | small | changes 1-4 (`u_acc_take_no_fence`, `decay_u_take_no_fence`, `kk_no_release_fence`, `y_inp_no_load_wait`, `y_inp_no_fence`, `final_state_no_load_wait`, `v_no_proxy_fence`), `scale_no_generation_wait` (change 6); `no_take_kq_ready` (TMA), `no_take_kq_done` (commit-freed stage), `no_take_v_done` (thread-freed stage), `no_take_gate_ready` (thread-filled stage), `no_take_cg0_acc_ready` (commit into TMEM), `no_take_cg0_acc_done` (TMEM handed back), `no_give_kq_ready` (TMA arming), `no_give_kq_done` (commit), `no_give_v_done` (arrivals), `no_give_beta_ready` (cp.async arrive); `no_inverse_last_barrier` (named barrier), `no_tinv_publish_fence` (proxy fence), `no_kk_load_wait` (wait::ld), `no_state_inp_store_wait` (wait::st) |
| S2 rows of no chunks (CG1 copies the state; every other role skips), one-token rows | `dynamic_init_one_cta`, `over_capacity_direct` (64 empty rows), the `CONFIGS` with `(63, 0, 129, 1)` | small | `empty_row_final_state_short` |
| S3 tails (1-token last chunk, 63/129/257/321 tokens), split rows' second half (recomputed chunks, no checkpoint 0), the last row's teardown | `ring_wrap_one_cta`, `split_ckpt64_static`, `split_ckpt128_dynamic` | small | `tmem_done_no_fence` (change 3) |
| S4 the dynamic ticket across CTAs; the prologue's descriptors and work rows read by the main launch | `pairwise_00`, `split_ckpt128_dynamic` (two CTAs); every frontier | small | `sched_no_warp_sync` (change 7), `no_kv_tensormap_acquire`, `ckpt_store_all_lanes` (change 10: the unacquired checkpoint descriptor) |
| S5 initial state (seed, the empty `STATE_ACC_READY` commit over several rows) | `dynamic_init_one_cta`, `pairwise_00` | small | `empty_commit_no_wait` (change 8), `scale_no_generation_wait` |
| S5 checkpoints (cadence 64/128/192; the zero checkpoint of a first half without initial state) | `pairwise_00`, `split_ckpt64_static` | small | `ckpt_no_warp_sync`, `zero_ckpt_no_warp_sync` (change 9), `ckpt_store_all_lanes` (change 10), `no_ckpt_staging_fence`, `no_zero_ckpt_staging_fence`, `no_take_ckpt_ready`, `no_take_ckpt_done`, `no_ckpt_read_wait` (bulk `wait_group.read`) |
| S5 the prologue: staged rows sorted across warps; over 4096 rows written in order; host-ordered rows (`run_order=False`) | `sort_64_rows`, `over_capacity_direct`, `pairwise_11` | small | `no_sort_barrier` |
| S5 the other synchronization parameters pairwise (initial/final state, cadence, beta path, dynamic, staged and host-ordered rows, split, one or several CTAs) | 8 of the 14 `CONFIGS` (`covering` over those parameters, with the cases above) | small | |
| S6 the dynamic ticket on one CTA: all 8 rows (2 empty) and 18 chunks, the two-slot ticket ring reused | `dynamic_init_one_cta` | small | `sched_no_done_wait`, `sched_no_warp_sync`, `no_take_kq_done` |
| S7 the benchmark rows' per-CTA work on fewer CTAs (dynamic, 64-token checkpoints): `perf_b4_s2048` (two rows of 32 chunks a CTA) without and with state, `perf_b1_s8192` (128 chunks a CTA) | `large_b4_s2048_h8_16cta_nostate`, `large_b4_s2048_h8_16cta_state`, `large_b1_s8192_h4_4cta_nostate` (24-38 s recorded) | large | |
| pressure | `pressure_perf_b4_s2048_h64_nostate`, `pressure_perf_b4_s2048_h64_state` (148 CTAs, 256 rows; est. 200 s: the large rows x 8). Not `perf_b1_s8192`: its per-CTA work is `large_b1_s8192_h4_4cta_nostate`'s, at 64 CTAs est. 610 s | pressure | |
| PDL | none: no `griddepcontrol` | | |
| `sm_110a` specialization (`uniform_generated_order`, 32-bit barrier addresses) | none: the frontiers are `sm_100a` (Known gaps) | unreachable | |

- Small: the `CONFIGS` frontiers are those `covering` picks over the synchronization parameters, with the
  constructed cases covered: 8 of 14. Removed `pairwise_03`, `pairwise_04`, `pairwise_06`, `pairwise_10`,
  `pairwise_12`, `pairwise_13` (their synchronization parameters and pairs are taken; the rest of their values are
  dtypes, gate modes, GQA ratios).
- Replaced `ring_wrap_init_one_cta` (static, initial state, one CTA) by `dynamic_init_one_cta` (S6: no frontier put
  the dynamic ticket on one CTA; it also takes the initial state over several rows and empty rows, S2).
- Added `pressure` (was none).
- `gpu_only`: the `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value of every
  parameter and every pair of values of the dtypes, `cu_dtype`, the state, checkpoint, gate, beta, scheduler, order
  and split options (`covering`): `pairwise_03`, `pairwise_06`, `pairwise_13` (was none).
- Controls 73 -> 38. Added `sched_no_done_wait` (S6), `empty_row_final_state_short` (S2). Removed by class: the 40
  link controls but 12 (above): takes of a TMA-filled stage `v_ready` (`no_take_kq_ready`); of a commit-freed stage
  `t_inv_done` (`no_take_kq_done`); of a thread-freed stage `gate_done`, `beta_done` (`no_take_v_done`); of a
  thread-filled stage `beta_ready`, `t_inv_ready` (`no_take_gate_ready`); of TMEM a commit fills `k_state_ready`,
  `u_acc_ready`, `state_acc_ready` (`no_take_cg0_acc_ready`); of TMEM threads hand back `state_inp_ready`,
  `y_inp_ready`, `decay_u_ready` (`no_take_cg0_acc_done`); every other give: TMA (`no_give_kq_ready`), commits
  (`no_give_kq_done`), arrivals (`no_give_v_done`). The original's own: `no_y_store_wait`, `no_decay_u_store_wait`
  (`no_state_inp_store_wait`), `no_ckpt_tensormap_acquire` (`no_kv_tensormap_acquire`), `no_key_barrier`
  (`no_sort_barrier`: the prologue's CTA barriers).
- Repair controls: one per (situation, mechanism) of each change. Change 1: after a commit's wait
  `u_acc_take_no_fence` (for `cg0_acc_ready_take_no_fence`), after threads' TMEM release `decay_u_take_no_fence` (for
  `cg0_acc_done_take_no_fence`). Change 2: `kk_no_release_fence`. Change 3: `y_inp_no_fence` (for
  `state_inp_no_fence`, `decay_u_no_fence`), `y_inp_no_load_wait` (for `decay_u_no_load_wait`), the row end
  `final_state_no_load_wait`, the teardown `tmem_done_no_fence`. Change 4: `v_no_proxy_fence`. Changes 6-10: `scale_no_generation_wait`, `sched_no_warp_sync`, `empty_commit_no_wait`,
  `ckpt_no_warp_sync`, `zero_ckpt_no_warp_sync`, `ckpt_store_all_lanes`.
- Cost: `perf_b4_s{2048,4096,8192}_h64_nostate`'s per-CTA work on 16 CTAs. Timed: the 18 `BENCH_CONFIGS`.

## Known gaps

- **Upstream checkers, one launch at a time**, as the prefill's: the main kernel on the prologue's work rows
  (captured from MK) and per-sequence descriptors encoded on the host as the prologue's `tensormap.replace` writes
  them.
- **Unloaded member box.** The fused KK's M=128 operand reads the stage's other member box, which this chunk's TMA
  did not write (stale or never-written shared memory; the accumulator rows it produces are never read). Upstream
  Synccheck asks for review of the uninitialized read on the erased program; PTX does not call it an error.
- **Controls MK accepts.** Removing the inverse's first `bar.sync 2` is clean: each warp's diagonal inversion reads
  only the rows its own KK stores wrote, and the other half writes a tile only after the second barrier.
- The sm_110a specialization (`uniform_generated_order`, the 32-bit barrier address in waits) is not built.
