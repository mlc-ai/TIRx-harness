# cuDNN SM100 GDN FP16/BF16 prefill port plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/linear_attention/gdn_prefill_f16.py"
sha256 = "f359fe5f05afb0a80dd03b9996d2f3007d9e7dfb037424f3c85c07bfaeef1a9a"
```

The original imports one helper module of the same revision, host code only (the cuDNN reference launch's work rows
and device): `tirx_kernels/ported/cudnn/linear_attention/_frost.py`, sha256
`b2991100e3fdd78fd701b54f4d6d61ec33e4865ccc4def1f08c6760d9692212a`. No device code comes from it, so it is not
copied; `original.py` imports it from the installed package of the pinned revision.

The legacy port (since removed) annotated the PyPI 0.1.2.post1 copy with the retired Tile/boundary
API. After the API renames (`txl.If`/`Then`/`While` to `if_`/`then_`/`while_`, `gptr` to `Tensor`, value-first
`reinterpret`, `device_entry` with `backend_config`) the kernel bodies are equal. Its program is not migrated: it
added no repairs and its markers do not exist in the current API. This port starts from the current source.

## Kernel

Chunked Gated DeltaNet prefill over 64-token chunks, 128-wide keys and values, as two ordered launches.

**Prologue** (one CTA, 32 warps). Warps 0-4's elected lanes load the host-encoded base TensorMap images (Q, K, V, O,
and with checkpoints the checkpoint map). Thread 0 resets the dynamic-scheduler ticket. The work table: with
`order_generate` the rows `(batch, head, 0, chunks, 0, chunks, begin, end)` are generated in place and the count is
written; otherwise the staged rows are copied. At most 4096 rows are ordered longest first by a shared bitonic
network (`__syncthreads` after each pass; a min/max reduction skips the sort when every key is equal); more rows are
written in order. Warps 0-3 (4 with checkpoints) then write one descriptor per sequence into the workspace (the base
image, `tensormap.replace` of the address and the outer dimension) and `fence.proxy.tensormap::generic.release.gpu`.

**Main** (12 warps, `min(num_sms, rows)` persistent CTAs, 232448 bytes of shared memory, 512 TMEM columns). A work
row is a (sequence, head) or a split half of one (`split`: the second half recomputes chunks `cstart .. wstart` and
stores only `wstart .. wend`). The next row comes from `tile += grid` or the dynamic ticket (warp 9's `atom.add`,
broadcast through the two-slot `SCHED` ring). Roles:

| Warps | Role | Per chunk (or per pair of chunks) |
|---|---|---|
| 9 | TMA | `KQ_DONE`, then K and Q of the chunk (4 boxes, member-dependent order) to a KQ stage (`KQ_READY`, armed with `arrive.expect_tx`); one chunk later `V_DONE`, then V (`V_READY`) |
| 8 | gate/beta | per chunk the gate prefix scan (`GATE_DONE` → cumsumlog and cumprod stage → 32 arrivals on `GATE_READY`), then beta (`BETA_DONE` → in-register sigmoid and 32 arrivals, or per-lane `cp.async` and `cp.async.mbarrier.arrive.noinc`) |
| 10 | MMA | per chunk the fused KK/QK of chunk `c + 2` into a CG0 accumulator stage (`CG0_ACC_DONE`, `KQ_READY`; commit `CG0_ACC_READY`) and GEMMs 3-7 of chunk `c` (below); allocates and frees TMEM |
| 0-3 | CG0 | per pair of chunks: gates, betas, the KK epilogue into two inverse tiles, the four-level pair inverse (`bar.sync 2, 128`), beta scaling (`T_INV_READY`, `BETA_DONE`), the causal A epilogue (`CG0_ACC_DONE`, `A_DONE`, `A_READY`) |
| 4-7 | CG1 | per chunk: state restage and rescale, checkpoint staging, Y, Q·S scaling, U and decayed U, the O epilogue into the staging tile |
| 11 | epilogue | per chunk the O store (two 3-D boxes) and the checkpoint store (two 4-D boxes) through the per-sequence descriptors; `wait_group.read` then `O_STG_DONE` / `CKPT_DONE` |

GEMMs of chunk `c` (single elected issuer, each `tcgen05.mma` chain committed to the barriers listed):

| GEMM | Waits | A (TMEM) × B (shared) → D (TMEM) | Commits |
|---|---|---|---|
| 3 (state) | `STATE_INP_READY` | STATE_INP × K → CG1 | `K_STATE_READY` |
| 4 (state) | — | STATE_INP × Q → QSTATE | `O_ACC_READY` |
| 5 | `T_INV_READY`, `Y_INP_READY` | YU (Y) × T_inv → CG1 | `U_ACC_READY`, `T_INV_DONE` |
| 6 | `A_READY`, (state) `O_SCALE_DONE`, `U_INP_READY` | YU (U) × A → QSTATE (accumulate with state) | `A_DONE`, `O_FINAL_READY` |
| 7 | `DECAY_U_READY` | DECAY_U × K^T → STATE (accumulate with state) | `STATE_ACC_READY`, `KQ_DONE` |

"State" chunks are every chunk with `use_initial_state`, otherwise every chunk but the first of a row. With
`use_initial_state` the MMA warp commits an empty `STATE_ACC_READY` before chunk 0 and CG1 seeds STATE first.

TMEM columns: STATE 0-127, QSTATE 128-191, STATE_INP 192-255, CG0 256-383 (two stages), CG1 384-447, YU 448-479,
DECAY_U 480-511. Shared memory: barriers 0-479, the TMEM mailbox 480, the ticket ring 496, cumsumlog / cumprod /
beta rings (3 stages of 64 floats) at 512 / 1280 / 2048, the O staging tile 3072 (16 KB), the checkpoint staging
19456 (32 KB, checkpoint builds), then the KQ ring (4 stages of 32 KB, 3 with checkpoints), T_inv and A rings
(3 × 8 KB) and the V ring (2 × 16 KB).

## Synchronization of the original

| Construct | Class |
|---|---|
| prologue `__syncthreads` (min/max cells, each bitonic pass) | internal to `order_work` |
| prologue descriptor writes, `tensormap.replace`, `fence.proxy.tensormap::generic.release.gpu` | `publish_descriptors`; the next launch reads the images |
| main barrier inits, `fence.mbarrier_init`, `__syncthreads`, `work_count` load | Residual (setup) |
| TMEM alloc, `bar.sync 1, 288`, mailbox loads; `TMEM_DONE`, relinquish, dealloc | Residual (setup, teardown) |
| work-row loads, `tile += grid`, `SCHED_READY` / `SCHED_DONE`, the ticket `atom.add` and slot | Residual (scheduler) |
| `fence.proxy.tensormap::generic.acquire.gpu` per row (TMA, epilogue) | Residual: before the row's load and store tasks, in the issuing lane |
| producers' final drains (`KQ_DONE`, `V_DONE`, `GATE_DONE`, `BETA_DONE`, `T_INV_DONE`, `A_DONE`, `O_STG_DONE`, `CKPT_DONE`) | Residual lifecycle waits |
| `STATE_SCALE_DONE` | a link with no bytes: CG1's 128 threads give in `cg1_chunk` and `store_final_state`; the next `cg1_chunk`, `store_final_state` or `seed_state`, and the MMA warp (change 8), take (change 6) |
| `bar.sync 2, 128` (CG0 inverse), `bar.sync 4, 128` (CG1 seed), shuffles, `mma.sync`, `ldmatrix`/`stmatrix` | internal to the CG0 / CG1 task |
| every other mbarrier | a link (below) |
| bulk commit / `wait_group.read` (epilogue) | internal to the store task: the wait precedes the give of the staging tile |

## Decomposition

Tasks (item `(tile, chunk)` unless stated; `tile` is the work-row index):

| Task | Role | Instance |
|---|---|---|
| `publish_descriptors` | prologue warp `a` (0-4), elected lane | item `a`; entered twice: the template load, then the publication |
| `order_work` | prologue, all threads | item 0: scheduler reset, work count, ordering, work rows |
| `load_kq`, `load_v` | TMA warp | per chunk |
| `produce_gate`, `produce_beta` | gate/beta warp | per chunk |
| `kkqk_pair` | CG0 | `(tile, pair)` |
| `mma` | MMA warp | per chunk; entered for the fused KK/QK of the chunk (two chunks earlier) and for its GEMMs 3-5 and 6-7 (the fused KK/QK of chunk `c + 2` runs between or before them, as the source orders it) |
| `seed_state` | CG1 | `tile` (`use_initial_state`) |
| `cg1_chunk` | CG1 | per chunk |
| `store_final_state` | CG1 | `tile`, after the chunks |
| `copy_final_state` | CG1 | `tile`, a row of no chunks |
| `store_chunk` | epilogue | per chunk: the O store and the checkpoint store after it |
| `store_initial_checkpoint` | epilogue | `tile` (`wstart == 0`, checkpoints) |

Links (every one `Mbarrier` on the source's barrier word, `wait_hint` = the source's 10^7 ticks; id = stage,
takes at the source's `(stage, phase)`):

| Link | Giver → taker | Memory |
|---|---|---|
| `kq_ready` | `load_kq` (arming give with `tx` at the `arrive.expect_tx`, payload give after the 4 copies) → `mma` (fused entry) | KQ stage W → R |
| `kq_done` | `mma` (commit after GEMM 7) → `load_kq`; init gives | KQ stage |
| `v_ready`, `v_done` | `load_v` → `cg1_chunk` (128 arrivals) → `load_v`; init gives | V stage |
| `gate_ready`, `gate_done` | `produce_gate` (32 arrivals) → `kkqk_pair` (cumsumlog R) and `cg1_chunk` (both arrays R) → 256 arrivals; init gives | gate stage |
| `beta_ready`, `beta_done` | `produce_beta` (32 arrivals, or `cp_async`) → `kkqk_pair` → 128 arrivals; init gives | beta stage |
| `cg0_acc_ready` (`tmem`) | `mma` fused (commit) → `kkqk_pair`, taken by the KK warps of the stage | CG0 stage (TMEM) |
| `cg0_acc_done` (`tmem`) | `kkqk_pair`, the A warps of the stage (64 arrivals) → `mma` fused; init gives | CG0 stage |
| `t_inv_ready`, `t_inv_done` | `kkqk_pair` (128 arrivals) → `mma` (commit after GEMM 5); init gives | T_inv stage |
| `a_ready`, `a_done` | `kkqk_pair`, the stage's two warps (64 arrivals) → `mma` (commit after GEMM 6); init gives | A stage |
| `state_inp_ready` (`tmem`) | `cg1_chunk` → `mma` | STATE_INP (W → R), QSTATE |
| `k_state_ready` (`tmem`) | `mma` (commit after GEMM 3) → `cg1_chunk` | CG1 (W → R) |
| `o_acc_ready` (`tmem`) | `mma` (commit after GEMM 4) → `cg1_chunk` | QSTATE, STATE_INP back |
| `y_inp_ready` (`tmem`) | `cg1_chunk` → `mma` | YU (W → R); CG1 back in state chunks; QSTATE in the first chunk of a row without state |
| `o_scale_done` (`tmem`) | `cg1_chunk` → `mma` | QSTATE |
| `u_acc_ready` (`tmem`) | `mma` (commit after GEMM 5) → `cg1_chunk` | CG1 (W → R), YU back |
| `u_inp_ready` (`tmem`) | `cg1_chunk` → `mma` | YU (W → R), CG1 back |
| `decay_u_ready` (`tmem`) | `cg1_chunk` → `mma` | DECAY_U (W → R), STATE |
| `o_final_ready` (`tmem`) | `mma` (commit after GEMM 6) → `cg1_chunk` | QSTATE, YU back |
| `state_acc_ready` (`tmem`) | `mma` (commit after GEMM 7; the empty commit before chunk 0 hands nothing) → `cg1_chunk` of the next chunk, or `store_final_state` | STATE, DECAY_U back |
| `o_stg_ready`, `o_stg_done` | `cg1_chunk` (128 arrivals) → `store_chunk` (32 arrivals after `wait_group.read`); init give | O staging tile |
| `ckpt_ready`, `ckpt_done` | `cg1_chunk` / its zero fill (one elected lane per warp, 4 arrivals) → `store_chunk` / `store_initial_checkpoint` (32 arrivals); init give | checkpoint staging |
| launch | | everything below |

TMEM a role keeps between its items goes back to the launch at the end of the item and is taken again by the same
threads at the start of the next: CG1 keeps STATE_INP, YU and QSTATE between chunks, and STATE and DECAY_U between
rows (from `state_acc_ready` after the last chunk to `decay_u_ready` of the next row's first chunk); the MMA warp
keeps CG1 between chunks (from `u_inp_ready` to GEMM 3 or 5 of the next chunk). Their first take is the launch's.
A CG1 thread reads and writes its warp's 32 lanes; takes and gives name all 128 lanes of a region, every thread of
the role taking and giving them (the barrier's count joins the gives).

Inside `kkqk_pair` the two warps of a pair half wait for their own stage only (the KK warps of an accumulator stage
wait `CG0_ACC_READY`, the other half then loads the same stage for the A epilogue; the KK warps wait `T_INV_DONE`,
every warp then writes both inverse tiles); the inverse's `bar.sync 2` orders the halves, as in the source.

Global memory: the Q, K, V boxes (R, through the row's descriptor) and the descriptor images (R) are taken by the
load tasks and kept (the copies read them after the issue); gate and beta rows (R) likewise by the producers; the
output and checkpoint boxes (W) by the store tasks, kept (the bulk stores run until the launch ends); the initial
state (R) and final state (W) of the row's (sequence, head) by the CG1 tasks that read or store them, kept. The
prologue's tasks keep the work rows, work count, scheduler word and descriptor slots they write; the main launch
reads them (Residual for the work rows, count and ticket; R through the descriptors).

Checks of decomposition.md §1.3: every task is a role's item (a chunk, a pair, a row); every link is one source
barrier and every take/give stands at the source's wait/arrive/commit; ids are the source's stages. Merging CG1's
chunk task with the MMA's would remove the TMEM handoffs the source synchronizes; splitting the CG0 pair task at the
inverse's named barriers would add handoffs between warps of one collective computation.

## Differences from the original

The links spell the source's own waits (`try_wait.parity.acquire.cta` with the 10^7 hint), arrives
(`mbarrier.arrive.shared.b64` without a count), `arrive.expect_tx`, predicated commits and
`cp.async.mbarrier.arrive.noinc` (spelled `.shared::cta`). The barrier words and the TMEM mailbox are named through
shared views at the source's byte offsets (no instruction). The work-row, gate, beta, state and box pieces are
marker-only. Changes 1-4 and 7-9 repair defects of the original (frontier.py `defects`); 5 and 6
are port differences (MK only, no PTX requirement).

1. **TMEM fences after a wait.** Every wait that observes a `tcgen05.commit` or another thread's `tcgen05.ld/st` is
   followed by `tcgen05.fence::after_thread_sync` (after the Tensor Memory links' takes): CG0 after `CG0_ACC_READY`; CG1
   after `STATE_ACC_READY`, `K_STATE_READY`, `O_ACC_READY`, `U_ACC_READY`, `O_FINAL_READY`; the MMA warp after
   `CG0_ACC_DONE`, `STATE_INP_READY`, `Y_INP_READY`, `O_SCALE_DONE`, `U_INP_READY`, `DECAY_U_READY`. PTX ISA
   9.7.17.6.4.2 (`mbarrier.try_wait` then `tcgen05.ld` of the MMA's result): "As tcgen05.ld is an asynchronous
   operation, the instruction tcgen05.fence::after_thread_sync is needed"; 9.7.17.6.4.4 the same after waiting a
   peer's `tcgen05.ld`. The source has none.
2. **CG0's accumulator stage across the pair halves.** The two warps of one half wait `CG0_ACC_READY` of a stage and
   load its upper or lower 64 lanes (KK); the other half loads the rest (A) after the inverse's `bar.sync 2` and
   alone arrives `CG0_ACC_DONE`. Repaired: the KK warps `tcgen05.wait::ld; tcgen05.fence::before_thread_sync` after
   their KK stores (before the barriers), the A warps `tcgen05.fence::after_thread_sync` before their loads and
   `tcgen05.fence::before_thread_sync` after their `wait::ld`, before the arrive. 9.7.17.6.4.4: "the producer
   threads that issue the asynchronous tcgen05 instructions must explicitly wait for the instructions' completion
   before synchronizing with the consumer threads" (`tcgen05.ld; tcgen05.wait::ld;
   tcgen05.fence::before_thread_sync` before the synchronization, `tcgen05.fence::after_thread_sync` after it);
   9.7.17.6.4.5: a register dependency does not order the load's access, "tcgen05.wait::ld must be used". The KK
   loads were never waited before the stage is released.
3. **CG1's TMEM releases.** `tcgen05.fence::before_thread_sync` before the `STATE_INP_READY`, `Y_INP_READY`,
   `O_SCALE_DONE`, `U_INP_READY`, `DECAY_U_READY` and `TMEM_DONE` arrives; `tcgen05.wait::ld` before `Y_INP_READY`
   (the K·S loads, whose columns GEMM 5 rewrites) and `U_INP_READY` (the U loads, rewritten by the next GEMM 3/5),
   and `wait::ld; fence::before_thread_sync` after the final-state loads (STATE is rewritten by the next row's GEMM 7
   and freed after `TMEM_DONE`, which also relays to the deallocating MMA warp the completion of its last commits
   that CG1 observed). Same sections as 2.
4. **Proxy fences.** GEMM 5 and GEMM 6 read the T_inv and A tiles through the async proxy (`tcgen05.mma`, PTX
   9.7.17.6.5); CG0 rewrites them with `stmatrix` after `T_INV_DONE` / `A_DONE`. CG1 reads V with `ldmatrix`, and the
   next TMA load rewrites the stage after `V_DONE`. 9.7.9.26.2: "Accessing the same memory location across multiple
   proxies needs a cross-proxy fence". Repaired: `fence.proxy.async.shared::cta` in CG1 between its V reads and its
   `V_DONE` arrive: before the `Y_INP_READY` arrive, where the lane has no memory access pending (`MEMBAR.ALL.CTA` +
   `FENCE.VIEW.ASYNC.S`; right before `V_DONE` it cost 1.5-2% on the h64 rows without state). The T_inv and A tiles
   are kept as in the original: the checker does not report a generic write after an async-proxy read.
5. **Port difference: TMEM returned to the launch.** CG1 keeps STATE_INP, YU and QSTATE between chunks (and STATE,
   DECAY_U between rows); each warp returns its quadrant to the launch at the end of a chunk and takes it again
   (no CG1 join exists there). A `tcgen05.fence::before_thread_sync` before that return carries the lanes' completed
   QSTATE loads to the next chunk's give.
6. **Port difference: `STATE_SCALE_DONE` generations.** CG1 arrives on this CG1-only barrier once per state chunk and
   once per row and waits on it only before an initial-state seed. MK's generation rule (impl-contracts M-gen) and
   upstream Synccheck (`mbarrier_arrive_before_consumption`) require a wait consuming generation g before any arrive
   of g+1; PTX does not. CG1 waits the previous generation after each `STATE_ACC_READY` wait (after the state
   loads' issue, and after the row): every arrive follows one, and the generation is complete there (the MMA warp's
   commit CG1 just observed followed every CG1 thread's previous arrive), so the parity is `state_ps`'s. Placed
   before the arrive it cost 1.5-2% on the h64 rows with state; waited by the MMA warp before GEMM 7 (on its chain),
   4.6%.
7. **Scheduler slot release** (dynamic scheduler). Each consumer warp reads the ticket slot with every lane and its
   elected lane arrives `SCHED_DONE`; the TMA warp rewrites the slot two tickets later. `elect.sync` (9.7.14.15)
   orders no memory; `bar.warp.sync` (9.7.14.2) "also guarantee[s] memory ordering among threads participating in
   barrier". Without it the other lanes' reads are not ordered before the rewrite: a data race (memory model,
   conflicting accesses not in causality order). Repaired: `__syncwarp()` before the elected arrive.
8. **`STATE_ACC_READY` two phases ahead** (initial state, several rows on a CTA). The MMA warp commits the last GEMM 7
   of row r and, at row r+1's first chunk, an empty commit; nothing orders the second after CG1's wait for the
   first, so both phases can complete before CG1 waits with the parity of the first. 9.7.14.16.19
   (`mbarrier.try_wait`): "The test_wait and try_wait operations are valid only for: the current incomplete phase
   ... the immediately preceding phase". CG1 would then wait the row's own GEMM 7, which needs CG1: a hang.
   Repaired: before the empty commit the MMA warp waits the last `STATE_SCALE_DONE` generation of the previous row
   (CG1's arrive after its `STATE_ACC_READY` wait; already complete in the common schedule).
9. **Checkpoint staging release.** Every CG1 lane writes the checkpoint tile and fences; one elected lane per warp
   arrives `CKPT_READY` (count 4), with no warp join: the other lanes' writes are not ordered before the epilogue's
   TMA read (7's PTX text). Upstream Racecheck reports it on the original. Repaired: `__syncwarp()` before the
   elected arrive (both the zero tile and the state tile).

## Frontiers

Each frontier is an entry configuration of the original (`get_kernel`'s config: lengths, heads, `num_sms`, the
options). The main kernel is persistent: `min(num_sms, rows)` CTAs walk the rows by `tile += grid` or the dynamic
ticket. Rings: KQ (4 stages; 3 with checkpoints), gate, beta, T_inv, A (3), V (2), CG0 accumulators (2), the ticket
slots (2); one-stage TMEM handoffs, O and checkpoint staging. A one-CTA frontier gives every ring at least
2 x stages + 1 uses.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 every ring and TMEM handoff reused across chunks and rows (16 chunks, 4 rows on one CTA) | `ring_wrap_one_cta` | small | changes 1-5 (`o_final_take_no_fence`, `decay_u_take_no_fence`, `kk_no_load_wait`, `kk_no_release_fence`, `a_no_acquire_fence`, `a_no_release_fence`, `y_inp_no_load_wait`, `y_inp_no_fence`, `final_state_no_load_wait`, `v_no_proxy_fence`, `chunk_return_no_fence`), `scale_no_generation_wait` (change 6); `no_take_kq_ready` (TMA), `no_take_kq_done` (commit-freed stage), `no_take_v_done` (thread-freed stage), `no_take_gate_ready` (thread-filled stage), `no_take_cg0_acc_ready` (commit into TMEM), `no_take_cg0_acc_done` (TMEM handed back), `no_give_kq_ready` (TMA arming), `no_give_kq_done` (commit), `no_give_v_done` (arrivals), `no_give_beta_ready` (cp.async arrive); `no_inverse_first_barrier` (named barrier), `no_tinv_publish_fence` (proxy fence), `no_a_load_wait` (wait::ld), `no_state_inp_store_wait` (wait::st), `no_output_read_wait` (bulk `wait_group.read`) |
| S2 rows of no chunks (CG1 copies the state; every other role skips), one-token rows | `dynamic_init_one_cta`, `over_capacity_direct` (64 empty rows), the `CONFIGS` with `(63, 0, 129, 1)` | small | `empty_row_final_state_short` |
| S3 tails (1-token last chunk, 63/129/257/321 tokens), split rows' second half (recomputed chunks, no checkpoint 0), the last row's teardown | `ring_wrap_one_cta`, `split_ckpt64_static`, `split_ckpt128_dynamic` | small | `output_box_unclipped`, `tmem_done_no_fence` (change 3) |
| S4 the dynamic ticket across CTAs; the prologue's descriptors and work rows read by the main launch | `pairwise_00`, `split_ckpt128_dynamic` (two CTAs); every frontier | small | `sched_no_warp_sync` (change 7), `no_kqv_tensormap_acquire` |
| S5 initial state (seed, the empty `STATE_ACC_READY` commit over several rows) | `dynamic_init_one_cta`, `pairwise_00` | small | `empty_commit_no_wait` (change 8), `scale_no_generation_wait` |
| S5 checkpoints (cadence 64/128/192; the zero checkpoint of a first half without initial state) | `pairwise_00`, `split_ckpt64_static` | small | `ckpt_no_warp_sync`, `zero_ckpt_no_warp_sync` (change 9), `no_ckpt_staging_fence`, `no_take_ckpt_ready`, `no_take_ckpt_done` |
| S5 the prologue: staged rows sorted across warps; over 4096 rows written in order | `sort_64_rows`, `over_capacity_direct` | small | `no_sort_barrier` |
| S5 the other synchronization parameters pairwise (initial/final state, cadence, beta path, dynamic, staged rows, split, one or several CTAs) | 10 of the 14 `CONFIGS` (`covering` over those parameters, with the cases above) | small | |
| S6 the dynamic ticket on one CTA: all 8 rows (2 empty) and 18 chunks, the two-slot ticket ring reused | `dynamic_init_one_cta` | small | `sched_no_done_wait`, `sched_no_warp_sync`, `no_take_kq_done` |
| S7 the benchmark rows' per-CTA work on fewer CTAs: `perf_b4_s2048` (two rows of 32 chunks a CTA) without and with state, `perf_b1_s8192` (128 chunks a CTA) | `large_b4_s2048_h8_16cta_nostate`, `large_b4_s2048_h8_16cta_state`, `large_b1_s8192_h4_4cta_nostate` (27-40 s recorded) | large | |
| pressure | `pressure_perf_b4_s2048_h64_nostate`, `pressure_perf_b4_s2048_h64_state` (148 CTAs, 256 rows; est. 220 s: the large rows x 8). Not `perf_b1_s8192`: its per-CTA work is `large_b1_s8192_h4_4cta_nostate`'s, at 64 CTAs est. 640 s | pressure | |
| PDL | none: no `griddepcontrol` | | |

- Small: the `CONFIGS` frontiers are those `covering` picks over the synchronization parameters, with the
  constructed cases covered: 10 of 14. Removed `pairwise_08`, `pairwise_10`, `pairwise_12`, `pairwise_13` (their
  synchronization parameters and pairs are taken; the rest of their values are dtypes, gate modes, GQA ratios).
- Replaced `ring_wrap_init_one_cta` (static, initial state, one CTA) by `dynamic_init_one_cta` (S6: no frontier put
  the dynamic ticket on one CTA; it also takes the initial state over several rows and empty rows, S2).
- Added `pressure` (was none).
- `gpu_only`: the `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value of every
  parameter and every pair of values of the dtypes, `cu_dtype`, the state, checkpoint, gate, beta, scheduler, order
  and split options (`covering`): `pairwise_08`, `pairwise_13` (was none).
- Controls 93 -> 42. Added `sched_no_done_wait` (S6), `empty_row_final_state_short` (S2). Removed by class:
  the 56 link controls but 12 (above): takes of a TMA-filled stage `v_ready` (`no_take_kq_ready`); of a
  commit-freed stage `t_inv_done`, `a_done` (`no_take_kq_done`); of a thread-freed stage `gate_done`, `beta_done`,
  `o_stg_done` (`no_take_v_done`); of a thread-filled stage `beta_ready`, `t_inv_ready`, `a_ready`, `o_stg_ready`
  (`no_take_gate_ready`); of TMEM a commit fills `k_state_ready`, `o_acc_ready`, `u_acc_ready`, `o_final_ready`,
  `state_acc_ready` (`no_take_cg0_acc_ready`); of TMEM threads hand back `state_inp_ready`, `y_inp_ready`,
  `o_scale_done`, `u_inp_ready`, `decay_u_ready` (`no_take_cg0_acc_done`); every other give: TMA (`no_give_kq_ready`),
  commits (`no_give_kq_done`), arrivals (`no_give_v_done`). The original's own: `no_inverse_last_barrier`
  (`no_inverse_first_barrier`), `no_key_barrier` (`no_sort_barrier`: the prologue's CTA barriers),
  `no_a_publish_fence`, `no_o_staging_fence` (`no_tinv_publish_fence`), `no_o_load_wait` (`no_a_load_wait`),
  `no_output_tensormap_acquire` (`no_kqv_tensormap_acquire`).
- Repair controls: one per (situation, mechanism) of each change. Change 1: after a commit's wait
  `o_final_take_no_fence` (for `cg0_acc_ready_take_no_fence`), after threads' TMEM release `decay_u_take_no_fence`
  (for `cg0_acc_done_take_no_fence`). Change 2: `kk_no_load_wait`, `kk_no_release_fence` (before the named barrier),
  `a_no_acquire_fence`, `a_no_release_fence` (before the arrive). Change 3: `y_inp_no_fence` (for
  `state_inp_no_fence`, `o_scale_no_fence`, `u_inp_no_fence`, `decay_u_no_fence`), `y_inp_no_load_wait` (for
  `u_inp_no_load_wait`), the row end `final_state_no_load_wait`, the teardown `tmem_done_no_fence`. Change 4:
  `v_no_proxy_fence`. Changes 5-9:
  `chunk_return_no_fence`, `scale_no_generation_wait`, `sched_no_warp_sync`, `empty_commit_no_wait`,
  `ckpt_no_warp_sync`, `zero_ckpt_no_warp_sync`. Port: `output_box_unclipped`.
- Cost: `perf_b4_s{2048,4096,8192}_h64_nostate`'s per-CTA work on 16 CTAs. Timed: the 18 `BENCH_CONFIGS`.

## Known gaps

- **Upstream checkers, one launch at a time.** Racecheck and Synccheck run each launch alone: the main kernel on the
  prologue's work rows (captured from MK) and per-sequence descriptors encoded on the host as the prologue's
  `tensormap.replace` writes them.
- **Controls MK accepts.** Removing CG1's `bar.sync 4` after the seed is clean: each warp seeds its own TMEM
  quadrant and the MMA warp reads STATE after `DECAY_U_READY`'s 128 arrivals. Removing the seed's `tcgen05.wait::st`
  is clean too: MK orders a thread's `tcgen05.st` before its later `tcgen05.ld` of the same lanes, as PTX 9.5
  §9.7.18.6.2 lists `tcgen05.st.sync.aligned -> tcgen05.ld.sync.aligned` as a pipelined pair (the wait in
  §9.7.18.6.4.2's first example is not required). Removing the prologue's
  `fence.proxy.tensormap::generic.release.gpu` is clean: the main launch follows the prologue's completion, and its
  TMA warp acquires each descriptor.
