# cuDNN SM100 GDN2 FP16/BF16 state recompute port plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/linear_attention/gdn2_recompute_f16.py"
sha256 = "2e3f1ea2cc54cefd92f6aec77aaa577b071c2e048991bef8e38c91404289e6a5"
```

The original imports one helper module of the same revision, host code only (the cuDNN reference launch's work rows
and device): `tirx_kernels/ported/cudnn/linear_attention/_frost.py`, sha256
`b2991100e3fdd78fd701b54f4d6d61ec33e4865ccc4def1f08c6760d9692212a`. No device code comes from it, so it is not
copied; `original.py` imports it from the installed package of the pinned revision.

The legacy port (since removed) annotated the PyPI 0.1.2.post1 copy with the retired Tile/boundary
API. Its program is not migrated (its markers do not exist in the current API); this port starts from the current
source. Its source corrections still apply and are kept: the V/W proxy fence before the raw-stage releases (change
3) and the drain of CG1's TMEM loads before the state is handed on (change 1).

## Relation to the other ports

This is the GDN2 engine of `cudnn_sm100_gdn2_prefill_f16` (the same 16-token chunks, 16 warps in six roles, raw input
rings, register KK/T-inverse warp, decay/restore/diagonal shared stages, CG0 ping-pong groups, CG1 TMEM quadrants)
without the query and output paths, with the two-launch structure, checkpoint series and host code of
`cudnn_sm100_gdn_recompute_f16`. The decomposition, links and repairs of the shared code follow the GDN2 prefill
port (`/home/guanjiew/tirx-ports/cudnn_sm100_gdn2_prefill_f16`, plan of 2026-11-20); the prologue, the scheduler
ring, the checkpoint tasks and the checker inputs follow `cudnn_sm100_gdn_recompute_f16`. What differs from the GDN2
prefill (designed here):

- no Q, O and A: the TMA warp loads K, V, beta, w and gate; CG0 writes K_DECAY, K_INV, K_RESTORE and the diagonal
  cell (no Q_DECAY); the epilogue warp only stores checkpoints (no causal A, no O staging);
- K_INV has one reader (warp 12), so `KINV_DONE` counts 32 and CG0's K_INV pieces need no second read share;
- the TCGEN warp runs four chains (K state, diagonal, U, state update), with no Q-state and output GEMMs; UP goes
  back to CG1 with `RESTORE_DONE`, the last GEMM that reads it;
- the CG1 first chunk is always peeled (`peel_cg1_first_chunk=True`); the checkpoint of a recurrent chunk waits
  `CKPT_DONE` after the `STATE_INP_READY` arrive and reloads the state with four x32 loads;
- the source's `tcgen05.ld`s in CG1 have no `tcgen05.wait::ld` at all (change 1);
- the prologue copies the base TensorMaps from grid-constant parameters (`txl.Ptr(txl.TensorMap)`, generic `ld.b64`
  through the parameter's address), five arrays and the checkpoints (warps 0-4 and 5);
- the main kernel always launches `num_sms` CTAs (CTAs without a row only set up and tear down).

## Kernel

**Prologue** (one CTA, 32 warps). Thread 0 resets four scheduler cells; the work rows are generated or copied,
ordered longest first by a shared bitonic network when at most 4096 (`__syncthreads` per pass, skipped when every key
is equal), written in order otherwise. Warps 0-4's elected lanes write one descriptor per sequence for K, V, gate,
beta and w (copy of the base image, `tensormap.replace` of the address and the outer dimension), warp 5 for the
checkpoints, each then `fence.proxy.tensormap::generic.release.gpu`.

**Main** (16 warps, `num_sms` persistent CTAs, 165888 bytes of shared memory, 206848 with checkpoints; 512 TMEM
columns). A work row is a (sequence, head) or a split half of one. The next row comes from `tile += grid` or the
dynamic ticket (warp 14's `atom.add`, broadcast through the eight-slot ring). `serial` counts a CTA's chunks over its
rows; every ring stage is `serial` modulo its depth.

| Warps | Role | Per chunk |
|---|---|---|
| 14 | TMA | for K, V, beta, w, gate in this order: the raw stage's done wait, `arrive.expect_tx` on the ready barrier, two (gate: four) 3-D boxes |
| 0-7 | CG0, two groups of four warps; group `g` takes the row's chunks `g, g+2, ...` | gate prefix in place (`GATE_READY`), the diagonal `exp(g_last)` cell (`DIAG_DONE`), `bar.sync 1+g, 128`; K and beta (`K_READY`, `BETA_READY`), K's L2 norm; K_INV and K_DECAY (`KINV_DONE`, `DECAY_DONE`), fence, `DECAY_READY` and the K, gate, beta done arrives; K_RESTORE (`RESTORE_DONE`), fence, `DIAG_READY` |
| 12 | register KK/T-inverse | `DECAY_READY`; `K_DECAY · K_INV^T` by `mma.sync`, strict-lower L, three Neumann rounds; `INTER_DONE`; T_inv by `stmatrix`, fence, `TINV_READY`, `KINV_DONE` |
| 13 | TCGEN (allocates TMEM) | the chains below |
| 8-11 | CG1 | state restage (`STATE_INP_READY`), checkpoint staging (`CKPT_DONE`, `STATE_READ`, `CKPT_READY`); Y = w·v − K·S (`V/W_READY`, `K_STATE_READY`, `Y_INP_READY`); U repack (`U_ACC_READY`, `U_INP_READY`); `RESTORE_DONE` |
| 15 | epilogue | the checkpoint stores (`CKPT_READY`, `wait_group.read`, `CKPT_DONE`) |

TCGEN chains of a chunk (each `tcgen05.mma` chain by the elected lane, committed to the barriers listed):

| GEMM | Waits | A (TMEM) × B (shared) → D (TMEM) | Commits |
|---|---|---|---|
| K state (state chunks) | `DECAY_READY`, `STATE_INP_READY` | STATE_INP × K_DECAY → KSTATE | `K_STATE_READY`; `DECAY_DONE` always |
| diagonal (state chunks) | (`STATE_READ`), `DIAG_READY` | STATE_INP × DIAG → STATE | `DIAG_DONE` |
| U | `TINV_READY`, `Y_INP_READY` | Y × T_inv → UACC | `U_ACC_READY`, `INTER_DONE` |
| state update | `U_INP_READY` | UP × K_RESTORE → STATE (accumulate in state chunks) | `RESTORE_DONE` |

"State" chunks are every chunk with `use_initial_state`, otherwise every chunk but the first of a row.

TMEM columns: STATE 0-127, STATE_INP 128-191, KSTATE 192-207, UACC 208-223, Y 224-231, UP 232-239. Shared memory:
barriers and the scheduler ring below 1024, then K_DECAY and K_RESTORE (2 × 4 KB each), the T_inv stages (2 × 512
B), the raw K, V, gate (f32), DIAG (4 × 4 KB: eight 16×16 diagonal blocks), K_INV (2 × 4 KB), raw beta and w, and
the checkpoint staging (2 × 32 KB). The raw arrays have 5 data stages and 6 ready stages (4 and 4 with checkpoints).

## Synchronization of the original

| Construct | Class |
|---|---|
| prologue `__syncthreads` (spread cells, each bitonic pass) | internal to `order_work` |
| prologue base-image copies, `tensormap.replace`, `fence.proxy.tensormap::generic.release.gpu` | `publish_descriptors`; the next launch reads the images |
| main barrier inits, `fence.mbarrier_init`, `work_count` load | Residual (setup) |
| the diagonal zero fill by every thread and the `__syncthreads` after it | `zero_diagonal` per thread; the barrier is the `diagonal_init` rendezvous link |
| TMEM alloc, `bar.sync 3, 160`, mailbox loads; `TMEM_DONE`, relinquish, dealloc | Residual (setup, teardown) |
| work-row loads, `tile += grid`, the scheduler ring and ticket | Residual (scheduler) |
| `fence.proxy.tensormap::generic.acquire.gpu` per row (TMA, epilogue) | Residual, in the issuing lane |
| CG0's `bar.sync 5, 256` per row | the `cg0_row` rendezvous link (it hands diagonal rows between the groups) |
| CG0's `bar.sync 1+g, 128`, shuffles, `mma.sync`, `ldmatrix`/`stmatrix`/`movmatrix` | internal to a task |
| bulk commit / `wait_group.read` (epilogue) | internal to the store task: the wait precedes the staging release |
| every other mbarrier | a link (below) |

## Decomposition

Tasks (item `(tile, chunk)` unless stated; `tile` is the work-row index):

| Task | Role | Instance |
|---|---|---|
| `publish_descriptors` | prologue warp `a` (0-5), elected lane | item `a` |
| `order_work` | prologue, all threads | item 0 |
| `zero_diagonal` | every main thread | item `thread`: its 16 diagonal-stage cells, until the barrier after them |
| `diagonal_rows` | every main thread | item `thread`: from the barrier, group 0's lanes their rows (returned to the launch) |
| `load_raw` | TMA, elected lane | per chunk: the five arrays |
| `cg0_row`, `cg0_row_after` | CG0 | `(tile, group)`: the safe-gate parameters and the row barrier's give; from the barrier's take (a give and its take belong to different Tile occurrences) |
| `cg0_chunk` | CG0 group | per chunk |
| `kk_inverse` | warp 12 | per chunk |
| `tcgen_chunk` | warp 13 | per chunk |
| `seed_state` | CG1 | `tile`: initial-state seed or zero checkpoint, before chunk 0 |
| `cg1_chunk` | CG1 | per chunk |
| `store_final_state` | CG1 | `tile`, after the chunks (`store_final_state`, the row ends its sequence) |
| `copy_final_state` | CG1 | `tile`, an empty sequence |
| `store_initial_checkpoint` | epilogue | `tile` (`wstart == 0`, checkpoints) |
| `store_chunk` | epilogue | per checkpoint chunk |

Links: every one `Mbarrier` on the source's barrier word (`wait_hint` = the source's 10^7 ticks), id = the stage the
source indexes, takes at the source's `(stage, phase)`. Init gives for each ring whose done barrier starts complete.

| Link | Giver → taker | Memory |
|---|---|---|
| `k/beta_ready`, `k/beta_done` | `load_raw` (arming give with `tx`, payload give after the boxes) → `cg0_chunk` (R) → 128 arrivals | raw stage `serial % raw_stages` (ready id `serial % ready_stages`) |
| `gate_ready`, `gate_done` | the same; CG0 rewrites the stage in place (W) | gate stage |
| `v/w_ready`, `v/w_done` | `load_raw` → `cg1_chunk` (R) → 128 arrivals | raw stage |
| `decay_ready` | `cg0_chunk` (128) → `kk_inverse` (K_DECAY, K_INV R) and `tcgen_chunk` (K_DECAY R, state chunks) | K_DECAY, K_INV |
| `kinv_done` | `kk_inverse` (32) → `cg0_chunk` | K_INV; K_DECAY R |
| `decay_done` (commit after the K-state GEMM) | `tcgen_chunk` → `cg0_chunk` | K_DECAY R (state chunks) |
| `diag_ready` (4 stages) | `cg0_chunk` (128) → `tcgen_chunk` | K_RESTORE; DIAG (state chunks) |
| `restore_done` (`tmem`) | `tcgen_chunk` (commit after the state update) → `cg0_chunk` (K_RESTORE) and `cg1_chunk` (STATE, STATE_INP, UP) | K_RESTORE; STATE, STATE_INP, UP |
| `diag_done` (4 stages) | `tcgen_chunk` (commit after the diagonal GEMM) → `cg0_chunk` (DIAG) and `tcgen_diagonal_wait` (change 5: the TCGEN warp's own wait, which returns STATE to the launch for the state update) | DIAG; STATE in state chunks |
| `tinv_ready`, `inter_done` | `kk_inverse` (32) → `tcgen_chunk` (commit after the U GEMM) | T_inv stage |
| `state_inp_ready` (`tmem`) | `seed_state` / `cg1_chunk` (128) → `tcgen_chunk` | STATE_INP W→R; STATE (without checkpoints) |
| `state_read` (`tmem`, checkpoints) | `seed_state` / `cg1_chunk` (128) → `tcgen_chunk` | STATE |
| `k_state_ready` (`tmem`) | `tcgen_chunk` (commit after the K-state GEMM) → `cg1_chunk` | KSTATE |
| `y_inp_ready` (`tmem`) | `cg1_chunk` (128) → `tcgen_chunk` | Y W→R; KSTATE back in state chunks |
| `u_acc_ready` (`tmem`) | `tcgen_chunk` (commit after the U GEMM) → `cg1_chunk` | UACC; Y back |
| `u_inp_ready` (`tmem`) | `cg1_chunk` (128) → `tcgen_chunk` | UP W→R; UACC back; STATE in a first chunk without state |
| `ckpt_ready`, `ckpt_done` (checkpoints, 2 stages) | `seed_state` / `cg1_chunk` (128) → `store_initial_checkpoint` / `store_chunk` (32 after `wait_group.read`); init gives | checkpoint staging stage |
| `diagonal_init` (`NamedBarrier`, rendezvous, 512) | `zero_diagonal` → group 0 of CG0 | the zero-filled diagonal stages (`zero_diagonal` gives, the next occurrence `diagonal_rows` takes) |
| `cg0_row` (`NamedBarrier`, rendezvous, 256, barrier 5) | CG0 group 0 → group 1 | diagonal rows group 1 uses first in this row |
| launch | | everything below |

A role keeps between its items what the next item uses first, through the launch (the same threads take it back):
CG1 keeps STATE, STATE_INP, Y and UP between chunks and rows; the TCGEN warp keeps KSTATE and UACC between chunks.
CG1 takes and gives its warp's 32 TMEM lanes; the TCGEN warp all 128.

**The base images.** The prologue reads each grid-constant base TensorMap through its parameter's generic address;
the publication names those 128 bytes through a `decl_tensor` view of that address (no instruction).

**K_DECAY's two returns** (as the GDN2 prefill). K_DECAY has two readers, warp 12 (returns on `KINV_DONE`) and the
TCGEN warp (returns on `DECAY_DONE`). A take recovers write permission from one handoff only (`also=` is not
supported by the checker), so CG0 takes the read share from each wait, returns both to the launch and takes the
write permission back (no instruction; as `kda_backward_packed`'s loader rejoins two read shares through the
launch). At a decay stage's first use both read shares come from the launch's give on `KINV_DONE`.

**Chunks without a state** (as the GDN2 prefill). Without an initial state a row's first chunk runs no K-state or
diagonal GEMM; its `DECAY_DONE` and `DIAG_DONE` commits then track no operation issued after the chunk's waits and
release nothing the TCGEN warp took in the chunk. So the TCGEN warp takes K_DECAY and the diagonal stage only in
state chunks, and the chunk that reuses a stage (two chunks later; four for the diagonal) takes the TCGEN warp's
share only when that earlier chunk was a state chunk. A row's first chunk is always CG0 group 0's (local chunk 0): its
diagonal rows go back to the launch, and the next use takes them from there (group 0) or through the row barrier
(group 1), as at a stage's first use. CG0 knows the earlier chunk's kind from the first serials of its last four rows
with chunks, four marker-only registers (dead in the generated code).

**The diagonal stages** (as the GDN2 prefill). Every thread zero-fills 16 cells of the four 4 KB stages; CG0 then
writes only the diagonal cell of each 32-byte row, and the TCGEN warp reads the whole stage. A CG0 lane `d` owns row
`d` of the stage it writes. The rows reach CG0 through the source's barriers: `__syncthreads` hands every row of every
stage to group 0's lane `d`; a stage whose first chunk falls to group 1 is handed over at the row barrier
`bar.sync 5, 256` of the row that uses it first. Later uses cycle through `DIAG_READY` → TCGEN → `DIAG_DONE`.

Global memory: the raw boxes (R, through the row's descriptor) and the descriptor images (R) are taken by `load_raw`
and kept (the copies read them after the issue); the checkpoint boxes (W) by the store tasks, kept (the bulk stores
run until the launch ends); `a_log`/`dt_bias` (R) by `cg0_row`; the initial state (R) and final state (W) of the row's
(sequence, head) by the CG1 tasks that read or store them, kept. The prologue's tasks keep the work rows, work count,
scheduler cells and descriptor slots they write; the main launch reads them (Residual for the work rows, count and
ticket; R through the descriptors).

Checks of decomposition.md §1.3: every task is a role's item (a chunk, a row); every link is one source barrier and
every take/give stands at the source's wait/arrive/commit; ids are the source's stages.

## Differences from the original

The links spell the source's own waits (`try_wait.parity.acquire.cta` with the 10^7 hint), arrives
(`mbarrier.arrive.shared.b64`), `arrive.expect_tx` and predicated commits; the rendezvous links take at the source's
`bar.sync` (the zero fill's `__syncthreads` becomes `bar.sync 0, 512`, the whole CTA). The barrier words are named
through shared views at the source's byte offsets (no instruction). Changes 1, 3 and 4 repair defects of the original
(frontier.py `defects`); 2 is kept as in the original; the rest are port differences.

1. **TMEM fences and load waits.** After every wait that observes a `tcgen05.commit` or another thread's
   `tcgen05.ld/st`, `tcgen05.fence::after_thread_sync` (after the Tensor Memory takes): CG1 after `K_STATE_READY`,
   `U_ACC_READY`, `RESTORE_DONE`; the TCGEN warp after `STATE_INP_READY`, `STATE_READ`, `Y_INP_READY`,
   `U_INP_READY`. Before every CG1 arrive that hands over TMEM it loaded or stored, `tcgen05.wait::ld` where loads are
   outstanding and `tcgen05.fence::before_thread_sync`: `STATE_INP_READY` (the state loads), `STATE_READ`,
   `Y_INP_READY` (the K·S loads), `U_INP_READY` (the U loads), `TMEM_DONE`. PTX ISA 9.5 §9.7.18.6.4.2: "As tcgen05.ld
   is an asynchronous operation, the instruction tcgen05.fence::after_thread_sync is needed"; §9.7.18.6.4.4: "the
   producer threads that issue the asynchronous tcgen05 instructions must explicitly wait for the instructions'
   completion before synchronizing with the consumer threads"; a register dependency on `tcgen05.ld` orders only the
   register use, not the Tensor Memory access (§9.7.18.6.4.5).
2. **No proxy fences after TCGEN completion waits.** The TCGEN warp's MMAs read K_DECAY, K_RESTORE, DIAG and T_inv
   through the async proxy (§9.7.18.6.5); CG0 and warp 12 rewrite them with `st.shared`/`stmatrix` after
   `DECAY_DONE`, `RESTORE_DONE`, `DIAG_DONE` and `INTER_DONE`. §9.7.9.26.2: "Accessing the same memory location
   across multiple proxies needs a cross-proxy fence". Kept as in the original: the checker does not report a generic
   write after an async-proxy read.
3. **V and w stages rewritten by TMA after CG1's `ldmatrix` reads.** Same text. Repaired:
   `fence.proxy.async.shared::cta` before CG1's `V_DONE`/`W_DONE` arrives. The fence and the two arrives stand after
   the `Y_INP_READY` arrive (the source arrives `V_DONE`, `W_DONE`, `Y_INP_READY`): before it, the fence delays the
   recurrence (KCoral, `perf_b1_s8192_h64`: 1.111 → 1.013 with the placement of change 5 below); the TMA warp has
   five stages of slack.
4. **Scheduler slot release** (dynamic scheduler). Each consumer warp reads the ticket slot with every lane and its
   elected lane arrives `SCHED_DONE`; `elect.sync` (§9.7.14.15) orders no memory; `bar.warp.sync` (§9.7.14.2) "also
   guarantee[s] memory ordering among threads participating in barrier". Repaired: `__syncwarp()` before the elected
   arrive.
5. **The diagonal GEMMs and the state update are no pipelined pair** (as the GDN2 prefill's change 5). In a state
   chunk the TCGEN warp issues eight diagonal GEMMs (M128 N16, accumulators STATE columns `16·k`) and, without waiting,
   the state-update GEMM (M128 N128, accumulating into STATE columns 0-127). §9.7.18.6.2: "The asynchronous tcgen05
   operations may execute and complete in a different order than they were issued. However, some specific pairs ...
   are guaranteed to execute in the same order ...: tcgen05.mma.cta_group::N -> tcgen05.mma.cta_group::N (same N and
   accumulator, shape and kind)"; these differ in shape and accumulator, so the state update may read STATE before the
   diagonal GEMMs wrote it. Repaired as §9.7.18.6.4.2's non-pipelined pattern with the commit the source already
   makes: the TCGEN warp waits its own `DIAG_DONE` phase before the `U_INP_READY` wait, whose
   `tcgen05.fence::after_thread_sync` orders the state update after both (after the `U_INP_READY` wait, with a fence
   of its own, it cost 4% on `perf_b1_s8192_h64_nostate`; the diagonal GEMMs complete before the U GEMM CG1 waits for,
   so the earlier wait adds no latency).

Port differences (no PTX requirement; MK only, or marker spelling):

6. The zero fill's `__syncthreads()` is the `diagonal_init` rendezvous's `bar.sync 0, 512`.
7. CG0's four marker-only registers of recent row starts (above), dead in the generated code; the base images'
   parameter views and the barrier words' shared views (unused declarations).

## Frontiers

Each frontier is an entry configuration of the original (`get_kernel`'s config: lengths, heads, `num_sms`, the
options; `sm_100a`). The main kernel is persistent: `num_sms` CTAs walk the rows by `tile += grid` or the dynamic
ticket; every ring stage is a CTA's chunk serial modulo its depth. Rings: the raw arrays (5 data and 6 ready stages;
4 and 4 with checkpoints), K_DECAY, K_RESTORE, K_INV, T_inv, checkpoint staging (2), the diagonal stages (4), the
ticket slots (8). A one-CTA frontier gives every chunk ring at least 2 x stages + 1 uses (`ring_wrap_one_cta`: 48
chunks) and the ticket ring 17 or more (`dynamic_init_ckpt_one_cta`: 18 rows, 51 chunks).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 every ring and TMEM handoff reused across chunks and rows (rows of 11, 8 and 5 chunks, two heads, one CTA; rows start on either CG0 group) | `ring_wrap_one_cta` | small | changes 1, 3 and 5 (`y_inp_no_load_wait`, `y_inp_no_fence`, `final_state_no_load_wait`, `u_acc_take_no_fence`, `restore_take_no_fence`, `y_inp_take_no_fence`, `v_no_proxy_fence`, `state_update_no_diag_wait`); `no_take_k_ready` (TMA), `no_take_raw_done` (thread-freed raw stage), `no_take_decay_done` (commit-freed stage), `no_take_decay_ready` (thread-filled stage), `no_take_k_state_ready` (commit into TMEM), `no_take_y_inp_ready` (TMEM handed back), `no_give_raw_ready_arm` (TMA arming), `no_give_k_done` (arrivals), `no_give_decay_done` (commit); `no_group_barrier` (named barrier), `no_decay_publish_fence` (proxy fence), `no_y_store_wait` (wait::st) |
| S2 rows of no chunks (CG1 copies the state; every other role skips), one-token rows | `dynamic_init_ckpt_one_cta`, `over_capacity_direct` (64 empty rows), the `CONFIGS` with empty sequences | small | `empty_row_final_state_short` |
| S3 the diagonal stages' first uses (the zero fill; a stage first used by CG0 group 1, handed over at the row barrier), tails, full tiles (no tail), the teardown | `ring_wrap_one_cta`, `full_tiles`, `dynamic_init_ckpt_one_cta` | small | `no_diagonal_init_barrier`, `no_row_barrier`, `tmem_done_no_fence` (change 1) |
| S4 the dynamic ticket across CTAs; the prologue's descriptors and work rows read by the main launch | `pairwise_00` (two CTAs, split rows), `sort_64_rows` (four CTAs); every frontier | small | `sched_no_warp_sync` (change 4), `no_raw_tensormap_acquire` |
| S5 initial state without checkpoints: the seed hands STATE with STATE_INP | `pairwise_04` | small | `seed_state_inp_no_load_wait`, `seed_state_inp_no_fence` (change 1), `no_seed_state_inp_store_wait` |
| S5 checkpoints (16/32/48 tokens; the seed's checkpoint with an initial state, the zero checkpoint without) | `dynamic_init_ckpt_one_cta`, `pairwise_03` | small | `state_read_no_fence`, `state_read_take_no_fence` (change 1), `no_take_state_read`, `no_take_ckpt_ready`, `no_take_ckpt_done`, `no_ckpt_staging_fence`, `no_seed_ckpt_staging_fence`, `no_zero_ckpt_staging_fence`, `no_ckpt_load_wait` (wait::ld), `no_ckpt_read_wait` (bulk `wait_group.read`) |
| S5 the prologue: staged rows sorted across warps; over 4096 rows written in order | `sort_64_rows`, `over_capacity_direct` | small | `no_sort_barrier` |
| S5 the other synchronization parameters pairwise (initial/final state, cadence, dynamic, staged rows, split, one or several CTAs) | 7 of the 14 `CONFIGS` (`covering` over those parameters, with the cases above) | small | |
| S6 the dynamic ticket on one CTA: all 18 rows (3 empty), the eight-slot ticket ring reused | `dynamic_init_ckpt_one_cta` | small | `sched_no_done_wait`, `sched_no_warp_sync`, `no_take_raw_done` |
| S7 the benchmark rows' per-CTA work on fewer CTAs (L2 norm, dynamic, 16-token checkpoints): `perf_b4_s2048` (two rows of 128 chunks a CTA) without and with state, `perf_b1_s8192` (512 chunks a CTA) | `large_b4_s2048_h8_16cta_nostate`, `large_b4_s2048_h8_16cta_state`, `large_b1_s8192_h4_4cta_nostate` (65-105 s recorded) | large | |
| pressure | `pressure_perf_b4_s2048_h64_nostate`, `pressure_perf_b4_s2048_h64_state` (148 CTAs, 256 rows; est. 520-530 s: the large rows x 8; within the limit only if the NumSim floor is 104 s or more) | pressure | |
| PDL | none: no `griddepcontrol` | | |
| `sm_110a` specialization (its `num_sms` choice) | none: the frontiers are `sm_100a` (Known gaps) | unreachable | |

- Small: the `CONFIGS` frontiers are those `covering` picks over the synchronization parameters, with the
  constructed cases covered: 7 of 14. Removed `pairwise_05`, `pairwise_08`-`pairwise_13` (their synchronization
  parameters and pairs are taken; the rest of their values are dtypes, L2 norm, gate modes, beta sigmoid, GQA ratios).
- Replaced `ring_wrap_init_ckpt_one_cta` (static, initial state, 32-token checkpoints, one CTA) by
  `dynamic_init_ckpt_one_cta` (the same options with the dynamic ticket and the final state: S6, no frontier put more
  than 16 tickets on a CTA; S2, empty rows with a final state).
- Added `pressure` (was none).
- `gpu_only`: the `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value of every
  parameter and every pair of values of the dtypes, `cu_dtype`, the state, checkpoint, L2 norm, gate, beta, scheduler,
  order and split options (`covering`): `pairwise_05`, `pairwise_08`, `pairwise_09`, `pairwise_12` (was none).
- Controls 90 -> 42. Added `sched_no_done_wait` (S6), `empty_row_final_state_short` (S2). Removed by class: the link
  controls but 12 (above): takes of a TMA-filled raw stage `v/w/gate/beta_ready` (`no_take_k_ready`); of a
  thread-freed stage `kinv_done` (`no_take_raw_done`); of a commit-freed stage `diag_done`, `restore_done`,
  `inter_done` (`no_take_decay_done`); of a thread-filled stage `diag_ready`, `tinv_ready` (`no_take_decay_ready`); of
  TMEM a commit fills `u_acc_ready` (`no_take_k_state_ready`); of TMEM threads hand back `state_inp_ready`,
  `u_inp_ready` (`no_take_y_inp_ready`); every other give: TMA (`no_give_raw_ready_payload`: `no_give_raw_ready_arm`),
  arrivals (`no_give_k_done`), commits (`no_give_decay_done`). The original's own: `no_diag_publish_fence`,
  `no_tinv_publish_fence` (`no_decay_publish_fence`), `no_up_store_wait`, `no_state_inp_store_wait`
  (`no_y_store_wait`), `no_initial_ckpt_read_wait` (`no_ckpt_read_wait`), `no_ckpt_tensormap_acquire`
  (`no_raw_tensormap_acquire`), `no_key_barrier` (`no_sort_barrier`: the prologue's CTA barriers).
- Repair controls: one per (situation, mechanism) of each change. Change 1: wait::ld before a CG1 arrive
  `y_inp_no_load_wait` (for `state_inp_no_load_wait`, `u_inp_no_load_wait`), fence before it `y_inp_no_fence` (for
  `state_inp_no_fence`, `u_inp_no_fence`), the row end `final_state_no_load_wait`, the teardown `tmem_done_no_fence`,
  the seed `seed_state_inp_no_load_wait`, `seed_state_inp_no_fence`, the checkpoint `state_read_no_fence`; CG1 after a
  commit's wait `u_acc_take_no_fence` (for `k_state_take_no_fence`), STATE kept across a row's chunks
  `restore_take_no_fence`; the TCGEN warp after CG1's release `y_inp_take_no_fence` (for `state_inp_take_no_fence`,
  `u_inp_take_no_fence`), the checkpoint's `state_read_take_no_fence`. Change 3: `v_no_proxy_fence`. Change 4:
  `sched_no_warp_sync`. Change 5: `state_update_no_diag_wait`.
- Cost: `perf_b4_s{2048,4096,8192}_h64_nostate`'s per-CTA work on 16 CTAs. Timed: the 18 `BENCH_CONFIGS`.

## Known gaps

- **Upstream checkers, one launch at a time** (as the GDN recompute): the main kernel on the prologue's work rows and
  host-encoded per-sequence descriptors.
- **Controls MK accepts.** The seed's `wait::st` after its state stores: the same warp's state loads follow them (`tcgen05.st -> tcgen05.ld`, a pipelined pair, PTX
  9.5 §9.7.18.6.2), and the `wait::st` before `STATE_INP_READY` completes them before the handoff.
- The `sm_110a` specialization (its `num_sms` choice) is not built; the frontiers are `sm_100a`, the benchmark's
  architecture.
