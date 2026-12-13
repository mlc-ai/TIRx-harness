# cuDNN SM100 GDN2 FP16/BF16 prefill port plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/linear_attention/gdn2_prefill_f16.py"
sha256 = "2a8b4bdde247b00912c69ad087d6f9b32f7a3f01558d1e6f83815d43d3d23c58"
```

The original imports one helper module of the same revision, host code only (the cuDNN reference launch's work rows
and device): `tirx_kernels/ported/cudnn/linear_attention/_frost.py`, sha256
`b2991100e3fdd78fd701b54f4d6d61ec33e4865ccc4def1f08c6760d9692212a`. No device code comes from it, so it is not
copied; `original.py` imports it from the installed package of the pinned revision.

The legacy port (since removed) annotated the PyPI 0.1.2.post1 copy with the retired Tile/boundary
API. Its program is not migrated (its markers do not exist in the current API); this port starts from the current
source. Its two source corrections still apply and are kept (changes 2 and 3 below: the V/W proxy fence and the
proxy fences of the generic writers after the TCGEN completion waits).

## Relation to `cudnn_sm100_gdn_prefill_f16`

The same cuDNN linear-attention family, the same two-launch structure (prologue: work rows, ordering, per-sequence
TensorMap descriptors; persistent main kernel over work rows), the same work-row format, split rows, static and
dynamic schedulers and host code. Reused from that port: the prologue's decomposition (`order_work`,
`publish_descriptors`), the per-row tensormap acquires as Residual, the scheduler ring as Residual with its repair
(change 4), the TMA load tasks (a target give with `tx` at the arming `arrive.expect_tx`, then the payload give), the
store tasks (O and checkpoint bulk stores, `wait_group.read` before the staging release), the TMEM handoff fences
(change 1), CG1's per-warp TMEM quadrants and its TMEM
return to the launch between items, the checker inputs and the GPU launch.

What differs (and is designed here): 16-token chunks; 16 warps in six roles; the raw input rings (six arrays, data
stages and ready stages of different depths); the register KK/T-inverse warp and the register causal-A in the
epilogue warp; the decay/inverse/restore/diagonal shared stages read by three roles; the diagonal tiles zero-filled
by every thread at kernel start; CG0 as two four-warp groups taking alternate chunks; the TCGEN warp's six chains
and the TMEM layout; CG1's peeled and unpeeled chunk loops and the `STATE_READ` edge of checkpoint builds.

## Kernel

Chunked Gated DeltaNet v2 prefill (channel-wise gates, beta and value weights `w`, optional Q/K L2 normalization)
over 16-token chunks, 128-wide keys and values, as two ordered launches.

**Prologue** (one CTA, 32 warps). Thread 0 resets the dynamic-scheduler ticket; the work rows are generated or
copied, ordered longest first by a shared bitonic network when at most 4096 (`__syncthreads` per pass, skipped when
every key is equal), written in order otherwise. Warps 0-6's elected lanes write one descriptor per sequence for Q,
K, V, gate, beta, w and O (copy of the host-encoded base image, `tensormap.replace` of the address and the outer
dimension), warp 7 for the checkpoints, each then `fence.proxy.tensormap::generic.release.gpu`.

**Main** (16 warps, `min(num_sms, rows)` persistent CTAs, 203776 bytes of shared memory, 211968 with checkpoints;
512 TMEM columns). A work row is a (sequence, head) or a split half of one. The next row comes from `tile += grid` or
the dynamic ticket (warp 14's `atom.add`, broadcast through the eight-slot ring). `serial` counts a CTA's chunks
over its rows; every ring stage is `serial` modulo its depth.

| Warps | Role | Per chunk |
|---|---|---|
| 14 | TMA | for Q, K, V, beta, w, gate in this order: wait the raw stage's done barrier, arm the ready barrier (`arrive.expect_tx`), two (gate: four) 3-D boxes |
| 0-7 | CG0, two groups of four warps; group `g` takes the row's chunks `g, g+2, ...` | gate prefix scan in place in the gate stage (`GATE_READY`), the diagonal `exp(g_last)` cell (`DIAG_DONE`), `bar.sync 1+g, 128`; Q, K, beta (`Q/K/BETA_READY`), L2 norms; `K_INV` and `K_DECAY` (`KINV_DONE`, `DECAY_DONE`), fence, `DECAY_READY` and the four raw done arrives; `Q_DECAY` and `K_RESTORE` (`RESTORE_DONE`), fence, `DIAG_READY` |
| 12 | register KK/T-inverse | `DECAY_READY`; `K_DECAY · K_INV^T` by `mma.sync`, strict-lower L, three Neumann rounds; `INTER_DONE`; T_inv into the intermediate stage's upper half, fence, `TINV_READY`, `KINV_DONE` |
| 15 | epilogue | `DIAG_READY`; causal `Q_DECAY · K_INV^T` by `mma.sync`; `INTER_DONE`; A into the lower half, fence, `A_READY`, `KINV_DONE`; then the previous chunk's checkpoint and O stores (`CKPT_READY`, `O_STG_READY`, `wait_group.read`, `CKPT_DONE`, `O_STG_DONE`) |
| 13 | TCGEN (allocates TMEM) | the chains below |
| 8-11 | CG1 | state restage and checkpoint staging (`STATE_INP_READY`, `STATE_READ`), the previous chunk's O staging (`O_ACC_READY`, `QSTATE_DONE`, `O_STG_*`), Y = w·v − K·S (`V/W_READY`, `K_STATE_READY`, `Y_INP_READY`), U repack (`U_ACC_READY`, `U_INP_READY`), `RESTORE_DONE` |

TCGEN chains of a chunk (each `tcgen05.mma` chain by the elected lane, committed to the barriers listed):

| GEMM | Waits | A (TMEM) × B (shared) → D (TMEM) | Commits |
|---|---|---|---|
| K state (state chunks) | `DECAY_READY`, `STATE_INP_READY` | STATE_INP × K_DECAY → KSTATE | `K_STATE_READY` |
| Q state (state chunks) | `DIAG_READY`, `QSTATE_DONE` | STATE_INP × Q_DECAY → QSTATE[serial % 2] | `DECAY_DONE` |
| diagonal (state chunks) | (`STATE_READ`) | STATE_INP × DIAG → STATE | `DIAG_DONE` |
| U | `TINV_READY`, `Y_INP_READY` | Y × T_inv → UACC | `U_ACC_READY` |
| state update | `U_INP_READY` | UP × K_RESTORE → STATE (accumulate in state chunks) | `RESTORE_DONE` |
| output | `A_READY` | UP × A → QSTATE (accumulate in state chunks) | `O_ACC_READY`, `INTER_DONE` |

"State" chunks are every chunk with `use_initial_state`, otherwise every chunk but the first of a row. The commits
of a chunk that skips a GEMM are still made.

TMEM columns: STATE 0-127, STATE_INP 128-191, QSTATE 192-223 (two stages), KSTATE 224-239, UACC 240-255, Y
256-263, UP 264-271. Shared memory: barriers and scheduler ring below 1024, then K_DECAY, Q_DECAY, K_RESTORE (2 ×
4 KB each), the intermediate stages (2 × 1 KB: A, then T_inv), the raw Q, K, V, gate (f32), DIAG (4 × 4 KB: eight
16×16 diagonal blocks), K_INV (2 × 4 KB), the O staging (2 × 4 KB), raw beta and w, checkpoint staging (2 × 32 KB).
The raw arrays have 5 data stages and 6 ready stages (3 and 4 with checkpoints).

## Synchronization of the original

| Construct | Class |
|---|---|
| prologue `__syncthreads` (spread cells, each bitonic pass) | internal to `order_work` |
| prologue descriptor writes, `tensormap.replace`, `fence.proxy.tensormap::generic.release.gpu` | `publish_descriptors`; the next launch reads the images |
| main barrier inits, `fence.mbarrier_init`, `work_count` load | Residual (setup) |
| the diagonal zero fill by every thread and the `__syncthreads` after it | `zero_diagonal` per thread; the barrier is the `diagonal_init` rendezvous link |
| TMEM alloc, `bar.sync 3, 160`, mailbox loads; `TMEM_DONE`, relinquish, dealloc | Residual (setup, teardown) |
| work-row loads, `tile += grid`, the scheduler ring and ticket | Residual (scheduler) |
| `fence.proxy.tensormap::generic.acquire.gpu` per row (TMA, epilogue) | Residual, in the issuing lane |
| CG0's `bar.sync 5, 256` per row | the `cg0_row` rendezvous link (it hands diagonal slices between the groups, below) |
| CG0's `bar.sync 1+g, 128`, shuffles, `mma.sync`, `ldmatrix`/`stmatrix`/`movmatrix` | internal to a task |
| bulk commit / `wait_group.read` (epilogue) | internal to the store task: the wait precedes the staging release |
| every other mbarrier | a link (below) |

## Decomposition

Tasks (item `(tile, chunk)` unless stated; `tile` is the work-row index):

| Task | Role | Instance |
|---|---|---|
| `publish_descriptors` | prologue warp `a` (0-7), elected lane | item `a` |
| `order_work` | prologue, all threads | item 0 |
| `zero_diagonal` | every main thread | item `thread`: its 16 diagonal-stage cells, until the barrier after them |
| `diagonal_rows` | every main thread | item `thread`: from the barrier, group 0's lanes their rows (returned to the launch) |
| `load_raw` | TMA, elected lane | per chunk: the six arrays |
| `cg0_row`, `cg0_row_after` | CG0 | `(tile, group)`: the safe-gate parameters and the row barrier's give; from the barrier's take (a give and its take belong to different Tile occurrences) |
| `cg0_chunk` | CG0 group | per chunk |
| `kk_inverse` | warp 12 | per chunk |
| `tcgen_chunk` | warp 13 | per chunk |
| `cg1_row` | CG1 | `tile`: the initial-state seed or zero checkpoint, every chunk, the last chunk's O staging and the final state |
| `copy_final_state` | CG1 | `tile`, an empty sequence |
| `causal_a` | epilogue | per chunk |
| `store_chunk` | epilogue | the chunk's checkpoint and O stores (one chunk behind) |
| `store_initial_checkpoint` | epilogue | `tile` (`wstart == 0`, checkpoints) |

Links: every one `Mbarrier` on the source's barrier word (`wait_hint` = the source's 10^7 ticks), id = the stage the
source indexes, takes at the source's `(stage, phase)`. Init gives for each ring whose done barrier starts complete.

| Link | Giver → taker | Memory |
|---|---|---|
| `q/k/beta_ready`, `q/k/beta_done` | `load_raw` (arming give with `tx`, payload give after the boxes) → `cg0_chunk` (R) → 128 arrivals | raw stage `serial % raw_stages` (ready id `serial % ready_stages`) |
| `gate_ready`, `gate_done` | the same; CG0 rewrites the stage in place (W) | gate stage |
| `v/w_ready`, `v/w_done` | `load_raw` → `cg1_row` (R) → 128 arrivals | raw stage |
| `decay_ready` | `cg0_chunk` (128) → `kk_inverse` (K_DECAY, K_INV R) and `tcgen_chunk` (K_DECAY R) | K_DECAY W, K_INV R |
| `kinv_done` | `kk_inverse` (K_INV, K_DECAY R) and `causal_a` (K_INV, Q_DECAY R), 64 arrivals → `cg0_chunk` | K_INV, K_DECAY, Q_DECAY |
| `decay_done` (commit after the Q-state GEMM) | `tcgen_chunk` → `cg0_chunk` (taken together with `kinv_done`) | K_DECAY, Q_DECAY R |
| `diag_ready` (4 stages) | `cg0_chunk` (128) → `tcgen_chunk` (Q_DECAY, K_RESTORE, DIAG R) and `causal_a` (Q_DECAY, K_INV R) | Q_DECAY, K_RESTORE, DIAG W; K_INV R |
| `restore_done` (`tmem`) | `tcgen_chunk` (commit after the state update) → `cg0_chunk` (K_RESTORE, the chunk's diagonal stage) and `cg1_row` (STATE, STATE_INP) | K_RESTORE, DIAG; STATE, STATE_INP |
| `diag_done` (4 stages) | `tcgen_chunk` (commit after the diagonal GEMM) → `cg0_chunk` and `tcgen_diagonal_wait` (change 5: the TCGEN warp's own wait, which returns STATE to the launch for the state update) | STATE in state chunks |
| `inter_done` | `tcgen_chunk` (commit after the output GEMM) → `kk_inverse` (upper half), `causal_a` (lower half) | intermediate stage |
| `tinv_ready`, `a_ready` | `kk_inverse` / `causal_a` (32 arrivals each) → `tcgen_chunk` | T_inv / A half |
| `state_inp_ready` (`tmem`) | `cg1_row` (128) → `tcgen_chunk` | STATE_INP W→R; STATE (without checkpoints) |
| `state_read` (`tmem`, checkpoints) | `cg1_row` (128) → `tcgen_chunk` | STATE |
| `k_state_ready` (`tmem`) | `tcgen_chunk` (commit after the K-state GEMM) → `cg1_row` | KSTATE |
| `y_inp_ready` (`tmem`) | `cg1_row` (128) → `tcgen_chunk` | Y W→R; KSTATE back in state chunks |
| `u_acc_ready` (`tmem`) | `tcgen_chunk` (commit after the U GEMM) → `cg1_row` | UACC; Y back |
| `u_inp_ready` (`tmem`) | `cg1_row` (128) → `tcgen_chunk` | UP W→R; UACC back; STATE in a first chunk without state |
| `o_acc_ready` (`tmem`) | `tcgen_chunk` (commit after the output GEMM) → `cg1_row` (the next chunk's O staging) | QSTATE[serial % 2]; UP back |
| `qstate_done` (`tmem`, 2 stages) | `cg1_row` (128) → `tcgen_chunk`; init gives | QSTATE stage |
| `o_stg_ready`, `o_stg_done` (2 stages) | `cg1_row` (128) → `store_chunk` (32 after `wait_group.read`); init gives | O staging stage |
| `ckpt_ready`, `ckpt_done` (checkpoints, 2 stages) | `cg1_row` (128) → `store_initial_checkpoint` / `store_chunk` (32); init gives | checkpoint staging stage |
| `diagonal_init` (`NamedBarrier`, rendezvous, 512) | `zero_diagonal` → group 0 of CG0 | the zero-filled diagonal stages (`zero_diagonal` gives, the next occurrence `diagonal_rows` takes) |
| `cg0_row` (`NamedBarrier`, rendezvous, 256, barrier 5) | CG0 group 0 → group 1 | diagonal slices group 1 uses first in this row |
| launch | | everything below |

A role keeps between its items what the next item uses first, through the launch (the same threads take it back):
CG1 keeps STATE, STATE_INP, Y and UP between rows; the TCGEN warp keeps KSTATE and UACC between chunks. Their first
take is the launch's. CG1 takes and gives its warp's 32 TMEM lanes; the TCGEN warp all 128.

CG1's item is a row, not a chunk: its next access to STATE after `RESTORE_DONE` is the next chunk's state load, and
MK checks a take's `tcgen05.fence::after_thread_sync` against the taking task's own later accesses only; with
per-chunk tasks STATE would cross a return to the launch, which carries no such obligation, and removing that fence
went unreported (a control). The TCGEN warp's takes that return KSTATE and UACC also carry Y and UP, which the same
task's MMAs read, so their fences are checked there.

**K_INV's two readers.** CG0 writes K_INV once and publishes it to warp 12 on `DECAY_READY` and to warp 15 on
`DIAG_READY`; both return their read share on `KINV_DONE`. A writer cannot give one read share twice, so each CG0
lane returns the two 16-byte K_INV pieces it wrote to the launch and takes them back as two read shares (no
instruction), one for each publication (as `alphamoe_fp8_blockscale_qwen3next`'s header writer forks read shares).

**K_DECAY's and Q_DECAY's two returns.** Each has one reader that returns on `KINV_DONE` (warp 12, warp 15) and the
TCGEN warp, which returns on `DECAY_DONE`. A take recovers write permission from one handoff only (`also=` is not
supported by the checker), so CG0 takes the read share from each wait, returns both to the launch and takes the
write permission back (no instruction; as `kda_backward_packed`'s loader rejoins two read shares through the
launch). At a decay stage's first use both read shares come from the launch's give on `KINV_DONE`.

**Chunks without a state.** Without an initial state a row's first chunk runs no K-state, Q-state or diagonal GEMM;
its `DECAY_DONE` and `DIAG_DONE` commits are then empty and release nothing the TCGEN warp took in the chunk. So the
TCGEN warp takes K_DECAY, Q_DECAY and the diagonal stage only in state chunks, and the chunk that reuses a stage
(two chunks later; four for the diagonal) takes the TCGEN warp's share only when that earlier chunk was a state
chunk. A row's first chunk is always CG0 group 0's (local chunk 0): its diagonal rows go back to the launch, and the
next use takes them from there (group 0) or through the row barrier (group 1), as at a stage's first use. CG0 knows
the earlier chunk's kind from the first serials of its last four rows with chunks, four marker-only registers
(dead in the generated code).

**The diagonal stages.** Every thread zero-fills 16 cells of the four 4 KB stages; CG0 then writes only the
diagonal cell of each 32-byte row (`exp(g_last)` of key `d` lands in row `d`), and the TCGEN warp reads the whole
stage. A CG0 lane `d` owns row `d` of the stage it writes (the union over the 128 lanes is the stage). The rows reach
CG0 through the source's barriers: `__syncthreads` hands every row of every stage to group 0's lane `d`; a stage
whose first chunk falls to group 1 is handed over at the row barrier `bar.sync 5, 256` of the row that uses it first
(the first use is at `serial == stage`). Later uses: `DIAG_READY` → TCGEN → `RESTORE_DONE` of that chunk (its
commit follows the diagonal GEMM) → the CG0 lane of the chunk two later, which keeps the row at the launch until the
stage's next use two chunks after that (the same lane within a row; across rows the row barrier hands it to the
other group when needed). After a chunk without a state the row stays with group 0, as at the first use.
`DIAG_DONE` keeps its wait and hands nothing.

Checks of decomposition.md §1.3: every task is a role's item (a chunk, a row); every link is one source barrier and
every take/give stands at the source's wait/arrive/commit; ids are the source's stages.

## Differences from the original

The links spell the source's own waits (`try_wait.parity.acquire.cta` with the 10^7 hint), arrives
(`mbarrier.arrive.shared.b64`), `arrive.expect_tx` and predicated commits; the rendezvous links take at the source's
`bar.sync` (the zero fill's `__syncthreads` becomes `bar.sync 0, 512`, the whole CTA). The barrier words are named
through shared views at the source's byte offsets (no instruction). Changes 1, 3 and 4 repair defects of the original
(frontier.py `defects`); 2 is kept as in the original; 5-8 are port differences.

1. **TMEM fences** (as `cudnn_sm100_gdn_prefill_f16` changes 1 and 3). After every wait that observes a
   `tcgen05.commit` or another thread's `tcgen05.ld/st`, `tcgen05.fence::after_thread_sync` (after the Tensor Memory takes):
   CG1 after `K_STATE_READY`, `U_ACC_READY`, `O_ACC_READY`, `RESTORE_DONE`; the TCGEN warp after
   `STATE_INP_READY`, `STATE_READ`, `Y_INP_READY`, `U_INP_READY`, `QSTATE_DONE`. Before every CG1 arrive that
   releases TMEM it loaded or stored, `tcgen05.fence::before_thread_sync` (its loads and stores are already waited):
   `STATE_INP_READY`, `STATE_READ`, `Y_INP_READY`, `U_INP_READY`, `QSTATE_DONE`, `TMEM_DONE`. PTX ISA 9.7.18.6.4.2:
   "As tcgen05.ld is an asynchronous operation, the instruction tcgen05.fence::after_thread_sync is needed";
   9.7.18.6.4.4: "the producer threads that issue the asynchronous tcgen05 instructions must explicitly wait for the
   instructions' completion before synchronizing with the consumer threads".
2. **No proxy fences after TCGEN completion waits.** The TCGEN warp's MMAs read K_DECAY, K_RESTORE and the
   intermediate halves through the async proxy (9.7.18.6.5: "The shared memory accesses by tcgen05.mma and tcgen05.cp
   operations are performed in the asynchronous proxy ... Accessing the same memory location across multiple proxies
   needs a cross-proxy fence"); CG0, warp 12 and warp 15 rewrite them with `st.shared`/`stmatrix` after
   `DECAY_DONE`, `RESTORE_DONE` and `INTER_DONE`, with no fence between. Kept as in the original: the checker does
   not report a generic write after an async-proxy read.
3. **V and w stages rewritten by TMA after CG1's `ldmatrix` reads** (as gdn_prefill change 4). Same text. Repaired:
   `fence.proxy.async.shared::cta` in the TMA warp's elected lane after its `V_DONE` and `W_DONE` waits, before it
   rewrites the stage (on the path from CG1's reads to the copy; 9.7.9.26.2 asks for a fence, either side). The
   legacy port fenced in CG1 before the arrives; there it cost 1.2% on the rows without state, in the idle TMA lane
   nothing measurable.
4. **Scheduler slot release** (dynamic scheduler; gdn_prefill change 7). Each consumer warp reads the ticket slot
   with every lane and its elected lane arrives `SCHED_DONE`; `elect.sync` (9.7.14.15) orders no memory;
   `bar.warp.sync` (9.7.14.2) "also guarantee[s] memory ordering among threads participating in barrier". Repaired:
   `__syncwarp()` before the elected arrive.
Port differences (no PTX requirement; MK only, or marker spelling):

5. **The TCGEN warp waits its own `DIAG_DONE` before the state update.** In a state chunk it issues eight diagonal
   GEMMs (M128 N16, accumulators STATE columns `16·k`) and later the state-update GEMM (M128 N128, accumulating into
   STATE columns 0-127). These are no pipelined pair (9.7.18.6.2: "same N and accumulator, shape and kind"), so the
   update must follow the diagonal GEMMs' completion. PTX orders it through CG1: the `U_ACC_READY` commit tracks the
   diagonal GEMMs too, CG1 observes it and only then arrives `U_INP_READY`, and the TCGEN warp's
   `tcgen05.fence::after_thread_sync` after that wait (change 1) orders the update after it. MK relays an observed
   completion through another warp only for returning Tensor Memory, not for ordering the issuing warp's later MMA,
   and reports the pair. The warp waits `DIAG_DONE` (the commit the source makes) right before the `U_INP_READY`
   wait, whose fence serves both; the diagonal GEMMs have completed by then (no measurable cost; placed after the
   wait for CG1 instead of right before the update it cost 2.5%).
6. The launch's init gives are declared by thread 0 (an empty `if (threadIdx.x == 0) {}` in the generated code).
7. The zero fill's `__syncthreads()` is the `diagonal_init` rendezvous's `bar.sync 0, 512`.
8. CG0's four marker-only registers of recent row starts (above), dead in the generated code (the SASS has no
   instruction for them).

## Frontiers

Each frontier is an entry configuration of the original (`get_kernel`'s config: lengths, heads, `num_sms`, the
options; `sm_100a`). The main kernel is persistent: `min(num_sms, rows)` CTAs walk the rows by `tile += grid` or the
dynamic ticket; every ring stage is a CTA's chunk serial modulo its depth. Rings: the raw arrays (5 data and 6 ready
stages; 3 and 4 with checkpoints), K_DECAY/Q_DECAY/K_RESTORE, K_INV, the intermediate halves, QSTATE, O and
checkpoint staging (2), the diagonal stages (4), the ticket slots (8). A one-CTA frontier gives every chunk ring at
least 2 x stages + 1 uses (`ring_wrap_one_cta`: 40 chunks) and the ticket ring 17 or more (18 rows).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 every ring and TMEM handoff reused across chunks and rows (rows of 11 and 9 chunks, two heads, one CTA) | `ring_wrap_one_cta` | small | changes 1, 3 and 5 (`y_inp_no_fence`, `k_state_take_no_fence`, `restore_take_no_fence`, `y_inp_take_no_fence`, `vw_no_proxy_fence`, `state_update_no_diag_wait`); `no_take_q_ready` (TMA), `no_take_q_done` (thread-freed raw stage), `no_take_decay_done` (commit-freed stage), `no_take_decay_ready` (thread-filled stage), `no_take_k_state_ready` (commit into TMEM), `no_take_y_inp_ready` (TMEM handed back), `no_give_q_ready` (TMA arming), `no_give_q_done` (arrivals), `no_give_decay_done` (commit); `no_group_barrier` (named barrier), `no_decay_publish_fence` (proxy fence), `no_u_load_wait` (wait::ld), `no_y_store_wait` (wait::st), `no_output_read_wait` (bulk `wait_group.read`) |
| S2 rows of no chunks (CG1 copies the state; every other role skips), one-token rows | `unpeeled_ckpt_init_dynamic_one_cta`, `unpeeled_ckpt`, `over_capacity_direct` (64 empty rows), the `CONFIGS` with `(31, 0, 63, 1)` | small | `empty_row_final_state_short` |
| S3 the diagonal stages' first uses (the zero fill; a stage first used by CG0 group 1, handed over at the row barrier), tails (1-token last chunks), full tiles (no tail), the teardown | `ring_wrap_one_cta`, `two_chunk_rows`, `full_tiles` | small | `no_diagonal_init_barrier`, `no_cg0_row_barrier`, `tmem_done_no_fence` (change 1) |
| S4 the dynamic ticket across CTAs; the prologue's descriptors and work rows read by the main launch | `pairwise_00` (two CTAs, split rows); every frontier | small | `sched_no_warp_sync` (change 4), `no_kqv_tensormap_acquire` |
| S5 initial state (the seed; with checkpoints its checkpoint) | `ring_wrap_init_ckpt_one_cta`, `unpeeled_ckpt_init_dynamic_one_cta` | small | `seed_no_fence` (change 1) |
| S5 checkpoints (16 tokens: every chunk staged, `STATE_READ`; the zero checkpoint without an initial state; more than four sequences: CG1's unpeeled loop) | `ring_wrap_init_ckpt_one_cta`, `unpeeled_ckpt`, `unpeeled_ckpt_init_dynamic_one_cta` | small | `state_read_take_no_fence` (change 1), `no_take_state_read`, `no_take_ckpt_ready`, `no_take_ckpt_done`, `no_ckpt_staging_fence`, `no_zero_ckpt_fence` |
| S5 the prologue: staged rows sorted across warps; over 4096 rows written in order | `sort_64_rows`, `over_capacity_direct` | small | `no_sort_barrier` |
| S5 the other synchronization parameters pairwise (initial/final state, cadence, dynamic, staged rows, split, one or several CTAs) | 9 of the 14 `CONFIGS` (`covering` over those parameters, with the cases above) | small | |
| S6 the dynamic ticket on one CTA: all 18 rows (3 empty), the eight-slot ticket ring reused | `unpeeled_ckpt_init_dynamic_one_cta` | small | `sched_no_done_wait`, `sched_no_warp_sync`, `no_take_q_done` |
| S7 the benchmark rows' per-CTA work on fewer CTAs: `perf_b4_s2048` (two rows of 128 chunks a CTA) without and with state, `perf_b1_s8192` (512 chunks a CTA) | `large_b4_s2048_h8_16cta_nostate`, `large_b4_s2048_h8_16cta_state`, `large_b1_s8192_h4_4cta_nostate` (71-122 s recorded before the rebase to 4c18def3; not rechecked since) | large | |
| pressure | `pressure_perf_b4_s2048_h64_nostate`, `pressure_perf_b4_s2048_h64_state` (148 CTAs, 256 rows; est. 560-600 s: the large rows x 8; within the limit only if the NumSim floor is 112 s or more) | pressure | |
| PDL | none: no `griddepcontrol` | | |
| `sm_110a` specializations (`short_epilogue_live_ranges`, `uniform_generated_order`) | none: the frontiers are `sm_100a` (Known gaps) | unreachable | |

- Small: the `CONFIGS` frontiers are those `covering` picks over the synchronization parameters, with the
  constructed cases covered: 9 of 14. Removed `pairwise_08`, `pairwise_09`, `pairwise_10`, `pairwise_12`,
  `pairwise_13` (their synchronization parameters and pairs are taken; the rest of their values are dtypes, gate
  modes, L2 norm, beta sigmoid, GQA ratios).
- Changed `unpeeled_ckpt_init` (two CTAs, two heads) to `unpeeled_ckpt_init_dynamic_one_cta` (one CTA, three heads:
  18 rows; S6: no frontier put the dynamic ticket on one CTA, nor more than 8 tickets on a CTA).
- Added `pressure` (was none).
- `gpu_only`: the `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value of every
  parameter and every pair of values of the dtypes, `cu_dtype`, the state, checkpoint, L2 norm, gate, beta, scheduler,
  order and split options (`covering`): `pairwise_08`, `pairwise_09` (was none).
- Controls 104 -> 36. Added `sched_no_done_wait` (S6), `empty_row_final_state_short` (S2). `no_cg0_row_barrier`
  also on `two_chunk_rows` (its situation, which no control was bound to). Removed by class: the link controls but 12
  (above): takes of a TMA-filled raw stage `k/v/w/gate/beta_ready` (`no_take_q_ready`); of a thread-freed stage
  `k/v/w/gate/beta_done`, `kinv_done`, `o_stg_done` (`no_take_q_done`); of a commit-freed stage `inter_done`,
  `diag_done`, `restore_done` (`no_take_decay_done`); of a thread-filled stage `diag_ready`, `tinv_ready`, `a_ready`,
  `o_stg_ready` (`no_take_decay_ready`); of TMEM a commit fills `u_acc_ready`, `o_acc_ready` (`no_take_k_state_ready`);
  of TMEM threads hand back `state_inp_ready`, `u_inp_ready`, `qstate_done` (`no_take_y_inp_ready`); every other
  give: TMA (`no_give_q_ready`), arrivals (`no_give_q_done`), commits (`no_give_decay_done`). The original's own:
  `no_diag_publish_fence`, `no_tinv_publish_fence`, `no_a_publish_fence`, `no_o_staging_fence`
  (`no_decay_publish_fence`), `no_output_tensormap_acquire` (`no_kqv_tensormap_acquire`).
- Repair controls: one per (situation, mechanism) of each change. Change 1: before a CG1 arrive `y_inp_no_fence`
  (for `u_inp_no_fence`, `state_inp_no_fence`, `qstate_done_no_fence`), the seed `seed_no_fence`, the teardown
  `tmem_done_no_fence`; CG1 after a commit's wait `k_state_take_no_fence` (for `u_acc_take_no_fence`,
  `o_acc_take_no_fence`), STATE kept across a row's chunks `restore_take_no_fence`; the TCGEN warp after CG1's release
  `y_inp_take_no_fence` (for `state_inp_take_no_fence`, `u_inp_take_no_fence`, `qstate_take_no_fence`), the
  checkpoint path's `state_read_take_no_fence`. Change 3: `vw_no_proxy_fence`. Change 4: `sched_no_warp_sync`.
  Change 5: `state_update_no_diag_wait`.
- Cost: `perf_b4_s{2048,4096,8192}_h64_nostate`'s per-CTA work on 16 CTAs. Timed: the 18 `BENCH_CONFIGS`.

## Known gaps

- **Upstream checkers, one launch at a time** (as gdn_prefill): the main kernel on the prologue's work rows and
  host-encoded per-sequence descriptors.
- `short_epilogue_live_ranges` and `uniform_generated_order` are `sm_110a` specializations; the frontiers are
  `sm_100a`, the benchmark's architecture.
- **MK gaps met here** (each worked around in the decomposition, none relaxed): a take recovers write permission from
  one handoff only (`also=`/`prior=` unsupported: the launch rejoin above); an empty `tcgen05.commit` hands back no
  share the warp took in that item (state-chunk-only shares above); a completion relayed through
  another warp does not order the issuing warp's later MMA (change 5).
- **Performance.** The rows without state run 0.9-3.5% slower than the original (with state -0.5-1.4%). Bisected on
  KCoral: every scaffolding marker and change 5 cost nothing (all repairs removed: 0.997); the TMEM fences nothing;
  the cost is the proxy fences of changes 2 (CG0's two: about 2% together, warps 12 and 15: about 0.7%), PTX-required
  repairs with no other placement after their waits.
