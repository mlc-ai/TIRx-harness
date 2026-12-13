# cuDNN SM100 GDN FP16/BF16 backward port plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/linear_attention/gdn_bprop_f16.py"
sha256 = "82413c62ddb3ae7cea1df129f4e76a75b420ecf5b928810afbddbd6dd6c26420"
```

The original imports one helper module of the same revision, host code only (the cuDNN reference launch's work rows
and device): `tirx_kernels/ported/cudnn/linear_attention/_frost.py`, sha256
`b2991100e3fdd78fd701b54f4d6d61ec33e4865ccc4def1f08c6760d9692212a`. No device code comes from it, so it is not
copied; `original.py` imports it from the installed package of the pinned revision. The original's host code also
prepares the entering-state checkpoints with the cuDNN reference recompute; the frontiers' GPU inputs fill them with
random values instead (the checkpoints are an input of both kernels; their values change no synchronization).

The legacy port (since removed) annotated the PyPI 0.1.2.post1 copy with the retired Tile/boundary API
and was never accepted. Its markers do not exist in the current API, so the program is not migrated; this port
starts from the current source.

## Kernel

The template is [cudnn_sm100_gdn_prefill_f16](../cudnn_sm100_gdn_prefill_f16/plan.md) and
[cudnn_sm100_gdn_recompute_f16](../cudnn_sm100_gdn_recompute_f16/plan.md), the same family and engine: the same
prologue (8 descriptor arrays: Q, K, V, dO, checkpoints, dQ, dK, dV; warps 0-7), the same persistent main kernel
with 12 warps, TMEM mailbox, work rows, static or dynamic scheduler (the TMA warp's ticket, 11 consumer warps), and
`try_wait.parity.acquire.cta` waits (here with a time hint of 0). What differs: every work row runs its chunks in
reverse, almost every ring has one stage (K two; gate, beta and the ticket two), and the chunk is 17 GEMMs whose
operands pass between the MMA warp, CG0 and CG1 through Tensor Memory and shared memory.

Main kernel: `num_sms` persistent CTAs (the argument, not clamped to the rows), 232448 bytes of shared memory, 512
TMEM columns. TMEM columns: DSTATE 0-127 (f32 dstate), DVDK 128-191 (dU, then dK), DSTATE_INP 192-255 (packed
dstate, then the dQ accumulator), ACC0 256-319 (KK, K·S, dY, dM), ACC1 320-383 (A, U, dA), INP0 384-415 (packed
dO'; with INP1 the dK-state accumulator), INP1 416-447 (packed dU, then dY'), Y 448-479 (packed Y, then Q), GK 480-511
(packed G). Shared memory: barriers 0-1055, the ticket ring 1056, the TMEM mailbox 1072, cumsumlog / cumprod / beta
rings (2 × 256 B) at 1152 / 1664 / 2176, then Q (16 KB), K (2 × 16 KB), dO (16 KB), the checkpoint STATE (32 KB),
T_inv (8 KB), KK (8 KB: the raw KK tile, then CG0's dgate partials), A/dA (8 KB), dM (8 KB), V/U (16 KB: V, then U),
DSTATE (32 KB: the packed dstate, then CG1's dQ·Q partials), dQ / dK / dV staging (16 KB each; dQ's also holds
CG1's dY·Y and dY·G partials, dV's is dY).

Roles: CG0 warps 0-3, CG1 warps 4-7, MMA warp 8 (allocates TMEM), TMA warp 9 (also the ticket producer), gate/beta
warp 10, epilogue warp 11.

Per chunk `c` (reverse order; "state chunk": `c >= first_state_chunk`, i.e. every chunk with an initial state,
else every chunk but 0; `have_dstate`: `use_dstate_in` or not the row's first processed chunk):

| GEMM | Waits | A × B → D | Commits |
|---|---|---|---|
| M1 | `K_READY[k]` | K × K → ACC0 (M64) | `KK_READY` |
| M2 | `Q_READY` | Q × K → ACC1 (M64) | `A_ACC_READY` |
| M3 (state) | `STATE_READY`, `KK_DONE` | STATE × K → ACC0 | `K_STATE_READY` |
| M4 (have_dstate) | `DSTATE_INP_READY`, `DK_TOTAL_DONE` (always) | DSTATE_INP (TMEM) × K → DVDK | `DU_SCALE_READY`, `DSTATE_INP_DONE` |
| M5 (state) | `DO_READY` (always), `DQ_TOTAL_DONE` | STATE^T × dO → DSTATE_INP | `DQ_SCALE_READY` |
| M6 | `A_READY`, `DU_SCALE_DONE` (have_dstate) | dO^T × A^T → DVDK (accumulate: have_dstate) | `DU_TOTAL_READY` |
| M7 | `DO_PRIME_READY`, `DSTATE_SCALE_DONE` | INP0 (TMEM) × Q^T → DSTATE (accumulate: have_dstate) | — |
| M8 | `TINV_READY`, `Y_READY` | Y (TMEM) × T_inv → ACC1 | `U_ACC_READY` |
| M9 | `DU_INP_READY` | INP1 (TMEM) × T_inv^T → ACC0 | `DY_ACC_READY` |
| M10 (have_dstate) | `U_READY` (always), `DSTATE_SMEM_READY` | DSTATE^T × U → DVDK | `DK_SCALE_READY` |
| M11 | — | dO × U → ACC1 (M64) | `DA_ACC_READY`, `DO_MMA_DONE` |
| M12 | `DV_STG_READY` | dY × U → ACC0 (M64) | `DM_ACC_READY`, `V_MMA_DONE` |
| M13 | `DYP_INP_READY` | INP1 (TMEM) × K^T → DSTATE (accumulate) | `DSTATE_ACC_READY` |
| M14 | `DK_SCALE_DONE` (have_dstate), `DA_READY` | Q^T × dA^T → DVDK (accumulate: have_dstate) | `DK_ATTN_READY`, `Q_MMA_DONE` |
| M15 | `DQ_SCALE_DONE` (state) or `DQ_TOTAL_DONE` | K^T × dA → DSTATE_INP (accumulate: state) | `DQ_TOTAL_READY`, `A_DONE` |
| M16 (state) | — | STATE^T × dY → INP0+INP1 (N64 f32) | `DK_STATE_READY`, `STATE_MMA_DONE`; always `SDV_DONE` |
| M17 | `DM_ACC_DONE`, `DK_ATTN_DONE` | K^T × dM^T + K^T × dM → DVDK (accumulate) | `DK_TOTAL_READY`, `K_MMA_DONE[k]` |

CG0 (128 threads, each warp its 16 rows / its TMEM quadrant): gate and beta rows; KK epilogue into KK (`KK_DONE` in
state chunks); A epilogue into the A tile (`A_DONE`, `A_READY`); the pair-free inverse of KK into T_inv (`bar.sync
2, 128` between levels; `bar.sync 3, 64` inside the last level) and its beta scaling (`TINV_READY`); the dQ state
scaling in TMEM (`DQ_SCALE_READY/DONE`); the dstate·state dot product over DSTATE and STATE (`DSTATE_SMEM_READY`,
`STATE_DOT_DONE`); the dK state scaling (`DK_SCALE_READY/DONE`, reading K); dA into the A tile (`DA_ACC_READY`,
`DA_READY`); dM into the dM tile (`DM_ACC_READY`, `DM_ACC_DONE`); the dK attention readout (`DK_ATTN_READY/DONE`);
the dbeta and dgate reductions in place in the beta and cumsumlog stages (`DBETA_CG1_READY`, `DGATE_CG1_READY`,
through KK as scratch); `K_CG0_DONE`, `GATE_DONE`, `BETA_DONE`.

CG1 (128 threads): with `use_dstate_in` the row's seed (dstate_in into DSTATE and DSTATE_INP, the packed copy into
DSTATE smem); per chunk the DSTATE rescale (`DSTATE_SCALE_DONE`), dO' into INP0 (`DO_READY`, `DO_PRIME_READY`), the
dU rescale (`DU_SCALE_READY/DONE`), Y and G from V and K·S (`V_READY`, `K_STATE_READY`, `Y_READY`), dU into INP1
(`DU_TOTAL_READY`, `DU_INP_READY`), U into the V stage (`U_ACC_READY`, `U_READY`), dY' into INP1 and dY into the dV
staging (`DY_ACC_READY`, `DYP_INP_READY`, `DV_STG_DONE`, `SDV_DONE`, `DV_STG_READY`), the dY·Y and dY·G partials in
the dQ staging and the dbeta / dgate partials (`DQ_STG_DONE`, `bar.sync 5, 128`, `BETA_DONE`, `DBETA_CG1_READY`), Q
into Y (`Q_CG1_DONE`), dQ into the dQ staging (`DQ_TOTAL_READY/DONE`, `DQ_STG_READY`), the dQ·Q partials in DSTATE
smem (`GATE_DONE`, `DGATE_CG1_READY`), the DSTATE_INP restage (`DSTATE_ACC_READY`, `DSTATE_INP_DONE`,
`DSTATE_INP_READY`), dK into the dK staging (`DK_STG_DONE`, `DK_STATE_READY`, `DK_TOTAL_READY/DONE`,
`DK_STG_READY`), the packed dstate into DSTATE smem (`STATE_DOT_DONE`, `DSTATE_SMEM_READY`); after the row the final
`DSTATE_ACC_READY`, d_initial_state and (without `use_dstate_in`) `DSTATE_SCALE_DONE`; an empty row's
d_initial_state copy.

TMA warp: per chunk K, Q, V, dO and (state chunks) the checkpoint, each after its done barriers, armed with a
predicated `arrive.expect_tx` and issued by the elected lane (`pred=leader`). Gate/beta warp: the gate prefix scan
and beta of the next chunk (`GATE_READY`, `BETA_READY` or `cp.async.mbarrier.arrive.noinc`), one chunk ahead, then
the current chunk's dgate suffix scan and dbeta from the stages (`GATE_DONE`, `BETA_DONE`) to global memory.
Epilogue: per chunk the dV, dQ and dK stores through the per-sequence descriptors (elected issuer), then
`wait_group.read 2/1/0` and `DV_STG_DONE`, `DQ_STG_DONE`, `DK_STG_DONE`.

## Synchronization of the original

As the prefill's (its plan's table): the prologue's `__syncthreads` are internal to `order_work`; its descriptor
writes and release fences belong to `publish_descriptors`; barrier init, TMEM allocation and `bar.sync 1, 288`, the
scheduler (`SCHED_READY`/`SCHED_DONE`, the ticket), the work-row loads, the per-row tensormap acquires, a_log /
dt_bias loads, the producers' and consumers' final drains, `TMEM_DONE` and the deallocation are Residual;
`bar.sync 2` / `bar.sync 3` (CG0's inverse and reductions), `bar.sync 5` (CG1's reductions), shuffles, `mma.sync`,
`ldmatrix` / `stmatrix` are internal to the CG0 / CG1 tasks, except CG0's `bar.sync 2` at the start of a chunk
(`reverse_index > 0`), which orders the previous chunk's dgate partials before the KK tile is rewritten: a
`NamedBarrier(rendezvous=True)` link between the two chunk tasks (the KDA backward's barrier 1, kda_backward_packed
plan.md). The epilogue's bulk commits and `wait_group.read` are internal to its store task. Every other mbarrier is
an `Mbarrier` link.

## Decomposition

Tasks (item `(tile, chunk)` unless stated; `tile` is the work-row index):

| Task | Role | Instance |
|---|---|---|
| `publish_descriptors` | prologue warp `a` (0-7), elected lane | item `a`; entered twice: the template load, then the publication |
| `order_work` | prologue, all threads (`run_order`) | item 0 |
| `load_chunk` | TMA warp | per chunk: K, Q, V, dO, checkpoint |
| `prefetch` | gate/beta warp | per chunk: gate scan and beta of the chunk |
| `store_gradients` | gate/beta warp | per chunk: dgate and dbeta of the chunk |
| `mma` | MMA warp | per chunk: M1-M17 |
| `zero_inverse` | CG0 | item 0: the T_inv zero fill before the first row |
| `cg0_chunk` | CG0 | per chunk |
| `seed_dstate` | CG1 | `tile` (`use_dstate_in`, rows with chunks) |
| `cg1_chunk` | CG1 | per chunk |
| `finish_row` | CG1 | `tile`, after the chunks: final dstate, d_initial_state |
| `copy_dstate0` | CG1 | `tile`, a row of no chunks (`use_dstate0`, `wstart == 0`) |
| `store_chunk` | epilogue | per chunk: the dV, dQ, dK stores |

Most barriers have one stage, and the MMA warp, CG0 and CG1 hand the same buffers back and forth several times per
chunk. A buffer read by two roles is given as two read shares (one `owns=` with the piece twice, the KDA idiom), and
a reader that waits on no barrier of the producer receives its share from the MMA warp, on the first commit it
waits for after the MMA warp acquired the buffer (the commit follows the MMA warp's wait, so it orders the producer's
writes before the reader). Two done barriers waited back to back by one producer (`K_MMA_DONE` and `K_CG0_DONE`,
`Q_MMA_DONE` and `Q_CG1_DONE`, `DV_STG_DONE` and `SDV_DONE`) each return one read share: the producer takes each
share at its wait, returns it to its own Launcher, and takes W back from the Launcher after the second wait (the
same threads, program order; MK does not support `prior=`). Each of the two barriers' initial phase is the
launch's init give of one read share (a `[shared]` MK change: init gives of several reader barriers may each
issue a read share of never-written bytes; `TIRx-harness tools/tests/analysis_tools/megaverify/permissions/test_two_reader_barriers.py`). The MMA warp keeps one
of its two read shares while it gives the other on a commit and keeps issuing GEMMs on the buffer (a `[shared]`
MK change: work the committing thread issues after the commit belongs to the share it still holds;
`TIRx-harness tools/tests/analysis_tools/megaverify/tcgen/test_tcgen_duplicate_read_share_commit.py`).

Shared memory (R: read share):

| Buffer | Path per chunk |
|---|---|
| Q | TMA → `q_ready` → MMA (two shares) → `du_total_ready` → CG1 (one share) → `q_cg1_done`; MMA's share `q_mma_done` → TMA |
| K[k] | TMA → `k_ready` → MMA (two shares) → `kk_ready` → CG0 → `k_cg0_done`; MMA's share `k_mma_done` → TMA |
| V/U | TMA → `v_ready` → CG1 (reads V, writes U) → `u_ready` → MMA → `v_mma_done` → TMA |
| dO | TMA → `do_ready` → MMA and CG1 (a share each); CG1's share → `u_ready` → MMA; both → `do_mma_done` → TMA |
| STATE | TMA → `state_ready` → MMA (two shares) → `dq_scale_ready` → CG0 → `da_ready` → MMA; both → `state_mma_done` → TMA |
| T_inv | CG0 → `tinv_ready` → MMA → `da_acc_ready` → CG0; CG0 keeps it between chunks (launch) |
| KK | CG0 only: to the next chunk by the `bar.sync 2` rendezvous within a row; at a row's last chunk on `gate_done` to the gate/beta warp, which returns it to the launch and hands it back on the next row's first `gate_ready` (the source's order: the next row's first `GATE_READY` follows the gate/beta warp's wait for the last `GATE_DONE`) |
| A/dA | CG0 (A, after `a_done`) → `a_ready` → MMA → `da_acc_ready` → CG0 (dA) → `da_ready` → MMA → `a_done` |
| dM | CG0 → `dm_acc_done` → MMA (GEMM 17) → `dk_total_ready` → CG1 → `dk_total_done` → MMA (the next chunk) → `da_acc_ready` → CG0 (GEMM 17's read completes only at its commit, which only CG1 waits) |
| DSTATE smem | CG1 → `dstate_smem_ready` → CG0 and MMA (a share each); CG0's → `da_ready` → MMA; both → `dq_total_ready` → CG1 (writes its dQ·Q partials, then restages); without `have_dstate` CG1 keeps it (launch) |
| dQ / dK staging | CG1 → `dq_stg_ready` / `dk_stg_ready` → epilogue → `dq_stg_done` / `dk_stg_done` → CG1 |
| dV staging | CG1 → `dv_stg_ready` → epilogue and MMA (a share each) → `dv_stg_done`, `sdv_done` → CG1 |
| cumsumlog, beta | gate/beta → `gate_ready`, `beta_ready` → CG0, CG1 (a share each); CG0's → `tinv_ready`, CG1's → `du_inp_ready` → MMA → `dy_acc_ready` → CG1 (writes) → `dgate_cg1_ready`, `dbeta_cg1_ready` → CG0 (writes) → `gate_done`, `beta_done` → gate/beta |
| cumprod | as cumsumlog, read only: CG0 keeps its share to `gate_done`; CG1's goes through the MMA warp and back to `gate_done` |

The gate/beta warp's chunk stages go back to the launch after its stores and are taken again by its next prefetch
into them, per lane (each lane reads and writes its own two cells).

Tensor Memory (CG0 and CG1: each warp its 32-lane quadrant; the MMA warp all 128 lanes):

| Region | Path per chunk |
|---|---|
| ACC0 | MMA (M1) → `kk_ready` → CG0 → `kk_done` (state chunks) or `tinv_ready` → MMA (M3) → `k_state_ready` → CG1 → `du_inp_ready` → MMA (M9) → `dy_acc_ready` → CG1 → `dv_stg_ready` → MMA (M12) → `dm_acc_ready` → CG0 → `dk_attn_done` → MMA (kept to the next chunk) |
| ACC1 | MMA (M2) → `a_acc_ready` → CG0 → `a_ready` → MMA (M8) → `u_acc_ready` → CG1 → `u_ready` → MMA (M11) → `da_acc_ready` → CG0 → `da_ready` → MMA (kept) |
| DVDK | `dk_total_done` → MMA (M4) → `du_scale_ready` → CG1 → `du_scale_done` → MMA (M6) → `du_total_ready` → CG1 → `du_inp_ready` → MMA (M10) → `dk_scale_ready` → CG0 → `dk_scale_done` → MMA (M14) → `dk_attn_ready` → CG0 → `dk_attn_done` → MMA (M17) → `dk_total_ready` → CG1 → `dk_total_done` |
| DSTATE_INP | CG1 (restage or seed) → `dstate_inp_ready` → MMA (M4, M5) → `dq_scale_ready` → CG0 → `dq_scale_done` → MMA (M15) → `dq_total_ready` → CG1; at a row's last chunk without `use_dstate_in` back on `dq_total_done` |
| DSTATE | CG1 (seed, rescale) → `dstate_scale_done` → MMA (M7, M13) → `dstate_acc_ready` → CG1 (restage, the next rescale, the final loads) |
| INP0, INP1 | CG1 → `do_prime_ready` (INP0), `du_inp_ready` (INP1) → MMA → `dy_acc_ready` (INP1) → CG1 → `dyp_inp_ready` → MMA (M13; M16 writes both) → `dk_state_ready` (state) or `dstate_acc_ready` → CG1 |
| Y | CG1 → `y_ready` → MMA (M8) → `u_acc_ready` → CG1 (reads Y, writes Q) |
| GK | CG1 only |

`dstate_inp_done`, `state_dot_done`, the CG1 half of `beta_done` and the M4 commit carry no memory (their order is
already given by the links above). Memory a role keeps between its items goes back to the launch at the end of the
item and is taken again by the same threads: the MMA warp ACC0 and ACC1; CG0 T_inv; CG1 Y, GK, INP0, INP1, DSTATE
(between chunks of a row), DSTATE smem and DSTATE_INP (at a row's end).

Global memory: the Q, K, V, dO and checkpoint boxes (R, through the row's descriptors) and the descriptor images are
taken by `load_chunk` and kept (the copies read them after the issue); gate, beta, a_log and dt_bias rows (R) by
`prefetch`; the dgate and dbeta rows (W) by `store_gradients`, the dQ, dK, dV boxes (W) by `store_chunk`, and
d_initial_state (W) and dstate_in (R) of the row's (sequence, head) by the CG1 tasks that touch them, all kept. The
prologue's tasks keep the work rows, work count, scheduler cells and descriptor slots they write.

Checks of decomposition.md §1.3: every task is a role's item (a chunk, a row); every link is one source barrier and
every take / give stands at the source's wait / arrive / commit; ids are the source's stages.

## Differences from the original

The links spell the source's own waits (`try_wait.parity.acquire.cta` with hint 0), arrives, predicated
`arrive.expect_tx` and commits, and `cp.async.mbarrier.arrive.noinc` (spelled `.shared::cta`). The barrier words
and the TMEM mailbox are named through shared views at the source's byte offsets (no instruction).

Numbering follows the prefill's plan; changes the prefill has but this kernel does not (8, 9, 10) are absent.

1. **TMEM fences after a wait** (defect). `tcgen05.fence::after_thread_sync` after every wait that observes a
   `tcgen05.commit` or another thread's `tcgen05.ld/st` (after the Tensor Memory links' takes; one fence after waits
   back to back): CG0 after `KK_READY`, `A_ACC_READY`, `DQ_SCALE_READY`, `DK_SCALE_READY`, `DA_ACC_READY`,
   `DM_ACC_READY`, `DK_ATTN_READY`; CG1 after `DSTATE_ACC_READY`, `DU_SCALE_READY`, `K_STATE_READY`,
   `DU_TOTAL_READY`, `U_ACC_READY`, `DY_ACC_READY`, `DQ_TOTAL_READY`, `DSTATE_INP_DONE`, `DK_STATE_READY`,
   `DK_TOTAL_READY`; the MMA warp after `KK_DONE`, `DK_TOTAL_DONE`, `DQ_TOTAL_DONE`, `A_READY`, `DU_SCALE_DONE`,
   `DSTATE_SCALE_DONE`, `Y_READY`, `DU_INP_READY`, `U_READY`, `DV_STG_READY`, `DYP_INP_READY`, `DA_READY`,
   `DQ_SCALE_DONE`, `DK_ATTN_DONE`. PTX ISA 9.5 §9.7.18.6.4.2: "As tcgen05.ld is an asynchronous operation, the instruction
   tcgen05.fence::after_thread_sync is needed"; §9.7.18.6.4.4 the same after waiting a peer's `tcgen05.ld`. The
   source has none.
2. **CG0's TMEM releases** (defect). `tcgen05.wait::ld; tcgen05.fence::before_thread_sync` after the KK stores
   (before `KK_DONE`, or the ACC0 release at `TINV_READY` in a chunk without state), before `A_READY` and before
   `DA_READY`; `tcgen05.fence::before_thread_sync` before `DQ_SCALE_DONE`, `DK_SCALE_DONE`, `DK_ATTN_DONE` (whose
   existing `wait::ld` also covers the dM loads, so ACC0 goes back to the MMA warp there). `TMEM_DONE` follows the
   last of these fences with no TMEM access between (§9.7.18.6.3), so it needs none (as in gdn2_bprop).
   §9.7.18.6.4.4: "the producer threads that issue the asynchronous tcgen05 instructions must explicitly wait for the
   instructions' completion before synchronizing with the consumer threads"; §9.7.18.6.4.5: a register dependency
   does not order the load's access, "tcgen05.wait::ld must be used".
3. **CG1's TMEM releases** (defect). `tcgen05.fence::before_thread_sync` before `DSTATE_SCALE_DONE`,
   `DO_PRIME_READY`, `DU_SCALE_DONE`, `Y_READY`, `DSTATE_INP_READY` and `DK_TOTAL_DONE` (`TMEM_DONE` follows the last
   such fence with no TMEM access between, so it needs none);
   `tcgen05.wait::ld; tcgen05.fence::before_thread_sync` before `DU_INP_READY` (the K·S and dU loads; GEMM 9
   rewrites ACC0, GEMM 10 or 14 DVDK), `U_READY` (the U loads; GEMM 11 rewrites ACC1), `DYP_INP_READY` (the dY
   loads; GEMM 12 rewrites ACC0 after `DV_STG_READY`), `DQ_TOTAL_DONE` (the dQ loads; DSTATE_INP is rewritten), and
   after the d_initial_state loads (the next row rewrites DSTATE). Same sections as 2.
4. **Proxy fences** (defect). The MMA warp reads the A/dA tile (GEMMs 6, 14, 15), the dV staging (GEMMs 12, 16)
   through the async proxy; CG0 rewrites the tile with `stmatrix` after `A_DONE` and `DA_ACC_READY`, CG1 the staging
   after `SDV_DONE`. CG1 reads the Q stage with `ldmatrix` and the next TMA load rewrites it after `Q_CG1_DONE`.
   §9.7.9.26.2: "Accessing the same memory location across multiple proxies needs a cross-proxy fence". Repaired:
   `fence.proxy.async.shared::cta` in CG1 before the `Q_CG1_DONE` arrive. The A/dA tile and the dV staging are kept as
   in the original: the checker does not report a generic write after an async-proxy read. The source's own fences
   already cover V and dO (CG1's fence before `U_READY`, which the MMA warp waits before the commits that release
   them) and the checkpoint (CG0's fence before `DA_READY`).
   Upstream Racecheck reports the Q-stage race on the original ("no generic->async proxy bridge", CG1's read, the
   TMA warp's write) on `ring_wrap_one_cta` and `dynamic_uneven`.
7. **Scheduler slot release** (defect, prefill change 7): `__syncwarp()` before the elected `SCHED_DONE` arrive.
   `elect.sync` (§9.7.14.15) orders no memory; `bar.warp.sync` (§9.7.14.2) "also guarantee[s] memory ordering among
   threads participating in barrier".
11. **Port difference: the dot product only where it is used.** CG0 reads DSTATE smem and the checkpoint for the
   dstate·state dot product in every chunk, but uses it only when the chunk has both (`have_dstate` and a state
   chunk). Elsewhere one of the two reads has no wait of this chunk before it: DSTATE in a row's first chunk without
   `use_dstate_in` (no `DSTATE_SMEM_READY`), STATE in chunk 0 without an initial state (no checkpoint load). They
   race with nothing (the next write of either follows a chain through the gate/beta warp or the MMA warp), but the
   reads cannot be declared without a share from a role that does not hold one. The loads and products are
   predicated on the condition the source uses for the result; the outputs are unchanged. Upstream Synccheck reports
   the unguarded read of the never-loaded checkpoint on the original (`basic_bf16_full`: "shared memory read ...
   includes uninitialized byte"), and not on the erased program.
12. **CG1's dQ·Q partials** (defect, new). CG1's 128 threads write their dQ·Q partials into DSTATE smem bytes
   0-1023, join at `bar.sync 5`, and threads 0-63 read them back; the same chunk then writes the packed dstate into
   DSTATE smem (threads 0-7 write rows 0-7, bytes 0-1023), or the next row's seed does, with no CG1 join after the
   reads: warp 1's reads and warp 0's writes are not ordered. Memory model (§8.7.1 / §8.9.5): two conflicting
   accesses not related in causality order are a data race. Repaired: `bar.sync 5, 128` before the packed-dstate
   staging block, in every chunk (the prefill and dQ staging have the same join: the source's second `bar.sync 5`
   before the dQ staging).
13. **Port difference: `STATE_DOT_DONE` generations.** CG0 arrives on it in every chunk; CG1 waits it only before
   the packed-dstate staging (not in a row's last chunk) and advances its parity in every chunk, so the generation of a
   row's last chunk is never consumed when CG0 arrives the next one. MK's generation rule (impl-contracts M-gen) and
   upstream Synccheck require a wait consuming generation g before an arrive of g+1; PTX does not. CG0 arrives only
   in the chunks where CG1 waits (`chunk >= wstart + 1`), and CG1 advances its parity with the wait: the waited
   generations are the source's.

## Frontiers

Each frontier is an entry configuration of the original (`get_kernel`'s config: lengths, heads, `num_sms`, the
options; `sm_100a`); the GPU runs the same configuration. The main kernel is persistent: `num_sms` CTAs walk the rows
by `tile += num_sms` or the dynamic ticket; every ring stage is a CTA's chunk serial modulo its depth. Rings: K, gate,
beta and the ticket slots (2 stages); every other buffer and TMEM handoff has one stage. A one-CTA frontier gives
every ring at least 2 x stages + 1 uses (`ring_wrap_one_cta`: 8 chunks; `dynamic_state_one_cta`: 8 chunks and 6
tickets after the first row).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 every ring, one-stage buffer and TMEM handoff reused across chunks and rows (rows of 6 and 2 chunks, one CTA) | `ring_wrap_one_cta` | small | changes 1-4 (`kk_ready_take_no_fence`, `dstate_scale_take_no_fence`, `kk_release`, `dq_scale_done_fence`, `du_inp_load_wait`, `y_ready_fence`, `q_cg1_proxy_fence`), changes 12, 13 (`dstate_partials_join`, `state_dot_done_every_chunk`); `no_take_k_ready` (TMA), `no_take_k_mma_done` (commit-freed stage), `no_take_k_cg0_done` (thread-freed stage), `no_take_gate_ready` (thread-filled stage), `no_take_kk_ready` (commit into TMEM), `no_take_du_inp_ready` (TMEM handed back), `no_give_k_ready` (TMA arming), `no_give_k_cg0_done` (arrivals), `no_give_kk_ready` (commit), `no_give_beta_ready` (cp.async arrive); `no_inverse_first_barrier` (named barrier in a task), `no_dgate_scratch_barrier` (the KK rendezvous across chunks), `no_a_tile_fence`, `no_k_read_fence` (proxy fences), `no_dk_attn_load_wait` (wait::ld), `no_restage_store_wait` (wait::st), `no_dv_read_wait` (bulk `wait_group.read`) |
| S2 rows of no chunks (CG1's d_initial_state copy; every other role skips), one-token rows, a CTA without rows | `dynamic_state_one_cta`, `state_io`, `sort_64_rows`, `over_capacity_direct`, `beta_sigmoid` (3 CTAs, 2 rows) | small | `empty_row_dstate0_short` |
| S3 a row's first processed chunk (no dstate without `use_dstate_in`; chunk 0 without a checkpoint), 1- and 17-token tails, a row's last chunk (KK to the gate/beta warp), the teardown | `ring_wrap_one_cta`, `dynamic_state_one_cta` | small | `dot_unguarded` (change 11), `no_tmem_done_wait` |
| S4 the dynamic ticket across CTAs; the prologue's descriptors and work rows read by the main launch | `split_dstate_dynamic`, `dynamic_scheduler` (two CTAs); every frontier | small | `sched_warp_sync` (change 7), `no_load_tensormap_acquire` |
| S5 dstate in (the seed of DSTATE, DSTATE_INP and DSTATE smem at each row), d_initial_state out | `dynamic_state_one_cta`, `state_io`, `final_state_only`, `split_dstate_dynamic` | small | `seed_dstate_inp_fence`, `dstate0_load_wait` (change 3), `dstate_partials_join` (change 12: the next row's seed) |
| S5 beta by `cp.async` (raw) or by the gate/beta warp's arrive (sigmoid) | `ring_wrap_one_cta`, `beta_sigmoid` | small | `no_give_beta_ready` |
| S5 the prologue: rows sorted across warps; over 4096 rows written in order; staged rows, split rows | `sort_64_rows`, `over_capacity_direct`, `split_scratch`, `split_dstate_dynamic` | small | `no_sort_barrier` |
| S5 the other synchronization parameters pairwise (initial state, dstate in/out, beta path, dynamic, order, split, one or several CTAs) | 6 of the 19 `CONFIGS` (`covering` over those parameters, with the cases above) | small | |
| S6 the dynamic ticket on one CTA: all 6 rows (2 empty), the two-slot ticket ring reused | `dynamic_state_one_cta` | small | `sched_no_done_wait`, `sched_warp_sync` |
| S7 the benchmark rows' per-CTA work on fewer CTAs: `perf_b4_s2048_h64` (two rows of 32 chunks a CTA), static and dynamic | `large_b4_s2048_h8_16cta`, `large_dynamic_b4_s2048_h8_16cta` (243-255 s recorded) | large | |
| pressure | `pressure_b1_s8192_h4_4cta`, `pressure_state_b1_s8192_h4_4cta` (one row of 128 chunks a CTA, without and with state: a CTA's benchmark work, 627-634 s recorded), `pressure_perf_basic_b1_s2048_h16` (the real shape: 152 CTAs, 16 rows of 32 chunks; est. 120 s) | pressure | |
| PDL | none: no `griddepcontrol` | | |
| clusters | none: cluster (1, 1, 1) | | |

- Small: the `CONFIGS` frontiers are those `covering` picks over the synchronization parameters, with the
  constructed cases covered: 6 of 19 (`beta_sigmoid`, `state_io`, `initial_state_only`, `final_state_only`,
  `dynamic_scheduler`, `split_scratch`). Removed `basic_bf16_full`, `basic_fp16_full`, `tail_zero`, `gqa`, `gva`,
  `safe_gate`, `raw_gate`, `order_scratch`, `order_generate`, `nondefault_scale`, `multi_tile` (268 s recorded),
  `strong_decay_ragged`, `int64_cu`: their synchronization parameters and pairs are taken; the rest of their values
  are dtypes, `cu_dtype`, gate modes, scale, GQA and GVA ratios. `beta_sigmoid` on 3 CTAs (was 2): a CTA without rows.
- `ring_wrap_one_cta`: one head (was two; 43 s recorded, est. 22 s); 8 chunks still wrap the two-stage rings twice.
- Replaced `ring_wrap_state_one_cta` (static, every state option, one CTA) by `dynamic_state_one_cta` (the same
  options with the dynamic ticket, rows of 4, 0, 2, 1, 0 and 1 chunks: S6, no frontier put the ticket on one CTA;
  S2, empty rows with dstate in and out; est. 23 s).
- Removed `dynamic_uneven` (34 s recorded): the ticket across two CTAs is `split_dstate_dynamic`'s and
  `dynamic_scheduler`'s, uneven and one-chunk rows `dynamic_state_one_cta`'s, the initial state without dstate
  `initial_state_only`'s.
- `sort_64_rows`: lengths (0, 0, 65, 1) on 16 CTAs (was (65, 1, 200, 130) on 8; 58 s recorded, est. 12 s): still 64
  rows, the longest in the second warp. `over_capacity_direct`: 16 CTAs (was 4; 56 s recorded: 16 one-chunk rows a
  CTA, now 4; est. 20 s).
- Large `large_b1_s8192_h4_4cta`, `large_state_b1_s8192_h4_4cta` moved to pressure (one CTA's benchmark work is over
  300 s); added `pressure_perf_basic_b1_s2048_h16`.
- `gpu_only`: the `CONFIGS` (at their 152 CTAs) that, with the frontiers, pressure and benchmark rows, take every
  value of every parameter and every pair of values of the dtypes, `cu_dtype`, the state options, gate modes, beta,
  strong decay, scheduler, order and split options (`covering`): `basic_bf16_full`, `tail_zero`, `raw_gate`,
  `nondefault_scale`, `multi_tile`, `strong_decay_ragged`, `int64_cu` (was none).
- `basic_bf16_full`, `tail_zero` and `dynamic_uneven`, where upstream verdicts were recorded, are no longer
  frontiers; `ring_wrap_one_cta` keeps its expected verdicts at one head (the same Q-stage race and `STATE_DOT_DONE`
  generation across its two rows).
- Controls 176 -> 36. Added `seed_dstate_inp_fence` (the seed's site of `dstate_inp_ready_fence`, S5),
  `no_restage_store_wait` (wait::st), `sched_no_done_wait` (S6), `no_tmem_done_wait` (S3), `empty_row_dstate0_short`
  (S2). Removed by class: the link controls but 10 (above): takes of a TMA-filled stage `q/v/do/state_ready`
  (`no_take_k_ready`); of a commit-freed stage `q/v/do/state_mma_done`, `a_done`, `sdv_done` (`no_take_k_mma_done`);
  of a thread-freed stage `q_cg1_done`, `gate_done`, `beta_done`, `dq/dk/dv_stg_done` (`no_take_k_cg0_done`); of a
  thread-filled stage `beta_ready`, `dstate_smem_ready`, `dgate/dbeta_cg1_ready`, `dq/dk/dv_stg_ready`
  (`no_take_gate_ready`); of TMEM a commit fills `a_acc_ready`, `k_state_ready`, `u_acc_ready`, `dy_acc_ready`,
  `da_acc_ready`, `dm_acc_ready`, `dk_state_ready`, `dstate_acc_ready`, `du_scale_ready`, `du_total_ready`,
  `dk_scale_ready`, `dk_attn_ready`, `dk_total_ready`, `dq_scale_ready`, `dq_total_ready` (`no_take_kk_ready`); of TMEM
  or tiles threads hand back `kk_done`, `tinv_ready`, `a_ready`, `da_ready`, `u_ready`, `y_ready`, `do_prime_ready`,
  `dyp_inp_ready`, `dstate_inp_ready`, `du_scale_done`, `dstate_scale_done`, `dq_scale_done`, `dq_total_done`,
  `dk_scale_done`, `dk_attn_done`, `dk_total_done`, `dm_acc_done` (`no_take_du_inp_ready`); the order-only
  `dstate_inp_done`, `state_dot_done` (change 13's controls); every other give: TMA (`no_give_k_ready`), commits
  (`no_give_kk_ready`), arrivals (`no_give_k_cg0_done`); `no_take_kk_join` (the rendezvous marker:
  `no_dgate_scratch_barrier`). The original's own: `no_inverse_last_barrier`, `no_cg1_ysum_barrier`,
  `no_cg1_qsum_barrier` (`no_inverse_first_barrier`); `no_da_tile_fence`, `no_dm_tile_fence`, `no_tinv_fence`,
  `no_u_fence`, `no_dv_staging_fence`, `no_dq_staging_fence`, `no_dk_staging_fence`, `no_dstate_smem_fence`
  (`no_a_tile_fence`); `no_dk_total_load_wait` (`no_dk_attn_load_wait`); `no_dk_read_wait` (`no_dv_read_wait`).
- Repair controls: one per (situation, mechanism) of each change. Change 1: a thread's take after a commit
  `kk_ready_take_no_fence`, the MMA warp's take after threads' TMEM accesses `dstate_scale_take_no_fence`. Change 2:
  wait::ld and fence before a release `kk_release` (for `a_ready_release`, `da_ready_release`), fence only
  `dq_scale_done_fence` (for `dk_scale_done_fence`, `dk_attn_done_fence`). Change 3: wait::ld before a release
  `du_inp_load_wait` (for `u_ready_load_wait`, `dyp_inp_load_wait`, `dq_total_done_load_wait`), fence only per chunk
  `y_ready_fence` (for `dstate_scale_done_fence`, `do_prime_fence`, `du_scale_done_fence`, `du_inp_fence`,
  `dk_total_done_fence` and the restage site of `dstate_inp_ready_fence`), the seed `seed_dstate_inp_fence`, the row
  end `dstate0_load_wait`. Change 4: a TMA rewrite after a generic read `q_cg1_proxy_fence`. Change 7:
  `sched_warp_sync`. Change 11: `dot_unguarded`. Change 12: `dstate_partials_join`. Change 13:
  `state_dot_done_every_chunk`.
- Cost: `perf_b4_s{2048,4096,8192}_h64`'s per-CTA work on 16 CTAs. Timed: the 21 `BENCH_CONFIGS`.

## Known gaps

- **Upstream checkers, one launch at a time**: the prologue on its inputs, then the main kernel on host-ordered work
  rows (the prologue's order: longest first when it sorts) and per-sequence descriptors encoded on the host as the
  prologue's `tensormap.replace` writes them. They run on a subset of the small frontiers (each takes tens of minutes).
- **Upstream Racecheck on the erased program** asks for review of TMEM reuse after `tcgen05.ld` (it cannot see the
  register dependency or the `tcgen05.wait::ld` the repairs add before the release).
- **The Launcher of a role with lane-varying pieces.** A Launcher give or take naming both per-warp TMEM quadrants and
  bytes every thread names is split into two markers (MK keys a Launcher give by its pieces; the whole-buffer
  bytes would be given by the first warp alone). No instruction.
