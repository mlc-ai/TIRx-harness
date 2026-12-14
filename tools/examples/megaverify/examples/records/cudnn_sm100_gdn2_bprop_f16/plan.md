# cuDNN SM100 GDN2 BF16 backward port plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/linear_attention/gdn2_bprop_f16.py"
sha256 = "a4125b9d2c9dbe3871782253eb1d7f12ed817cd452a6d84760bbb61fed1983d0"
```

The original imports one helper module of the same revision, host code only (the cuDNN reference launch's work rows
and device): `tirx_kernels/ported/cudnn/linear_attention/_frost.py`, sha256
`b2991100e3fdd78fd701b54f4d6d61ec33e4865ccc4def1f08c6760d9692212a`. No device code comes from it, so it is not
copied; `original.py` imports it from the installed package of the pinned revision.

The legacy port (since removed) annotated the PyPI 0.1.2.post1 copy with the retired Tile/boundary
API. After the API renames (`txl.If`/`Then`/`While` to `if_`/`then_`/`while_`, `gptr` to `Tensor`, value-first
`reinterpret`, `device_entry` with `backend_config`) the kernel bodies are equal. Its markers do not exist in the
current API, so its program is not migrated; this port starts from the current source and keeps the legacy port's
routing of the shared operands and its three source corrections, each checked against the current source (changes
4, 7 and the STATE fence of change 3 below).

## Relation to the other ports

The GDN2 family (`cudnn_sm100_gdn2_recompute_f16`, accepted; `cudnn_sm100_gdn2_prefill_f16`, in progress) supplies
the 16-token engine: barrier words named through shared views at the source's offsets, the raw TMA rings, the
register KK/T-inverse warp, the decay/inverse/restore/diagonal stages, the diagonal tiles zero-filled by every thread
and handed over at the CTA barrier, the TMEM handoff fences, the
non-pipelined-pair repair (recompute change 5), the scheduler repair, the per-lane K_INV read-share fork
(gdn2_prefill) and the two-reader rejoin through the launcher (recompute's K_DECAY). The GDN backward
(`cudnn_sm100_gdn_bprop_f16`, in progress) supplies the backward pattern: a reader that waits on no barrier of the
producer gets its share relayed by a role that does, and the two `[shared]` MK commits this branch carries
(two-reader barriers' init read shares; commit give of one of duplicate read shares). The prologue and the checker
inputs follow `cudnn_sm100_gdn_prefill_f16` (base TensorMap images in global arrays).

## Kernel

GDN-2 backward (per-key erase gate beta, per-value write gate w, channel-wise gates) over 16-token chunks, 128-wide
keys and values, as two ordered launches. Every work row is a full sequence (`wstart = cstart = 0`, `wend = cend =`
chunks); its chunks run in reverse (`chunk = cend - 1 - reverse_index`).

**Prologue** (one CTA, 32 warps). With `run_order`: thread 0 zeroes the four scheduler words, the rows are generated
(`order_generate`) or copied from the staging rows, ordered longest first by a shared bitonic network when at most
4096 (`__syncthreads` per pass, skipped when every key is equal), written in order otherwise. Always: warps 0-12's
elected lanes write one descriptor per sequence for q, k, v, gate, dO, beta, w, dq, dk, dv, dgate, dw, dbeta (copy of
the host-encoded base image in global memory, `tensormap.replace` of the address and the outer dimension), warp 13
for the checkpoints, each then `fence.proxy.tensormap::generic.release.gpu`.

**Main** (16 warps, `num_sms` persistent CTAs, 225280 bytes of shared memory, 512 TMEM columns). The next row comes
from `tile += num_sms` or the dynamic ticket (warp 14's `atom.add`, broadcast through the eight-slot ring, prefetched
before the row's chunks). `serial` counts a CTA's chunks over its rows; `rs = serial % 2` is the stage of every
two-stage ring (raw inputs, decay tiles, intermediate tiles, STATE_INPUT), `qs = serial % 4` the stage of the raw
Q/K TMEM copies. "State chunk" (`sc`): `chunk >= first_state_chunk` (every chunk with `use_initial_state`, else all
but chunk 0, the row's last). `hd` (has dstate): `use_dstate_in` or `reverse_index > 0`.

| Warps | Role | Per chunk |
|---|---|---|
| 14 | TMA | q, k, gate, beta, (sc) checkpoint STATE, dO, v, w: the stage's done wait(s), `arrive.expect_tx`, the boxes, by the elected lane (`pred=`) |
| 0-3 | CG0 | gate prefix in place (`GATE_READY`, after `DECAY_DONE`), the diagonal cell; raw Q/K into TMEM (`QK_RAW_DONE`, `QK_RAW_READY`), `bar.sync 1, 128`; Q/K/beta fragments, L2 norms into NORM; `Q_DONE`, `K_DONE`, `BETA_DONE`, `GATE_DONE`; K_DECAY, K_INV (`K_DECAY_INV_READY`); Q_DECAY, K_RESTORE (`Q_DECAY_K_RESTORE_READY`); (sc) STATE into STATE_INPUT (`STATE_INP_DONE`, `STATE_INP_CG2_DONE`, `STATE_READY`, `STATE_CG0_DONE`); `STATE_INP_READY` |
| 12 | super-MMA | `T_INV_DONE`, `K_DECAY_INV_READY`; KK by `mma.sync`, three Neumann rounds; T_inv (`T_INV_READY`); `DM_DONE`, `DY_SMEM_READY`; dM = strict(dY·U^T), dM and -dM (`DM_READY`) |
| 15 | epilogue | `A_DONE`, `Q_DECAY_K_RESTORE_READY`; causal A (`A_READY`); `U_SMEM_READY`; dA = dO·U^T (`DO_DONE`); `DA_DONE`; dA (`DA_READY`); then the previous chunk's six stores (dq, dk, dgate, dbeta, dv, dw: `*_TMASTG_READY`, bulk stores, `wait_group.read 5..0`, `*_TMASTG_DONE`) |
| 13 | TCGEN | GEMMs G1-G15 below; allocates and frees TMEM; `DSTATE0_ACC_STORED` after each row |
| 8-11 | CG2 | gate column (`K_DECAY_INV_READY`, `GATE_DONE`); `QK_RAW_READY`, `STATE_INP_READY`; (hd) dgate·dstate dot over STATE_INPUT and DSTATE smem (`DSTATE_SMEM_READY`, `DSTATE_SMEM_CG2_DONE`); `STATE_INP_CG2_DONE`; (hd) dK restore part; dQ, dK inverse and decay parts (`DQ_ACC_READY`, `DK_*_PART_ACC_READY`), beta (`BETA_READY`), `DQK_ACC_DONE`; dgate, dbeta; `BETA_DONE`; (l2norm) the norm backward over RED1 (`bar.sync 2, 128`); `QK_RAW_DONE`; dQ/dK staging, dgate/dbeta staging (`*_TMASTG_DONE`, `*_TMASTG_READY`) |
| 4-7 | CG1 | (row start, `use_dstate_in`) the dstate seed into DSTATE, DSTATE_INPUT and DSTATE smem; per chunk Y = w·v − K·S (`V/W_READY`, (sc) `STATE_K_ACC_READY`, `Y_INP_READY`); dU repack (`DU_ACC_READY`, `DU_INP_READY`); U into smem (`U_ACC_READY`, `U_SMEM_READY`); dY into smem and −dY into TMEM (`DY_ACC_READY`, `DY_SMEM_DONE`, `DY_SMEM_READY`, `NEG_DY_INP_READY`); dV and dW staging (`DV/DWO_TMASTG_DONE`, `bar.sync 4, 128`, `*_READY`, `V_DONE`, `W_DONE`); `DSTATE_ACC_READY`; restage of DSTATE into DSTATE_INPUT and DSTATE smem (not the row's last chunk); after the row d_initial_state and `DSTATE0_ACC_STORED` |

TCGEN GEMMs of a chunk (each chain by the elected lane; commits predicated on `elect.sync`):

| GEMM | Waits | A × B → D | Commits |
|---|---|---|---|
| G1 (sc) | `K_DECAY_INV_READY`, `STATE_READY` | STATE × K_DECAY → STATE_K_DY (M128 N16) | `STATE_K_ACC_READY`, `STATE_DONE` |
| G2 (sc) | `DQK_ACC_DONE`, `STATE_INP_READY`, `DO_READY` | STATE_INPUT[rs] × dO → DQ | — |
| G3, G4 (hd) | `Q_DECAY_K_RESTORE_READY`, `DSTATE_INP_READY` | DSTATE_INPUT × K_RESTORE → DU; 8 × DSTATE_INPUT × DIAG[rs] block → DSTATE block (N16) | — |
| G5 | `A_READY` | dO^T × A^T → DU (accumulate: hd) | `DU_ACC_READY`, `A_DONE` |
| G6 | — | dO^T × Q_DECAY^T → DSTATE (N128, accumulate: hd) | — |
| G7 | `T_INV_READY`, `Y_INP_READY` | Y × T_inv → U | `U_ACC_READY`, `DO_MMA_DONE` |
| G8 | `DU_INP_READY` | dU × T_inv^T → STATE_K_DY | `DY_ACC_READY`, `T_INV_DONE` |
| G9 (hd) | `U_SMEM_READY`, `DSTATE_SMEM_READY` | DSTATE^T × U → DK_RESTORE | `DK_RESTORE_PART_ACC_READY`, `DSTATE_SMEM_DONE` |
| G10 | `NEG_DY_INP_READY` | −dY × K_DECAY^T → DSTATE (accumulate) | `DSTATE_ACC_READY` |
| G11, G12 | `DA_READY` | Q_DECAY^T × dA^T → DK_INV; K_INV^T × dA → DQ (accumulate: sc) | `DQ_ACC_READY`, `DA_DONE` |
| G13 (sc) | `DY_SMEM_READY` | STATE_INPUT[rs] × dY → DK_DECAY | `STATE_INP_DONE` (always) |
| G14, G15 | `DM_READY` | K_DECAY^T × (−dM)^T → DK_INV (acc); K_INV^T × dM → DK_DECAY (acc: sc) | `DK_INV_PART_ACC_READY`, `DK_DECAY_PART_ACC_READY`, `DY_SMEM_DONE`, `DM_DONE`, `DECAY_DONE` |

TMEM columns: DSTATE 0-127 (f32), DSTATE_INPUT 128-191 (packed), STATE_INPUT 192-319 (two stages of 64),
STATE_K_DY 320-335 (K·S, then dY), U 336, DU 352, DQ 368, DK_DECAY 384, DK_INV 400, DK_RESTORE 416 (16 each),
Y_NEG_DY 432-439 (Y, then −dY), DU_INPUT 440-447, Q_RAW 448-479 and K_RAW 480-511 (four stages of 8). Shared memory:
barriers 0-983, the TMEM mailbox 984, the ticket ring 992, RED1 1024 (256 B), NORM 1280 (four stages of 128 B),
STATE 2048 (32 KB), DSTATE 34816 (32 KB), K_DECAY, K_INV, K_RESTORE, Q_DECAY, DIAG (two stages of 4 KB each, from
67584), the intermediate stages 108544 (two of 2560 B: A, T_inv, dA, dM, −dM at 0/512/1024/1536/2048), dO 113664,
beta 121856, Q 131072, K 139264, V 147456 (two stages of 4 KB each), gate 155648 (two of 8 KB), w 172032, U 180224,
DY 184320, dQ / dK staging 188416 / 192512, dV staging 196608 (two), dgate staging 204800 (8 KB), dW staging 212992
(two), dbeta staging 221184.

## Synchronization of the original

| Construct | Class |
|---|---|
| prologue `__syncthreads` (spread cells, each bitonic pass) | internal to `order_work` |
| prologue base-image copies, `tensormap.replace`, `fence.proxy.tensormap::generic.release.gpu` | `publish_descriptors`; the next launch reads the images |
| main barrier inits, `fence.mbarrier_init`, `work_count` load | Residual (setup) |
| the diagonal zero fill by every thread and the `__syncthreads` after it | `zero_diagonal` per thread; the barrier is the `diagonal_init` rendezvous link |
| TMEM alloc, `bar.sync 3, 416`, mailbox loads; `TMEM_DONE`, relinquish, dealloc | Residual (setup, teardown) |
| work-row loads, `tile += num_sms`, the scheduler ring and ticket | Residual (scheduler) |
| `fence.proxy.tensormap::generic.acquire.gpu` per row (TMA, epilogue) | Residual, in the issuing lane |
| `bar.sync 1, 128` (CG0), `bar.sync 2, 128` (CG2), `bar.sync 4, 128` (CG1), shuffles, `mma.sync`, `ldmatrix`/`stmatrix`/`movmatrix` | internal to a task |
| bulk commit / `wait_group.read` (epilogue) | internal to the store task: each wait precedes its staging release |
| every other mbarrier (67 of 70) | a link (below) |

## Decomposition

Tasks (item `(tile, chunk)` unless stated; `tile` is the work-row index):

| Task | Role | Instance |
|---|---|---|
| `publish_descriptors` | prologue warp `a` (0-13), elected lane | item `a` |
| `order_work` | prologue, all threads (`run_order`) | item 0 |
| `zero_diagonal` | every main thread | item `thread`: its 8 diagonal cells, until the barrier after them |
| `diagonal_rows` | every main thread | item `thread`: from the barrier, CG0's lanes their rows (returned to the launch) |
| `load_chunk` | TMA warp | per chunk: q, k, gate, beta, (sc) STATE, dO, v, w |
| `cg0_row` | CG0 | `tile` (`safe_gate`): a_log and dt_bias |
| `cg0_chunk` | CG0 | per chunk |
| `kk_inverse` | warp 12 | per chunk: T_inv, then dM |
| `tcgen_chunk` | warp 13 | per chunk: G1-G15 |
| `tcgen_row` | warp 13 | `tile` (a row with chunks): the `DSTATE0_ACC_STORED` wait |
| `causal` | epilogue | per chunk: A and dA |
| `store_chunk` | epilogue | per chunk (one chunk behind): the six stores |
| `cg2_chunk` | CG2 | per chunk |
| `seed_dstate` | CG1 | `tile` (`use_dstate_in`, a row with chunks) |
| `cg1_chunk` | CG1 | per chunk, with the restage after it |
| `finish_row` | CG1 | `tile` (a row with chunks): d_initial_state, `DSTATE0_ACC_STORED` |
| `copy_dstate0` | CG1 | `tile` (`use_dstate0`, a row without chunks) |

Links: every one `Mbarrier` on the source's barrier word (`wait_hint` = the source's one tick), id = the stage the
source indexes, takes at the source's `(stage, phase)`; a `fence::after_thread_sync` follows a take where the handoff carries Tensor Memory. The
launch's init gives declare each pre-completed first phase. R×n: n read shares (the buffer's readers each take one;
a W give split by several readers' takes).

| Link | Giver → taker | Memory |
|---|---|---|
| `q/k_ready`, `q/k_done` | `load_chunk` (arming give with `tx`, payload give) → `cg0_chunk` (R) → 128 arrivals | raw stage |
| `gate_ready`, `gate_done` (256) | `load_chunk` → `cg0_chunk` (W, prefix in place); CG0's arrive gives nothing, CG2's gives W (below) | gate stage |
| `beta_ready`, `beta_done` (256) | `load_chunk` → `cg0_chunk` (R) and `cg2_chunk` (R); CG0's arrive gives nothing, CG2's both shares | beta stage |
| `do_ready`; `do_done` (32), `do_mma_done` | `load_chunk` → `tcgen_chunk` (R×2: its own, and EP's relayed through CG1) → epilogue (`causal`) and TCGEN; init R on each done | dO stage |
| `v/w_ready`, `v/w_done` | `load_chunk` → `cg1_chunk` (R) → 128 arrivals | raw stage |
| `state_ready`; `state_done`, `state_cg0_done` | `load_chunk` (sc) → `tcgen_chunk` (R, commit after G1) and `cg0_chunk` (R); init R on each | STATE |
| `k_decay_inv_ready` | `cg0_chunk` → `kk_inverse` (K_DECAY, K_INV R), `tcgen_chunk` (K_DECAY, K_INV R), `cg2_chunk` (gate stage W, beta R, NORM[qs]) | K_DECAY W; K_INV R (CG0's fork); gate; beta R; NORM |
| `q_decay_k_restore_ready` | `cg0_chunk` → `tcgen_chunk` (Q_DECAY, K_RESTORE, DIAG[rs]) and `causal` (Q_DECAY, K_INV R) | Q_DECAY, K_RESTORE W, diagonal rows W; K_INV R |
| `decay_done` (commit) | `tcgen_chunk` → `cg0_chunk`; init W | every share of the decay stage (SM's and EP's relayed) |
| `t_inv_ready` (32), `t_inv_done` | `kk_inverse` → `tcgen_chunk` (T_inv; SM's K_DECAY, K_INV shares) → (commit after G8) `kk_inverse`; init W | T_inv[rs] |
| `a_ready` (32), `a_done` | `causal` → `tcgen_chunk` (A; EP's Q_DECAY, K_INV shares) → (commit after G5) `causal`; init W | A[rs] |
| `da_ready` (32), `da_done` | `causal` → `tcgen_chunk` (dA; EP's U share) → (commit after G12) `causal`; init W | dA[rs] |
| `dm_ready` (32), `dm_done` | `kk_inverse` → `tcgen_chunk` (dM, −dM; SM's DY and U shares) → (last commit) `kk_inverse`; init W | dM, −dM[rs] |
| `state_inp_ready` (`tmem`); `state_inp_done`, `state_inp_cg2_done` | `cg0_chunk` → `tcgen_chunk` (R) and `cg2_chunk` (R, its quadrant) → back on each; init R on each | STATE_INPUT[rs] |
| `qk_raw_ready`, `qk_raw_done` (`tmem`, 4 stages) | `cg0_chunk` → `cg2_chunk` → `cg0_chunk`; init W | Q_RAW[qs], K_RAW[qs]; NORM[qs] back (written after `QK_RAW_READY`, it goes on `K_DECAY_INV_READY`) |
| `state_k_acc_ready` (`tmem`) | `tcgen_chunk` (G1) → `cg1_chunk` (sc) | STATE_K_DY |
| `y_inp_ready` (`tmem`) | `cg1_chunk` → `tcgen_chunk` | Y_NEG_DY W→R; STATE_K_DY back (sc) |
| `du_acc_ready` (`tmem`) | `tcgen_chunk` (G5) → `cg1_chunk`; `tcgen_diagonal_wait` (change 5: the TCGEN warp's own wait, which returns DSTATE to the launch for G6) | DU; DSTATE in hd chunks |
| `du_inp_ready` (`tmem`) | `cg1_chunk` → `tcgen_chunk` | DU_INPUT W→R; DU back |
| `u_acc_ready` (`tmem`) | `tcgen_chunk` (G7) → `cg1_chunk` | U (TMEM); Y back; dO R (EP's, relayed); U smem R×2 (EP's and SM's from the previous chunk, relayed through CG2) |
| `u_smem_ready` | `cg1_chunk` → `tcgen_chunk` (U TMEM back, U smem R) and `causal` (U smem R, dO R) | U smem R (CG1's per-warp fork); U TMEM |
| `dy_acc_ready` (`tmem`) | `tcgen_chunk` (G8) → `cg1_chunk` | STATE_K_DY (dY); DU_INPUT back |
| `dy_smem_ready` | `cg1_chunk` → `kk_inverse` (DY, U R); waited by `tcgen_chunk` in sc chunks without a share | DY R, U R (CG1's forks) |
| `neg_dy_inp_ready` (`tmem`) | `cg1_chunk` → `tcgen_chunk` | Y_NEG_DY (−dY) W→R; STATE_K_DY back; DY R (TCGEN's share, CG1's fork) |
| `dy_smem_done` (commit) | `tcgen_chunk` → `cg1_chunk` (next chunk; joined with CG1's own share through the launcher) | DY R×2 |
| `dstate_acc_ready` (`tmem`) | `tcgen_chunk` (G10) → `cg1_chunk` | DSTATE; DSTATE_INPUT R (hd); Y_NEG_DY back; U smem R (TCGEN's own) |
| `dstate_inp_ready` (`tmem`) | `seed_dstate` / `cg1_chunk` restage → `tcgen_chunk` (hd) | DSTATE; DSTATE_INPUT R (CG1's per-warp fork) |
| `dstate_smem_ready`; `dstate_smem_done`, `dstate_smem_cg2_done` | `seed_dstate` / restage → `tcgen_chunk` (R, G9) and `cg2_chunk` (R) (hd) → back on each; init R on each | DSTATE smem |
| `dq_acc_ready`, `dk_inv/dk_decay/dk_restore_part_acc_ready` (`tmem`) | `tcgen_chunk` → `cg2_chunk` | DQ (+ DK_RESTORE without hd), DK_INV, DK_DECAY, DK_RESTORE (hd); U smem R×2 on `dk_decay_part_acc_ready` (EP's and SM's, relayed) |
| `dqk_acc_done` (`tmem`) | `cg2_chunk` → `tcgen_chunk` (next chunk); init W | DQ, DK_DECAY, DK_INV, DK_RESTORE; U smem R×2 (relayed) |
| `dq/dk/dgate/db_tmastg_ready`, `_done` | `cg2_chunk` → `store_chunk` (32 after `wait_group.read`) → `cg2_chunk`; init W | staging tiles |
| `dv/dwo_tmastg_ready`, `_done` (2 stages) | `cg1_chunk` → `store_chunk` → `cg1_chunk`; init W | staging stages |
| `dstate0_acc_stored` (`tmem`) | `finish_row` → `tcgen_row` (rows with chunks, change 7) | DSTATE (without `use_dstate_in`) |
| `diagonal_init` (`NamedBarrier`, rendezvous, 512) | `zero_diagonal` → CG0's lanes | the zero-filled diagonal rows (`zero_diagonal` gives, the next occurrence `diagonal_rows` takes) |
| launch | | everything below |

**Relays.** A reader that waits on no barrier of the producer receives its share from a role that does (as the GDN
backward): dO for the epilogue (`do_ready` → TCGEN, commit `u_acc_ready` → CG1 → `u_smem_ready` → epilogue →
`do_done`); the decay stage's SM and epilogue shares go back through TCGEN (`t_inv_ready`, `a_ready`) to
`decay_done`; U's SM and epilogue shares through TCGEN (`da_ready`, `dm_ready`), its `dk_decay_part_acc_ready`
commit, CG2 and `dqk_acc_done` back to TCGEN, which gives them to CG1 on the next chunk's `u_acc_ready` (a Launcher
return of them by the TCGEN warp would not follow G9's asynchronous read of U); DY's through TCGEN to
`dy_smem_done`. The gate stage goes CG0 → CG2 on `K_DECAY_INV_READY` (CG0's last gate access precedes it) and back
from CG2 on `GATE_DONE`; CG0's `GATE_DONE` and `BETA_DONE` arrives give nothing (CG0 reads beta after its
`BETA_DONE` arrive: its share goes to CG2 on `K_DECAY_INV_READY` and back on CG2's arrive, as the legacy port has
it).

**Forks.** A writer that gives the same bytes on two links splits them first through the launcher (no instruction),
per lane or per warp where the bytes are that thread's or warp's own: CG0's K_INV (`k_decay_inv_ready`,
`q_decay_k_restore_ready`; two 16-byte pieces per lane, as gdn2_prefill), CG1's U (`u_smem_ready`,
`dy_smem_ready`) and DY (`dy_smem_ready`, `neg_dy_inp_ready`, its own reads) per warp (a warp's `stmatrix` rows of
32 values: 16 pieces of 64 bytes), CG1's DSTATE_INPUT (`dstate_inp_ready`, its own re-read) per warp quadrant.

**Rejoins.** A writer whose readers return on two barriers, or partly through the launcher, takes each share, returns
them to its launcher and takes W back (recompute's K_DECAY): TMA (dO, STATE), CG0 (STATE_INPUT), CG1 (DSTATE smem, U,
DY, DSTATE_INPUT). Each two-reader done barrier's initial phase is an init give of one read share (`[shared]`).

What each role keeps between items goes back to the launch at the item's end and is taken again by the same threads
at the next: TCGEN STATE_K_DY, U, DU (DSTATE across a row boundary without `use_dstate_in`); CG1 Y_NEG_DY, DU_INPUT,
its DY share, the U and DSTATE_INPUT shares it rejoins, DSTATE after a row's last chunk; CG0 the diagonal rows
before a stage's first use; CG2 RED1 (`l2norm`). TMEM: CG0, CG1 and CG2 take and give their warp's 32 lanes; the
TCGEN warp all 128.

Global memory: the boxes (R, through the row's descriptors) and the images are taken by `load_chunk` and kept; the
output boxes (W, clipped to the sequence) by `store_chunk`, kept; a_log and dt_bias (R) by `cg0_row`; the row's
d_final_state (R) by `seed_dstate` / `copy_dstate0`, its d_initial_state (W) by `finish_row` / `copy_dstate0`. The
prologue's tasks keep the rows, count, scheduler words and descriptor slots they write.

Checks of decomposition.md §1.3: every task is a role's item (a chunk, a row); every link is one source barrier and
every take/give stands at the source's wait/arrive/commit; ids are the source's stages.

## Differences from the original

The links spell the source's waits (`try_wait.parity.acquire.cta`, hint 1), arrives (`mbarrier.arrive.shared.b64`
with count 1), predicated `arrive.expect_tx` and commits; the rendezvous takes at the source's barrier (the zero
fill's `__syncthreads` becomes `bar.sync 0, 512`, the whole CTA). Barrier words are named through shared views at the
source's offsets (no instruction). Changes 1 and 3-7 repair defects of the original (frontier.py `defects`); 2 is kept
as in the original; 8-10 are port differences.

1. **TMEM fences.** `tcgen05.fence::after_thread_sync` after every wait that observes a commit or another thread's
   `tcgen05.ld/st` (after the Tensor Memory takes; one fence where a later fenced take precedes the next TMEM access: CG0's
   `STATE_INP_DONE`, CG2's `QK_RAW_READY`, the TCGEN warp's `DQK_ACC_DONE`, `U_SMEM_READY` and `DSTATE0_ACC_STORED`),
   and `tcgen05.fence::before_thread_sync` (with the source's `tcgen05.wait::ld` where loads are outstanding) before
   every arrive that releases TMEM a thread loaded or stored (CG1's and CG2's `TMEM_DONE` arrives follow such a fence
   with no TMEM access between).
   PTX ISA 9.5 §9.7.18.6.4.2: "As tcgen05.ld is an asynchronous operation, the instruction
   tcgen05.fence::after_thread_sync is needed"; §9.7.18.6.4.4: "the producer threads that issue the asynchronous
   tcgen05 instructions must explicitly wait for the instructions' completion before synchronizing with the consumer
   threads". The source has none.
2. **No proxy fences after TCGEN completion waits.** The TCGEN warp's MMAs read the diagonal stage, T_inv, A, dA, dM,
   U (G9), DY and DSTATE smem through the async proxy (§9.7.18.6.5); CG0, warp 12, the epilogue and CG1 rewrite them
   with `st.shared`/`stmatrix` after `DECAY_DONE`, `T_INV_DONE`, `A_DONE`, `DA_DONE`, `DM_DONE`, `U_ACC_READY`,
   `DY_SMEM_DONE` and `DSTATE_SMEM_DONE` with no fence between. §9.7.10.28.2: "Accessing the same memory location
   across multiple proxies needs a cross-proxy fence". Kept as in the original: the checker does not report a generic
   write after an async-proxy read.
3. **Shared tiles rewritten by TMA after generic reads.** CG0 reads STATE with `ld.shared`, arrives
   `STATE_CG0_DONE`, and the TMA warp rewrites STATE with no proxy fence (§9.7.10.28.2, the same text). Repaired:
   `fence.proxy.async.shared::cta` in the TMA warp after its two STATE waits (the legacy port's correction).
4. **Scheduler slot release** (dynamic scheduler). `__syncwarp()` before each consumer warp's elected `SCHED_DONE`
   arrive; `elect.sync` (§9.7.15.15) orders no memory, `bar.warp.sync` (§9.7.15.2) "also guarantee memory
   ordering among threads participating in barrier".
5. **The diagonal GEMMs and G6 are no pipelined pair.** In an hd chunk TCGEN issues eight G4 (M128 N16 into DSTATE
   columns `16·k`) and then G6 (M128 N128 into DSTATE 0-127) without a wait. §9.7.18.6.2: "The asynchronous tcgen05
   operations may execute and complete in a different order than they were issued", except the listed pairs, among
   them "tcgen05.mma.cta_group::N (D writes) -> tcgen05.mma.cta_group::N (D writes) (same N and accumulator address
   and shape)". Repaired as recompute change 5: TCGEN waits its own `DU_ACC_READY` commit (which follows G4) before
   G6, in hd chunks.
6. **(none)**
7. **`DSTATE0_ACC_STORED` phases ahead.** CG1 arrives it after every row and TCGEN waits it after every row; CG1
   waits nothing in a row without chunks, so after a row with chunks and an empty row two phases can complete before
   TCGEN waits the first: §9.7.15.16.19 "The test_wait and try_wait operations are valid only for : the current
   incomplete phase, for which waitComplete returns False. the immediately preceding phase, for which waitComplete
   returns True." On a B200 the original does not finish `over_capacity_direct` (about 500 rows without chunks per
   CTA; 3 of 3 runs over 300 s, the program 0.3 s), which is therefore no GPU case. Repaired (the legacy port's
   correction): the arrive, the wait and the cursor advance only for rows with chunks.

Port differences:

8. The zero fill's `__syncthreads()` is the `diagonal_init` rendezvous's `bar.sync 0, 512`.
9. Forks, rejoins and relays through the launcher (above) and the barrier words' shared views: markers only.
10. **CG1's DY share joined before its return.** Each CG1 lane reads its own DY column (`ld.shared.b16`, the
   dV/dW pass) and the warp returns its DY read share to its launcher at the chunk's end; the next chunk's `stmatrix`
   rewrites the warp's DY rows with other lanes' addresses. The launch orders no lanes (the source's order goes
   through `Y_INP_READY` and the TCGEN warp's commits, which do not carry this share), so `__syncwarp()` joins the
   lanes before the return. Stricter than the source; one `bar.warp.sync` per CG1 warp and chunk.

## Frontiers

Each frontier is an entry configuration of the original (`get_kernel`'s config: lengths, heads, `num_sms`, the
options; `sm_100a`); the GPU runs the same configuration. The main kernel is persistent: `num_sms` CTAs walk the rows
by `tile += num_sms` or the dynamic ticket; `serial` (a CTA's chunk count over its rows) picks the stages. Rings: the
raw inputs, decay tiles, intermediate tiles and STATE_INPUT (2 stages), the raw Q/K TMEM copies (4), the ticket slots
(8); STATE, the staging buffers and the other TMEM handoffs one stage. A one-CTA frontier gives every ring at least
2 x stages + 1 uses (`ring_wrap_one_cta`: 14 chunks; `dynamic_state_one_cta`: 18 chunks and 18 tickets after the
first row).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 every ring and TMEM handoff reused across chunks and rows (rows of 4, 4, 3, 3 chunks, one CTA) | `ring_wrap_one_cta` | small | change 1 (`no_fence_u_acc_ready`, `no_fence_y_inp_ready`, `no_fence_state_inp_ready`, `y_inp_tcgen_fence`, `qk_raw_ready_tcgen_fence`), 3 (`state_tma_proxy_fence`), 5 (`dstate_update_no_diag_wait`), 10 (`dy_share_warp_sync`); `no_take_q_ready` (TMA), `no_take_decay_done` (commit-freed stage), `no_take_q_done` (thread-freed stage), `no_take_t_inv_ready` (thread-filled stage), `no_take_u_acc_ready` (commit into TMEM), `no_take_y_inp_ready` (TMEM to the TCGEN warp), `no_take_qk_raw_ready` (TMEM between threads, the four-stage ring), `no_give_raw_ready_arm` (TMA arming), `no_give_q_done` (arrivals), `no_give_decay_done` (commit); `no_cg0_bar1` (named barrier), `no_t_inv_ready_fence`, `no_qk_done_fence` (proxy fences), `no_du_wait_ld` (wait::ld), `no_y_wait_st` (wait::st), `no_dq_read_wait` (bulk `wait_group.read`) |
| S2 rows of no chunks after a row with chunks on one CTA (change 7; CG1's d_initial_state copy), CTAs without rows (the `CONFIGS` at 148 CTAs) | `ring_wrap_one_cta`, `dynamic_state_one_cta`, `sort_64_rows`, `over_capacity_direct`, the `CONFIGS` | small | `dstate0_every_row` (change 7), `empty_row_dstate0_short` |
| S3 the diagonal stages' first use (the zero fill), 1- to 15-token tails, full tiles (`basic`, `l2norm`: the `full_tiles` specialization), a row's end (d_initial_state), the setup and the teardown | `ring_wrap_one_cta`, `basic` | small | `no_diagonal_init_barrier` (change 8), `dstate0_stored_tcgen_fence` (change 1), `no_cg0_bar3` (setup), `no_tmem_done_wait` (teardown) |
| S4 the dynamic ticket across CTAs; the prologue's descriptors and work rows read by the main launch | `dynamic_two_cta`, `sort_64_rows`; every frontier | small | `sched_warp_sync` (change 4), `no_load_tensormap_acquire` |
| S5 dstate in (the seed of DSTATE, DSTATE_INPUT and DSTATE smem at each row), the initial state (every chunk a state chunk), d_initial_state | `dynamic_state_one_cta`, `state` | small | `seed_dstate_inp_tcgen_fence` (change 1) |
| S5 L2 norm (CG2's norm backward over RED1, `bar.sync 2`) | `dynamic_two_cta`, `l2norm` | small | `no_cg2_norm_bar2_first` |
| S5 the prologue: rows sorted across warps; over 4096 rows written in order; staged rows | `sort_64_rows`, `over_capacity_direct`, `order_scratch` | small | `no_sort_barrier` |
| S5 the other synchronization parameters pairwise (state options, L2 norm, dynamic, order, one or several CTAs) | 4 of the 10 `CONFIGS` (`covering` over those parameters, with the cases above) | small | |
| S6 the dynamic ticket on one CTA: all 18 rows (9 empty), the eight-slot ticket ring reused | `dynamic_state_one_cta` | small | `sched_no_done_wait`, `sched_warp_sync` |
| S7 a CTA's smallest benchmark work: one row of 128 chunks (`perf_basic_b1_s2048_h16`; the CTAs with one row of `perf_l2_b4_s2048_h64`), L2 norm | `large_l2_b1_s2048_h1_1cta` (est. 190-460 s: the two-row frontiers' 372-926 s halved) | large | |
| pressure | `pressure_l2_b4_s2048_h2_4cta`, `pressure_dynamic_b4_s2048_h2_4cta` (two rows of 128 chunks a CTA, 372-960 s recorded), `pressure_state_b1_s8192_h1_1cta` (one row of 512 chunks, the state options; 1827 s recorded), `pressure_basic_b1_s2048_h16` (`perf_basic_b1_s2048_h16` on 148 CTAs: 16 rows of 128 chunks, one a CTA; est. 190-460 s, as the large frontier) | pressure | |
| PDL | none: no `griddepcontrol` | | |
| clusters | none: cluster (1, 1, 1) | | |

- Small: the `CONFIGS` frontiers are those `covering` picks over the synchronization parameters, with the
  constructed cases covered: 4 of 10 (`basic`, `l2norm`, `state`, `order_scratch`). Removed `tail`, `grouped`,
  `safe_gate`, `beta_sigmoid`, `dynamic`, `order_generate`: their synchronization parameters and pairs are taken; the
  rest of their values are gate modes, beta sigmoid, full tiles, GQA ratios. `l2norm` is 43 s recorded (unpinned,
  load 150-280); the pair L2 norm with the static schedule is its alone.
- Replaced `ring_wrap_state_one_cta` (static, every state option, one CTA) by `dynamic_state_one_cta` (the same
  options with the dynamic ticket, rows of 3, 0, 2, 1, 0, 0 chunks at three heads: S6, no frontier put more than 16
  tickets on a CTA; S2, empty rows after rows with chunks with dstate in and out; est. 25 s).
- `sort_64_rows`: lengths (0 x 14, 17, 1) at four heads (was (33, 1, 70, 17) at 16; 106 s recorded, est. 25 s): still
  64 rows, the longest in the second warp; the dynamic ticket on four CTAs. `original_skip` as `over_capacity_direct`
  (Nov 21, B200: the original did not finish in 180 s, the program in 0.3 s).
- `over_capacity_direct` unchanged (64 s recorded; its 4160 rows are the situation) and `original_skip` (the
  original hangs on it: change 7): on the GPU the program runs alone, untimed.
- Large: one row of 128 chunks on one CTA (new). `large_l2_b4_s2048_h2_4cta`, `large_dynamic_b4_s2048_h2_4cta`,
  `large_state_b1_s8192_h1_1cta` moved to pressure (a CTA's benchmark work over 300 s); `large_l2_b1_s8192_h1_1cta`
  removed (1854 s recorded: its row of 512 chunks is the state pressure frontier's, L2 norm at depth the
  `pressure_l2_b4` one's).
- Real-budget backstop: `pressure_basic_b1_s2048_h16`, the smallest benchmark row on the original's 148 CTAs (`num_sms`
  default); the other large and pressure frontiers run on 1 or 4 CTAs.
- `gpu_only`: the `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value of every
  parameter and every pair of values of the state options, L2 norm, gate, beta, scheduler and order options
  (`covering`): `tail` (was none).
- Upstream: `dynamic_state_one_cta` and the new `sort_64_rows` shape were not run upstream (`upstream_not_run`).
- Controls 224 -> 38. Added `sched_no_done_wait` (S6), `no_tmem_done_wait` (S3), `empty_row_dstate0_short` (S2).
  Removed by class: the link controls but 10 (above): takes of a TMA-filled stage `k/gate/beta/do/v/w/state_ready`
  (`no_take_q_ready`); of a commit-freed stage `a_done`, `t_inv_done`, `da_done`, `dm_done`, `do_mma_done`,
  `state_done`, `dstate_smem_done`, `dy_smem_done`, `state_inp_done` (`no_take_decay_done`); of a thread-freed stage
  `k/gate/beta/do/v/w_done`, `state_cg0_done`, `dstate_smem_cg2_done`, `state_inp_cg2_done`, `qk_raw_done`, the six
  `*_tmastg_done` (`no_take_q_done`); of a thread-filled stage `a_ready`, `da_ready`, `dm_ready`,
  `k_decay_inv_ready`, `q_decay_k_restore_ready`, `u_smem_ready`, `dy_smem_ready`, `dstate_smem_ready`, the six
  `*_tmastg_ready` (`no_take_t_inv_ready`); of TMEM a commit fills `state_k_acc_ready`, `du_acc_ready`,
  `dy_acc_ready`, `dstate_acc_ready`, `dq_acc_ready`, `dk_*_part_acc_ready` (`no_take_u_acc_ready`); of TMEM threads
  hand to the TCGEN warp `du_inp_ready`, `neg_dy_inp_ready`, `dstate_inp_ready`, `dqk_acc_done`
  (`no_take_y_inp_ready`); between threads `state_inp_ready` (`no_take_qk_raw_ready`); `dstate0_acc_stored` (change
  7's control); every other give: the TMA payload marker (`no_give_raw_ready_arm`), commits (`no_give_decay_done`),
  arrivals (`no_give_q_done`). The original's own: `no_dm_ready_fence`, `no_a_ready_fence`, `no_da_ready_fence`,
  `no_k_decay_inv_ready_fence`, `no_q_decay_k_restore_ready_fence`, `no_u_smem_ready_fence`,
  `no_dy_smem_ready_fence`, `no_restage_dstate_smem_ready_fence`, `no_seed_dstate_smem_ready_fence`,
  `no_dq_dk_staging_fence`, `no_dgate_db_staging_fence`, `no_dv_dwo_staging_fence` (`no_t_inv_ready_fence`);
  `no_do_done_fence`, `no_cg2_gate_done_fence`, `no_beta_done_fence` (`no_qk_done_fence`); `no_cg2_dstate_dot_wait_ld`,
  `no_cg2_qk_raw_wait_ld`, `no_state_k_wait_ld`, `no_u_wait_ld`, `no_dy_wait_ld`, `no_restage_wait_ld`,
  `no_dstate0_wait_ld` (`no_du_wait_ld`); `no_qk_raw_wait_st`, `no_state_input_wait_st`, `no_seed_wait_st`,
  `no_du_wait_st`, `no_neg_dy_wait_st`, `no_restage_wait_st` (`no_y_wait_st`); `no_tma_bar3`, `no_epilogue_bar3`,
  `no_cg2_bar3` (`no_cg0_bar3`); `no_cg2_norm_bar2_second` (`no_cg2_norm_bar2_first`); `no_cg1_bar4` (`no_cg0_bar1`);
  `no_ticket_warp_sync` (`sched_warp_sync`); `no_dk/dgate/db/dv/dwo_read_wait` (`no_dq_read_wait`);
  `no_order_pad_barrier`, `no_order_spread_barrier` (`no_sort_barrier`); `no_store_tensormap_acquire`
  (`no_load_tensormap_acquire`).
- Repair controls: one per (situation, mechanism) of each change. Change 1: the fence after a take of TMEM a commit
  filled `no_fence_u_acc_ready` (for `no_fence_state_k_acc_ready`, `du_acc_ready`, `dy_acc_ready`,
  `dstate_acc_ready`, `dq_acc_ready`, `dk_*_part_acc_ready`), the TCGEN warp's after threads' TMEM accesses
  `no_fence_y_inp_ready` (for `no_fence_du_inp_ready`, `neg_dy_inp_ready`, `dstate_inp_ready`), a thread's after
  another thread's `no_fence_state_inp_ready` (for `no_fence_state_inp_cg2_done`, `qk_raw_done`); the fence before a
  release to the TCGEN warp `y_inp_tcgen_fence` (for `du_inp_tcgen_fence`, `u_smem_ready_tcgen_fence`,
  `neg_dy_inp_tcgen_fence`, `dqk_acc_done_tcgen_fence`, `restage_dstate_inp_tcgen_fence`), to other threads
  `qk_raw_ready_tcgen_fence` (for `qk_raw_done_tcgen_fence`, `state_inp_cg2_done_tcgen_fence`,
  `state_cg0_done_tcgen_fence`), the seed `seed_dstate_inp_tcgen_fence`, a row's end `dstate0_stored_tcgen_fence`.
  Change 3: `state_tma_proxy_fence`. Change 4: `sched_warp_sync`. Change 5:
  `dstate_update_no_diag_wait`. Change 7: `dstate0_every_row`. Change 8: `no_diagonal_init_barrier`. Change 10:
  `dy_share_warp_sync`.
- Cost: `perf_l2_b4_s{2048,4096,8192}_h64`'s per-CTA work on 16 CTAs. Timed: the 19 `BENCH_CONFIGS`.

## Known gaps

- **Upstream checkers, one launch at a time** (as the GDN family): the prologue on its inputs, then the main kernel on
  host-ordered work rows and per-sequence descriptors encoded on the host as the prologue's `tensormap.replace`
  writes them; run on the small frontiers only.
- **Upstream review of an uninitialized register read** (`tail`, `dynamic`, `order_scratch`, `order_generate`): a
  local array read with bytes never written ("materialized with zero"), on the original and the marker-erased
  program alike; not synchronization.
- **Controls MK accepts** (the original's own instructions, kept): removing CG0's proxy fence before its
  `GATE_DONE` arrive (CG2's fence before its own `GATE_DONE` arrive follows CG0's writes, observed on
  `K_DECAY_INV_READY`); CG2's `tcgen05.wait::ld`s that another wait of the same loads covers before the release, and
  the seed's and restage's DSTATE_INPUT re-read waits (§9.7.18.6.4.5: "an intra-thread ordering through true register
  dependency will be respected"; the next TMEM write is this warp's own `tcgen05.st`); the prologue's
  `fence.proxy.tensormap::generic.release.gpu` (MK orders every proxy at the launch boundary, so these fences are
  not checked).
- **A CTA's benchmark work over 300 s.** Two rows of 128 chunks (`b4_s2048`) or one row of 512 chunks (`b1_s8192`):
  pressure frontiers; MK's time follows the work of one CTA, and fewer CTAs do not shorten it.
