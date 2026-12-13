# cuDNN SM100 KDA FP16/BF16 backward port plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/linear_attention/kda_bprop_f16.py"
sha256 = "dd2d2811ec5484e0388161b6f6fd86a1dc9904eb47f75f1a430db12a42831e20"
```

The original imports one helper module of the same revision, host code only (the cuDNN reference launch's work rows
and device): `tirx_kernels/ported/cudnn/linear_attention/_frost.py`, sha256
`b2991100e3fdd78fd701b54f4d6d61ec33e4865ccc4def1f08c6760d9692212a`. No device code comes from it, so it is not
copied; `original.py` imports it from the installed package of the pinned revision.

The legacy port (since removed) annotated the PyPI 0.1.2.post1 copy with the retired Tile/boundary API
and was never accepted. After the API renames (`txl.While` to `while_`, value-first `reinterpret`, `backend_config`)
the kernel bodies are equal; its markers do not exist in the current API and it made no repairs, so this port starts
from the current source.

## Kernel

Chunked Kimi Delta Attention backward over 16-token chunks, 128-wide keys and values, per-channel gates, as two ordered
launches.

**Prologue** (one CTA, 32 warps): the work-row ordering of the GDN family (`run_order`: thread 0 resets the four
scheduler words; the rows are generated or copied, at most 4096 ordered longest first by the shared bitonic network,
`__syncthreads` after each pass); warps 0-9's elected lanes then write one descriptor per sequence for Q, K, V, gate,
dO, dQ, dK, dV, dgate and the checkpoints (copy of the base image, `tensormap.replace` of the address and the outer
dimension, `fence.proxy.tensormap::generic.release.gpu`). The 10-warp sm_110a prologue is not built.

**Main** (16 warps, `num_sms` persistent CTAs, 196608 bytes of shared memory, 512 TMEM columns). A work row is a
(sequence, head); its chunks run in reverse (`chunk = cend - 1 - reverse_index`). `serial` counts the CTA's chunks
over its rows; stage `ds = serial % 2` selects the two-stage rings, `serial % 4` the beta and Q/K-raw rings. A "state
chunk" is every chunk with `use_initial_state`, else every chunk but 0; `has_dstate` is `use_dstate_in` or not the
row's first processed chunk. Roles:

| Warps | Role | Per chunk |
|---|---|---|
| 14 | TMA (elected lane) | Q, K, gate, dO, V of the chunk (each after its done barrier, `arrive.expect_tx` on its ready barrier); in state chunks the checkpoint (after 176 and 168); the dynamic ticket |
| 0-3 | CG0 | warp 0 writes beta (`216` → `184`); gate prefix in place in the gate stage and the diagonal tile (after `488`); Q/K raw into TMEM (`352` → `320`); L2 norms; `16`, `48`, `80`; K_DECAY, K_INV (`456`); Q_DECAY, K_RESTORE (`472`); after `400`, `416` (and `160` in state chunks) the state into STATE_INPUT (`176`), `384` |
| 8-11 | CG2 | gate stage (`456` → `80`); with `has_dstate` the dstate·state dot over STATE_INPUT and DSTATE smem (`384`, `672` → `688`, `416`); dK restore, dQ, dK inverse, dK decay from TMEM (`304`, `280`, `296`, `288` → `312`); Q/K raw (`320` → `352`, L2 corrections with `bar.sync 2, 128`); dQ, dK staging (`704`, `720` → `696`, `712`); dgate staging (`768` → `760`) |
| 4-7 | CG1 | with `use_dstate_in` the row's seed (`680`, `688` → DSTATE, DSTATE_INPUT, `664`, DSTATE smem, `672`); per chunk V (`128` → `144`), beta (`184`), state·K (`248`), Y (`432`), dU → DU_INPUT (`256` → `440`), U into U smem (`264` → `632`), dY into DY smem (`272` → `640`), `216`, −β·dY (`448`), dV staging (`744` → `728`), dbeta (`bar.sync 4, 128`, `648`), `656`, the DSTATE restage (`680`, `688` → `664`, `672`); after the row d_initial_state, `776` |
| 12 | super MMA | KK from K_DECAY, K_INV (`520`, `456`), beta (`184` → `216`), the 16×16 inverse into TINV (`504`); DM, −DM from DY and U smem (`616`, `640` → `600`); β·M row sums into BETA_M (`648`) |
| 13 | tcgen | allocates TMEM; the chunk's 15 MMAs (below); after each row `776`; deallocates after `784` |
| 15 | epilogue | A from Q_DECAY, K_INV (`552`, `472` → `536`); dA from dO and U smem (`632` → `112`; `584` → `568`); the previous chunk's dQ, dK, dgate, dV stores (`696`, `712`, `760`, `728`; `wait_group.read` 3/2/1/0 → `704`, `720`, `768`, `744`) |

MMAs of chunk `s` (single elected issuer, in order):

| Step | Waits | A × B → D | Commits |
|---|---|---|---|
| 1 | `456` | — | — |
| 2 (state) | `160` | STATE smem × K_DECAY → STATE_K_DY | `248`, `168` |
| 3-4 | `312`, `384`, `96`; (state) | STATE_INPUT[ds] × dO → DQ | — |
| 5-6 | `472`; (has_dstate) `664` | DSTATE_INPUT × K_RESTORE → DU; 8 × DSTATE_INPUT[kb] × DIAG[kb] → DSTATE[kb] | — |
| 7 | `536` | dOᵀ × A → DU (accumulate: has_dstate) | `256`, `552` |
| 7b | — | dOᵀ × Q_DECAY → DSTATE (accumulate: has_dstate) | — |
| 8 | `504`, `432` | Y × TINV → U | `264` |
| 9 | `440` | DU_INPUT × TINVᵀ → STATE_K_DY | `272`, `520` |
| 10 (has_dstate) | `632`, `672` | DSTATE smemᵀ × U smem → DK_RESTORE | `304`, `680` |
| 11 | `448` | −β·dY × K_DECAYᵀ → DSTATE (accumulate) | `656` |
| 12 | `568` | Q_DECAYᵀ × dA → DK_INV; K_INVᵀ × dA → DQ (accumulate: state) | `280`, `584` |
| 13 | `728` | (state) STATE_INPUT[ds] × dV staging → DK_DECAY | `400` |
| 14 | `600` | K_DECAYᵀ × −DM → DK_INV (accumulate); K_INVᵀ × DM → DK_DECAY (accumulate: state) | `296`, `288`, `616`, `488` |

TMEM columns: DSTATE 0-127 (f32), DSTATE_INPUT 128-191, STATE_INPUT 192-319 (two stages), STATE_K_DY 320-335, U
336-351, DU 352-367, DQ 368-383, DK_DECAY 384-399, DK_INV 400-415, DK_RESTORE 416-431, Y / −β·dY 432-439, DU_INPUT
440-447, Q raw 448-479 and K raw 480-511 (four stages of 8 columns). Shared memory: barriers 0-919 (the source's
115-word table, byte offsets below), the TMEM mailbox 920, the ticket ring 928, beta (4 × 64 B) 960, norms (4 × 128 B)
1216, CG1's reduction 1728, CG2's 1984, BETA_M 2240, then STATE (32 KB), DSTATE (32 KB), K_DECAY, K_INV, K_RESTORE,
Q_DECAY, DIAG (2 × 4 KB each), the intermediate ring (2 × 2560 B: A, TINV, dA, DM, −DM at 0, 512, 1024, 1536, 2048),
dO, dV staging, Q, K, V (2 × 4 KB each), gate (2 × 8 KB), DY, U, dQ, dK (4 KB each), dgate (8 KB).

## Synchronization of the original

| Construct | Class |
|---|---|
| prologue `__syncthreads` (min/max cells, each bitonic pass) | internal to `order_work` |
| prologue descriptor writes, `tensormap.replace`, `fence.proxy.tensormap::generic.release.gpu` | `publish_descriptors` |
| main barrier inits, `fence.mbarrier_init` | Residual (setup) |
| the diagonal stages' zero fill by all 512 threads, then `__syncthreads` | `zero_diagonal`, a `NamedBarrier` rendezvous link (bar 0, 512) to CG0 |
| `work_count` load, TMEM alloc, `bar.sync 3, 416`, mailbox loads; `784`, relinquish, dealloc | Residual (setup, teardown) |
| work-row loads, `tile += num_sms`, the ticket ring (`792`, `856`, `atom.add`, the slot) | Residual (scheduler) |
| `fence.proxy.tensormap::generic.acquire.gpu` per row (TMA, epilogue) | Residual: before the row's tasks, in the issuing lane |
| `bar.sync 1, 128` (CG0), `bar.sync 2, 128` (CG2), `bar.sync 4, 128` (CG1), shuffles, `mma.sync`, `ldmatrix`/`stmatrix`, `movmatrix` | internal to the role's task |
| bulk commit / `wait_group.read` (epilogue) | internal to `store_chunk`: each wait precedes the give of its staging tile |
| every other mbarrier | an `Mbarrier` link (below) |

## Decomposition

Tasks (item `(tile, chunk)` unless stated; `tile` is the work-row index):

| Task | Role | Instance |
|---|---|---|
| `publish_descriptors` | prologue warp `a` (0-9), elected lane | item `a` |
| `order_work` | prologue, all threads (`run_order`) | item 0 |
| `zero_diagonal`, `diagonal_join` | main, all threads | item 0: the zero fill, then the source's `__syncthreads` |
| `load_chunk` | TMA, elected lane | per chunk (entered for Q-V, and again for the checkpoint) |
| `cg0_chunk` | CG0 | per chunk |
| `cg2_chunk` | CG2 | per chunk |
| `seed_dstate` | CG1 | `tile` (`use_dstate_in`, rows with chunks) |
| `cg1_chunk` | CG1 | per chunk |
| `finish_row` | CG1 | `tile`, after the chunks (d_initial_state, `776`) |
| `copy_dstate0` | CG1 | `tile`, a row of no chunks (`use_dstate0`) |
| `super_mma` | warp 12 | per chunk |
| `mma` | tcgen | per chunk; entered again after the row for `776` |
| `a_tiles` | epilogue | per chunk: A and dA |
| `store_chunk` | epilogue | per chunk: its dQ, dK, dgate, dV stores (run one chunk later, as the source pends them) |

Links: every barrier of the protocol table is an `Mbarrier` link on the source's word (`wait_hint` = the source's
10^7 ticks; id = stage, takes at the source's `(stage, phase)`), except `784` and the ticket ring (Residual). Those
whose handoffs carry Tensor Memory have a `fence::after_thread_sync` after each take. A buffer read by several roles is given once and taken as one read
share by each (the KDA idiom); a writer that waits two done barriers takes one share from each and recovers W through
its launcher (`dv_stg_done` idiom of cudnn_sm100_gdn_bprop_f16). A reader that waits on no barrier of the writer
before the writer's next write hands its share to a role that does: the MMA warp relays it on a commit, or the reader
keeps it to its next arrive to the MMA warp.

Shared memory:

| Buffer | Path per chunk |
|---|---|
| Q, K raw [ds] | TMA → `q_ready`/`k_ready` (`0`/`32`) → CG0 → `q_done`/`k_done` (`16`/`48`) → TMA |
| gate [ds] | TMA → `gate_ready` (`64`) → CG0 (writes the prefix in place) → `decay_ready` (`456`) → CG2 → `gate_done` (`80`; CG0's arrives carry nothing: its last read precedes its `456` arrive) → TMA |
| dO [ds] | TMA → `do_ready` (`96`) → MMA and epilogue; MMA's share → `u_ready` (`264`) → CG1 → `u_smem_ready` (`632`) → epilogue → `do_done` (`112`, both shares) → TMA |
| V [ds] | TMA → `v_ready` (`128`) → CG1 → `v_done` (`144`) → TMA |
| STATE | TMA → `state_ready` (`160`) → MMA, CG0 → `state_mma_done` (`168`), `state_cg0_done` (`176`) → TMA |
| beta [s%4] | CG0 warp 0 → `beta_ready` (`184`) → super MMA, CG1 → `beta_done` (`216`) → CG0 warp 0 |
| norms [s%4] | CG0 (after `qk_done`) → `decay_ready` → CG2 → `qk_done` (`352`) → CG0 |
| K_DECAY, K_INV [ds] | CG0 → `decay_ready` → super MMA, MMA (and the epilogue's K_INV share, joined to its `472` take); super MMA's → `tinv_ready` (`504`), the epilogue's → `a_ready` (`536`) → MMA → `decay_done` (`488`) → CG0 |
| Q_DECAY, K_RESTORE, DIAG [ds] | CG0 → `restore_ready` (`472`) → MMA (Q_DECAY also the epilogue: → `536` → MMA) → `decay_done` → CG0 |
| TINV, A, dA, DM/−DM [ds] | writer → `504`/`536`/`568`/`600` → MMA → `520`/`552`/`584`/`616` → writer |
| U smem | CG1 → `u_smem_ready` (`632`) → MMA, epilogue (and super MMA, joined to its `640` take); MMA's → `dstate_ready` (`656`); the epilogue's and super MMA's kept to their next `536`/`504` → MMA → `u_ready` of the next chunk → CG1 |
| DY smem | CG1 → `dy_smem_ready` (`640`) → super MMA, kept to its next `504` → MMA → `264` of the next chunk → CG1 |
| BETA_M | super MMA → `648` → CG1, kept to its next `640` → super MMA |
| DSTATE smem | CG1 → `dstate_smem_ready` (`672`) → MMA, CG2 → `680`, `688` → CG1 |
| dQ, dK, dgate staging | CG2 → `696`/`712`/`760` → `store_chunk` → `704`/`720`/`768` → CG2 |
| dV staging [ds] | CG1 → `dv_stg_ready` (`728`) → MMA, `store_chunk`; MMA's → `dk_decay_ready` (`288`) → CG2 → `dq_stg_ready` (`696`) → `store_chunk` → `dv_stg_done` (`744`, both) → CG1 |
| DIAG zero fill | `zero_diagonal` → `bar.sync 0, 512` → CG0 (launcher) |

Tensor Memory (CG warps: each its 32-lane quadrant; the MMA warp all 128 lanes):

| Region | Path per chunk |
|---|---|
| Q, K raw [s%4] | CG0 → `qk_ready` (`320`) → CG2 → `qk_done` (`352`) → CG0 |
| STATE_INPUT [ds] | CG0 → `state_input_ready` (`384`) → MMA, CG2 → `400` (commit), `416` → CG0 |
| STATE_K_DY | MMA → `248` (state) → CG1 → `y_ready` (`432`) → MMA (step 9) → `272` → CG1 → `448` → MMA |
| U, DU | MMA → `264`/`256` → CG1 → `632`/`440` → MMA |
| DQ, DK_INV, DK_DECAY, DK_RESTORE | MMA → `280`/`296`/`288`/`304` (DK_RESTORE on `280` without `has_dstate`) → CG2 → `dqk_done` (`312`) → MMA |
| Y / −β·dY | CG1 → `432` → MMA → `264` → CG1 → `448` → MMA → `656` → CG1 |
| DU_INPUT | CG1 → `440` → MMA → `272` → CG1 |
| DSTATE | CG1 (seed, restage) → `664` → MMA → `656` → CG1; after a row's last chunk `776` → MMA (without `use_dstate_in`) |
| DSTATE_INPUT | CG1 → `664` → MMA → `656` → CG1 |

Memory a role keeps between its items goes back to the launch at the end of the item and is taken again by the same
threads: the MMA warp STATE_K_DY, U, DU and (between rows, without `use_dstate_in`) DSTATE; CG1 Y/−β·dY, DU_INPUT,
DSTATE_INPUT and DSTATE (to the next restage or row), its U-smem and BETA_M shares; super MMA its U and DY shares;
the epilogue its U share; CG0 the diagonal stages before their first use.

Global memory: the Q, K, V, gate, dO and checkpoint boxes and their descriptor images (R) are taken by `load_chunk` and
kept (the copies read them after the issue); the dQ, dK, dgate, dV boxes (W) by `store_chunk`, kept (the bulk stores
run until the launch ends); beta rows (R) by CG0 warp 0, a_log / dt_bias (R) by CG0, dbeta rows (W) by CG1,
d_final_state (R) by `seed_dstate` and `copy_dstate0`, d_initial_state (W) by `finish_row` and `copy_dstate0`. The
prologue's tasks keep the work rows, work count, scheduler words and descriptor slots they write.

Checks of decomposition.md §1.3: every task is a role's item (a chunk, a row); every link is one source barrier and
every take/give stands at the source's wait/arrive/commit; ids are the source's stages.

## Differences from the original

The links spell the source's own waits (`try_wait.parity.acquire.cta` with the 10^7 hint), arrives
(`mbarrier.arrive.shared.b64` with count 1), `arrive.expect_tx` and elected commits. The barrier words and the TMEM
mailbox are named through shared views at the source's byte offsets (no instruction). Changes marked "defect" repair
the original (frontier.py `defects`); the others are port differences. Numbering follows
cudnn_sm100_gdn_prefill_f16's plan where the change is the same.

1. **TMEM fences after a wait** (defect). `tcgen05.fence::after_thread_sync` after every wait that observes a
   commit or another thread's `tcgen05.ld/st` before the waiting threads' next tcgen05 access (after the Tensor Memory
   links' takes; one fence after waits back to back; none after the MMA warp's `776` wait, whose next DSTATE access
   follows the next chunk's `384` wait and its fence). PTX 9.5 §9.7.18.6.4.2; §9.7.18.6.3: "An asynchronous
   tcgen05 operation subsequent to a tcgen05.fence::after_thread_sync is ordered after all the prior tcgen05 and the
   execution ordering operations".
2. **CG0's and CG2's TMEM releases** (defect). `tcgen05.fence::before_thread_sync` before CG0's `320` and `384`
   arrives (after the source's `wait::st`) and CG2's `416`, `312`, `352` arrives (after the source's `wait::ld`).
   §9.7.18.6.4.4.
3. **CG1's TMEM releases** (defect). `tcgen05.fence::before_thread_sync` before `432`, `440`, `632`, `448`, `664`
   and `776`. §9.7.18.6.4.4.
4. **No proxy fences** (kept as in the original). The MMAs read TINV, A, dA, DM/−DM, the decay tiles (K_DECAY,
   K_INV, Q_DECAY, K_RESTORE, DIAG), U smem, DSTATE smem and the dV staging through the async proxy (§9.7.18.6.5: "The shared memory
   accesses by tcgen05.mma ... are performed in the asynchronous proxy"); their writers rewrite them with generic
   stores after a wait on a commit. §9.7.18.6.5: "Accessing the same memory location across multiple proxies needs a
   cross-proxy fence"; unlike `cp.async.bulk` (§9.7.9.26.2), no implicit fence follows an MMA's completion. Kept as in
   the original: the checker does not report a generic write after an async-proxy read.
7. **Scheduler slot release** (defect, prefill change 7): `__syncwarp()` before each consumer's elected `856` arrive.
11. **`776` two phases ahead** (defect, new). CG1 arrives `776` after every row; the MMA warp waits it after every
   row. After a row with chunks, a row with none lets CG1 arrive twice with no wait of the MMA warp between, so both
   phases can complete before the MMA warp waits the first: §9.7.14.16.19 (`mbarrier.try_wait`) "valid only for:
   the current incomplete phase ... the immediately preceding phase" (a hang). Repaired: both sides skip `776` for a
   row of no chunks (it orders nothing then: CG1 touches no TMEM).
12. **Port difference: two more waits.** The epilogue reads K_INV after `472` only, and super MMA reads U smem after
   `640` only; CG0 and CG1 release those bytes once, on the earlier `456` / `632`, which the other readers wait. The
   epilogue also waits `456` and super MMA `632` (their phases are complete already: CG0 arrives `456` before `472`,
   CG1 `632` before `640`), each one `try_wait` per chunk.
13. **Block-diagonal MMAs before the dstate MMA** (defect, new). With `has_dstate` the MMA warp writes DSTATE with
   eight M=128 N=16 MMAs (DSTATE_INPUT × DIAG, one 16-column slice each, not accumulating), then accumulates into
   DSTATE with one M=128 N=128 MMA (dOᵀ × Q_DECAY). §9.7.18.6.1: asynchronous tcgen05 operations "are not inherently
   ordered with respect to other tcgen05 operations in the same thread (unless pipelined)"; §9.7.18.6.2 pipelines
   `tcgen05.mma` -> `tcgen05.mma` only with the "same N and accumulator, shape and kind". The two writes of DSTATE are
   unordered. Repaired as §9.7.18.6.4.2 shows (commit, wait, `tcgen05.fence::after_thread_sync`): the MMA warp waits
   the `256` commit it issued after the slices (which tracks them) before the N=128 MMA. The wait is a Task of its own,
   `mma_diagonal_wait`: the commit gives DSTATE to it, and it returns DSTATE to the launch for the N=128 MMA.

14. **Checkpoint stage release** (defect, new). CG0 reads the checkpoint stage with `ld.shared` (generic proxy) and
   arrives `176`; the TMA warp waits it and rewrites the stage with a TMA load (async proxy). No proxy fence lies
   between: CG0's own fences precede its read in the chunk, and the TMA's next waits on CG0 do not follow a later one
   (§9.7.18.6.5 / §9.7.9.26.2, the same text). Upstream Racecheck reports it on the original ("no generic->async
   proxy bridge"). Repaired: `fence.proxy.async.shared::cta` before CG0's `176` arrive (after its `wait::st`).

Shared memory not in the source's table: none; the decay tiles' first users take the diagonal stages from their zero
fill (`zero_diagonal`), the source's `__syncthreads` (a `NamedBarrier(count=512, rendezvous=True)` link, emitted as
`bar.sync 0, 512`).

## Frontiers

Each frontier is an entry configuration of the original (`get_kernel`'s config: lengths, heads, `num_sms`, the
options; `sm_100a`); the GPU runs the same configuration. The main kernel is persistent: `num_sms` CTAs walk the rows
by `tile += num_sms` or the dynamic ticket; `serial` (a CTA's chunk count over its rows) picks the stages. Rings: the
raw inputs, decay tiles, intermediate tiles and STATE_INPUT (2 stages), beta, the norms and the Q/K raw TMEM copies
(4), the ticket slots (8); the other buffers and TMEM handoffs one stage. A one-CTA frontier gives every ring at least
2 x stages + 1 uses (`ring_wrap_one_cta`: 14 chunks; `empty_rows_dynamic`: 21 tickets after the first row).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 every ring and TMEM handoff reused across chunks and rows (two rows of 7 chunks, one CTA; L2 norm, safe gate, sigmoid beta) | `ring_wrap_one_cta` | small | change 1 (`cg2_state_input_take_no_fence`, `mma_dstate_input_take_no_fence`, `cg1_du_take_no_fence`), 2 (`qk_ready_no_fence`, `dqk_done_no_fence`), 3 (`y_ready_no_fence`), 12 (`epilogue_no_decay_ready_wait`), 13 (`mma_no_diagonal_wait`); `no_take_q_ready` (TMA), `no_take_decay_done` (commit-freed stage), `no_take_q_done` (thread-freed stage), `no_take_tinv_ready` (thread-filled stage), `no_take_du_ready` (commit into TMEM), `no_take_y_ready` (TMEM to the MMA warp), `no_take_qk_ready` (TMEM between threads, the four-stage ring), `no_give_q_ready` (TMA arming), `no_give_q_done` (arrivals), `no_give_decay_done` (commit); `no_cg0_bar1` (named barrier), `no_tinv_publish_fence`, `no_qk_release_fence` (proxy fences), `no_qk_raw_load_wait` (wait::ld), `no_y_store_wait` (wait::st), `no_dv_store_read_wait` (bulk `wait_group.read`) |
| S2 rows of no chunks between rows with chunks on one CTA (`ROW_DONE`, change 11; CG1's d_initial_state copy); CTAs without rows | `empty_rows_state`, `empty_rows_dynamic`, `basic_3cta` (two CTAs without rows) | small | `row_done_after_empty_rows` (change 11), `empty_row_dstate0_short` |
| S3 the diagonal stages' first use (the zero fill), tails (100 = 6 x 16 + 4 tokens, 17, 33), a row's end (d_initial_state), the teardown | `ring_wrap_one_cta`, `empty_rows_state`, `state_2cta` | small | `no_take_diagonal_join`, `finish_row_no_fence` (change 3), `no_tmem_done_wait` |
| S4 the dynamic ticket across CTAs; the prologue's descriptors and work rows read by the main launch | `dynamic_2cta`; every frontier | small | `sched_no_warp_sync` (change 7), `no_load_tensormap_acquire` |
| S5 every state option (the seed of DSTATE, DSTATE_INPUT and DSTATE smem; the checkpoint stage; d_initial_state) | `state_2cta`, `empty_rows_state` | small | `seed_no_fence` (change 3), `state_no_proxy_fence` (change 14) |
| S5 L2 norm (CG2's corrections, `bar.sync 2`; the norm ring) | `l2norm_2cta`, `ring_wrap_one_cta` | small | `no_cg2_bar2_first` |
| S5 the prologue: staged and generated orders, the sorting network | `order_scratch_2cta`, `order_generate_2cta`, `empty_rows_dynamic` | small | `no_sort_barrier` |
| S5 the other synchronization parameters pairwise (state options, L2 norm, dynamic, order, one or several CTAs) | 5 of the 10 `CONFIGS` on two CTAs (`covering` over those parameters, with the cases above) | small | |
| S6 the dynamic ticket on one CTA: 21 rows (6 empty), the eight-slot ticket ring reused | `empty_rows_dynamic` | small | `sched_no_done_wait`, `sched_no_warp_sync` |
| S7 the benchmark rows' per-CTA work: one row of 512 chunks with L2 norm and with every state option (`perf_l2_b1_s8192_h16`, `perf_state_b1_s8192_h16`); two rows of 128 chunks with the dynamic ticket (`perf_dynamic_b4_s2048_h64`) | `large_l2_s8192_h1_1cta`, `large_state_s8192_h1_1cta`, `large_dynamic_b2_s2048_h2_2cta` (91-203 s recorded) | large | |
| pressure | `pressure_l2_b2_s8192_h1_1cta` (`perf_l2_b4_s8192_h64`'s two rows of 512 chunks a CTA, on one CTA; 415 s recorded), `pressure_perf_basic_b1_s2048_h16` (the real shape: 148 CTAs, 16 rows of 128 chunks; est. 175-350 s) | pressure | |
| PDL | none: no `griddepcontrol` | | |
| clusters | none: cluster (1, 1, 1) | | |

- Small: the `CONFIGS` on two CTAs that `covering` picks over the synchronization parameters, with the constructed
  cases covered: 5 of 10 (`l2norm_2cta`, `state_2cta`, `dynamic_2cta`, `order_scratch_2cta`,
  `order_generate_2cta`). Removed `basic_2cta`, `tail_2cta`, `grouped_2cta`, `safe_gate_2cta`, `beta_sigmoid_2cta`:
  their synchronization parameters and pairs are taken; the rest of their values are gate modes, beta sigmoid, full
  tiles, GQA ratios.
- `empty_rows_dynamic`: 21 rows at three heads (was 8 rows at two; est. 4 s): S6, more than 2 x 8 + 1 tickets on one
  CTA. Removed `dynamic_many_rows` (20 one-chunk rows on two CTAs, about 10 tickets each): the ticket across CTAs is
  `dynamic_2cta`'s, the wrapped ticket ring `empty_rows_dynamic`'s.
- Added `basic_3cta` (the original's `basic` on three CTAs, two without rows: no other small frontier has a CTA
  without rows).
- The reuse controls bound to `basic_2cta` (one row of 4 chunks: the four-stage rings never wrap) moved to
  `ring_wrap_one_cta`.
- Added `pressure` (was none).
- `gpu_only`: the `CONFIGS` (at their 148 CTAs) that, with the frontiers, pressure and benchmark rows, take every
  value of every parameter and every pair of values of the state options, L2 norm, gate, beta, scheduler and order
  options (`covering`): `tail`, `grouped` (was none).
- Controls 191 -> 38. Added `sched_no_done_wait` (S6), `no_tmem_done_wait` (S3), `empty_row_dstate0_short` (S2).
  Removed by class: the link controls but 10 (above): takes of a TMA-filled stage `k/gate/do/v/state_ready`
  (`no_take_q_ready`); of a commit-freed stage `state_mma_done`, `state_input_mma_done`, `tinv_done`, `a_done`,
  `da_done`, `dm_done`, `dstate_smem_mma_done` (`no_take_decay_done`); of a thread-freed stage `k/gate/do/v/beta_done`,
  `state_cg0_done`, `dstate_smem_cg2_done`, `dq/dk/dv/dgate_stg_done` (`no_take_q_done`); of a thread-filled stage
  `beta_ready`, `beta_m_ready`, `a_ready`, `da_ready`, `dm_ready`, `decay_ready`, `restore_ready`, `u_smem_ready`,
  `dy_smem_ready`, `dstate_smem_ready`, `dq/dk/dv/dgate_stg_ready` (`no_take_tinv_ready`); of TMEM a commit fills
  `state_k_ready`, `u_ready`, `dy_ready`, `dq_ready`, `dk_decay/inv/restore_ready`, `dstate_ready` (`no_take_du_ready`);
  of TMEM threads hand to the MMA warp `state_input_ready`, `du_input_ready`, `neg_beta_dy_ready`,
  `dstate_input_ready`, `dqk_done` (`no_take_y_ready`); between threads `qk_done`, `state_input_cg2_done`
  (`no_take_qk_ready`); `row_done` (change 11's control); every other give: TMA (`no_give_q_ready`), commits
  (`no_give_decay_done`), arrivals (`no_give_q_done`). The original's own: `no_dm/a/da/decay/restore_publish_fence`,
  `no_u_smem_publish_fence`, `no_dq_dk_staging_fence`, `no_dgate_staging_fence`, `no_dv_staging_fence`,
  `no_seed_dstate_smem_fence`, `no_restage_dstate_smem_fence` (`no_tinv_publish_fence`); `no_do_release_fence`,
  `no_v_release_fence`, `no_cg2_gate_release_fence` (`no_qk_release_fence`); `no_qk_store_wait`,
  `no_state_input_store_wait`, `no_seed_store_wait`, `no_du_input_store_wait`, `no_neg_store_wait`,
  `no_restage_store_wait` (`no_y_store_wait`); `no_state_input_load_wait`, `no_dk_decay_load_wait`,
  `no_state_k_load_wait`, `no_du_load_wait`, `no_u_load_wait`, `no_dy_load_wait`, `no_restage_load_wait`,
  `no_d_initial_load_wait` (`no_qk_raw_load_wait`); `no_cg2_bar2_last` (`no_cg2_bar2_first`); `no_cg1_bar4_mid`,
  `no_cg1_bar4_last` (`no_cg0_bar1`); `no_store_tensormap_acquire` (`no_load_tensormap_acquire`); `no_key_barrier`
  (`no_sort_barrier`).
- Repair controls: one per (situation, mechanism) of each change. Change 1: a thread's take after another thread's
  TMEM accesses `cg2_state_input_take_no_fence`, the MMA warp's after threads' `mma_dstate_input_take_no_fence`, a
  thread's after a commit `cg1_du_take_no_fence`. Change 2: CG0's release after its stores `qk_ready_no_fence` (for
  `state_input_no_fence`), CG2's after its loads `dqk_done_no_fence` (for `state_input_cg2_no_fence`,
  `qk_done_no_fence`). Change 3: per chunk `y_ready_no_fence` (for `du_input_no_fence`, `u_smem_no_tmem_fence`,
  `neg_beta_dy_no_fence`, `restage_no_fence`), the seed `seed_no_fence`, the row end `finish_row_no_fence`. Change 7:
  `sched_no_warp_sync`. Change 11: `row_done_after_empty_rows`. Change 12: `epilogue_no_decay_ready_wait` (for
  `super_mma_no_u_smem_wait`). Change 13: `mma_no_diagonal_wait`. Change 14: `state_no_proxy_fence`.
- Cost: one row of 2048, 4096, 8192 tokens on one CTA. Timed: the 11 `BENCH_CONFIGS`.

## Known gaps

- **Controls MK accepts.** Removing these instructions of the original is clean, because each is unneeded by the PTX
  text:
  - the seed's `tcgen05.wait::ld` and CG2's `wait::ld` after the DK_RESTORE and K_RAW loads: the loaded registers
    are used right after (§9.7.18.6.4.5: "an intra-thread ordering through true register dependency will be respected
    regardless of the presence or absence of other forms of synchronization"), and a later `wait::ld` of the same
    thread precedes the next write of those columns or the release to their next writer (CG1's restage; CG2's `312`
    and `352` arrives) (§9.7.18.6.4.4; §9.7.18.8.5: the wait blocks "until all prior tcgen05.ld operations issued by
    the executing thread have completed");
  - CG0's `fence.proxy.async` before its `80` arrive: that arrive releases nothing; CG0's gate reads go to CG2 on
    `456`, and CG0's own fence before `456` follows them (and CG2 fences before its `80` arrive);
  - CG1's `fence.proxy.async` before `640`: DY smem is read only by super MMA's `ldmatrix` (generic proxy), so no
    cross-proxy access follows;
  - CG1's first `bar.sync 4` of a chunk (before `648`): it orders the previous chunk's RED0 reads before this
    chunk's RED0 writes, which the previous chunk's last `bar.sync 4` already does (§9.7.14.1, `barrier.sync`
    orders the participants' memory accesses).
- **Large frontiers.** `perf_l2_b4_s8192_h64` puts two rows of 512 chunks on a CTA; MK takes 415 s (unpinned) on it,
  over the 300 s limit: a pressure frontier; the large L2 frontier is one row of 512 chunks (`perf_l2_b1_s8192_h16`'s
  per-CTA work).

- **Upstream checkers, one launch at a time**, as the family's: the main kernel on the prologue's work rows and
  per-sequence descriptors encoded on the host as the prologue's `tensormap.replace` writes them.
- The sm_110a specialization (10-warp prologue, Thor register split) is not built.
