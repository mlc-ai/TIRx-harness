# KDA forward portfolio migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below; `_kda_forward_schedule.py` is the pinned sibling it imports
(`from ._kda_forward_schedule import packed_schedule`), copied unchanged (SHA-256
`717b94dcc2d818e93e31845ffa60122d89037c9a3e7e9750364cbe5914758be1`).

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/kda/kda_forward_portfolio_multishape.py"
sha256 = "d25935e797a5fbe5c33814c8c826c78b76950019c2cc395313cee5bb7e4cd218"
```

The legacy port (since removed) was written against the old API and never
accepted; its kernel bodies equal the current source up to the API renames. This port is written from the current
source. `program.py` holds the three kernel factories with their synchronization declared and imports everything else
(constants, helpers, host side) from `original.py`.

## Kernels and launches

`get_kernel` returns one of two routes:

- **split** (one sequence, `T % 32 == 0`): `make_front(H)` and `make_chain(H, hpc)` (`hpc = 1` when
  `H <= SMs / 2`: H = 64; else 2: H = 96). `_split_setup` loads both modules with one call in stream order, then runs
  the pair concurrently on two streams (under a CUDA graph): the chain's TMA warp polls `flags[item]`, which the
  front's signal warp raises after each item's global scratch is written.
- **packed** (several sequences): `build_kernel(H, intra_unroll, bf16_handoff, max_items)`, one persistent launch
  over a host-built per-CTA item table; a CTA may continue a (sequence, head) state the previous CTA started
  (continuation flag `flags[cta]`, state slot `hand[cta]`).

MK checks the split route as the ordered launch sequence front -> chain (`check_sequence`) with the setup's
arguments (`do_signal = 1`, `flag_from = 0`, `flag_target = 1`): the setup's first call. The GPU runs the setup's
schedule (that call, then the concurrent pair). The chain's flag poll is Residual code (Known gaps).

## Chain (`make_chain`)

24 warps: `st` 0-15 (head `h = warp >> 3`; two 128-thread halves, state columns `64 half .. +64`), `epi` 16-19, `mma`
20-21 (warp `hm` runs head `hm`), `tma` 22, `idle` 23. One CTA per `hpc` heads; ring item `j = c * hpc + h`.

| Task | Item | Takes | Gives |
|---|---|---|---|
| `chain_initial_state` | h | launch: R `state_in` rows, W each warp's quadrant of its state columns | launch (each warp its quadrant: no join follows) |
| `chain_state` (both halves: one instance per head) | j | launch (chunk 0: state; chunks 0, 1: the `s_qne` slot); `m_s` (c > 0: state, snapshot, `s_qne` slot of chunk c - 2); `p_ring.full` (R `s_dec`, `s_qn`); half 0: `m_u` (U columns) | `m_snap` (snapshot), `m_decay` (state, `s_dec`/`s_qn` reads, `s_qne` slot), half 0: `m_ub` (U) |
| `chain_final_state` | h | `m_s` (last chunk: state); launch: W `state_out` rows | nothing (no barrier follows its stores but the deallocation's) |
| `chain_mma` | j | launch (U; chunk 0: O); `p_ring.full` (stage tiles); `m_snap`; `m_ofree` (c > 0: O, `s_qne` slot); `m_ub`; `m_decay` | `m_u` (U), `m_s` (state, snapshot, `s_qne` relay), `m_o` (O, `s_qne` slot), `p_ring.empty` (stage tiles, `s_dec`/`s_qn` relay), launch (U: its A reads in flight) |
| `chain_output` | j | `m_o` (O, `s_qne` slot); the staging tile `s_o[h]`: chunk 0 from the launch, then `stored` (`BulkGroup`, `wait_group.read hpc - 1`) | `m_ofree` (O, `s_qne` slot), `stored` (commit: R `s_o[h]`, released at the read milestone); the output rows stay (the bulk store runs until the final full wait) |
| `chain_load` | j | `m_dfree` (j >= 5: nothing), `p_ring.empty` (stage); launch: R `v` rows, W the item's scratch rows | `p_ring.full` (arm `tx = TX2` at the source's arrive, payload after the copies: stage, scratch rows) |
| `chain_discard` | j | `p_ring.full` (W the item's scratch rows: the discards write them) | `m_dfree` (nothing: the TMA warp re-arms the stage only after this warp observed its generation), launch |

The ring's first round is the launch's init give. The flag poll before each `chain_load` (lanes read up to 32 future
items' flags, ballot, `fence.proxy.async.global`, reset) is Residual: in the ordered sequence it reads what the front
launch left.

## Front (`make_front`)

20 warps: `prep` 0-7 (two groups of 128 threads, parity `li & 1`), `rdo` 8-11, `solve` 12-15 (warp `sidx` runs
`li = 4 ci + sidx`), `mma2` 16, `mma3` 17, `tma` 18, `aux` 19. Item `li` is `it = item_base + cta + li * num_ctas`.

| Link | Giver -> taker | Memory |
|---|---|---|
| `p_raw.full`/`.empty` (4) | tma <-> prep | `s_q`, `s_k` stage (init give: first round) |
| `p_g.full`/`.empty` (2, 128 arrivals) | tma <-> prep | `s_g` stage (init give) |
| `m_beta` (8, 32 arrivals) | aux -> prep (R `s_ha`, `s_hadt`), rdo (R `s_bt`), solve (nothing: it reads through rdo's relay) | the constants slot |
| `m_tiles` (2) | prep -> mma2 | `s_a`, `s_b` slot; relays: `s_kt[li & 3]`, prep's constants read |
| `m_akk` (2, commit) | mma2 -> rdo (A columns, relays), prep (li + 2: `s_a`, `s_b`) | |
| `m_afree` (2) | rdo -> mma2 | A columns |
| `m_lready` (4) | rdo -> solve | `s_l`, `s_kn` slot; R `s_bt`, the relays |
| `m_lfree` (4) | solve -> rdo | `s_l`, `s_kn` slot |
| `m_tp` (4) | solve -> mma3 | `s_t2`, `s_kt` slot |
| `m_w1` (4, commit) | mma3 -> rdo (W1 columns), prep (li + 4: `s_kt`), solve (li + 4: `s_t2`) | |
| `m_w1free` (4) | rdo -> mma3 | W1 columns |
| `m_bdone` (8) | solve -> aux | the constants slot (both read shares) |
| `m_pdone` (16, 4 arrivals) | prep, rdo (A pass, W1 readout), solve -> aux | the item's global outputs |
| `m_gates0`, `m_sfree` (16) | prep parity 0 -> parity 1; aux -> prep | nothing (start order; the `m_pdone` slot's next generation) |

Tasks per role and item: `front_prep`, `front_apass`, `front_w1_readout`, `front_solve`, `front_mma_a`,
`front_mma_w1`, `front_load`, `front_beta`, and `front_signal` per batch of four items: it takes each item's outputs
from `m_pdone`, raises the flags (W `flags[item]` from the launch; the source's `fence.acq_rel.gpu` and
`red.relaxed.gpu`), gives `m_sfree` and returns everything to the launch. The scratch slot `s_bblk` of each prep
group goes back to the launch after the group's last barrier. The TMEM allocation, the preamble barrier and the
deallocation are Residual.

## Packed (`build_kernel`)

20 warps: `state` 0-3, `load` 4, `norm` 5, `mma_c` 6, `rounds` 7, `intra` 8-11, `prep` 12-19; item `c` is the CTA's
table index, `s = c % 2`, `sb = c % 3`.

| Link | Giver -> taker | Memory |
|---|---|---|
| `ring_full` (2, TMA, armed after the copies as in the source) | load -> prep | `kq_t`, `g_t`, `beta_s` slot; `rsq` slot (relay) |
| `v_full` (TMA) | load -> mma_c | `v_t` |
| `NB_PREP` (bar.sync 1, 288; rendezvous) | prep <-> norm | first barrier: `rsq`, `beta_s`, `bsig` slots to norm; second: back to prep; the head-constant barrier: nothing |
| `rfull` (2, 8 warp arrivals) | prep -> rounds (`kq_t`, `g_t`, `beta_s`, `rsq`, R `kA`, `bsig`), mma_c (`q2t`, `k2t`, R `kA`) | |
| `akk_r` (2, commit) | rounds -> intra | AA half-0 lanes; `bsig` slot |
| `aa_r` (2, commit) | rounds -> intra (AA half-1 lanes, rounds' R `kA`), load (item c + 2: `kq_t`, `g_t`, `beta_s`, `rsq`), prep (c + 1: nothing) | |
| `T_ready` (2, 4) | intra -> mma_c | `TpT`, `TpTlo`, AA, `bsig`, rounds' R `kA` |
| `u_done` (commit) | mma_c -> load | `v_t` |
| `g_done`/`g_ready` | mma_c <-> state | G columns (fp32 and bf16) |
| `vnew_done` (2, commit) | mma_c -> state (AA quadrant; from item 1, v_new's bf16 columns: both read shares of item c - 1), intra (c + 1: `TpT`, `TpTlo`) | |
| `aa_free` (2, 4) | state -> rounds (c + 2: AA), mma_c (v_new's bf16 columns: two R shares) | |
| `kA_free` (2, commit) | mma_c -> state | S columns, one v_new R share, both R shares of `kA` |
| `S_ready` (4) | state -> mma_c | S columns; relays to item c + 1's `oi_done`: the `kA` shares, the v_new share |
| `oi_done` (commit) | mma_c -> prep (c + 1) | `q2t`, `k2t`, both `kA` shares of item c - 1, `bsig` of item c - 1 |
| `Aqk_ready` (4) | intra -> mma_c | `Aqk_s`, `o_st` (the staging pair) |
| `o_done` (commit) | mma_c -> state (O, the staging pair), intra (c + 1: nothing) | |
| `o_free` (4) | state -> mma_c | O columns |
| `aqk_stage_free` | state -> intra (c + 1) | the staging pair (after the bulk store's read wait or the tail stores) |
| `dvec_ready` (3, 2) / `dvec_free` (3, 4) | prep <-> state | `dvec` slot |
| `flags[cta + 1]` (`Counter`) | the head piece's state warps -> the continuation's state warp 0, relayed by `bar.sync NB_STATE` | `hand` slot |

Tasks: `pk_prologue` (all threads: the item table, the CTA barriers, the TMEM allocation; the table returns to the
launch after the second barrier, the mailbox stays), one `*_items` task per role around its item-count read, then per
item `pk_load_ring` (cc), `pk_load_v`, `pk_rounds`, `pk_mmc`, `pk_state` (with `pk_state_load` for item 0),
`pk_intra` (with `pk_intra_zero`: warp 11's zero blocks of T'^T), `pk_norm` / `pk_norm_head` / `pk_norm_work` /
`pk_norm_end` and `pk_prep_head` / `pk_prep` / `pk_prep_b` / `pk_prep_c` (each `NB_PREP` barrier ends one and opens the
next: a give and its take belong to different Tile occurrences; what prep holds goes along through the barrier). Every task takes R of the item
words from the launch. Memory a role keeps between its items (G columns and the beta-slot relay of mma_c, `tot`,
`adt_s` and the beta-slot relay of prep, `LTT` of intra) goes back to the launch at the end of each item; the
chained relays above go through links where the next reuse depends on an asynchronous read (shared memory read by an
MMA needs completion before its release: `kA` rides commits, v_new's bf16 copy comes back on `vnew_done`).

## Differences from the original

Defects of the original (PTX ISA 9.3; repaired, each with a control that restores the original):

1. **Missing `tcgen05.fence::after_thread_sync`.** §9.7.17.6.4.2: after the wait that observes a `tcgen05.commit`,
   "As `tcgen05.ld` is an asynchronous operation, the instruction `tcgen05.fence::after_thread_sync` is needed";
   §9.7.17.6.4.4 (non-pipelined, different thread: `tcgen05.ld; tcgen05.wait::ld; tcgen05.fence::before_thread_sync;
   mbarrier.arrive` / `mbarrier.try_wait; tcgen05.fence::after_thread_sync; tcgen05.mma`). Added after: the chain's
   `m_s` (state warps, both waits), `m_o` (epilogue), `m_snap`/`m_ofree` and `m_ub`/`m_decay` (MMA warp); the
   front's `m_akk` and `m_w1` (rdo), `m_afree` (mma2), `m_w1free` (mma3); the packed `aa_free` (rounds) and
   `S_ready`, `o_free`, `T_ready`, `g_ready`, `aa_free` (mma_c). The program writes it after the chain's `m_u` take in the
   state warps' take.
2. **Missing `tcgen05.fence::before_thread_sync`** (§9.7.17.6.4.4, the thread-0 column above). Added before the join
   that the arrive follows: the chain's `m_snap`, `m_decay`, `m_ub` (state warps), `m_ofree` (epilogue), and before
   the barrier that precedes the deallocation (final state loads); the front's `m_afree` and `m_w1free` (rdo; the last
   W1 readout also precedes the deallocation).

Port differences (no defect):

3. **Polling.** Each Mbarrier link has one polling policy. The front's `m_beta`, `m_akk`, `m_w1` are waited with the
   plain `mbarrier_wait` by prep and with `_slow_wait` (suspend hint 1) by rdo and solve; their links use the plain
   wait (rdo's and solve's waits change). The other links keep the source's policy (`_slow_wait` hint 1 or 200, the
   packed kernel's hint-less spin).
4. **One proxy fence (MK only).** The front's prep group reads the raw Q/K stage, then waits `m_w1`, then executes
   the source's `fence.proxy.async.shared::cta`; PTX orders the reads before the TMA's rewrite of the stage through
   that fence (§9.7.9.26.2), but MK counts a lane's proxy fence only before the lane's next wait. The port executes
   the same fence once more before the `m_w1` wait.
5. **Continuation flags** (packed). The head piece's `st.release.gpu flags[cta + 1], 1` is the `Counter` give
   (`red.release.gpu.global.add`), the continuation's poll (`ld.acquire.gpu` with `nanosleep`) the `Counter` take
   (the same acquire loop without the sleep), its reset `st.global 0` the `Counter` reset (`st.relaxed.gpu`): the
   additive contract of impl-contracts §6 ("KDA continuation uses the ordinary Counter too"). The source's
   `fence.acq_rel.gpu` instructions stay.
6. **The chain's staging tile.** Its `cp.async.bulk.wait_group.read hpc - 1` is the `BulkGroup` take of the store two
   (hpc = 2) or one chunk back; `commit_group` its give. Same instructions.
7. **The head constants in two branches** (packed, port difference). Prep's `if (first item of a head) { store adt_s;
   bar.sync; load adt_s }` is two branches on the same condition, the store's ending `pk_prep_head` and the barrier and
   load opening `pk_prep` (the barrier's give and take belong to different Tile occurrences). Same instructions, in two
   blocks (16 more SASS instructions on `packed_h8_tails_c6`).

## Frontiers

Each frontier is an entry configuration of a route with the frontier's own grid: the split route's head grouping
(`hpc`) and front CTA count, the packed kernel's CTA count and host schedule. The GPU runs every frontier with those
arguments (the split cases on the setup's two streams), the six `BENCH_CONFIGS` with the setup's. The schedules are
host-built (no run-time claims). Rings: front `p_raw` (4), `p_g` (2), `m_beta` (8), `m_tiles`, `m_akk` (2), `m_lready`,
`m_tp`, `m_w1` (4), `m_bdone` (8), `m_pdone` / the signal ring (16); chain `p_ring` (5); packed 2-, 3- and 4-stage
rings. A frontier gives every ring of its kernel at least 2 x stages + 1 uses on a CTA: `split_h8_c6_hpc2_f1` (48 front
items on one CTA, 12 ring items per chain CTA), `packed_h8_tails_c6` (14-15 items per CTA).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 split: every front ring and the signal ring, the chain's 5-stage ring and its per-chunk TMEM handoffs | `split_h8_c6_hpc2_f1` | small | chain: `chain_no_full_wait_mma` (TMA), `chain_no_empty_wait` (commit-freed stage), `chain_no_dfree_wait` (thread-freed stage), `chain_no_s_wait` (commit into TMEM), `chain_no_snap_wait` (TMEM to the MMA warp), `chain_no_store_read_wait` (bulk read), `chain_no_full_arm`, `chain_no_s_commit`, `chain_no_snap_arrive`, `chain_no_store_commit`, `chain_no_decay_proxy_fence`, `chain_no_store_proxy_fence`; repairs `chain_restore_s_unfenced`, `chain_restore_snap_unfenced`, `chain_restore_mma_snap_unfenced`. Front: `front_no_rawfull_wait` (TMA), `front_no_akk_wait_prep` (commit-freed stage), `front_no_rawempty_wait` (thread-freed stage), `front_no_tiles_wait` (thread-filled stage), `front_no_akk_wait_rdo` (commit into TMEM), `front_no_afree_wait` (TMEM to the MMA warp), `front_no_pdone_wait` (the signal ring), `front_no_rawfull_arm`, `front_no_akk_commit`, `front_no_tiles_arrive`, `front_no_gates_proxy_fence`; repairs `front_restore_akk_unfenced`, `front_restore_afree_unfenced`, `front_restore_mma_a_unfenced`, `front_no_raw_reads_fence` (change 4) |
| S1 packed: every ring wraps twice (14-15 items per CTA) | `packed_h8_tails_c6` | small | `packed_no_ringfull_wait` (TMA), `packed_no_udone_wait` (commit-freed stage), `packed_no_dvecfree_wait` (thread-freed stage), `packed_no_rfull_wait_rounds` (thread-filled stage), `packed_no_akkr_wait` (commit into TMEM), `packed_no_sready_wait` (TMEM to the MMA warp), `packed_no_ringfull_arm`, `packed_no_akkr_commit`, `packed_no_sready_arrive`, `packed_no_norm_bar1` (named barrier), `packed_no_state_s_fence`, `packed_no_epi_after_fence` (tcgen05 fences), `packed_no_tready_proxy_fence`, `packed_no_rfull_proxy_fence` (proxy fences); repairs `packed_restore_mmc_s_unfenced`, `packed_restore_rounds_unfenced` |
| S2 one-token sequences; items without valid tokens past a tail | `packed_h8_lpt_c16`, `large_packed_h8_global_c1`, `packed_h8_tails_c6` | small, large | |
| S3 tail chunks (1-64 valid tokens: predicated stores), the chain's last chunk (final state), the teardown | `packed_h8_tails_c6`, `split_h8_c6_hpc2_f1` | small | `packed_no_stagefree_arrive_tail`, `chain_restore_last_s_unfenced`, `chain_restore_dealloc_unfenced`, `front_restore_w1free_unfenced` (the last W1 readout before the deallocation) |
| S4 packed: a CTA continues a state another CTA started (`flags[cta + 1]`, `hand`) | `packed_h8_cut_c5` (fp32), `large_packed_h64_bf16_c9` (bf16) | small, large | `packed_no_hand_wait`, `packed_no_hand_release`, `packed_no_hand_reset`, `packed_no_hand_bar`, `packed_no_hand_relay_bar` |
| S4 split: the chain polls the front's flags (two concurrent launches) | checked in stream order (Known gaps) | | |
| S5 the chain's head grouping (`hpc` 1 and 2), front grids of 1 and 5 CTAs; the packed kernel's whole-unit schedule, `intra_unroll` (H = 64, one sequence), the bf16 handoff (H = 64, 6 or 8 sequences: at least 448 items, the large tier only), global item words (more than 160 items on a CTA) | `split_h8_c6_hpc1_f5`, `packed_h8_lpt_c16`, `packed_h64_unroll_c8`, `large_packed_h64_bf16_c9`, `large_packed_h8_global_c1` | small, large | |
| S6 run-time work distribution | none: host-built schedules | unreachable | |
| S7 the benchmark rows' per-CTA work: split T = 8192 (256 front items a CTA; 512 or 256 ring items a chain CTA), packed 64 items with bf16 continuations, the longest whole unit (48 chunks) | `large_split_h8_c256_hpc2_f8`, `large_split_h8_c256_hpc1_f8`, `large_packed_h64_bf16_c9`, `large_packed_h8_lpt_c16` (42-122 s recorded) | large | |
| pressure | `pressure_h64_uniform` (the benchmark row at its real shape: 56 items on each of 148 CTAs; est. 900 s) | pressure | |
| PDL, clusters | none | | |

- `split_h8_c3_hpc2_f1` became `split_h8_c6_hpc2_f1` (6 chunks: 48 front items on one CTA, the 16-slot signal ring
  used three times; 12 ring items per chain CTA; was 24 and 6; est. 12 s).
- The packed reuse controls moved from `packed_h8_cut_c5` (4-7 items per CTA: the 4-stage rings wrap at most once) to
  `packed_h8_tails_c6`; the continuation controls stay on `packed_h8_cut_c5`.
- Added `pressure` (was none).
- `gpu_only`: the `CONFIGS` that, with the frontiers, pressure and benchmark rows, take every value of every
  parameter (heads, lengths, route, `intra_unroll`, the bf16 handoff) and every pair of heads and route
  (`covering`): `h8_many_sequences`, `h8_global_items_high_offset` (was none).
- Controls 180 -> 55. Removed by class (per kernel; the representative in parentheses): chain waits
  `chain_no_full_wait_state`, `chain_no_full_wait_idle` (`chain_no_full_wait_mma`), `chain_no_u_wait`,
  `chain_no_o_wait`, `chain_no_last_s_wait` (`chain_no_s_wait`; the last chunk: `chain_restore_last_s_unfenced`),
  `chain_no_ofree_wait`, `chain_no_ub_wait`, `chain_no_decay_wait` (`chain_no_snap_wait`); chain arrives
  `chain_no_decay_arrive`, `chain_no_ub_arrive`, `chain_no_ofree_arrive`, `chain_no_dfree_arrive`
  (`chain_no_snap_arrive`), `chain_no_u_commit`, `chain_no_o_commit`, `chain_no_empty_commit` (`chain_no_s_commit`);
  chain repairs `chain_restore_u_unfenced`, `chain_restore_o_unfenced`, `chain_restore_mma_decay_unfenced`
  (`chain_restore_s_unfenced`, `chain_restore_mma_snap_unfenced`), `chain_restore_decay_unfenced`,
  `chain_restore_ub_unfenced`, `chain_restore_ofree_unfenced` (`chain_restore_snap_unfenced`). Front waits
  `front_no_gfull_wait` (`front_no_rawfull_wait`), `front_no_w1_wait_prep` (`front_no_akk_wait_prep`),
  `front_no_gempty_wait`, `front_no_lfree_wait`, `front_no_bdone_wait`, `front_no_sfree_wait`
  (`front_no_rawempty_wait`), `front_no_lready_wait`, `front_no_tp_wait`, `front_no_beta_wait_prep`,
  `front_no_beta_wait_rdo` (`front_no_tiles_wait`), `front_no_w1_wait_rdo`, `front_no_w1_wait_solve`
  (`front_no_akk_wait_rdo`), `front_no_w1free_wait` (`front_no_afree_wait`); front arrives `front_no_gempty_arrive`,
  `front_no_gates0_arrive`, `front_no_rawempty_arrive`, `front_no_afree_arrive`, `front_no_lready_arrive`,
  `front_no_w1free_arrive`, `front_no_tp_arrive`, `front_no_lfree_arrive`, `front_no_bdone_arrive`,
  `front_no_beta_arrive`, `front_no_sfree_arrive`, the four `front_no_pdone_arrive_*` (`front_no_tiles_arrive`),
  `front_no_w1_commit` (`front_no_akk_commit`), `front_no_gfull_arm` (`front_no_rawfull_arm`); front fences
  `front_no_t2_proxy_fence` (none: MK does not report a generic write after an async-proxy read),
  `front_no_t2_store_proxy_fence` (`front_no_gates_proxy_fence`);
  front repairs `front_restore_w1_unfenced` (`front_restore_akk_unfenced`), `front_restore_mma_w1_unfenced`
  (`front_restore_mma_a_unfenced`). Packed waits `packed_no_vfull_wait` (`packed_no_ringfull_wait`),
  `packed_no_aar_wait_load`, `packed_no_odone_wait_state`, `packed_no_gdone_wait`, `packed_no_vnewdone_wait_state`,
  `packed_no_vnewdone_wait_intra`, `packed_no_kafree_wait`, `packed_no_oidone_wait` (`packed_no_udone_wait`),
  `packed_no_aafree_wait_rounds`, `packed_no_stagefree_wait`, `packed_no_dvecready_wait` (`packed_no_dvecfree_wait`),
  `packed_no_rfull_wait_mmc`, `packed_no_aqkready_wait` (`packed_no_rfull_wait_rounds`), `packed_no_aar_early_wait_intra`,
  `packed_no_aar_wait_intra` (`packed_no_akkr_wait`), `packed_no_ofree_wait`, `packed_no_tready_wait`,
  `packed_no_gready_wait`, `packed_no_aafree_wait_mmc` (`packed_no_sready_wait`), `packed_no_norm_bar2`,
  `packed_no_prep_bar1`, `packed_no_prep_bar2` (`packed_no_norm_bar1`); packed arrives `packed_no_vfull_arm`
  (`packed_no_ringfull_arm`), `packed_no_aar_commit`, `packed_no_gdone_commit`, `packed_no_oidone_commit`,
  `packed_no_udone_commit`, `packed_no_vnewdone_commit`, `packed_no_kafree_commit`, `packed_no_odone_commit`
  (`packed_no_akkr_commit`), `packed_no_stagefree_arrive_full`, `packed_no_sready_arrive_load`, `packed_no_ofree_arrive`,
  `packed_no_gready_arrive`, `packed_no_aafree_arrive`, `packed_no_dvecfree_arrive`, `packed_no_tready_arrive`,
  `packed_no_aqkready_arrive`, `packed_no_dvecready_arrive`, `packed_no_rfull_arrive` (`packed_no_sready_arrive`);
  packed fences `packed_no_ofree_fence`, `packed_no_gready_fence`, `packed_no_aafree_fence`,
  `packed_no_decay_before_fence`, `packed_no_tready_fences` (`packed_no_state_s_fence`), `packed_no_gconv_after_fence`,
  `packed_no_vnconv_after_fence`, `packed_no_decay_after_fence`, `packed_no_intra_after_fence`,
  `packed_no_intra_after_fence2` (`packed_no_epi_after_fence`), `packed_no_epi_staging_proxy_fence`,
  `packed_no_store_proxy_fence`, `packed_no_aqkready_proxy_fence`, `packed_no_prepb_proxy_fence`
  (`packed_no_tready_proxy_fence`); packed repairs `packed_restore_mmc_o/t/g/vn_unfenced`
  (`packed_restore_mmc_s_unfenced`). The nine controls expected clean (synchronization another handoff covers:
  `chain_no_staging_proxy_fence`, `front_no_gates0_wait`, `front_no_beta_wait_solve`, `front_no_kt_store_proxy_fence`,
  `packed_no_odone_wait_intra`, `packed_no_aar_wait_prep`, `packed_no_aqk_proxy_fence`, `packed_no_ring_proxy_fence`,
  `packed_no_hand_store_fence`) are removed: a sentinel must fail.
- Repair controls: changes 1 and 2 per kernel and (situation, mechanism): after a commit wait in threads
  (`chain_restore_s_unfenced`, `front_restore_akk_unfenced`), the MMA warp after threads' TMEM
  (`chain_restore_mma_snap_unfenced`, `front_restore_mma_a_unfenced`, `packed_restore_mmc_s_unfenced`), a thread
  role after threads' TMEM (`packed_restore_rounds_unfenced`), before an arrive (`chain_restore_snap_unfenced`,
  `front_restore_afree_unfenced`), the chain's last chunk (`chain_restore_last_s_unfenced`), before the deallocation
  (`chain_restore_dealloc_unfenced`, `front_restore_w1free_unfenced`); change 4: `front_no_raw_reads_fence`; change 5
  (the continuation `Counter`): the `packed_no_hand_*` controls; change 6 (`BulkGroup`): `chain_no_store_read_wait`,
  `chain_no_store_commit`. Change 3 (one polling policy per link) changes no synchronization: no control.
- Cost: `split_chunks` (H = 8, 8/16/32 chunks, 2 front CTAs) and `packed_tokens` (H = 8, a sequence of 256/512/1024
  tokens and one of 64, on 5 CTAs). Timed: the six `BENCH_CONFIGS`.

## Known gaps

- The split route's two kernels run concurrently on the GPU; MK checks them in stream order (the setup's first call),
  and the chain's flag poll is Residual: the cross-kernel protocol (the front's `fence.acq_rel.gpu;
  red.relaxed.gpu.add`, the chain's `ld.acquire.gpu` poll, `fence.proxy.async.global` and reset) is not checked as a
  handoff. `check_sequence` models ordered launches only (checker-design, Ordered kernel launches).
