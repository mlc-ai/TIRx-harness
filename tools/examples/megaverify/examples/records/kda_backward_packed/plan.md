# KDA backward (packed) migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/kda/kda_backward_packed.py"
sha256 = "43b45c930ef2ca4dff0bc91658f82c5d4a60e6d80b625b0bf652659e287fbf9c"
```

`program.py` imports the original's module-level helpers (operand descriptors, MMA chains, gate predicates, constants)
and its host side (schedules, `setup`, data); it holds the five kernel factories with their synchronization declared.

## Kernels and launch sequence

`setup` launches, per call, the range guard, then for the fused family (`Hqk == Hv`, `Hv % 8 == 0`, whole chunks) the
native fused chain kernel and the extended fused kernel, and otherwise the native megakernel, the item-only retry
megakernel and the extended megakernel. The guard writes one dispatch word per (chain, range partition): bit 0 a
strong gate, bit 1 an out-of-range amplitude. A native kernel returns at once when any word has bit 0; an extended
kernel returns at once unless one has (the retry kernel: bit 2, which the native megakernel sets when it queues an
item). Every kernel is checked as its own launch; the earlier launches' outputs are its inputs.

## Range guard

| Task | Item | Takes from the launch | Gives |
|---|---|---|---|
| `guard_entry` | the CTA's (chain, partition) entry | `cu` of its sequence; then the gate, v and do rows of its (sequence, head), h0 and dht of its chain, W its flag word | nothing: its flag store has no barrier after it |

The two `bar.red.popc` reductions join the CTA's own threads inside the task.

## Native fused chain kernel

Twelve warps: compute warps 0-7 (256 threads), loader warp 8, MMA warp 9, snapshot storer warp 10 and warp 11. Pass 1
recomputes each scheduled chain's forward states into Tensor Memory, stores per-chunk bf16 snapshots (`hsnap`) and
the rounded decay cache (`egcache`), and publishes the chain with `flags[chain] = epoch`; after the 384-thread
barrier 5, pass 2 walks each of the CTA's chains backwards. Shared memory is one pool of 27 64x64 bf16 stages
(`TT`) whose meaning changes between the passes; Tensor Memory has 512 columns.

### Links

Every mbarrier of the source is an `Mbarrier` link at its own slots (handoff id = stage; the hardware generation
tells rounds apart). `flags` is a `Counter(publication="eq")`: one storer thread per chain, the waiting loader
compares with `epoch`. Barrier 5 between the passes and the compute warps' barrier 1 (where it orders the
gate-gradient partials into the next chunk) are `NamedBarrier(rendezvous=True)` links; the prologue CTA barrier that
publishes the identity operand is one too (bar.sync 0, 384): the 256 writers give in `identity`, warps 8-11 in
`identity_join_arrive`, and `identity_join` takes it.

Pass 1 (item: the role's (chain iteration, chunk)):

| Link | Giver -> taker | Memory |
|---|---|---|
| `p_g.full` (TMA, 2) | `p1_load` -> `p1_gate` | gate stage TT[13+4s:17+4s], `s_beta_g[s]`, `s_beta1[s]` (relayed) |
| `p_g.empty` (256) | `p1_gate` -> `p1_load` | the same |
| `p_kv.full` (TMA, 2) | `p1_load` -> `p1_kv_transpose` / `p1_mma` | K/V stage TT[4s:4s+4] |
| `b_kvT_done` (tcgen05) | MMA -> `p1_kv_read` | the K/V stage, K^T columns 256:320 |
| `p_kv.empty` (256) | `p1_kv_read` -> `p1_load` | the K/V stage |
| `b_kv_read` (256) | `p1_kv_read` -> MMA | K^T columns |
| `p_akk1.full` / `.empty` | `p1_load` <-> `p1_mma` | Akk TT[8] |
| `p_tiles.full` (256) | `p1_state` -> `p1_mma` | Kg, Kbg, Vb tiles TT[21:27] |
| `p_tiles.empty` (tcgen05) | `p1_mma` -> `p1_state`, `p1_drain` | the tiles, the state H columns 0:128 |
| `p_w.full` / `.empty` | `p1_mma` <-> `p1_w_transpose` | W columns 128:192, TT[23:25] (Kbg, then W^T) |
| `p_hs.full` (256) | `p1_state` -> `p1_mma` (H W, snapshot R), `p1_store` (snapshot R, the chunk's `egcache` rows W) | |
| `p_vn.full` / `.empty` | `p1_mma` <-> `p1_vn_transpose` | U columns 192:256, TT[25:27] (Vb, then Vn^T); the MMA's snapshot R share (to the compute warps) |
| `p_hs.empty` (9) | 8 elected compute lanes (the MMA's share) and `p1_store` -> `p1_state` | snapshot TT[9:13] |
| `flags[chain]` | `p1_store` -> `p2_chain_ready` (any CTA) | the chain's `hsnap` slices and `egcache` rows |

The launch gives each initially complete ring its first phase at the barrier init: the gate, K/V, Akk, snapshot
stages, the tiles with the state columns, the K^T columns. A depth-2 ring's second stage only when pass 1 has two
chunks or more (marker-only, from the immutable schedule and `cu_seqlens`). A ring's last pass-1 rounds hand
nothing to the empty barrier, which no pass-1 take waits on again: the stage goes to barrier 5 instead
(`p1_tail`, marker-only: the CTA's last one or two pass-1 chunks).

Pass 2 (item: the role's cycle `cyc`, one chunk):

| Link | Giver -> taker | Memory |
|---|---|---|
| `b_in_full` (TMA) | `p2_load` -> `p2_mma` (q, k, v TT[12:18]), `p2_compute` (`s_beta_in`) | |
| `b_eg_full` (TMA) | `p2_load` -> `p2_mma` | decay cache TT[8:10] |
| `xT_done` | `p2_mma` -> `p2_compute` | TT[8:10], TT[12:18], transposes S1-S4 (128:384), T1/T2 scratch TT[0:4] and `s_beta` (relayed) |
| `t_early` | compute -> MMA | T1-T3 TT[0:6], S1-S4 |
| `b_h_full` (TMA) | `p2_load` -> MMA (R), compute (R) | H snapshot TT[20:24] |
| `Z_done`, `zT_ready`, `Vn_done`, `vnT_ready`, `Y_done`, `intra_ready` | MMA <-> compute | S2; ZT TT[8:10], T6 TT[10:12], dAkk TT[9] |
| `dhb_ready` | compute -> MMA | DHB TT[12:16], dH columns 0:128 |
| `dv2_done`, `dv2T_ready`, `dvb_done`, `dv_epi_done` | MMA <-> compute | S3; DV2/DVB TT[6:8] |
| `dAs_done`, `dAm_ready` | MMA <-> compute | S4, TT[8:10] / DAM TT[9] |
| `dAqk_done`, `dAqk_tile_ready`, `X_done`, `X_ready` | MMA <-> compute | S1; T5 TT[8]; X TT[10:12] |
| `dk_done` | MMA -> compute | S5, DHB TT[12:16], TT[10:12] |
| `dq2_done` | MMA -> compute | S4, the rounded diagonal `s_beta1[0]` the MMA lanes copied |
| `dkt_done` | MMA -> compute | S3, S6, TT[0:4] |
| `chunk_done` | MMA -> `p2_load` (TT[8:10], its H share), `p2_compute` (TT[4:8], TT[10:12], dH), `p2_final_state` (dH) | |
| `b_mid_free` (256) | compute -> loader | TT[12:18], `s_beta_in` |
| `b_h_free` (256) | compute -> loader (its H share), MMA (S3-S6, `s_beta1[0]`, TT[0:4], `s_beta`) | |
| `b_do_full` / `b_do_empty` | loader <-> MMA | dO TT[18:20] |
| `b_aqk_full`, `b_aqk_masked` (64), `b_aqk_empty` | loader -> `p2_mask` -> MMA -> loader | Aqk TT[24] |
| `b_akk_full` / `b_akk_empty` (2) | loader <-> MMA | Akk TT[25+par] |
| `b_dg0_ready` (256) | `p2_compute` -> `p2_gate_gradient` | `s_dgk` partials |
| barrier 1 | `p2_gate_gradient` -> next `p2_compute` (the first cycle: `p2_compute_arrive`, no memory) | `s_dgk` |

The loader joins its two H shares with `take(h_free, prior=(chunk_done's,))`. The pass-2 rings' first phases hand
over nothing (pass 1 still uses the memory): each role's first cycle takes its stages from the launch, returned at
barrier 5 by the role's `phase_join` task (the MMA's take in `phase_join_mma_take`, after its give). The compute warps carry their dH lanes across a chain boundary through
the launch (per warp: each warp reads and writes only its own lanes and columns).

## Native megakernel

Twelve warps as in the fused kernels. A CTA claims work units from a host-ordered table through the source's work
ring (`s_work`, `b_work`, the `stream_counter` claim): first the backward and forward recurrence streams of each
(sequence, value head), each publishing per-chunk state snapshots (`hsnap`, `dhsnap`, `egcache`) with
`flags[stream] = (epoch << 32) + chunks done`, then the (chunk, qk head) items, which loop over the grouped value
heads and wait for both streams' flags. The work ring (with the port's slot-free barrier), the coordinate reads,
the retry-queue atomics, the storer's end-of-stream bulk wait and fence, `bar.sync 7, 128`, the final CTA barrier
and the deallocation stay Residual.

Tasks: per role and stream (item: the CTA's unit counter `kk_`) `c_fwd`/`c_bwd` (compute), `m_fwd`/`m_bwd` (MMA),
`l_fwd`/`l_bwd` (loader), `s_fwd`/`s_bwd` (warp 10: snapshot storer), `x_bwd` (warp 11: Aqk mask), `c_hs_arrive`
(below), and a `*_join` task per role at barrier 5 after each stream; per item `c_item`, `l_item`,
`mask0_item`/`mask1_item` (the two mask warps own rows 0:32 and 32:64 of Aqk and Akk), and per cycle `m_cycle` (the
MMA warp rereads the `s_tmem` mailbox every cycle) and `c_gate_gradient` (the compute warps after `b_dg0_ready`). A stream task holds one role's whole stream: its chunks hand
over through the links below; `c_fwd` is entered around each chunk's parts. On `p_hs.empty` the 8 elected compute
lanes arrive for the MMA without bytes, in `c_hs_arrive`: the compute warps keep the MMA's snapshot read share from
`p_vn.full`, and their next W take collects it with the storer's (a W take counts the shares the taker holds,
checker-design §3.3). On `b_dg0_ready` `c_item` gives `s_dgk` to `c_gate_gradient`, which returns each lane's
partial to the launch; `c_item` takes it back at its next cycle. In the extended megakernel `c_item` ends at the
stable barrier, `c_epilogue` gives on `b_dg0_ready`, and `c_gate_gradient` also returns the dq/dk accumulator
columns and `s_beta1[0]`, which `c_item` takes back every cycle.

Each unit's memory comes from a fixed home role, since which kind of unit comes next is decided at run time:
the loader holds every TT stage, `s_beta1`, `s_bbeta` and `s_beta`; the compute warps hold Tensor Memory columns
0:128 (per warp) and `s_dgk`; the MMA warp holds columns 128:512. A unit's first round takes its stages from the
launch, and pieces another role writes first travel on that unit's first full handoff (forward: `p_g.full`
round 0 with TT[6:10], TT[14:26]; backward: `b_g_full` round 0 with TT[14:22] and the first `b_qkT_done` with
columns 384:512; items: the CTA's first `b_in_full` with TT[0:8] and TT[10:12]). The rings' init gives hand over
nothing; a ring's last rounds in a stream go to barrier 5 (through an observer of the commit when an MMA read
them), where each role's join task takes back its home part. Barrier 6 (256 compute threads) is a rendezvous that
repartitions columns 0:128 per warp: 64 state columns per warp in streams, 32 dq and 32 dk columns in items; its
take is in a task of its own (`c_phase_split`) after `c_phase`'s give.

| Link | Giver -> taker | Memory |
|---|---|---|
| `p_kv.full` (TMA), `p_kv.empty` (tcgen05) | loader <-> MMA | K/V TT[0:4] |
| `b_kvT_done` (tcgen05), `b_kv_read` | MMA <-> compute | K^T/V^T columns 384:512 (and TT[0:4] on a stream's last transpose) |
| `p_g.full` (TMA and 32 lane arrivals), `p_g.empty` | loader <-> compute | gate TT[10:14], the `s_beta1` slot |
| `p_akk1.full` / `.empty` (2) | loader <-> MMA | Akk TT[4+s] |
| `p_tiles.full` / `.empty` (2) | compute <-> MMA | tile set n&1; the empty adds columns 0:128 and the stream's last Akk stages |
| `p_w`, `p_vn` full/empty | MMA <-> compute | W/KBG and U/VB sets; `p_vn.full` also the MMA's snapshot read share |
| `p_hs.full`, `p_hs.empty` (9) | compute -> MMA, storer; storer and 8 compute lanes -> compute | state columns 0:128, snapshot read shares, the chunk's `egcache` rows; the empty carries the storer's share only |
| `p_qk`, `b_qkT_done`, `b_qk_read` | as K/V | Q/K, columns 256:384 |
| `b_g_full` / `b_g_free` | loader <-> compute | backward gate TT[8:12], `s_bbeta` slots |
| `prep_ready`, `W_done`, `wT_ready`, `dhb_ready`, `dv2_done`, `dv2T_ready`, `dh_done` | compute <-> MMA (`dhb_ready` and `dh_done` also storer, loader) | backward T1/T2/kbg sets, DHB read shares, DV2, dH columns 0:128, dO slots |
| `b_dhb_stored` | storer -> compute | the storer's DHB read share (rejoined per warp through the launch) |
| `b_bdo_full`, `b_baqk_full`/`masked`/`empty`, `b_bakk_full`/`empty` | loader, mask warp, MMA | dO slots, TT[12], TT[13] |
| `flags` (`Counter`, `publication="ge"`) | storer -> item loaders (any CTA) | the chunk's `hsnap`/`dhsnap` slice and `egcache` rows (also the next sequences' first rows inside a ragged chunk's 64-row box, from `cu_seqlens`) |
| item links | as native fused pass 2 | S4 split into its 16-lane halves (`dAs_done`/`dAm_ready` lower, `dAqk_done`/`dAqk_tile_ready` upper); the compute warps' DHB read share goes to the MMA on `zT_ready` and both come back on `dk_done`; `s_dgk` compute -> MMA (`t_early`) -> compute (`Z_done`); `b_h_free` returns the `s_beta` read share; the loader rejoins H's two read shares through the launch |
| barriers 5 and 6 | `NamedBarrier(rendezvous=True)` | see above |

## Extended megakernel and the item-only retry

`make_mega_kernel` is native mega plus the strong-channel paths; with `item_only` it has no streams and runs the
items the native launch queued (bit 2 of the dispatch words), reading their snapshots and ready flags as launch
inputs: its readiness polls stay raw Residual waits and the item task opens after them. The tasks and the stream
links are native mega's. `rsd = range_safe & diagonal_needed` is the source's own uniform predicate; with `rsd` the
`dq2_done` commit follows every MMA of the cycle, so every region the stable-cache pass touches is routed without a
per-channel predicate. Item links that differ from native mega:

| Link | Giver -> taker | Memory |
|---|---|---|
| `xT_done` | MMA -> compute | T1-DVB TT[0:8] on later cycles |
| `chunk_done` (previous cycle) | MMA -> compute, loader | T6; TT[8:10] to the loader only without `rsd`; no H share |
| `dv2_done` / `dv2T_ready` | MMA <-> compute | also T2 TT[2:4] (a strong-state lane zeroes its row in between) |
| `Y_done` | MMA -> compute | the H stage (W: the MMA's read share with the compute warps' own from `p_h.full`); with `rsd` also TT[0:6], T6, S4, S6 |
| `intra_ready` | compute -> MMA | with `rsd`: TT[0:6], T6, S4, S6, the H stage (W) |
| `do_empty` | MMA -> loader | nothing: the stable cache overwrites dO after it; dO returns on `intra_free` |
| `dq2_done` | MMA -> compute | S_DO TT[18:20]; with `rsd` TT[0:10], the H stage, S3, S6 |
| `dkt_done` | MMA -> compute | S3, S6, TT[0:8] only without `rsd` |
| `b_stable_full` | `c_item` -> `c_epilogue` (per cycle: the stable pass and the epilogue) | the dq/dk accumulator columns, `s_beta1[0]`, `s_dgk`, `s_beta[par]` (R), the cycle's output rows and g, q, k rows, S4, S5, dO TT[18:20], H, with `rsd` S3, S6, TT[0:10]; each state-strong lane's TT[12:18] cells. Each reader takes every strong channel's TT[12:18] cells of its warp quarter |
| `mid_free` | compute -> loader | each lane its channel's f32 cells of its warpgroup's partial stages (wg 0 also stages 16-17): lanes without a strong state at the dbv point, strong-state lanes after the stable pass; the loader takes TT[12:18] whole |
| `b_intra_free` (lane 0 of each warp, `arrival_count=32`) | compute -> loader | S_DO, and TT[8:10] with `rsd` |
| `h_free` | compute -> MMA, loader | the H stage (W), columns S3-512, TT[0:8], `s_beta[par]` (R) |

`s_beta1[0]` (the diagonal copy) goes loader -> `in_full` -> compute on the first cycle, then a per-item launch
round trip by its writers (warp 0 rows 0:32, warp 1 rows 32:64). The compute item also takes R rows of g, q and k
for the stable pass. The extended source has no MMA-warp diagonal reads (its copy is the compute warps' own), so
only the native mega repairs apply.

## Extended fused chain kernel

Pass 1, the prologue, the phase joins and the identity rendezvous are native fused's (the source is identical
there). Pass 2 adds the strong-channel paths: a compute lane's channel is state-strong or strong by the source's
own predicates (`_state_needs_stable`, `_needs_stable` on the chunk's last gate: `ex2.approx.ftz`, BF16 rounding,
the floor); the markers evaluate the same predicates on the immutable gate input (marker-only `ex2.approx.ftz`), the
MMA warp for the current chunk, the loader for its previous one (the next chunk of the chain or chunk 0 of the
previous chain: chains are walked backwards). A channel's f32 cells in a stage are two rectangles of a physical
`[27, 8, 8, 64]` view of TT (one per row parity under the 128-byte swizzle).

Tasks: `p2_compute` (`in_full` to the `b_stable_full` arrive), `p2_epilogue` (its wait to the `dg0` arrive),
`p2_gate_gradient`, `p2_final_state`, `p2_mma`, `p2_chain_ready`, `p2_load`, `p2_mask`. Links that differ from
native fused:

| Link | Giver -> taker | Memory |
|---|---|---|
| `xT_done` | MMA -> compute | also `s_beta1[0]` |
| `dv2_done` / `dv2T_ready` | MMA <-> compute | also the state-strong channels' T2 rows |
| `b_mid_free` (256) | compute -> loader | each lane its own cells of TT[12:18] and its piece of `s_beta_in`: lanes without a strong state at the dbv point, state-strong lanes after the stable pass, strong lanes after the cache readers (with their dO cells) |
| `Y_done` / `intra_ready` | MMA <-> compute | the MMA's H read share (joined per warp with the compute warps' into W); with `range_safe`: TT[0:6], S4, S6, T6 |
| `dq2_done` | MMA -> compute | S4 (its commit is the last of the cycle with `range_safe`) |
| `do_empty`, `dkt_done` | MMA -> loader, compute | the cells of channels that are not strong |
| `chunk_done` | MMA -> compute (strong warps of this cycle; next cycle), loader | the strong channels' cells of TT[0:4] and dO, TT[8:10] R to strong warps and the loader |
| `b_stable_full` (256) | `p2_compute` -> `p2_epilogue` | S4, S5, `s_beta`, `s_beta1`, `s_dgk`, the strong lanes' stages and cells |
| `b_intra_free` (lane 0 of each warp, `arrival_count=32`) | `p2_epilogue` -> loader | TT[8:10] R of warps with a strong channel |
| `b_h_free` | compute -> MMA, loader | as native; the H stage W without `range_safe`, else the strong channels' cells |
| `b_dg0_ready`, barrier 1 | compute -> gate gradient -> next compute | `s_dgk` and the strong lanes' TT[4:8] cells |

The strong warps also wait on `intra_ready` before their cache writes (Differences from the original), in
`p2_stable_cache`: the readers' `intra_ready` arrivals give the strong lanes' alpha-cache cells (and warp group 0's
word-cache cells), `p2_compute` returns warp group 1's dO cells to the launch after `chunk_done`, and
`p2_stable_cache` returns all of them to the launch for `p2_compute`'s stable give.

## Differences from the original

- Repair (native fused, pass 2 MMA warp): every lane of the MMA warp copies two entries of the rounded dAqk
  diagonal into `s_beta1[0]`, then only the elected lane issues the MMAs and the `dq2_done` commit that the compute
  warps wait on before reading the copy. `elect.sync` orders no memory (PTX 9.3 §9.7.14 `elect.sync`), so the other
  lanes' stores are not in causality order with the compute warps' loads: a data race (§8.7.1). The port adds
  `bar.warp.sync 0xffffffff` after the copy's `fence.proxy.async`; `bar.warp.sync` "also guarantee[s] memory
  ordering among threads participating in barrier" (§9.7.14.2). Upstream Racecheck reports the race on the original
  (`unordered write/read` of `s_beta1` between the MMA warp's store and the compute warps' epilogue load).
- Repair (native mega, forward stream): the compute warps arrive on `p_tiles.full[m & 1]` (m: the chunk within the
  stream) while the MMA warp waits on its running stage over every stream of the CTA. After a forward stream with
  an odd chunk count, the CTA's next forward stream waits on the other slot: both sides block. Upstream Racecheck
  on the original reports an executor deadlock on `nmega_hq2_hv4_s129_79` (4 CTAs). The port arrives on the slot
  the MMA waits on (`st_te.stage ^ min(m, 1)`); the tile data set stays `m & 1`. On the GPU the grids of the
  original's configurations give a CTA at most one forward stream, so the outputs agree.
- Repair (native mega, items): the retry scan reads the rounded diagonal with every MMA lane's ordinary loads, and
  only the elected lane's commit releases the stage the loader's TMA overwrites next: `fence.proxy.async` and
  `bar.warp.sync` after the reads (§9.7.14.2; the generic-to-async proxy rule, §9.7.9.26.2).
- Repair (native fused and native mega): the epilogue's `tcgen05.ld` of S3-S6, waited, reaches the `b_h_free`
  arrive after which the MMA overwrites the columns without `tcgen05.fence::before_thread_sync`; and the compute
  warps' last `tcgen05.ld` reaches the CTA barrier before `tcgen05.dealloc` without it. PTX 9.3 §9.7.17.6.4.4
  (non-pipelined, different thread: `tcgen05.ld; tcgen05.wait::ld; tcgen05.fence::before_thread_sync;
  mbarrier.arrive`): the port adds the fence before each.
- Repair (both megakernels and the retry, work ring): the loader's elected lane stores work word j into
  `s_work[j % 4]` while the MMA warp and warps 10-11 may still read word j - 4 there. In the item loop their only
  synchronization towards the loader goes through `tcgen05.commit` arrivals (warps 10-11 → `b_aqk_masked`,
  `b_akk_masked` → MMA → `aqk_empty`, `akk_empty`, `xT_done`, ... → loader). A commit's arrive releases no access of
  the issuing thread: what a successful `mbarrier.try_wait` makes visible (PTX 9.3 §9.7.14.16.19) is the accesses
  before an `mbarrier.arrive` with release semantics, `cp.async` and `cp.async.bulk`, not a thread's accesses before
  `tcgen05.commit`. So the reads and the store are not in causality order (§8.9.5): a data race (§8.7.1). The
  compute warps' reads reach the loader through their thread arrivals (`b_mid_free`, `b_h_free`, ...), streams
  through barrier 5. The port adds `b_work_free` (4 slots, count 3): those three warps arrive after each read
  (`bar.warp.sync`, then lane 0), and the loader's elected lane waits for the slot's previous round before the store
  (the first round passes on the initial phase). Reached when a CTA runs five or more items after its streams.
- Repair (both megakernels, dO slots): in round r the loader reuses dO slot r % 2 after waiting `dh_done` for round
  r - 2's dh MMA. `dh_done` completes once per round, so the dh MMA of round r - 1 (whose dO the loader issued a round
  earlier) can complete the next phase first; the loader's parity wait then refers to round r's phase, which needs
  the dO the loader issues after it: a deadlock. The port gives each slot its own release (`b_do_free`, 2 slots,
  committed with `dh_done`); the loader waits its slot's previous phase, whose next phase needs the loader's next dO
  in that slot. The compute warps take the last two rounds' slots from it as they took them from `dh_done`.
- Repair (extended fused, pass 2): after their `chunk_done` wait the strong warps write their caches over the V
  stage and the dbp partials (TT[12:18]), which every compute thread reads earlier in the cycle. Those reads reach
  the strong warps only through the MMA's `tcgen05.commit` on `chunk_done`, and a commit releases no access of its
  thread (the work ring repair below): a data race (§8.7.1). The port has the strong warps also wait on
  `intra_ready`, on which every compute thread arrives after those reads (CUTLASS's pattern: the readers arrive, the
  writer waits).
- The CTA barrier after the identity-operand stores is `bar.sync 0, 384` (the rendezvous link) instead of
  `barrier.sync 0`; same barrier, all 384 threads.
- The retry launch's count word `range_flags[range_entries]` (every CTA's threads read it at entry; the last CTA to
  finish resets it): the source's `atom.acq_rel` on `stream_counter[1]` and the last arriver's `st.release` resets
  become a `Counter` link on that word, as in radix_topk_multi_cta. Each CTA's read share travels with its CTA
  barriers (the identity rendezvous, then `bar.sync 0, 384` for the two later CTA barriers) to thread 0, whose give
  (`atom.release.gpu.add.u32`, returning the old value) elects the last arriver; that CTA takes the counter (one
  acquire load) and resets the count word, the done word with the contract's `st.relaxed` and the claim word as
  before. Once per launch; only the retry specialization.
- The item flag polls lose the dead zero initialization of their destination (`flf`, `flb`, `fl2`); the take emits
  the same GPU-scope `>=` wait.
- Each link emits the source's own barrier instruction; markers emit nothing.

## Frontiers

Every frontier is one kernel of the launch sequence (`kernel`), with the inputs the earlier launches would leave:
the range words (bit 0 set for strong gates), and for the retry kernel the native launch's queue and ready flags.
On the GPU each frontier's configuration runs the original's whole sequence (`setup`'s arguments, the ready flags
cleared before each call instead of a new epoch) on the frontier's CTA count (`ctas` is the SM count `setup` reads,
`TIRX_PREPARE_NUM_SMS`, while the kernels are built and launched), and every output is compared byte for byte; the
timed cases are the original's `BENCH_CONFIGS`. The fused kernels run a static schedule (each CTA its chains); the
megakernels claim units at run time (`stream_counter`) through the four-slot work ring. Rings: the depth-2 pass-1
and pass-2 rings, the work ring (4); one-CTA megakernel frontiers run 26 and 14 units (2 x 4 + 1 = 9).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 native fused: every depth-2 ring wraps (a CTA runs 16 pass-1 chunks and 5-6 pass-2 chains) | `nfused_h8_s192_64_3cta`, `nfused_h8_s64_2cta` | small | `restore_diag_copy_race`, `restore_h_free_without_fence` (repairs); `no_take_g_full` (TMA), `no_take_g_empty` (thread-freed stage), `no_take_tiles_empty` (commit-freed stage and columns), `no_take_tiles_full` (thread-filled stage), `no_take_w_full` (commit into TMEM), `no_take_kv_read` (TMEM to the MMA warp), `no_give_g_full` (TMA arming), `no_give_tiles_full` (arrivals), `no_give_w_full` (commit), `no_take_bar1` (barrier 1 across chunks); `no_kv_proxy_fence` (proxy fence), `no_w_transpose_wait_ld` (wait::ld), `no_snapshot_read_wait` (bulk `wait_group.read`) |
| S1, S6 megakernels: all units on one CTA (the claim and the work ring wrap in the items) | `nmega_hq2_hv4_s129_79_1cta`, `xmega_hq2_hv4_s129_1cta` | small | `restore_work_ring_without_free` |
| S2 a kernel the guard's word disables returns at once (no synchronization before it); one-token sequences | the guard frontiers, `nmega_hq2_hv8_tails`, `xmega_hq2_hv8_tails` | small | `guard_flag_read_only` (the guard's declared word) |
| S3 the pass boundary (barrier 5), the identity operand's first use, one chain per CTA (one stage of each ring), a CTA's last unit a stream, every ragged tail (1-129 tokens), the teardown | `nfused_h8_s64_2cta`, `nfused_h8_s64_8cta`, `nmega_hq1_hv1_s128_3cta`, `nmega_hq2_hv8_tails`, `xmega_hq2_hv8_tails` | small | `no_take_phase`, `no_take_ident`, `no_identity_proxy_fence`, `restore_dealloc_without_fence`, `restore_mega_dealloc_without_fence` (repairs) |
| S4 cross-CTA: pass 2 of chains other CTAs ran (`flags[chain] = epoch`), items waiting the streams' snapshots on other CTAs, the retry launch's done counter | `nfused_h8_s192_64_3cta`, `nmega_hq2_hv4_s129_79`, `retry_hq2_hv4_s129_79` | small | `no_take_ready`, `no_publication_wait`, `no_take_flags`, `restore_tiles_slot_deadlock`, `restore_retry_diag_race`, `restore_mega_h_free_without_fence` (repairs), `no_retry_count_take` (the counter) |
| S5 gates: strong (extended kernels), mixed per-channel (stable, shifted, strong-state, mild), `range_allowed = 0`, G = 1; the retry kernel; the guard's partitions and amplitudes | the `xmega_*`, `retry_*` and `guard_*` frontiers | small | `restore_xmega_h_free_without_fence` |
| S5 the extended fused kernel (strong, mixed, `range_allowed = 0`) | the four `xfused_*` frontiers | small | `x_restore_cache_without_intra_ready` (repair), `x_no_take_bar1`, `x_no_take_dg0`, `x_no_take_stable_full`, `x_no_take_mid_free`, `x_bar1_without_t3_cells`, `x_readers_own_half_only`, `x_no_dkt_done_wait` |
| S7 the original's longest configurations on setup's grids: `init_fused_t4096`'s pattern at 2048 tokens (32 chunks per chain), `init_mega_t4097` (138 CTAs) | `large_nfused_t2048`, `large_nmega_t4097` (27-30 s recorded) | large | |
| pressure | `pressure_nfused_t4096` (`init_fused_t4096` itself: 64 chunks per chain; 396 s recorded), `pressure_nmega_p04_hq2_hv4_t18432` (the benchmark row `p04_hq2_hv4_t18432` on 148 CTAs: 88 streams and 582 items; est. 150-870 s: 4.9 x `large_nmega_t4097`'s 138 units, 30-178 s recorded) | pressure | |
| the extended megakernel without `range_safe` and with strong channels | none (Known gaps) | unreachable | |
| PDL, clusters | none | | |

- The guard frontiers take the partition count `setup` derives (`_range_parts`: 16 for their 1-8 chains; was 2 and 4,
  which `setup` builds only for about 342-512 and 205-256 chains), so the GPU runs the guard MK checks.
- Removed `nmega_hq1_hv1_s64_1cta` (one head, one chunk, one CTA): the one-head kernel is `nmega_hq1_hv1_s128_3cta`'s,
  one-chunk sequences `nmega_hq2_hv8_tails`'s, one CTA `nmega_hq2_hv4_s129_79_1cta`'s.
- Removed `xmega_mixed_hq2_hv8_tails` (57 s recorded): mixed gates are `xmega_mixed_hq2_hv4_s129_79`'s, the tails on
  the extended kernel `xmega_hq2_hv8_tails`'s; its configuration (`mixed_gva4_tails`) stays a GPU case through the
  covered values.
- `xmega_hq2_hv4_s129_79_1cta` (39 s recorded) became `xmega_hq2_hv4_s129_1cta` (one 129-token sequence: 8 streams and
  6 items on one CTA, est. 20 s): the items still wrap the four-slot work ring.
- Added `pressure_nfused_t4096`.
- Real-budget backstop: `pressure_nmega_p04_hq2_hv4_t18432`, a benchmark row on `setup`'s grid at 148 SMs (`ctas` 148, as
  the device gives); the other frontiers' `ctas` are 1-8 (138 for `large_nmega_t4097`, a correctness configuration).
- GPU: the frontiers now run on their own CTA counts (before: the hardware's 148 SMs, a different schedule and
  kernel shape for the fused kernels). `gpu_only`: the `CONFIGS` that, with the frontiers, pressure and benchmark rows,
  take every value of every parameter (heads, lengths, gate profile, kernel family) and every pair of gate profile
  and family (`covering`): `reset`, `extreme`, `init`, `init_large_grad`, `aligned`, `aligned_shift` for both
  families (was none).
- Controls 16 -> 30. Added the link controls above (one take and one give per mechanism on the native fused kernel's
  deep frontier: there were none), barrier 1, barrier 5 and the identity barrier, the cross-CTA flag waits of the
  fused kernel and the megakernel. Every repair keeps its control (each kernel's site of the shared repairs its own).
- Cost: chunk-count series (2, 4, 8 chunks) of the native fused and native megakernels. Timed: the 17
  `BENCH_CONFIGS`.

## Known gaps

- GPU: since the GPU runs each frontier's own configuration (Nov 21), the original deadlocks (defect 2) on the 11
  stream frontiers with a second forward stream on a CTA (the nmega, retry and xmega small frontiers): they are
  `original_skip`: MK checks them; on the GPU the program runs alone, untimed.
- The extended megakernel without `range_safe` (a sequence over 4096 tokens) and with strong channels: a compute
  warp's read of a beta partial in TT[14] and another warp's stable-cache write there are ordered only through
  `intra_ready` -> the MMA's issue -> `tcgen05.commit` on `chunk_done`; MK reports them unordered, and the
  strong warps' Akk reads return their share only on `chunk_done`, so the loader's share count would depend on the
  previous item's ballot, which no immutable input decides. No frontier reaches this path (MK: error on such a
  case, not claimed clean); `range_allowed = 0` with mild gates is checked.
- MK cost: the race shadow's per-access records (`intra_access`) are most of MK's time (native fused, 3 CTAs: floor
  3.3 s, MK 75 s); the original's benchmark shapes (8192-32768 tokens on 148 CTAs) are timed on the GPU but not
  checked (packed_1024x8_h96 on the native fused kernel ran over two hours and 470 GB without finishing; the
  native fused large frontier is 2048 tokens because 4096 took 396 s, over the 300 s limit).
