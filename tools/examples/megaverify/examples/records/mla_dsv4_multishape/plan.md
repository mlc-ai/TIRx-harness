# DeepSeek-V4 sparse MLA (multishape) migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below. The kernel imports only the `tirx_lite` library and the
runner; no helper of the kernel lives in another file.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/mla/mla_dsv4_multishape.py"
sha256 = "968f2c337b9f780454c9aa537734bade30542e639c909d5a32bee43f396336f6"
```

The legacy port (since removed) ports the PyPI 0.1.2.post1 release (3483 lines). The current source differs in
more than the API (the planner, the split epilogue, the H128 kernel's static scheduler and its five-unit ring), so
this port starts from the current source. The legacy program made no repair.

## Scope

The entry (`_launch_state` → `_candidate_setup`) runs one of three launch shapes:

- **split-K** (`make_kernel`, `mla_dsv4_splitk`): every row but H = 128 BF16 prefill with a compressed pool; one
  launch with the planner's `(splits C, bpc, nstage)`.
- **split-K with a split tail** (`_tail_plan`, prefill with a partial last wave): two launches of the same factory,
  the main one (`C = 1`, every block) for the full waves and the tail one (`C > 1`) from `item_base`. The source
  runs them on two streams; they write disjoint output rows and share only read-only inputs, and are checked and
  compared as an ordered sequence. The tail plan reads the GPU's SM count (148 on the B200 hosts; frontier key
  `sms`).
- **H128 BF16 prefill** (`_make_h128_bf16_prefill`'s `make_kernel`, the "dual-issuer" kernel).

`get_kernel` returns only the planner's main split-K launch; the frontiers follow `_candidate_setup`. Both factories
are ported. The H128 factory's constants and helper are locals of `_make_h128_bf16_prefill` and cannot be imported:
`program.py` copies them verbatim and exposes the factory as `make_h128_kernel`.

## Split-K kernel

### Execution structure

Grid `n_items * C` CTAs, cluster `C` when `C > 1`, 10 warps, not persistent: a cluster owns one work item `(token,
64-head group)`, CTA `rank` the item's blocks `[rank * bpc, rank * bpc + n_blk)` of 64 sparse slots (`n_blk` from the
token's length, possibly 0).

| Warps | Role |
|---|---|
| 0-3 | loader: barrier init and the Q TMA (warp 0's elected lane); per block the index ballot and mask word (lane 0 of each warp, `mask_ready`), and the K gather (every lane: `cp.async` 16-byte pieces, `cp.async.mbarrier.arrive.noinc` on `k_ready`); after the loop (C > 1) each warp's elected lane announces the receive window to the peers `r` with `r % 4 == warp` (`peer_ready`, `release.cluster`) |
| 4-7 | softmax: per block mask word, S from TMEM (`s_ready`; `s_free` back), row max over a warp pair (layout E) or the warpgroup (G), P to shared memory (`p_ready`), O rescale after `p_free` of the previous block; the statistics |
| 8 | QK issuer (elected lane): TMEM allocation (warp), Q (BF16 prefill H = 64: copied into TMEM, `q_tmem_ready`), per block the QK MMAs (`k_ready`, `s_free` → `s_ready`); C > 1: after `bar.sync 11` the statistics bulk copies to the peers (`stats_full`) |
| 9 | PV issuer (elected lane): per block `k_ready`, `p_ready` → PV MMAs → commits `pv_half` (two-pass, last block), `k_empty`, `p_free` |
| 4-7 (and 0-3 if `h_valid > 32`) | epilogue: O chunks from TMEM; C = 1: scale, stage, TMA-store (or store directly); C > 1: send the chunks other ranks own (bulk copy into the owner's receive window, `recv_full`), combine the owned chunks with the peers' partials (`stats_full`, `recv_full`) and store |

Modes, all reached by release rows and by frontiers: BF16/FP8, layout G (`h_valid <= 32`) or E, two-pass
(`bpc == 1`), `C == 1` or the cluster exchange with the receive window over Q (and unused K stages) or in its own
memory, Q in TMEM (BF16 prefill H = 64), direct FP8 output stores, the short split decode, 2-4 K stages, guarded index
columns.

### Classification

| Construct | Classification |
|---|---|
| `q_ready` (TMA, 1) | link: `load_q` → `qk` (Q smem) or `copy_q`; the announce (alias, no blocks) |
| `q_tmem_ready` (commit, 1) | link: `copy_q` → `qk` (Q TMEM), `load` at block 2 (Q aliases K stage 2) |
| `k_ready[nstage]` (128 `cp.async` arrivals) | link: `load` → `qk` (the stage, W); the PV's wait is a take of nothing (the stage reaches it through the QK and the softmax) |
| `mask_ready[nstage]` (4) | link: `load` → `attention` (softmax, R) |
| `k_empty[nstage]` (PV commit) | link: `pv` → `load` (stage and mask words, unless one of the last `nstage` blocks) |
| `s_ready[n_sbuf]` (QK commit) | link: `qk` → `attention` (S, the K stage; after the last block Q) and `announce` (Q pieces) |
| `s_free[n_sbuf]` (128) | link: `attention` → `qk` (S) |
| `p_ready[2]` (128) | link: `attention` (softmax) → `pv`: P, the K stage, its mask words (R), O |
| `p_free[2]` (PV commit) | link: `pv` → `attention`: the P buffer (taken two blocks later or in the tail); one-pass also O (taken by the next block's rescale point or the tail) and a stage no later block reuses |
| `pv_half[2]` (PV commit, two-pass) | link: `pv` → `attention` (epilogue `fetch`): the O columns and the staging rows over the stage of every chunk that waits for that half |
| `peer_ready` (C - 1, remote `release.cluster`) | link: `announce` of CTA x → the send leaders of CTA r (x's slots r writes) |
| `recv_full[ch_max]` (owner's arm + peers' bulk copies) | link: the owner's `arm` and the peers' `attention` → the owner's `attention` |
| `stats_full` (owner's arm + peers' bulk copies) | link: the owner's `arm` and the peers' `attention` → the owner's `attention` |
| named 3, 4-7, 8-9, 11 | raw inside `attention` (11 with the QK warp's statistics publish) |
| named 1 (`role_sync`), `barrier.cluster` arrive/wait, final `cluster_sync`/`cta_sync`, TMEM alloc/dealloc | Residual |
| the announce's `s_ready` wait when the receive window is its own memory | Residual (it orders no memory: no QK reads the window) |

### Tasks

Precedents: `msa_prefill_multishape` and `cudnn_sm100_bsa_forward_blk128` (a loader task per ring item; one CTA
task whose handoffs stay raw, checked by happens-before inside the instance); `flashmla_sparse_prefill_head128_phase1`
(`copy-q` then the MMA task take the copy's commit; physical byte views of an aliased union region; launcher takes
for read-only inputs kept to the end); `alphamoe_fp8_blockscale_qwen3next` and `flash_attention_backward` (bulk copies
into a peer's shared memory: a local link armed by the receiver, target gives naming the peer's bytes with `ctas=`,
the peer's region taken from the launch).

| Task | Instance | Takes / gives |
|---|---|---|
| `load_q` | warp 0's elected lane | the Q region (W) and boxes (R, kept) from the launch → arm, TMA → `q_ready` (target) |
| `copy_q` | warp 8's lane (Q in TMEM) | Q TMEM from the launch, `q_ready` (Q smem) → `tcgen05.cp` → `q_tmem_ready` (commit): Q smem, Q TMEM |
| `load` | warps 0-3, per block `k` | index cells (R, returned); stage `k % nstage` and its mask words: the launch (first use), `q_tmem_ready` (block 2 with Q in TMEM), `k_empty`; pool rows (R, kept) → lane 0: its mask word → `mask_ready`; every lane: its `4 × natom` 16-byte pieces → `k_ready` (`cp_async`) |
| `qk` | warp 8's lane | S buffers from the launch; Q (`q_ready` when the rank has blocks, or `q_tmem_ready`); per block `k_ready` (W stage), `s_free` (S) → MMAs → `s_ready` (commit): S, the stage, after the last block Q |
| `pv` | warp 9's lane | per block `k_ready` (no memory), `p_ready` → PV MMAs → `k_empty`, `p_free` (commits); two-pass `pv_half` (commits) |
| `attention` | softmax warps; the loader warps for the epilogue; the QK warp for the statistics publish; one per CTA | O TMEM, P, row/stat buffers from the launch; per block `mask_ready` (R), `s_ready` (S lanes of the warp; the stage by warp 0 (G) or warps 0/1 by halves (E): the staging rows the warp's pair writes); `s_free` gives S; `p_ready`/`p_free` with the PV; the epilogue stages over the stages it holds and takes the never-loaded ones from the launch; C > 1: send leaders take `peer_ready` (the owner's slot, `ctas=`), give `recv_full` (target); reduce threads take `stats_full`, `recv_full` (R); output boxes and direct output rows from the launch |
| `arm` | the epilogue threads, between two regions of `attention` (C > 1) | thread `etid == 0` arms `stats_full`/`recv_full` (no memory): an arm and its take in one `attention` would be a give and its take in one instance (decomposition.md §1.3) |
| `announce` | each loader warp's elected lane (C > 1) | its peers' slots of the window: from the launch (own memory, or over unused stages) and over Q from `q_ready` (no blocks) or the last `s_ready` → `peer_ready` (remote) |

The K stage's W travels `load` → `k_ready` → `qk` → `s_ready` → `attention` (softmax) → `p_ready` → `pv` →
`k_empty` → `load` (or `p_free`/`pv_half` to the epilogue for the last `nstage` blocks). O travels softmax → `p_ready`
→ PV → `p_free` → the next block's softmax every block (the previous PV's commit is waited every block, difference
13). Two MMA warps read the stage: a second take of one W
handoff in one task is rejected, and an access needs a take that happens before it in its own thread's view (a
commit carries no thread order), so the stage cannot be taken twice in `attention` nor held by the QK and PV in one
task.

Permissions name physical bytes through a flat `uint8` view of the union region (`phys`): K stage `s` row `r` atom
`a` 16-byte piece `j` at `s * stage_bytes + a * 8192 + r * 128 + (j ^ (r & 7)) * 16`.

## H128 BF16 prefill kernel

### Execution structure

Clusters of two CTAs (20 warps each, `cta_group::2`): CTA `c` holds heads `64c..64c+63` and columns `256c..256c+255`
of every gathered row. Grid `2 * s_q` (one job a cluster), or 152 CTAs for the release rows' 386 tokens, each cluster
walking jobs `block_idx + 152 i` (a static stride, permuted by `scheduled_q_idx`). A five-unit ring holds each job's Q
(two units) and its KV blocks; `k_ready`/`k_empty` serve both uses.

| Warps | Role |
|---|---|
| 0-3 | CTA 0 warp 0's lane: per job `tq_ready` (previous job's last QK), wait the two Q units (`k_ready`), `tcgen05.cp` Q into TMEM, commit `k_empty` (units) and `q_consumed`. All: the previous job's output (`li_full` → scale → `li_empty`; `q_released` → O loads → `t_out_empty` on CTA 0 → `st.global`); `bar.sync 0` and the deallocation |
| 4-7 | gather lanes: per job the Q TMA into two units (warp 4's lane, after `k_empty`; CTA 0's arms `k_ready`, change 12); per block the mask bytes (`valid_empty` → `valid_full`) and 16 `gather4` boxes (`k_empty` → CTA 0's warp 4 lane arms → `k_ready` on CTA 0) |
| 8 (CTA 0) | QK: per job `q_consumed`; per block `p_empty` (CTA 0's, both CTAs' arrivals), wait `k_ready`, MMAs into S, commit `umma_ready` (both CTAs), after the last `tq_ready` |
| 10 (CTA 0) | PV: per block `so_full` (CTA 0's), first block `t_out_empty`, MMAs into O, commits `softmax_ready`, `k_empty` (both CTAs); per job `q_released` |
| 12-15, 16-19 | softmax warpgroups 0/1 for blocks of parity 0/1: `valid_full`, `umma_ready` → S loads → `p_empty`; pair exchanges (`bar.sync 2..5`); the running maximum through `m_buf`/`m_ready`; `softmax_ready` before the S stores; rescale O after the other warpgroup's PV (`softmax_ready[other]`); `so_full`, `valid_empty`; per job `li_empty`, `bar.sync 1`, warpgroup 0 the row scale and `li_full` |

Precedent: `flashmla_sparse_prefill_head128_small_topk_phase1`, the same kernel family (its `q_load_output`,
`kv_gather`, `qk/pv`, `softmax` roles and barriers).

### Classification and tasks

| Barrier | Classification |
|---|---|
| `k_ready[5]` (CTA 0's, `domain="cluster"`) | link: `gather` → `copy_q` (Q units of both CTAs), `qk` (KV unit) |
| `k_empty[5]` (commit, both CTAs) | link: `copy_q` (Q units) and `pv` (KV units) → `gather` |
| `q_consumed` | link: `copy_q` → `qk` (Q TMEM) |
| `tq_ready` | link: `qk` → `copy_q` (Q TMEM) |
| `umma_ready[2]` (commit, both CTAs) | link: `qk` → `softmax` (S lanes, the KV unit) |
| `p_empty[2]` (CTA 0's) | link: `softmax` → `qk` (S lanes) |
| `so_full[2]` (CTA 0's) | link: each CTA's `softmax` → `pv`: P (`s_smem_gemm`), the KV unit, O after a job's first block |
| `softmax_ready[2]` (commit, both CTAs) | link: `pv` → `softmax`: the P buffer (two blocks later), O unless the job ends (the next block's warpgroup, every block); init gives the P buffers |
| `m_ready[2]` (128) | link: `softmax` ↔ `softmax`: the running maximum (`m_buf`, both buffers from the second block) |
| `q_released` / `t_out_empty` | link: `pv` → `store` (O, after the job's last PV) / `store` → `pv` (O; init gives it for the first job) |
| `li_full` / `li_empty` | link: `softmax` (warpgroup 0's first 64 threads) → `store` / `store` → `softmax`: the row scale and both warpgroups' row statistics (init gives them) |
| named 1 | link `stats_relay` (rendezvous, 256): warpgroup 1's statistics → warpgroup 0; each side's other half in `stats_join` |
| `valid_full[4]`, `valid_empty[4]` | link: `gather` ↔ `mask_read` (the softmax's mask word) |
| named 0, 2-5 | raw inside their Tasks |
| `clc_response_ready`, `clc_empty` | initialized only (the static scheduler issues no CLC) |
| init, `cluster_sync`, TMEM alloc/dealloc | Residual |

| Task | Instance | Takes / gives |
|---|---|---|
| `gather` | the four gather lanes, per CTA, per job | index cells (R, returned); Q: `k_empty` (every lane, change H4; warp 4's the unit) → CTA 0's warp 4 lane arms `k_ready` (no memory) → Q box (R, kept) → TMA → `k_ready` (target); per block `valid_empty` → its two mask bytes → `valid_full`; `k_empty` → CTA 0's warp 4 lane arms → its 16 boxes (gather sources R, kept) → `k_ready` (target) |
| `copy_q` | CTA 0 warp 0's lane, per job | Q TMEM (launch, first job; then `tq_ready`); takes both Q units of both CTAs → cp → `k_empty` (units), `q_consumed` (Q TMEM) |
| `qk` | CTA 0 warp 8's lane | `q_consumed` (Q TMEM); per block `p_empty` (S both CTAs), `k_ready` (unit both CTAs) → `umma_ready` (S, unit); last block `tq_ready` (Q TMEM) |
| `pv` | CTA 0 warp 10's lane | per block `so_full`, first block `t_out_empty` → PV MMAs → `softmax_ready`, `k_empty` (commits); per job `q_released` (commit) |
| `softmax` | each CTA's warpgroup `sel` | per-warpgroup buffers (launch); per block `umma_ready` (S lanes of the warp, the CTA's unit by warp 0: block `k`'s unit is ring position `2 (j + 1) + c0 + k` for the cluster's `j`-th job), `p_empty` (S), `m_ready`, `softmax_ready` (P buffer; O from the previous block) → `so_full`; per job `li_empty` → `stats_relay` → `li_full` |
| `store` | warps 0-3 of each CTA | per job `li_full` → `li_empty`, `q_released` (O) → `t_out_empty`; output rows (W, returned per job) |
| `stats_join` | each CTA's warpgroup `sel` | the half of the `bar.sync 1` rendezvous its warpgroup does not use for bytes |
| `mask_read` | per CTA and warpgroup | `valid_full` → its mask word (R) → `valid_empty` |

O travels PV → `softmax_ready` → the next block's warpgroup (its wait for the previous PV is unconditional,
difference 13; the rescale stays conditional) → `so_full` → PV, and after a job's last block → `q_released` → store
→ `t_out_empty`. The mask word passes through a per-CTA task.

## Differences from the original

Generated CUDA otherwise differs by the contracts' spellings (`try_wait` loops through the barrier's generic address,
`cp.async.mbarrier.arrive.noinc.shared::cta`), unused declarations of the physical views, and empty `if` blocks left by
erased markers.

### Defects of the original (repaired)

1. **Split-K, layout G two-pass, C > 1: the CTA's own statistics.** Warp 4's lanes store `stats_all[rank, head]`;
   warps 5-7 read them in `head_scales` with no synchronization between the stores and the reads: the only path is
   `stats_full`, armed by warp 4's lane 0 (`etid == 0`), which orders lane 0's own accesses only. PTX 8.7.1: conflicting
   operations "are in a data-race if they are not related in causality order and they are not morally strong".
   Upstream Racecheck reports it on the original (`d_h8_c3b1_bf16`, `d_h16_c4b1_fp8`: write by warp 4 lane 1, read
   by warp 5 lane 1). Repair: `bar.sync 3` of the four softmax warps (128) in the epilogue before the arm when
   `small and two_pass` (difference 14).
   Rows: the 24 decode H = 8/16/32 rows with a compressed pool.
2. **Split-K, FP8 layout E two-pass: staging over the V the second PV half reads.** FP8 stages are 32 KB; the PV's
   first half reads V bytes `[0, 16 KB)` and commits `pv_half[0]`, the second reads `[16 KB, 32 KB)` and commits
   `pv_half[1]`. Softmax warps 6/7 stage chunks 2/3 (`[16 KB, 32 KB)` of stage 0) after waiting only `pv_half[0]`,
   while the second half's MMAs may still read them. PTX 9.7.18.12.1: a commit makes the mbarrier track the completion
   of the prior asynchronous tcgen05 operations of the thread (the second half is issued after it); the generic
   stores and the async-proxy reads then race (8.7.1). Upstream Racecheck reports it on the original
   (`d_h64_c5b1_fp8`: "no async->generic proxy bridge", the PV MMA's read and warp 6's store). Repair: in FP8 layout E
   two-pass, chunks `c >= 2` wait `pv_half[1]` (which completes after the first half too). Rows: the 6 decode FP8
   H = 64/128 two-pass rows.
3. **Split-K: Tensor Memory deallocation.** The epilogue's last `tcgen05.ld` are not fenced before the final
   `cluster_sync`/`cta_sync` and warp 8's deallocation. PTX 9.7.18.6 (tcgen05 memory consistency): a thread needs to
   fence its Tensor Memory accesses that it wants to order with other threads' (as head64/head128 change 3). Repair:
   `tcgen05.fence::before_thread_sync` at the end of the epilogue.
4. **H128: cross-CTA arrivals at CTA scope (change H1).** CTA 1's softmax arrives on CTA 0's `p_empty` and `so_full`,
   and its output warps on CTA 0's `t_out_empty`, with `mbarrier.arrive.shared::cluster.b64` (default `.release`,
   `.cta`; PTX 9.7.15.16.16), and CTA 0 waits `.acquire.cta`. PTX 8.7: operations are morally strong only if each
   "specifies a scope that includes the thread executing the other operation"; 8.7.1: otherwise a data race. Kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).
5. **H128: the `cta_group::2` deallocation (change H2).** Warp 0 of each CTA deallocates after its own `bar.sync 0`;
   nothing orders the peer CTA's Tensor Memory accesses before it. PTX 9.7.18.7.1: with `.cta_group::2` the issuing
   warp and the peer CTA's warp must synchronize Tensor Memory accesses before deallocating collectively. As
   small_topk change 4, the deallocation moves after the final `cluster_sync`.

### Port differences (MK needs them; PTX states no requirement)

6. **Split-K relay fence.** The softmax observes the last PV's completion (`p_free`/`pv_half`) and passes it to the
   epilogue warps through `bar.sync 3`; MK orders Tensor Memory across such a relay only through
   `tcgen05.fence::before_thread_sync` in the observing lane (bsa_forward_blk64/128 change 2/3). One fence per thread
   after the softmax's tail wait. With the PV Task handing O to the softmax on `p_free`/`pv_half`, the relay is a
   chain of handoffs and needs no fence (as in bsa_forward_blk64/128); the fence is kept, its control removed.
7. **H128 relay fence (QK).** The QK lane observes the Q copies' completion through `q_consumed` and relays it to the
   deallocating warps through the final `cluster_sync`: one `tcgen05.fence::before_thread_sync` after the QK's job loop.
8. **H128 `q_consumed` commit to CTA 0 only (change H3).** The copy commits `q_consumed` with `cta_mask = 3`; nobody
   waits CTA 1's copy, whose generations then complete unobserved, which MK rejects for a persistent schedule
   ("asynchronous completion joins generation 1 before any wait consumed generation 0"). The port commits to CTA 0's
   copy only (one commit per job).
9. **H128: every gather lane waits the Q units' release (change H4).** Warp 4's lane alone waits `k_empty` before the
   Q TMA; the other three lanes' next wait on that unit is then two of its phases later, and MK's simulator (which
   lets a commit's arrival trail later ones) observed a lane's parity wait completing on an older phase (M-pos). The
   other lanes now take the same handoff (no memory): three more waits per job. Only warp 4's lane writes the Q, so
   the unit's next phase (the Q's consumption) need not follow the other lanes' waits; a slow lane's parity wait would
   then refer to the phase after it, which needs that lane's next gather: a deadlock (M-gen). Warps 5-7 therefore
   take the Q units in a Task of their own (`gather_q_wait`) and arrive on `q_met` (4 barriers, count 3: job parity
   by Q unit); warp 4's lane waits there before the Q copy.
10. **H128 waits through the contracts.** `k_ready` is one link: the Q copier's two waits (the source's suspend-hint
    `mbarrier_wait`) now spin without the hint like the QK's.
11. **Split-K: the announce's `s_ready` wait stays Residual when the receive window is the CTA's own memory**
    (no change of code): it orders nothing there, and with three or four stages its parity can refer to a phase two
    ahead (the loader has not observed the earlier one), which MK would reject as a take.
12. **H128: `k_ready` armed by the gather.** The Q copier and the QK lane armed each unit (`arrive.expect_tx`, 64 KB)
    and then waited on it, with their earlier copies and MMAs in flight: an arrival and its wait in one Tile
    occurrence, and no cut can carry the MMA's memory. CTA 0's warp 4 lane arms the unit after its `k_empty` wait
    and before its copies; the Q copier and the QK lane only wait. The phase still needs the one arrival and both
    CTAs' bytes.

13. **The previous PV's commit waited every block (user accepted).** The softmax waited the previous block's PV only
    when it rescaled O, a handoff whose taker decides it; now it waits every block (split-K `p_free`, H128
    `softmax_ready`) and rescales conditionally, so O has a handoff every block.
14. **Split-K two-pass, C > 1: the statistics stores before the epilogue's reads (user accepted).** The source orders
    them only through the `stats_full` arm, which is in a Task of its own, and the CTA's statistics cannot travel
    with it (the QK warp's bulk copy reads them and is never waited). Layout E: the softmax warps' `bar.arrive(3,
    256)` after the stores becomes `bar.sync(3, 256)`. Layout G: the repair's `bar.warp.sync` before the arm becomes
    `bar.sync(3, 128)` of the four softmax warps (the epilogue's only threads), the smallest barrier that covers the
    readers.

## Frontiers

Every frontier is an entry configuration (`prepare_data`'s keys; `lens` overrides some tokens' sparse lengths;
`pattern="rising"` makes Q all ones and the compressed rows larger, so O is rescaled when the compressed blocks start;
`cta_items` builds a launch for fewer work items, each CTA's work the row's); its inputs are `prepare_data`'s
structure drawn in numpy, and the GPU runs the same tensors.

The split-K kernel is not persistent: a cluster of C ranks owns one work item, a rank walks `bpc` blocks through the
K and mask rings (2-4 stages), two S buffers and the P handoffs; ranks meet in the receive window (bulk copies into
the peer, `peer_ready`, `recv_full`, `stats_full`). The H128 kernel's pairs meet through CTA 0's barriers and the
multicast commits; at 386 tokens (the only persistent grid, 152 CTAs) a cluster walks about five jobs with a static
stride, so its rings and per-job barriers cross jobs.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 split-K: ten blocks on three and four stages (Q copied into TMEM, aliasing stage 2), 18 on four; four blocks on two stages with the exchange | `p_h64_fp8_items4`, `p_h64_bf16_rising_items4`, `p_h128_fp8_tail_items2`, `d_h128_c5b4_bf16_rising_items4` | small | `sk_k_empty_take_dropped` (mbarrier wait), `sk_k_ready_gives_nothing` (cp.async arrive), `sk_s_ready_without_stage` (commit), `sk_s_free_gives_nothing` (thread arrive), `sk_no_p_ready_wait`, `sk_no_p_free_wait_before_p` (raw waits), `sk_no_pair_sync` (named barrier), `sk_no_s_free_fence` (tcgen05 fence), `sk_q_tmem_ready_take_dropped` (Q in TMEM), `sk_no_rescale_wait` (rescale) |
| S1, S6 H128: the five-unit ring, four mask stages over 18-block jobs; five jobs a cluster (persistent grid) | `h128_q65_long_rising`, `h128_s386_short` | small | `h_k_empty_gives_nothing` (commit), `h_gather_gives_nothing` (TMA gathers), `h_valid_full_gives_nothing` (thread arrive), `h_no_m_ready_wait`, `h_no_pair_barrier`, `h_no_rescale_wait`, `h_no_p_empty_fence`, `h_no_s_proxy_fence`; across jobs `h_tq_ready_gives_nothing`, `h_no_li_empty_wait`, `h_no_q_released_wait`, `h_no_t_out_empty_wait`, `h_q_consumed_multicast` (change 8), `h_q_unit_wait_one_lane` (change 9) |
| S2 ranks without blocks (a 70-slot token), an all `-1` SWA block (the `-inf` row path), H128 tokens of length 0 and 1 | `d_h64_c5b2_bf16_len70`, `d_h64_c5b1_bf16_swa32`, `d_h32_c5b1_fp8_swa32`, `h128_q65_short` | small | `sk_announce_q_from_s_ready_nothing` (a rank's window over Q released after its last block, or at once without blocks) |
| S3 the last block (the softmax's tail wait, the relay to the epilogue), the epilogue and the deallocation; partial blocks (100, 260, 388 slots: guarded index columns) | every frontier; `d_h8_c3b1_fp8_len100`, `d_h64_c7b1_*` | small | `sk_no_tail_wait`, `sk_no_cta_bar`, `sk_no_dealloc_fence`, `sk_no_dealloc_fence_c1` (defect 3, C > 1 and C = 1), `h_dealloc_in_role` (defect 5), `h_no_qk_relay_fence` (change 7) |
| S4 split-K ranks: the receive window (over Q, over unused stages, own memory), the statistics copies; the H128 pair | the `c*` frontiers, `d_h128_c4b2_fp8` (unused stages), `p_h128_fp8_tail_items2` (own memory); every H128 frontier | small | `sk_peer_ready_gives_nothing` (remote release), `sk_recv_full_gives_nothing` (bulk copy into the peer), `sk_no_stats_publish_bar`, `sk_no_send_proxy_fence`, `sk_no_stats_warp_sync` (defect 1); `h_no_so_full_wait` |
| S5 BF16/FP8; layout E/G; C 1, 3-7; one-pass and two-pass; Q in TMEM; direct FP8 stores; the split tail (two launches in stream order); H128 | the small frontiers by their comments | small | `sk_pv_half_original` (defect 2, FP8 E two-pass), `sk_q_ready_gives_nothing` (TMA) |
| S7 split-K: the benchmark's per-CTA work is the `p_*` frontiers' (not persistent); H128: the release row's jobs at their lengths | `large_h128_s386` (60 s recorded) | large | |
| pressure | `pressure_prefill_h128_swa16384_topk4x_c16384_k1024_fp8_hnd` (740 CTAs of 18 blocks and the split tail; est. 100 s), `pressure_prefill_h64_swa16384_topk4x_c16384_k512_bf16_hnd` (386 CTAs, Q in TMEM; est. 40 s), `pressure_decode_h128_swa512_topk4x_c1024_k1024_fp8_hnd` (14 s recorded as a large frontier) | pressure | |
| PDL | none: no `griddepcontrol` | | |

Estimates from the recorded prefill cost (`cost_p_h64_fp8_items*`: under 0.1 s a work item).

- Moved to small, renamed: `large_d_h128_c5b4_bf16_rising` -> `d_h128_c5b4_bf16_rising_items4`, `large_p_h64_*` ->
  `p_h64_*`, `large_p_h128_fp8_tail_items2` -> `p_h128_fp8_tail_items2` (S1: the only frontiers whose ranks reuse a
  stage twice; 2-6 s recorded), `large_h128_s386_short` -> `h128_s386_short` (S6: the only persistent H128 grid;
  20 s recorded).
- Removed `large_p_h64_bf16_items4` (`p_h64_bf16_rising_items4` is the same launch, rescaled), the large
  `large_d_h128_c5b4_bf16` (`d_h128_c5b4_bf16_rising_items4`), `large_d_h128_c4b2_bf16` (four ranks of two blocks on
  two stages: `d_h64_c5b2_bf16`'s window over Q); `large_d_h128_c4b2_fp8` -> the one-token `d_h128_c4b2_fp8` (a
  rank's work is the row's); `large_d_h128_c5b4_fp8` -> pressure.
- `gpu_only`: every `CONFIGS` row is a benchmark row (`covering` chooses none).
- Controls 55 -> 43. Kept every repair's and port difference's and every control a `Defect` names. Removed by class:
  `sk_k_ready_short_piece` (`sk_k_ready_gives_nothing`), `sk_mask_ready_gives_nothing` (`sk_s_free_gives_nothing`:
  a thread-arrived handoff per block), `sk_k_empty_gives_nothing`, `sk_no_s_free_wait` (`sk_k_empty_take_dropped`:
  a reused stage without its wait), `sk_stats_full_gives_nothing` (`sk_recv_full_gives_nothing`: a bulk copy into
  the peer), `h_umma_ready_without_unit`, `h_softmax_ready_gives_nothing` (`h_k_empty_gives_nothing`: a commit per
  block), `h_p_empty_gives_nothing` (`h_no_so_full_wait`: a cross-CTA arrival per block),
  `h_q_consumed_gives_nothing` (`h_tq_ready_gives_nothing`: a commit per job), `h_no_li_full_wait`
  (`h_no_li_empty_wait`: a thread-arrived wait per job), `h_no_li_barrier` (`h_no_pair_barrier`).
- Repair controls: defect 1 `sk_no_stats_warp_sync`; defect 2 `sk_pv_half_original`; defect 3 one per launch shape
  (`sk_no_dealloc_fence` before the cluster's final sync, `sk_no_dealloc_fence_c1` before the CTA's); defect 4 is kept
  (W-scope); defect 5 `h_dealloc_in_role`; changes 6-9 one site each. Not kept: the softmax's `fence.proxy.async` before
  `p_ready` (split-K: the PV issues its own after the wait) and the two-pass softmax's tail wait on `pv_half[0]`
  (every epilogue warp waits the `pv_half` of its chunks): MK accepts both removals.
- Cost: decode tokens 1, 2, 4; FP8 prefill items 2, 4, 8; H128 tokens 65, 97, 129.
- GPU bench: the 94 release rows (`CONFIGS`), timed.

## Known gaps

- The two split-tail launches run concurrently in the source; the checker and the GPU comparison run them in order
  (they share no written memory).
- Upstream Racecheck and Synccheck do not model the tcgen05 fences, the cluster-scope rule or M-pos; they find
  defects 1 and 2 on the original (Racecheck) and nothing on the erased split-K program. On H128 Racecheck asks for
  review of reads through the ring's pool aliases on the original, and both stop (incomplete) on the erased program at
  the contract's `fence.release.sync_restrict` helper, which NumSim does not execute.
