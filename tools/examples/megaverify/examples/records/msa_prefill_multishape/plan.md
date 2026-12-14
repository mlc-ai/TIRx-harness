# MSA sparse-attention prefill (multishape) migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/msa/msa_prefill_multishape.py"
sha256 = "9c47fff9a8740174db9e372f703ea77cf55bda876e3c51b3f649bc75992bd1ab"
```

The legacy port (since removed, PyPI 0.1.2.post1, old Tile API) differs from this source
in more than the API (the union kernel's role layout, the main kernel's polling, the combine), and its program
changed the original's polling (it dropped the MMA warp's `q_full`, `s_empty` and `o_empty` probes). This port
starts from the current source.

## Scope

`setup` dispatches on the selection density `topk / selectable blocks` (`selectable`: the page table's width, else
the flat K tensor's blocks, over every sequence):

- **union** (density >= 0.25): `make_union_kernel`, one launch.
- **reverse**: `make_prep_kernel`, `make_main_kernel` (programmatic dependent launch) and the combine,
  `make_combine_kernel_tma` for top-k 4 and 8, `make_combine_kernel` (one thread per eighth of an output row)
  otherwise.

All five factories are ported, in every mode `setup` reaches: bf16 and fp8 K/V, flat and paged, GQA 4, 8, 16, one
or more mask words (the union kernel at GQA 4 or with two mask words does not launch on the GPU hosts: Known gaps).
`make_combine_kernel_legacy` is not reachable from `setup` and is not ported. The release rows:
`flat_bf16_b1_q4096_kv4096_h64` (union), `flat_fp8_b3_q1024_kv8192_h32` (reverse, top-k 8, TMA combine),
`paged_bf16_b3_q4096_kv8192_h8` (reverse, top-k 4, TMA combine). `get_kernel` derives the flat block count from
one sequence; `setup` (what runs and is timed) from the whole K tensor; the frontiers follow `setup`.

The program keeps every factory body and imports the constants. Environment switches keep their defaults
(`MSA_PDL=1`, `MSA_EPI_CONV=1`, `MSA_FUSED_COMBINE=0`, ...); the paths they disable are not ported.

## Precedents

- One Task per role, each handoff between roles a link carrying the Tensor Memory or shared memory it hands over:
  `msa_decode_multishape` (the union kernel's MMA, softmax and turn links, with its ownership of S, P and O).
- Rings released by `tcgen05.commit` and refilled by TMA or generic stores are links (`completion="tcgen05"` gives,
  target gives for the copies): `msa_decode_multishape`, `cudnn_sm100_bsa_forward_blk128`. MK carries the MMA's
  completion across a commit only through a give that names the memory (`msa_sparse_atten_fwd` plan.md).
- Ring ids are their stages (`cudnn_sm100_moe_grouped_gemm_dglu_dbias`, `deepgemm_sm100_fp8_fp4_gemm_1d1d`).
- The source's arming arrive before its copies: the arming give owns nothing, each issuing lane's copies are a
  target give without `tx` after them (`msa_sparse_atten_fwd` gather4, `cudnn_sm100_bsa_forward_blk128` change 1).
- TMEM fences after the waits and before the arrives of cross-warp Tensor Memory handoffs (PTX 9.3
  9.7.17.6.4.2-4): `msa_decode_multishape` change 3, `msa_sparse_atten_fwd` changes 1-2.
- A last-arriver done count: an additive `Counter`, the elected CTA's take, the reset by `mk.init` (`moe_fp8`).
- No-async kernels: one Task per CTA with launcher pieces, APPEND for atomically placed slots, ADD for atomic
  counters (`msa_sparse_prepare_fwd_split_atomic`).
- PDL: the kernels wait before their first global access; the reverse route is checked as the ordered launch
  sequence (`cudnn_sm100_moe_grouped_gemm_dglu_dbias`), PDL per launch (TIRx-harness tools/docs/megaverify/checker-design.md §3.17).

- The source's look-ahead `try_wait`/`test_wait` probes stay its own control flow; the take is the contract's wait
  where the code first uses the memory after the probes succeed (one more poll, the phase complete):
  `cudnn_sm100_moe_grouped_gemm_dglu_dbias` difference 1.

## Union kernel

One persistent CTA of 16 warps; each task is (query group of `TOK_PER_CTA` tokens, kv head), from a global counter
(`sched[0]`). Warp 13 builds the task's union of selected KV blocks (per-token selection masks, the block list, the
MMA's per-block output lane masks) into one of two metadata slots, loads the two Q tiles and streams the union's K/V
blocks, highest first, through a ring of `kv_depth` stages (K and V alias one ring; fp8: through a 2-stage staging
ring, expanded by warps 8-11). Warp 12 issues `QK(i_q, n+1)` and `PV(i_q, n)` for the two Q tiles; softmax
warpgroup `wg` handles Q tile `wg` (P over the upper half of the other tile's S), rescales O lazily, and at the end
stages O in `o_smem` (one tile, the warpgroups in turn) for warp 14's TMA store, or writes a partial tile's rows.

| Task | Instance | Takes / gives |
|---|---|---|
| `load` | warp 13, per task `it` | `union_free` → the slot → `union_ready`; `q_empty` → TMA Q → `q_full` (target); `kv_empty` → TMA K/V → `kv_full` (target); fp8: `stg_empty` → TMA → `stg_full` (target); the launch: `q2k` rows, the bounds, the copies' boxes |
| `xform` | warps 8-11, per task (fp8) | `union_ready` → the block count → `union_free`; per block `stg_full` → `kv_empty` → expand → `kv_full`, `stg_empty` |
| `mma` | warp 12, one per CTA | S's columns from the launch; the slot (`union_ready` → `union_free`); `q_full`/`kv_full` → `q_empty`/`kv_empty` (commit); per block `s_free`, `o_empty` (first block), `p_head`, `p_tail` → `s_full`, `pv_full`, `o_full` (commits) |
| `softmax` | each softmax warp, one per CTA | the slot; per block `s_full` → `s_free`; `pv_full` (O for the rescale, the P region), the other warpgroup's `s_free` → `p_head`, `p_tail`; `xu_next`; epilogue `o_full` → `o_empty`; `staged` (the other warpgroup's previous tile, count-only), `staging_free` → its staging rows → `staged`; the launch: each output row |
| `store` | warp 14, one per CTA | the slot; per tile `staged` → TMA store → `staging_free`; the launch: each TMA store box |
| `xu_turn_first` | warpgroup 1, each warp | warpgroup 1's first arrive on `xu_turn` (count-only) |

The batch counter (`sched`), the TMEM allocation, the end-of-launch done count and reset stay Residual.

| Link | Contract | Memory |
|---|---|---|
| `union_ready` / `union_free` | Mbarrier, 32 thread arrives / 320 (+128 fp8) | the metadata slot |
| `q_full` / `q_empty` | Mbarrier, target / commit | Q tile `i_q` |
| `kv_full` / `kv_empty` | Mbarrier, target (bf16) or 128 thread arrives (fp8) / commit | the K/V stage |
| `stg_full` / `stg_empty` | Mbarrier, target / 128 thread arrives | the fp8 staging stage |
| `s_full`, `pv_full`, `o_full` / `s_free`, `p_head`, `p_tail`, `o_empty` | Mbarrier, commit / 128 thread arrives (as `msa_decode_multishape`) | S, P and O columns of tile `i_q` |
| `xu_next` (`xu_turn`) | Mbarrier, 128 thread arrives | nothing |
| `staged` (`o_staged`) / `staging_free` (`o_smem_free`) | Mbarrier, 128 thread arrives / the store's elected arrive | a warp's staging rows / `o_smem` |

## Reverse route

### prep

Grid (chunks of 256 tokens, kv heads). Each thread reads its token's selections; per sequence the CTA counts each
block's edges in shared memory, reserves them with one `atom.add` per block on `cursor`, writes the edges
(`edge_table`, positions from the atomic), the token's degree and zero `arrivals`, and zeroes the output rows of a
token with no selection. Thread 0's add on the done count `plan[2]` elects the last CTA, which scans every item's
edge count into the guided batch table (`batch_tab`, `plan[0..1]`) and resets `plan[2]`.

| Task | Instance | Takes |
|---|---|---|
| `prep` | the CTA (chunk, head) | the launch: its shared arrays, its tokens' selections, the bounds, ADD `cursor` (its head's items), APPEND `edge_table` (its head's items), W its tokens' `deg`, `arrivals` and output rows |
| `plan` | the CTA (chunk, head), after `prep`'s CTA barrier | from `prep` through the launch: the shared arrays and the bounds; the last CTA: R `cursor` (`done`), W `plan[0:2]`, `batch_tab` |

| Link | Contract | Memory |
|---|---|---|
| `done` (`plan[2]`) | Counter, additive, target `num_chunks * hkv`; `prep` gives, every thread of the last arriver's `plan` takes; `mk.init` resets | each CTA's ADD of `cursor` → R of all of it |

### main

Persistent, 16 warps. Warp 13 grabs batches (the counter `sched[0]`), loads each item's K and V block into one of
two stages (`kv_full`; fp8: the staged bytes, `kv_tma`, and `kv_issued`), and publishes each tile's edges and
metadata into one of four edge slots (`edges_ready`: lanes 1..`TOK/4` by `cp.async` completion, the others by
arrive), prefetching the next batch's block while it waits for a free slot (`edges_free`). Warps 14-15 gather the
tile's Q rows (one TMA per row and half) into one of two Q stages. Warp 12 issues `QK(tq)` when the slot, Q, S, the
previous PV and (new block) K/V are ready, and `PV(tp)` when P and the output stage are, freeing K/V by commit at a
block change. Warpgroups 0 and 1 handle the score columns 0-63 and 64-127 (the row maximum through `bar.sync 1`)
and write P; warpgroup 2 (the epilogue) expands fp8 blocks as they land, loads O and stores the partial rows and
statistics.

| Task | Instance | Takes / gives |
|---|---|---|
| `load` | warp 13, per tile (the tile count) | `edges_free` (after the probes) → the slot → `edges_ready` (cp_async, thread); `kv_empty` (wait, or after the probe while prefetching) → TMA K/V → `kv_full` (target) / fp8 `kv_tma` (target, upper halves), `kv_issued` (thread, lower halves); the launch: the schedule, bounds, boxes, edge lists |
| `gather` | warps 14-15, per tile | `edges_ready` (after its probe, once a tile) → `q_empty` (after its probe) → TMA Q rows → `q_full` (arming arrive, then each lane's copies), `edges_free` |
| `mma` | warp 12, one per CTA | P's columns from the launch; `edges_ready` (after its probe, once a tile), `q_full`, `kv_full` (a new block) and `s_empty` (once the probes succeed) → `s_full`, `q_empty` (commits); `p_full`, `o_empty` (once the probes succeed) → `o_full`, `pv_done` (commits), `kv_empty` (commit), `edges_free` |
| `softmax` | warpgroups 0 and 1, one per CTA | `edges_ready` → `edges_free`; `s_full` (its columns) → `s_empty` (warpgroup 1's columns); `pv_done` (count-only) → P → `p_full`; `stats_free` (warpgroup 1 word 2 of each row, warpgroup 0 the rest) → `stats_ready`; the launch: the row maxima (`bar.sync 1` inside the Task) |
| `epilogue` | warpgroup 2, one per CTA | `stats_ready` (after the probes, fp8) → `stats_free`; `o_full` → O → `o_empty`; the launch: each partial row |
| `convert` | warpgroup 2, one per CTA, fp8 | `kv_issued`, `kv_tma` (once both probes succeed) → expand → `kv_full` |

The source's probes run outside every Task (Residual). The Q, score and output stages' probes in the MMA warp are
followed by the take (one more poll); `pv_done`'s probe there needs none (the MMA warp's own commit, Tensor Memory
reused in issue order).

| Link | Contract | Memory |
|---|---|---|
| `edges_ready` / `edges_free` | Mbarrier, cp_async + thread (32) / thread (352) | the edge list and metadata of a slot |
| `q_full` / `q_empty` | Mbarrier, target (2 arming arrives) / commit | the Q stage |
| `kv_full` (bf16) / `kv_empty` | Mbarrier, target / commit | the K and V tiles of a stage |
| `kv_tma`, `kv_issued` (fp8) | Mbarrier, target / thread | the upper halves (the TMA's) / the lower halves |
| `kv_full` (fp8) | Mbarrier, 128 thread arrives | the expanded stage |
| `s_full` / `s_empty` | Mbarrier, commit / 256 thread arrives | a score stage's columns / columns 64-127 (0-63 return with P) |
| `p_full` / `pv_done` | Mbarrier, 256 thread arrives / commit | P (columns 0-63) / nothing |
| `o_full` / `o_empty` | Mbarrier, commit / 128 thread arrives | the output stage |
| `stats_ready` / `stats_free` | Mbarrier, 256 / 128 thread arrives | a statistics slot |

### combine

One Task per CTA (`combine`): each group of eight threads one output row; the launch: the degrees, the row's
statistics and partials (TMA: the CTA's partial rows), W its eighth of the output row. The TMA combine's copy is
`combine_copy` (warp 0's elected lane): the staging from the launch → TMA → `part_full` (target), which `combine`
takes.

## Differences from the original

1. **TMEM fences** (defect of the original). PTX 9.3 9.7.17.6.4.2-4: after the wait that observes another thread's
   `tcgen05` operation "`tcgen05.fence::after_thread_sync` is needed" before the thread's own `tcgen05`
   instruction; a producer orders its `tcgen05.ld`/`st` before its arrive with `tcgen05.fence::before_thread_sync`.
   Main: after the softmax's `s_full` and `pv_done` waits, the epilogue's `o_full` wait and the MMA's successful PV
   probes (P and the O stage free); before the softmax's `s_empty` and `p_full` arrives and the epilogue's
   `o_empty` arrive. Union: after the softmax's `s_ready` wait, its `pv_done` wait before a rescale, its
   `pv_done`/`s_consumed` waits before the P stores and its `o_ready` wait, and the MMA's `s_consumed`,
   `p_o_rescale` and `p_ready_2` waits; before the softmax's `s_consumed`, `p_o_rescale`, `p_ready_2` and
   `o_free` arrives (as `msa_decode_multishape` change 3). Not added (as `msa_sparse_atten_fwd` difference 1):
   after main's successful QK probes. The MMA issues `QK(t)` at most one tile ahead of `PV`, so after the fence of
   `PV(t - 2)`'s probes, which orders it after the softmax's S loads of tile `t - 2` (they precede that tile's
   `p_full` arrive and its fence); MK finds the program without that fence clean.
2. **fp8 expansion: the stage overwritten after the MMA's read** (union). Warps 8-11 store the expanded block over
   the stage the MMA read, after `kv_empty`, with `fence.proxy.async` only after the stores; kept as in the
   original.
3. **prep's done count** (port difference): thread 0's add on `plan[2]` is the Counter's `atom.release.gpu.add`
   (the source's `atom.acq_rel`), every thread of the last CTA then takes it after the CTA barrier, in `plan` (an
   acquire load that finds the count complete; the source's thread 0 alone, before the barrier: a give and its take
   belong to different Tile occurrences), and the reset is `mk.init` (`st.relaxed.gpu`; the source's `st.global`),
   as `moe_fp8`.
4. **union fp8: warps 8-11 arrive on `union_free`** (port difference; `union_free` counts 448). They read the
   slot's block count; the source orders that read before the slot's reuse through `kv_full` and the MMA's
   `union_free` arrive, a chain MK carries for none of the memory the links name.
5. **union: the staged output tile in turn** (defect of the original). The two softmax warpgroups write their O
   tiles into the one `o_smem` in turn (`seq = 2 it + wg`) for warp 14's TMA store, each after
   `o_smem_free.wait(0, (seq + 1) & 1)`: one parity bit for the phase of the previous tile's store. Nothing orders
   warpgroup 1's tile `2 it + 1` after warpgroup 0's tile `2 it` (warpgroup 0 waits for the store of `2 it - 1`;
   the `xu_turn` exchanges order warpgroup 0's tile after warpgroup 1's previous one, not the reverse). When the
   store of `2 it - 1` is still reading `o_smem`, `o_smem_free` is in phase `2 it - 1`, whose parity is the one
   warpgroup 1 waits for, so the wait returns and warpgroup 1 overwrites the tile the TMA reads. PTX 9.3 9.7.9.26.1:
   "Once an asynchronous copy operation is initiated, modifying the source memory location ... before the
   asynchronous operation completes, exhibits undefined behavior." (Its 128 `o_staged` arrivals would also complete
   the phase the store expects from warpgroup 0's tile.) MK reports it on 148 SMs (`union_short_tasks`, one block a
   task), as do upstream Racecheck and Synccheck on the original (there and at 1024 tokens on 148 SMs).
   Repair: before that wait, each warpgroup waits for the previous tile's staging (`o_staged.wait(0, (seq + 1) &
   1)`); with tile `seq - 1` staged, `o_smem_free` is in phase `seq - 1` or `seq`, and the parity names one. For
   warpgroup 0 the wait has already completed.
6. **Takes after the source's probes** (port difference). Where the main kernel polls a link with
   `mbarrier.test_wait` (the MMA warp: the edge slot, Q and a new K/V block; the gathers: the edge slot and the Q
   stage; the loader: the edge slot, and the K/V stage while prefetching; the fp8 epilogue: the issued and landed
   block), the probes stay and the link's take, the contract's `try_wait` loop, follows where the memory is first
   used; it returns at once. The MMA warp and the gathers read the edge slot before their other probes and retry
   while those fail: one take per tile, guarded by a register holding the tile last taken (`edges_taken`; a
   retaken read share would never be returned). The main kernel's links wait without the suspend hint
   (`wait_hint="none"`, as `flashinfer_mamba_ssu_*` where the source spins): with the hint, the MMA warp's two takes
   cost 4.4% on the fp8 row (KCoral), without it 1.0%. The source's blocking waits on these links (the softmax's
   `edges_ready`, the loader's `kv_empty` and its last `edges_free`) then also spin without the hint.
7. Spellings: the `cp.async` completion arrive is `cp.async.mbarrier.arrive.noinc.shared::cta.b64` (the source's
   `.shared`); checker-only `uint8` views of the Q and fp8 K/V rings (unused declarations).

## Frontiers

Every frontier is a configuration of the entry (`prepare_data`'s keys) and the SM count `setup` builds for; its
inputs are `prepare_data`'s tensors drawn in numpy, and the GPU runs the same inputs byte for byte (`blank_tokens`:
the first tokens select nothing; `rising`: scores rising block by block). The union kernel and the reverse route's
main kernel are persistent with a dynamic schedule (`sched[0]`): on one SM every task or batch runs on one CTA.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1, S6 union on one SM: the metadata slots (2) over 7 tasks, Q tiles, the K/V ring (4 stages; fp8 3 and the 2-stage staging ring, 6 tasks) | `union_g16`, `union_fp8_paged`, `union_fp8_g16` | small | `union_mma_union_ready_bare`, `union_load_union_free_bare` (the slot, thread arrives), `union_mma_q_full_bare` (TMA), `union_load_kv_empty_bare` (commit), `union_no_s_consumed_wait` (raw, S reuse), `union_no_s_ready_fence`, `union_no_qk_fence`, `union_no_s_consumed_fence`, `union_no_p_head_fence` (difference 1); fp8: `union_expand_no_union_free` (difference 4), `union_expand_stg_full_bare`, `union_load_stg_empty_bare` |
| S1, S6 reverse main on one SM: the edge slots (4) over tens of tiles, Q stages (2), K/V stages (2) | `reverse_g16_t4`, `reverse_fp8_t8_b2`, `reverse_t12_rows` | small | `main_mma_edges_take` (cp.async and arrives, after the probes), `main_mma_q_full_take` (TMA), `main_gather_q_empty_take` (commit), `main_load_edges_free_take` (thread arrives), `main_kv_release_names_nothing`, `main_q_rows_not_given` (difference 6); `main_no_s_full_fence`, `main_no_pv_fence`, `main_no_s_empty_fence`, `main_no_p_full_fence` (difference 1); raw `main_no_s_empty_probe`, `main_no_row_max_barrier` (bar.sync 1); fp8 `main_epi_kv_issued_take`, `main_epi_kv_tma_take` |
| S2 tokens that select nothing (union, reverse: prep zeroes their rows) | `union_g16`, `reverse_g16_t4` | small | `prep_short_out_rows` |
| S3 partial tiles (union output rows, reverse partial rows), the staged output tiles back to back (difference 5), the TMA store's read | `union_g16`, `union_short_tasks`, `reverse_g16_t4` | small | `union_no_staging_wait` (difference 5), `union_no_o_staged_wait`, `union_no_store_read_wait` (bulk wait_group.read), `union_short_out_row`, `union_short_q_box`, `main_short_partial_row`, `main_short_q_rows` |
| S4 reverse: prep's done count (the last CTA builds the plan), the edge cursors across CTAs, prep -> main -> combine in stream order (PDL), the combine; union on two SMs | `reverse_g16_t4`, `reverse_paged_g4` (two SMs), `union_g8_b2` | small | `prep_no_done_take` (difference 3), `main_no_pdl_wait` (griddepcontrol.wait), `combine_short_out` |
| S5 route; bf16 / fp8 K/V; flat / paged; GQA 4 (reverse), 8, 16; top-k 4, 8 (TMA combine), 12 (row combine); rescales | one small frontier each; `union_rescale_g16` | small | `union_no_rescale_fence` |
| S5 union at GQA 4 or with two mask words (more than 32 selectable blocks) | none: unreachable (Known gaps) | | |
| S7 the union row's per-CTA work (one KV head on 37 SMs, about seven tasks of up to 32 blocks a CTA); the reverse release rows as they run | `large_union_q4096_sm37` (59 s recorded), `large_paged_bf16_b3_q4096_kv8192_h8` (76 s), `large_flat_fp8_b3_q1024_kv8192_h32` (144 s) | large | |
| pressure | `pressure_flat_bf16_b1_q4096_kv4096_h64` (the union release row on 148 SMs: 1024 tasks; est. 240 s, four times the 37-SM frontier) | pressure | |

- `reverse_fp8_t8_b2`: 40 -> 24 queries a sequence (37 s recorded, over the small tier; the edge slots still turn
  over tens of times on the one CTA).
- Added the pressure frontier.
- `gpu_only`: none (every configuration is a benchmark row).
- Controls 58 -> 38. Added `main_no_pdl_wait` (PDL). Removed by class: `main_no_p_store_fence` (`main_no_pv_fence`:
  after waits on arrives), `main_no_o_full_fence` (`main_no_s_full_fence`: after a commit's wait),
  `main_no_o_empty_fence` (`main_no_s_empty_fence`: before a release); `main_gather_edges_take`,
  `main_softmax_edges_bare` (`main_mma_edges_take`); `main_mma_kv_full_take` (`main_mma_q_full_take`: TMA
  completion); `main_load_kv_empty_bare` (`main_gather_q_empty_take`: commit release); `main_no_o_empty_probe`,
  `main_no_stats_free_wait` (`main_no_s_empty_probe`: raw release waits); `main_short_kv_box`
  (`main_short_q_rows`); `union_no_p_store_fence`, `union_no_pv_head_fence`, `union_no_pv_tail_fence`
  (`union_no_qk_fence`: after waits on arrives), `union_no_o_ready_fence` (`union_no_s_ready_fence`: after a
  commit's wait), `union_no_p_tail_fence` (`union_no_p_head_fence`: P published), `union_no_o_free_fence`
  (`union_no_s_consumed_fence`: before a release); `union_mma_kv_full_bare` (`union_mma_q_full_bare`),
  `union_load_q_empty_bare`, `union_expand_kv_empty_bare` (`union_load_kv_empty_bare`); `union_no_o_smem_free_wait`
  (`union_no_staging_wait`).
- Repair controls: difference 1 main `main_no_s_full_fence` (after a commit's wait), `main_no_pv_fence` (after
  waits on arrives), `main_no_s_empty_fence` (before a release), `main_no_p_full_fence` (before P is published);
  union `union_no_s_ready_fence`, `union_no_qk_fence`, `union_no_s_consumed_fence`, `union_no_p_head_fence`, and
  `union_no_rescale_fence` (the rescale path); difference 3
  `prep_no_done_take`; difference 4 `union_expand_no_union_free`; difference 5 `union_no_staging_wait`; difference
  6 `main_mma_edges_take`, `main_mma_q_full_take`, `main_gather_q_empty_take`, `main_load_edges_free_take`,
  `main_epi_kv_issued_take`, `main_epi_kv_tma_take`.
- Cost: the union row along its sequence length (256, 512, 1024) and the paged reverse row along its query length
  (1024, 2048, 4096).

## Known gaps

- The union kernel at GQA 4, and with more than 32 selectable blocks (two mask words), is not a frontier: its
  tiles and metadata then exceed the default shared-memory maximum (232536 and 234584 bytes against 232448; the
  K/V depth is `setup`'s, 4 for bf16 and 3 for fp8, so no entry configuration fits), and its launch asks for the oversized
  shared-memory mode, which the CUDA runtime of the GPU hosts rejects ("CUDA oversized shared memory requires CUDA
  13.4 or newer", KCoral and local); the original does not run there either. GQA 4 is checked on the reverse
  route; the union's mask-word loops run with one word.
- Upstream Racecheck and Synccheck do not model the tcgen05 fences of difference 1: they find the original clean
  where MK reports those sites. They report differences 2 and 5 on the original (Racecheck: the async proxy read
  of the stage and the TMA store's read of `o_smem`; Synccheck: an `o_staged` arrival on a generation before the
  previous one was consumed); the marker-erased program is clean on every frontier.
