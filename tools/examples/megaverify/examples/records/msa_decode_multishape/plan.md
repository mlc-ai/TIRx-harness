# MSA sparse decode, two-tile Q-major (q16) migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the standalone source.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/msa/msa_decode_multishape.py"
sha256 = "ec8295b888a6139185fff82aa51ff16968878056277af5b5e474b6556e2cc3d9"
```

## Scope

The original dispatches six device programs: q1d, q4r, q4d, qm, qm64 and q16_twotile
(`_candidate_setup`). This migration ports q16_twotile only: `make_kernel_q16_twotile` and
`setup_q16_twotile`. Of the release configurations only `mtp_bf16_b128_q16_kv4096_h64` routes there
(B = 128, T = 16, 64 query heads, 4 KV heads, top-k 16, 4096 KV tokens per request). The other five programs
stay in `original.py` and are not part of this example.

`examples/msa_decode_multishape` (PyPI 0.1.2.post1) is the earlier accepted port of all six programs. Its q16
decomposition is the reference; this plan restates it for the task/link API and the current checker.

## Computation

One work item is a (request, KV head) pair: 16 query tokens × 16 heads = two 128-row query tiles (`i_q`), one per
softmax warpgroup. The item visits its selected 128-token KV blocks from the highest down, with bottom-right causal
masking on the first `n_masked` blocks, online softmax with lazy O rescale (threshold 8), and BF16 output. With
`R_SPLIT = items mod CTAs > 0`, the last `R_SPLIT` items are split into two halves that run as separate tasks;
half 0 publishes its partial (O, m, l) to global memory and half 1 merges it.

## Execution structure

12 warps per CTA, persistent over items fetched from a global counter (`sched[0]`):

| Warps | Role |
|---|---|
| 0–3, 4–7 | softmax warpgroup `wg` for query tile `i_q = wg`; epilogue and split merge |
| 8 | MMA (elected lane issues), TMEM allocation |
| 9 | loader: item fetch, metadata, Q and K/V TMA |
| 10, 11 | idle |

Tensor Memory (128 lanes; warp `w` of a warpgroup reaches lanes `32 (w mod 4)`…):

| Columns | Contents |
|---|---|
| 0–127, 128–255 | S0, S1: QK scores of tile 0, 1 (F32) |
| 64–127 | P1 (BF16 packed) over the upper half of S0 |
| 192–255 | P0 over the upper half of S1 |
| 256–383, 384–511 | O0, O1 |

Per KV block `n`, the MMA warp issues, for `i_q = 0, 1`: `QK_iq(n+1)` (if any), then `PV_iq(n)`. `wg1` writes
`P1(n)` into S0 only after `wg0` has read `S0(n+1)`; `wg0` writes `P0(n)` into S1 after `wg1` has read `S1(n)`.

## Basis

| Source construct | Classification |
|---|---|
| `sched[0]` fetch, `sched[1]` done count and reset, TMEM alloc/dealloc, barrier init | Residual |
| `union_ready` / `union_free` (2 slots) | metadata slot: `union_meta`, `token_masks`, `output_lane_masks` |
| `q_load` (2), `kv_load` (4) | TMA payload rings; empty side by MMA commit |
| `s_ready`, `pv_done`, `o_ready` | MMA commit to softmax: S, O rescale permission, final O |
| `s_consumed`, `p_o_rescale`, `p_ready_2`, `o_free` | softmax threads to MMA (and `s_consumed` to the other warpgroup) |
| `xu_turn` | exponent-phase turn between warpgroups (link `xu_next`, count-only); warpgroup 1's first arrive in `xu_turn_first` |
| `mrg_ctl` flag, `bar.sync 1 + wg` | split partial publication and the writers' join |

## Tasks and links

| Task | Instance | Takes / gives |
|---|---|---|
| `load` | loader, per item | `union_free` → write metadata slot → `union_ready`; launch reads of `cu_k`, `q2k`; `q_load.empty` → Q TMA → `q_load.full` (target, tx); `kv_load.empty` → K/V TMA → `kv_load.full` |
| `mma` | MMA warp, per item | metadata, Q, K/V takes; S, P, O exchanges below; commits as gives; S0/S1 returned to the launch at the item's end and retaken by the next item |
| `softmax` | per (item, `wg`) | `union_ready` → metadata reads → `union_free`; per block `s_ready`, `s_consumed`, `pv_done`, `p_o_rescale`, `p_ready_2`; epilogue `o_ready` → O → `o_free`; output writes from the launch |
| `merge` | per (item, warp), split items | half 0: its rows' partial (launch) → stores → relay; half 1: thread 0 takes `mrg_ctl` (the whole partial) → relay |
| `merge_after` | per (item, warp), split items | half 0: relay (thread 0: the whole partial) → thread 0 gives `mrg_ctl`; half 1: relay (each thread its rows) → flag reset (thread 0) → combine |

Some of the MMA warp's Tensor Memory order is only the issue order of one warp: `PV_1(n)` reads P1 in S0 and
`QK_0(n+2)` overwrites S0 with no completion between them, and the last `PV_1` of an item precedes the next item's
first `QK_0` the same way. PTX pipelines these pairs (`mma (A reads) -> mma (D writes)`, 9.7.18.6.2). Within an
item they are inside one task; across items the in-flight PV read travels with S0 as a pipeline obligation
(`TIRx-harness tools/docs/megaverify/impl-contracts.md` G3) and the next item's first QK is its successor.

Read-only inputs (`cu_k`, `q2k`, the Q/K/V tensor-map sources) and each output row are taken from the launch and
kept to its end: the loader never observes its TMA's completion, a launch give by a warp needs every lane's
accesses ordered before every lane's give, and each output row is written once.

`s_consumed(i)` has two takers of one give: the MMA warp takes the lower half of `S_i` (next QK) and the other
warpgroup takes the upper half (its P).

Links: `union_ready`, `union_free`, `q_load.full`, `kv_load.full` are `Mbarrier` without `tmem`;
`q_load.empty`, `kv_load.empty` are `Mbarrier` with tcgen05 completion; the seven S/P/O barriers are
`Mbarrier(...)` (the after-fence written after its takes); `mrg_ctl` is an additive `Counter`; the merge relay is
`NamedBarrier(count=128, rendezvous=True)` at `1 + wg`. The relay is a rendezvous of the warpgroup's four warps:
each warp's `merge` ends at it and its `merge_after` begins there (a give and its take belong to different Tile
occurrences). The relay carries every thread's rows to thread 0 (half 0) and from thread 0 back to each thread (half
1). The `softmax` Task leaves before the split merge and re-enters after it; it also leaves and re-enters at the
item's `n_blocks > 0` branch, since Task scopes nest in the branches.

## Synchronization changes

The original is incorrect in four places under the PTX ISA (9.5). Each change below needs a failure witness
(the checker reports the original form) and costs at most 1% on the benchmark configuration.

1. **Metadata slot readers.** `union_free.init(256)` counts only the softmax threads. The MMA warp reads
   `union_meta[slot]` and `output_lane_masks[slot]` after `union_ready` and never arrives on `union_free`, so the
   loader can overwrite slot `s` for item `t + 2` while the MMA warp still reads it for item `t`. The port
   initializes `union_free` with 288 and the MMA warp's 32 lanes arrive after their last read of the slot.
2. **Score reads before reuse.** Softmax lanes read S with `tcgen05.ld` and arrive on `s_consumed` without
   `tcgen05.wait::ld`. A register dependency does not order the load's Tensor Memory access before later
   accesses (9.7.18.6.4.5). The port waits for the loads before that arrive.
3. **Tensor Memory across warps.** Instructions of different warps are never pipelined (9.7.18.6.2), so every
   S/P/O handoff between softmax and MMA warps, and between the two softmax warpgroups, needs the pattern of
   9.7.18.6.4.4: the accessing thread completes its `ld`/`st` with `tcgen05.wait`, then executes
   `tcgen05.fence::before_thread_sync` before it arrives; the waiting thread executes
   `tcgen05.fence::after_thread_sync` before its next tcgen05 instruction. The original has no tcgen05 fence.
   A commit gives without a fence (9.7.18.6.4.2).
4. **Merge flag reset.** All 128 threads of half 1 poll `mrg_ctl` and thread 0 resets it after its own merge, so a
   slower thread of that warpgroup can miss the flag and spin forever. As in the accepted port, thread 0 alone
   polls the Counter, the warpgroup joins at `bar.sync 1 + wg`, and the reset follows the join. Half 0 publishes
   with the Counter's `atom.release.gpu.add` instead of `fence.acq_rel` + relaxed store (the same release).

`s_ready` and `o_ready` are declared `MBarrier` but completed by `tcgen05.commit`; the port declares them
`TCGen05Bar`, which emits the same commit.

## Not added

- No fence or completion inside the MMA warp's own sequence: its QK/PV pairs are PTX pipeline pairs (above).
- No fence between a softmax lane's `ld` and `st` of O in the rescale: `ld -> st` of one warp is a pipeline pair.
- One `before_thread_sync` per lane covers every later arrive until its next tcgen05 access (9.7.18.6.3), so the
  idle step and back-to-back arrives add none.
- One `after_thread_sync` after consecutive waits: the first of two back-to-back Tensor Memory takes has
  no fence after it (MMA: `o_free` then `p_o_rescale`; softmax: `pv_done` then the other warpgroup's `s_consumed`).

## Frontiers

`make_kernel_q16_twotile(BATCH, 16, 16 * HKV, HKV, 16, NUM_CTAS)`: the entry's configuration and the CTA count
the kernel is built for (`ctas`). The selections take every block of a request up to 16 (`masked` empties some);
the GPU runs each frontier's checker inputs (Q, K, V and selections). The schedule is persistent and dynamic
(`sched[0]`): a CTA fetches items until none is left; with `items mod CTAs > 0` the last items are split and their
halves meet through `mrg_ctl` across CTAs.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1, S6 five items on one CTA: the metadata slots (2) and Q tiles (2) used a third time, the K/V ring (4) 30 times, S/P/O per block | `items5_ctas1` | small | `metadata_free_without_mma` (change 1), `no_kv_empty_take` (K/V stage reuse), `no_score_load_wait` (change 2), `no_score_fence`, `no_p_tail_fence` (change 3, arrive side), `no_p_tail_after_fence` (change 3, wait side) |
| S2 a token selecting nothing, a warp with no selection in a block (idle softmax steps) | `items3_ctas2_masked` | small | `idle_without_scores` |
| S3 the item's last block and its epilogue (O handed back) | every frontier | small | `no_output_fence` (change 3) |
| S4 a split item: half 0 publishes its partial, half 1 merges it (`mrg_ctl`, the warpgroup's join); four splits over four KV heads | `items3_ctas2_split`, `items16_ctas6` | small | `merge_without_acquire`, `merge_poll_all_threads` (change 4) |
| S5 CTA count (split or not), KV heads 1 and 4 | the frontiers above | small | |
| S7 the release row's per-CTA work: three or four items of 16 blocks, one split | `large_items7_ctas2_kv4096` (est. 8 s: 0.07 s a block step) | large | |
| pressure | `pressure_mtp_bf16_b128_q16_kv4096_h64` (the release row on 148 CTAs: 512 items, 68 split; est. 600 s) | pressure | |
| PDL | none: no `griddepcontrol` | | |

- `items4_ctas1` -> `items5_ctas1` (S1: four items reused each metadata slot and Q tile only once more).
- Added `large_items7_ctas2_kv4096` (S7: no frontier had more than four blocks an item) and the pressure frontier.
- `gpu_only`: none (the release row is the only configuration that routes to q16_twotile, a benchmark row).
- Controls 6 -> 10 (the `FAULTS` list, traced by `fault_kernel`). Added `no_p_tail_after_fence` and
  `merge_poll_all_threads` (the two defects without a control), `no_kv_empty_take` (S1), `idle_without_scores`
  (S2).
- Repair controls: change 1 `metadata_free_without_mma`; change 2 `no_score_load_wait`; change 3 `no_score_fence`
  (`s_consumed`), `no_p_tail_fence` (`p_ready_2`), `no_output_fence` (`o_free`), `no_p_tail_after_fence` (a
  waiter's fence); change 4 `merge_poll_all_threads` (the original's poll and reset), `merge_without_acquire`.

## Cost model

For every frontier run MK in full and count-only mode with one and 16 workers and record each term
(the cost model). The model holds if the rest stays within ±10%, no term's cost per call grows
with items or blocks (beta ≈ 0), no serial call over a second appears, and fitting two sizes predicts the third
within the model's 10%. Compare each term's cost per call with the other kernels.

## Acceptance sequence

```bash
python -m mvtools.example check msa_decode_multishape; python -m mvtools.example faults msa_decode_multishape
```

1. Snapshot hash; marker erasure equals the original except the four changes above.
2. Frontiers clean under MK; record upstream Racecheck/Synccheck on the original.
3. Controls reported.
4. GPU: the port matches the original byte for byte and the FP32 reference on the release configuration and two
   further seeds; paired timing within 1% (`python -m mvtools.example gpu msa_decode_multishape`).
5. Cost-model check above.
