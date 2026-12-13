# Multishape KDA decode migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/kda/kda_decode_multishape.py"
sha256 = "da88802f570e1af42bac5ffd732e4409e599e132241fc2d01c4d66728f3c418f"
```

`program.py` is the original with the five device programs' synchronization declared; the host side (dispatch,
setup sizing, data, reference) is the original's text. The legacy port (since removed) ported an older
release (0.1.2.post1, old marker API); its source differs in API and formatting, so this port starts from the current
source. Its per-lane decomposition is not reused.

## Programs

`_candidate_setup` picks one of five programs from T, N, the pool size and the device's SM count: `clc` (T = 1, N in
{8, 32, 64, 128}), `split` ((T, N) in `SPLIT_ROWS`), `dyn` (T in {2, 4} with enough items per CTA), `defer` (T = 6),
else `base`. All five share the unit computation. A unit is (sequence, value head, column slice of `cpt` rows); a
persistent CTA of 4 warps walks its units. Per unit:

1. wait the raw vectors (`bar_vec`, TMA-prefetched by the previous unit), preprocess them into the tables `ftab`,
   `vtab`, `svec` (warp w: tokens w, w + 4, ...), `fence.proxy.async`, CTA barrier (B1), then prefetch the next unit's
   vectors into `raw`;
2. wait the state tile A (`bar_state`), load it into registers, `fence.proxy.async`, CTA barrier (B2), then thread 0
   loads the next unit's state into tile A (or, after the CTA's last unit, the first copy tile);
3. per token: update the registers, pack the checkpoint into staging tile 1 + (ck & 1) (tiles B/C), `fence.proxy.async`,
   a warp (`warp_auto`) or CTA barrier, then lane 0 of each warp (its rows) or thread 0 (the tile) stores it with
   `cp.async.bulk` and commits a group; a staging tile is rewritten after `wait_group.read 1` by the same issuer;
4. a CTA barrier ends the unit.

Speculative rows (T > 1) also copy the pool slots no token touches: the CTAs resolve their copy slots in a prologue
(touched-slot flags in tile B or a bitset, a warp-0 ballot scan into `cpslots`) and copy tile-sized units after their
recurrence units, three per batch (TMA load, bulk store, `wait_group.read 0`), or one at a time after rescanning the
flags when a CTA has more than 16.

- `defer` issues each checkpoint's store one phase later.
- `dyn` takes every item after the first two from a global ticket counter (`sched[0]`); items past the units are
  copies; the last CTA resets the counters.
- `split` runs the partial last round of units as half units (half the rows, their own geometry); before a CTA's
  first half unit every issuing lane waits `wait_group.read 0` and the CTA synchronizes (the source's own switch).
- `clc` (T = 1) launches one CTA per unit; a resident CTA cancels the next one with `clusterlaunchcontrol.try_cancel`.
  Vectors and state rotate through 2 and 3 stages; the checkpoint is packed into the state stage itself.

## Decomposition

| Task | Item | Threads | Takes | Gives |
|---|---|---|---|---|
| `prologue` | the CTA | all | R the slot indices, W `cpslots`, the flags; the first unit's vector and state issue (its sources R, `raw` and tile A W) | the first unit's `raw` and tile A to `l_vec`, `l_state`; the flags and `cpslots[MAXC+1:]` to the launch; `cpslots[0:MAXC+1]` to `l_slots` |
| `copy_count` | thread | each | R `cpslots[0:MAXC+1]` (`dyn`: and the first tickets) from `l_slots` | the same to the launch |
| `unit` | the unit | all | the tables W, the unit's output columns of every token W; `raw` from `l_vec`, tile A from `l_state`; a staging tile from `l_store` (or, for the first two checkpoints of a CTA or geometry, from the launch); the indices it reads (R) | the next unit's `raw` and tile A to `l_vec`, `l_state` (target gives at its TMA issue); each checkpoint's staging rows R to `l_store` at the commit; the tables to the launch after the end barrier (`dyn`: every thread gives them to `l_end`, whose barrier joins the gives) |
| `half_unit` | the half unit | all | as `unit`, half the rows | as `unit` |
| `half_switch` | the last full unit | all | the issuers' last two staging tiles R from `l_store` (their `wait_group.read 0`), both staging tiles W from `l_switch` | the issuers' rows to `l_switch`, the tiles to the launch |
| `copy_wait` | the CTA | all | the issuers' pending staging rows R from `l_store`; thread 0: their tiles W from `l_drain` | the rows to `l_drain`; the tiles to the launch |
| `copy_batch`, `copy_batch_store` | the batch | all | `copy_batch`: thread 0 its tiles W (but the first batch's tile 0) and its `cpslots` R from the launch; `copy_batch_store`: the tiles from `l_state` (the first batch's tile 0 loaded by the last unit), thread 0 the `cpslots` | `copy_batch`: the loaded tiles to `l_state` (target), the `cpslots` to the launch; `copy_batch_store`: all to the launch |
| `copy_slow`, `copy_slow_load`, `copy_slow_store` | the copy | all; thread 0; all | `copy_slow`: the flags and `cpslots[MAXC+1]` W, the indices R; `copy_slow_load`: tile A and the slot word W from the launch; `copy_slow_store`: both from `l_state` | `copy_slow`: the flags and the slot word to the launch; `copy_slow_load`: tile A and the slot word to `l_state` (target); `copy_slow_store`: both to the launch |
| `copy_scan`, `copy_load` (`dyn`, a rescan) | the copy item | all; thread 0 | `copy_scan`: the flag words of tile B and slot word `cpslots[MAXR]` W, the indices R; in the CTA's first copy thread 0's last two staging tiles W from `l_store`; `copy_load`: tile A and the slot word W from the launch | `copy_scan`: all to the launch; `copy_load`: tile A and the slot word to `l_state` (target) |
| `copy`, `copy_store`, `copy_end` (`dyn`) | the copy item | all; thread 0; all | `copy`: tile A (with a rescan's slot word) from `l_state`; `copy_store`: tile A, its slot word, in the CTA's first copy thread 0's last two staging tiles R from `l_store`; `copy_end`: those tiles and a rescan's slot word W from `l_cend` | `copy`: tile A (and the slot word) to the launch; `copy_store`: the next copy's tile A to `l_state` (to the launch when the next copy rescans), the drained tiles and a rescan's slot word to `l_cend`, a cached slot word to the launch; `copy_end`: all to the launch |
| `unit_end` (`dyn`) | the unit | all | the tables W from `l_end` | the tables to the launch |
| `first_copy` (`dyn`) | the CTA | thread 0 | a CTA whose first item is a copy: tile A W | tile A to `l_state` |
| `unit_load`, `prefetch`, `unit` (`clc`) | the unit; the next unit | all; thread 0 | `unit_load`: the tables, `raw[stage]` from `l_vec`, the state stage from `l_state`; `prefetch`: the next vectors' and state's stages W and sources R, thread 0's previous stage rows R from `l_store`; `unit`: the tables, the stage, the outputs | `unit_load`: all to the launch (per-warp stores: warps 1-3's lane 0 give their freed rows to `l_b1`, thread 0 takes them W); `prefetch`: to `l_vec`, `l_state`; `unit`: the stage rows R to `l_store`, the tables to the launch |

A role keeps nothing across units in a task: the tables return through the launch at each unit's end barrier, the
vector and state buffers through their rings, the staging tiles through the bulk groups. A store's destination rows
stay with the issuing task (the store runs until the launch ends: the source waits only `.read`). Read-only sources
of a TMA stay with the issuing task. The CLC poll (`bar_clc`, the response, the mailbox), the tickets and the done
counter of `dyn` are Residual: the scheduler that picks the next item.

No link has a give and its take in one Tile occurrence (decomposition.md §1.3). A checkpoint's store gives to
`l_store` only when a later occurrence waits for it (the unit's last two stores); the unit's other stores are plain
commits and their read waits plain waits, and the issuer keeps the tile (no Launcher round trip). A copy's own TMA
loads give their tiles to `l_state` in one Task and the copy takes them in the next (`copy_batch` →
`copy_batch_store`, `copy_slow_load` → `copy_slow_store`, `copy_load` → `copy`); a rescan's slot word rides with its
tile, since a Launcher take reuses only bytes the same threads returned. The relaying barriers (`l_drain`, `l_switch`,
`l_b1`) take in a Task of their own (`copy_drain`, `half_switch_drain`, `unit_load_relay`).

A `BulkGroup` take stands at every read wait that completes a group another task (or an earlier checkpoint) gave:
the issuer's `wait_group.read 1` from its third checkpoint on (`split`: of each geometry), the `read 0` before the
copies, at `split`'s switch, in `dyn`'s first copy (thread 0's checkpoint groups: its first copy is the item where
`scount == vcount + 1`) and in `clc`'s prefetch from the CTA's second unit. A wait that completes no group (a ring's
first cycle; a lane without stores) has nothing to take and stays the source's plain wait in the other branch; the
`BulkGroup` contract has no initial give. The counters that select the branch are the source's (`ck`, `vcount`,
`scount`).

### Links

| Link | Contract | Giver -> taker | Memory |
|---|---|---|---|
| `l_vec` | `Mbarrier(bar_vec)`, 1 stage (`clc`: 2) | the vector issuers (target, the source's `arrive.expect_tx`) -> the next unit | `raw` (its stage) |
| `l_state` | `Mbarrier(bar_state)`, 1 stage (`clc`: 3) | thread 0 (target) -> the next unit, a copy batch, a copy | tile A (its stage) |
| `l_store` | `BulkGroup`, handoff = the issuing warp | a checkpoint issuer (its commit) -> the same lane's `wait_group.read 1` two checkpoints later, or its `read 0` at the switch, before the copies, in `dyn`'s first copy and in `clc`'s prefetch | the issuer's staging rows (R) when the wait is in a later occurrence, else none |
| `l_slots` | `NamedBarrier(128, rendezvous)` on the prologue's last CTA barrier | `prologue` -> `copy_count` | `cpslots[0:MAXC+1]` (`dyn`: and the tickets `mailbox[0:2]`) |
| `l_drain` | `NamedBarrier(128, rendezvous)` on the CTA barrier before the copies | issuers -> thread 0 | the drained staging rows |
| `l_switch` | `NamedBarrier(128, rendezvous)` on `split`'s switch barrier | issuers -> all | both staging tiles |
| `l_end` | `NamedBarrier(128, rendezvous)` on `dyn`'s end-of-unit barrier | `unit` -> `unit_end` | the tables |
| `l_cend` | `NamedBarrier(128, rendezvous)` on `dyn`'s end-of-copy barrier | `copy_store` (thread 0) -> `copy_end` | the drained staging tiles (a later rescan writes flags into tile B), a rescan's slot word |
| `l_b1` | `NamedBarrier(128, rendezvous)` on `clc`'s B1, per-warp stores only | warps 1-3's lane 0 -> thread 0 | their rows of the stage thread 0 reloads |

Precedents: TMA target gives as the source's `arrive.expect_tx` then the payload give after the copies
(`alphamoe_fp8_blockscale_qwen3next`, `cudnn_sm100_dense_blockscaled_gemm_persistent_dsrelu_quant`); a `BulkGroup`
staging ring whose read wait takes the stage back and whose first waits, completing no group, stay plain
(`flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin`, `TIRx-harness tools/tests/analysis_tools/megaverify/asynchronous/test_bulk_group_ring.py`);
CTA barriers that publish shared memory as `NamedBarrier` rendezvous (`flashinfer_gdn_decode_bf16_wide_vec_mtp`
`prefetch_ready`, `kda_backward_packed`'s identity barrier); per-thread read loans returned by their own thread
(`copy_count`, as `flashinfer_gdn_decode_bf16_wide_vec_mtp`); the scheduler as Residual between items
(`kda_backward_packed` work ring; `TIRx-harness tools/docs/megaverify/decomposition.md` §1.1). Splitting the CLC unit around its poll has no
precedent: the poll (Residual) runs between the state wait and the register loads, so the unit is two tasks.

## Differences from the original

- Repair (`clc`, per-warp stores): each warp's lane 0 stores its rows of the state stage and commits; three units
  later thread 0 reloads that stage with a TMA after `wait_group.read 0`, which waits only for thread 0's own groups.
  Lanes 0 of warps 1-3 never wait for theirs before the drain. PTX ISA 9.3 §9.7.9.26.1: "Once an asynchronous copy
  operation is initiated, modifying the source memory location ... before the asynchronous operation completes,
  exhibits undefined behavior." The port has lane 0 of warps 1-3 wait `cp.async.bulk.wait_group.read 1` (their
  store two units back) before B1, which orders it before thread 0's reload. The benchmark row `t1_b32_hv32_standard`
  runs this path (2048 units on 592 resident CTAs). Upstream Racecheck cannot reach it: it runs every CTA of the grid
  at once, so no CTA cancels another and no stage is reused.
- Repair (`dyn`, a rescanning copy right after the CTA's units): a copy whose rank is past the cached slot table
  rebuilds the touched-slot flags in tile B. When it is the CTA's first copy, thread 0's last two checkpoint stores
  still read tiles B and C: the CTA's last unit ends without a read wait, and thread 0's `wait_group.read 0` follows
  only after the flags (in the copy's store). PTX ISA 9.3 §9.7.9.26.1: "Once an asynchronous copy operation is
  initiated, modifying the source memory location ... before the asynchronous operation completes, exhibits
  undefined behavior." Tickets grow per CTA, so this happens when the other CTAs claimed every cached copy (64 * HV *
  split) while the CTA still ran units. The checker runs the CTAs at one pace, so none falls behind on its own:
  `large_dyn_t4_first_rescan` (148 SMs) starts the ticket counter past the cached copies, and every CTA's first copy,
  right after its first unit, rescans. Upstream Racecheck on the original (the counter starting at 0) reports `unordered read/write` between the bulk store's read of tile B and a flag write, with no
  async-to-generic bridge, and is clean on the repaired program. The port has thread 0 wait `wait_group.read 0`
  before a rescan and the CTA synchronize (`bar.sync 0, 128`) before the flags: thread 0's take of the stores' read
  share (the stage's only one) is W, and the barrier orders every thread's flag writes after it, inside the `copy_scan` Task. It runs only on
  rescans, which no benchmark row reaches (6 untouched slots). Its first-copy test goes through `txl.uniform` (one
  `shfl.sync` per copy): tested per lane, ptxas spilled 3 registers in `t4_b128_hv32_spec` (KCoral 1.027).
- `dyn`'s last CTA resets the ticket and done counters with plain `st.global`; other CTAs reach the words with
  atomics. The acquire-release add orders them (no race under PTX §8.7.1), but MK does not model a weak write to bytes
  other clusters access with atomics (incomplete). The port uses `st.relaxed.gpu` (strong), as `mega_moe`'s counter
  resets; once per launch.
- The CTA barriers that carry a rendezvous (`l_slots`, `l_drain`, `l_switch`, `l_end`, `l_cend`, `l_b1`) and the rescan's barrier are `bar.sync 0, 128`
  instead of `barrier.sync 0`: the same barrier, all 128 threads.
- The first two checkpoint waits of a CTA (of a geometry, in `split`), the waits for a group committed earlier in the
  same unit and the read waits of lanes without stores are plain waits in a branch beside the bulk-group take (the
  same instruction); a store the same unit waits for is a plain commit, in a branch beside the give where the
  phase is a loop variable (`base`, `dyn`, `split`). The checkpoint branch tests the warp's
  count through `txl.uniform` (one `shfl.sync` per checkpoint): with the count tested per lane, ptxas moved the
  unit's address arithmetic off the uniform datapath (`t3_b8_hv16_lower_bound`: UIMAD 59 -> 9, 160 -> 163 registers,
  KCoral 1.034 twice); with it the SASS matches the original's (UIMAD 61, 159 registers).
- Declarations of the prologue's locals move before its task; `issue_state`, `issue_vec`, `prefetch_copy` and the
  store helpers take the link round and a flag for markers only. A task whose scope ends in both branches of a static
  Python `if` (or spans a long block) is entered and exited explicitly (`task.__enter__()`), the same marker region.
- Each link emits the source's own instruction; markers emit nothing.

## Frontiers

Each frontier is an entry configuration (`_candidate_setup`'s dispatch and the setup's sizing for a device of `sms`
SMs, a pool of `n * t + extra` slots, and optionally the setup's own `OVERRIDE["ctas_per_sm"]`); the GPU runs the
same build. MK runs the CTAs the GPU keeps resident (`num_sm` = `num_main`); a CLC grid runs that many and cancels
the rest. The rings: vectors (1 stage; `clc` 2), state tile A (1 stage; `clc` 3), two staging tiles per issuer
(`wait_group.read 1`). Every small frontier gives each CTA at least 2 x stages + 1 units of every ring.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 vector, state and staging rings reused (persistent CTAs walk 10-60 units) | `base_t1_n1`, `defer_t6`, `dyn_t2`, `split_t3_n2_switch`, `clc_t1_n8` and every small frontier | small | `no_vector_wait`, `no_clc_state_wait`, `no_state_barrier`, `no_state_fence`, `staging_wait_too_weak` |
| S2 copies of untouched slots (fast and rescanning path, a CTA whose first item is a copy); no copies at all (every slot touched: the copy phase skipped) | `base_t3_gate_copy`, `base_t3_gate_rescan`, `defer_t6_rescan`, `dyn_t2_rescan`, `dyn_t4_warp_copyfirst`; `base_t3_gate_nocopy` | small | `no_copy_read_wait`, `no_flags_barrier`, `copy_table_not_published`, `copy_end_not_relayed` |
| S2 `dyn` rescan as a CTA's first copy, right after its units (the repair) | `large_dyn_t4_first_rescan` (148 SMs, the ticket counter starting past the cached copies: the tickets before them are skipped) | large | `restore_rescan_over_staging` (repair) |
| S3 `split`'s partial last round: full then half units (the switch), half units only | `split_t3_n2_switch`, `split_t3_n2_warp_switch`, `split_t3_n2_halves`, `split_t6_n8_warp` | small | `switch_staging_not_relayed` |
| S4 cross-CTA: `dyn`'s ticket and done counters (the last CTA resets them), the CLC cancel | `dyn_t2`, `clc_t1_n8` | small | `weak_ticket_reset` (incomplete: the port's strong reset back to plain stores) |
| S5 the five programs x per-CTA / per-warp stores (warp or CTA barrier before the bulk store, the end-of-unit barrier), vector split, L2 prefetch, the gate, cpt 32 / 64 | `base_t1_n1`, `base_t1_n2_warp`, `base_t3_gate_warp`, `base_t2_l2pf`, `defer_t6_vsplit`, `defer_t6_warp_gate`, `dyn_t4`, `clc_t1_n8_warp`, `clc_t1_n8_gate` | small | `no_preprocess_barrier`, `no_staging_fence`, `no_store_barrier`, `no_unit_end_barrier`, `unit_tables_not_relayed` |
| S5 `clc` per-warp stores: warps 1-3's stages reloaded by thread 0 (the repair) | `clc_t1_n8_warp` | small | `restore_clc_stage_reuse` (repair), `clc_stage_not_relayed` |
| S6 dynamic distribution on one CTA: every `dyn` ticket (64 units, 64 copies); one resident CLC CTA cancels all others and runs 256 units | `dyn_t2_1cta`, `clc_t1_n8_1cta` | small | `no_vector_wait`, `staging_wait_too_weak`, `no_clc_state_wait` |
| S7 the benchmark rows' per-CTA schedules on fewer CTAs | `large_base_t5`, `large_defer_t6`, `large_dyn_t4`, `large_split_t6_n8`, `large_clc_t1_n8` (2-8 s each) | large | |
| pressure | 148 SMs, the timed data's pool: `pressure_t5_b128_hv32_spec` (base, the heaviest per-CTA work, 444 CTAs; est. 81 s: `large_base_t5` x 37), `pressure_t4_b128_hv32_spec` (dyn; est. 73 s), `pressure_t1_b128_hv32_standard` (CLC, 8192 CTAs, 592 resident; est. 36 s) | pressure | |
| PDL | none: the kernel has no `griddepcontrol` | | |

- Added `dyn_t2_1cta` and `clc_t1_n8_1cta` (S6: one CTA through the setup's `OVERRIDE["ctas_per_sm"] = 1`), and
  `base_t3_gate_nocopy` (S2: no copies).
- Added `pressure`: three timed rows at 148 SMs (was none).
- `gpu_only`: none; every configuration of the original's `CONFIGS` is a timed (benchmark) row, compared on the GPU
  before timing.
- Controls 20 -> 19: added `no_clc_state_wait` (the CLC state ring, S1/S6); removed `no_state_wait` (S1 TMA wait:
  `no_vector_wait` stands for it), `no_preprocess_fence` (S1 proxy fence before a ring's TMA rewrite: `no_state_fence`),
  `drained_staging_not_relayed` (the relaying barriers of the copy phase: `copy_table_not_published`).
  `no_vector_wait`, `staging_wait_too_weak` also on `dyn_t2_1cta`; `no_flags_barrier` also on `base_t3_gate_nocopy`.
- `defects` names the two repairs (`restore_clc_stage_reuse`, `restore_rescan_over_staging`).
- Cost: base T = 5 and defer T = 6 along the sequence count (1, 2, 4). Timed: the original's 30 `CONFIGS`.

## Known gaps

- `dyn` with per-warp stores and a pool over 512 slots would write flags into warps 1-3's rows of tile B, which no
  copy waits for. Unreachable on a B200: per-warp stores in `dyn` need cpt 32 (N * HV <= 16, so N = 1, HV = 16),
  T = 4 (T = 2's dispatch needs 48 items per 3 SMs, per-warp stores allow 30), and items between 24 and 30 per SM;
  a pool of 513 slots has 509 untouched slots, 32 576 copies, so more than 1087 SMs. With a pool of at most 512 slots
  the flags stay in warp 0's rows, which thread 0 drains (MK checks the flag words exactly).
