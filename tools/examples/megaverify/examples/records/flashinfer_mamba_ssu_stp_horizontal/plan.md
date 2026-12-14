# FlashInfer selective-state-update STP horizontal migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below; `selective_state_update_stp_simple.py` is the sibling
module it imports (`from . import selective_state_update_stp_simple`), copied from the same commit.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/mamba/selective_state_update_stp_horizontal.py"
sha256 = "425f606dbea30391a105134ede9ceef0d4dd07d0d6ae88ea5157778acb1757ce"
```

## Kernel

A CTA per (batch row, head): `CONSUMER_WARPS` = dim / 16 consumer warps and one producer warp. The head's state
tile (dim rows x dstate columns) streams through a ring of up to four shared stages of `STAGE_COLS` columns
(64 bytes a row). Every participant meets on the ring's barriers with `_mbarrier_arrive_wait` (an arrive that
returns a token, then `try_wait` on it): the producer's elected lane on `empty` before it uses a stage, the
consumers on `full` before they update it; consumers arrive on `empty` after a stage (and once per stage at the
start), the producer on `full` (`arrive.expect_tx` behind a TMA load, a plain arrive for a padding slot). In the
steady and drain steps the producer TMA-stores the updated stage (`wait_group.read 0`) before reloading it. Warps
0 and 1 stage B and C; the consumers meet on `consumers_ready`; each consumer row accumulates its output and the
row's member-0 lane stores it.

## Decomposition

| Task | Item | Takes from the launch | Links |
|---|---|---|---|
| `producer` | the CTA's producer warp | the slot indices and seed; its elected lane: R the source slot's tile, W the destination's (W alone in place) | step `j`: rendezvous on `empty` (handoff `j`) for the stage and, from step `NUM_STAGES` on, the source column block the consumers return; gives the stage and the block it loaded to `full` (target-completed after a TMA load, thread-completed for a padding slot) |
| `stage` | the CTA's consumer warps | B (warp 0) and C (warp 1) and their shared copies | the shared copies given to `consumers_ready` (warps 0 and 1; the other warps' arrivals carry nothing) |
| `consumer` | the CTA's consumer warps | the indices and seed; the ring; the head's parameters; the row's x, z and output | each stage returned to `empty` at the start; R of B and C taken from the `consumers_ready` rendezvous; step `i`: rendezvous on `full` (handoff `i`) for the stage and its source block, both returned to `empty` (handoff `i + NUM_STAGES`) |

All three barriers keep the source's token rendezvous (`mk.contracts.Mbarrier(spelling="token")`, `rendezvous=True`
on the waiting participants' gives). The source column block travels with its stage: the TMA load's global read
completes at `full`, and the producer's later TMA store of the same columns (in place) follows the consumers'
return through `empty`. Each Task's last stores (the outputs, the TMA stores) have no barrier after them.


Warps 0 and 1 stage B and C in Task `stage`; `consumers_ready` hands them to every consumer.
Removing its wait is clean (control `no_ready_wait`): each consumer's `full` arrival follows warps 0 and 1's stores,
and every read of B and C follows a `full` wait.

## Differences from the original

The ring barriers count only their givers: `empty` the consumers' arrivals, `full` the producer's. In the original
every waiter also arrived on the barrier it then waited on (the producer on `empty`, each consumer on `full`), an
arrival and its wait in one Tile occurrence; the program drops those arrivals and their counts (`empty` `CONSUMER_WARPS * 32`, `full`
1 instead of `1 + CONSUMER_WARPS * 32`). Each phase still completes after the same givers.
Without the consumers' `full` arrivals, `consumers_ready` is the only order between warps 0 and 1's B and C stores and
the other warps' reads (control `no_ready_wait`).

## Frontiers

Each CTA does one (batch row, head) and ends; its ring runs `dstate / STAGE_COLS` steps through `min(4, steps)`
stages (STAGE_COLS 32 for a 16-bit state, 16 for float32), so stage reuse is within the CTA. CTAs share no
synchronization (their state tiles are disjoint; the launch takes check it). The synchronization is the `empty`,
`full` and `consumers_ready` barriers (token rendezvous), the TMA loads' completion on `full`, the steady and drain
steps' proxy fence, TMA store and `wait_group.read 0`, the CTA barrier after the barriers' initialization, warp
shuffles, `elect.sync` and the launch's takes. The state type and dstate (steps and stages), dim (consumer warps),
the update flag and padding (which TMA operations run) and destination indices (where the stores go) change the
synchronization; the weight and index types, z, D, dt bias, softplus, Philox and the group ratio change values only.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 each stage used a 2nd, 3rd and 4th time (16 steps through 4 stages: store and reload after the consumers return it) | `f32_dstate256_deep` | small | `no_empty_wait`, `no_proxy_fence_steady`, `no_store_wait_steady` |
| S2 padding slot (no TMA load: the producer's plain arrive on `full`, no store), no update (no TMA store), no steady step (the ring filled exactly) | `padded`, `no_update`, `bf16_dstate128` | small | `padding_no_full_arrive` |
| S3 a partial last round (6 steps through 4 stages: stages 0 and 1 reused, 2 and 3 not) | `f32_dstate96_dst_indices` | small | |
| S4 cross-CTA | none: CTAs share no synchronization | unreachable | |
| S5 stage count 2 / 3 / 4 | `dstate64_two_stages` / `dstate96_three_stages` / the rest | small | |
| S5 4 / 8 consumer warps (dim 64 / 128) | `bf16_dstate128` / `f16_dim128` | small | `no_full_wait`, `no_ready_wait`, `no_barrier_after_init` |
| S5 load and store / load only / neither; destination slot (TMA stores to another slot, steady and drain) | `bf16_dstate128`, `f32_dstate256_deep` / `no_update` / `padded`; `f32_dstate96_dst_indices` | small | |
| S6 schedule-dependent distribution | none: the grid is (batch, heads) | unreachable | |
| S7 benchmark per-CTA work: the longest ring (dstate 256, 8 steps through 4 stages) at 64 heads | `large_b2_h64_d64_s256` (128 CTAs; est. 2 s: the base shape's 27.6 s over 4096 CTAs, twice the steps) | large | |
| pressure | `pressure_b64_h64_d64_s256_r8` (the longest ring), `pressure_b64_h64_d128_s128_r8` (8 consumer warps), 4096 CTAs each (est. 55 s each: twice the base shape's work) | pressure | |
| launch takes | every frontier | small | `no_launch_take` |
| PDL | none: the kernel has no `griddepcontrol` | | |

- Added `f32_dstate256_deep` (S1: the previous frontiers used each stage at most twice), `dstate96_three_stages`
  (3-stage ring) and `f32_dstate96_dst_indices` (S3 partial round, with the destination indices of the removed
  `dst_indices`).
- Removed `bf16_dstate256_steady` and `f32_dstate128_steady` (each stage twice: `f32_dstate256_deep` reuses deeper),
  `dst_indices` (merged into `f32_dstate96_dst_indices`), `z_no_bias_no_softplus` and `philox10` (values only;
  `gpu_only` and the benchmark rows take them on the GPU).
- Changed the large frontier from the base benchmark shape (`large_b64_h64_d64_s128`, 4096 CTAs, 27.6 s) to the
  longest ring on 128 CTAs; the real grid is pressure.
- The drain step's fence and wait are the steady step's mechanisms (one control each, on the steady step). Warp
  shuffles are warp-internal and have no control.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers and the benchmark rows, take every value of every
  parameter and every pair of values of `state_dtype`, `weight_dtype`, `index_dtype`, `has_dst_indices`,
  `index_rank`, `update_state` at least once (`covering`), 6 configurations (was none: the GPU cases were the
  frontiers).
- Controls 2 -> 8: added `no_empty_wait`, `no_proxy_fence_steady`, `no_store_wait_steady` (S1), `padding_no_full_arrive`
  (S2, deadlock), `no_barrier_after_init`, `no_launch_take`; `no_full_wait` moved from the removed
  `bf16_dstate256_steady` to `bf16_dstate128`.
