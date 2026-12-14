# FlashInfer selective-state-update STP vertical migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below; `selective_state_update_stp_simple.py` is the sibling
module it imports (`from . import selective_state_update_stp_simple`), copied from the same commit.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/mamba/selective_state_update_stp_vertical.py"
sha256 = "9e10d21542fddbbd1f78059581b0c7619e00206e66f8e980e1ebe7b9daddfa3e"
```

## Kernel

A CTA per (batch row, head): four consumer warps and one producer warp. The head's state tile (dim rows x dstate
columns) streams through a ring of three shared stages of 16 rows. Every participant meets on the ring's barriers
with `_mbarrier_arrive_wait` (an arrive that returns a token, then `try_wait` on it): the producer's lane 0 on
`empty` before it uses a stage, the consumers on `full` before they update it; consumers arrive on `empty` after a
stage (and once per stage at the start), the producer on `full` (`arrive.expect_tx` behind its copies, a plain
arrive for a padding slot). Step 0 also bulk-copies x, B, C, z and the int16 decode scales into shared memory. From
step 3 on the producer TMA-stores the updated stage (`wait_group.read 0`) before reloading it. Lane 0 of warp `w`
stores the output sums of rows `w, w + 4, ...` (and, for int16 state, their new scales); the consumers meet on
`consumers_ready`, and thread `warp * 32 + lane` finishes row `warp * 32 + lane`.

## Decomposition

| Task | Item | Takes from the launch | Links |
|---|---|---|---|
| `producer` | the CTA's producer warp | the slot indices and seed; its lane 0: x, B, C, z and their shared copies; R the source slot's tile, W the destination's (W alone in place); the source scales and `s_scale` (W when stored back in place) | step `j`: rendezvous on `empty` (handoff `j`) for the stage and, from step 3 on, the source rows the consumers return; gives the stage and the rows it loaded to `full` (target-completed after its copies, thread-completed for a padding slot); step 0 also gives the shared vectors and the in-place scales |
| `consumer` | the CTA's consumer warps | the indices and seed; the ring; `s_out`; the head's parameters | each stage returned to `empty` at the start; step `i`: rendezvous on `full` (handoff `i`) for the stage, its source rows and at step 0 the vectors, the stage and rows returned to `empty` (handoff `i + 3`); gives `s_out`, `s_z`, `s_scale` and the in-place scales to `consumers_ready` |
| `finish` | the CTA's consumer warps, after `consumers_ready` | the row's output; the destination scales when they are not the source's | takes what the consumers gave to `consumers_ready` |

All three barriers keep the source's token rendezvous (`mk.contracts.Mbarrier(spelling="token")`, `rendezvous=True`
on the waiting participants' gives).

## Differences from the original

The ring barriers count only their givers: `empty` the consumers' arrivals, `full` the producer's. In the original
every waiter also arrived on the barrier it then waited on (the producer on `empty`, each consumer on `full`), an
arrival and its wait in one Tile occurrence; the program drops those arrivals and their counts (`empty` 128, `full`
1 instead of 129). Each phase still completes after the same givers.

int16 state: every lane of a warp reads `s_scale[row_d]` at the start of a row, and lane 0 stores the row's new scale
at its end, with only shuffles between them. These are a data race (PTX 9.3 §8.7.1: conflicting, not in causality
order); PTX does not call it an error, and the read cannot return the new scale (§8.10.4, no thin air: that value
depends on the read through the shuffles), but no checker can order them. The program adds the simple kernel's
`warp_sync` between the max reduction and its broadcast (§9.7.14.2: `bar.warp.sync` "also guarantee[s] memory ordering among
threads participating in barrier"). Upstream Racecheck reports the race on the original.

## Frontiers

Each CTA does one (batch row, head) and ends; its ring runs `dim / 16` steps through 3 stages, so stage reuse is
within the CTA. CTAs share no synchronization (their state tiles are disjoint; the launch takes check it). The
synchronization is the `empty`, `full` and `consumers_ready` barriers (token rendezvous), the bulk copies' and TMA
loads' completion on `full`, the consumers' and the producer's proxy fences, the TMA stores and `wait_group.read 0`,
the warp barrier before the int16 scale broadcast (the port's), the CTA barrier after the barriers' initialization,
warp shuffles and the launch's takes. dim (steps), int16 state (scales copied with the vectors, stored back),
z (a fourth bulk copy on `full`), the update flag and padding (which TMA operations run) and destination indices
change the synchronization; the other state types, dstate, the weight and index types, D, dt bias, softplus, Philox
and the group ratio change values or sizes only.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 stages used a 2nd and 3rd time (8 steps through 3 stages) | `f32_dim128` | small | `no_empty_wait`, `no_proxy_fences`, `no_store_wait_steady` |
| S2 padding slot (stages 1 and 2: the producer's plain arrive on `full`; stage 0: the vectors' bytes only), no update (no TMA store) | `padded`, `no_update` | small | `padding_no_full_arrive` |
| S3 a partial round (4 steps: stage 0 reused, 1 and 2 not) | `bf16_dim64` | small | `no_full_wait`, `no_ready_wait`, `no_barrier_after_init` |
| S4 cross-CTA | none: CTAs share no synchronization | unreachable | |
| S5 int16 state: scales in place / to a destination slot | `int16_scales` / `int16_dst_indices` | small | `source_scale_race` (repair) |
| S5 z (a fourth bulk copy on `full`) | `z_no_bias_no_softplus` | small | |
| S5 load and store / load only / neither | `bf16_dim64`, `f32_dim128` / `no_update` / `padded` | small | |
| S6 schedule-dependent distribution | none: the grid is (batch, heads) | unreachable | |
| S7 benchmark per-CTA work: the longest ring (dim 128) at 64 heads | `large_b2_h64_d128_s128` (128 CTAs; est. 2 s: the base shape's 23.2 s over 4096 CTAs, twice the steps) | large | |
| pressure | `pressure_b64_h64_d128_s128_r8` (the longest ring; est. 46 s), `pressure_b64_h64_d64_s128_r8_int16` (scales; est. 25 s), 4096 CTAs each | pressure | |
| launch takes | every frontier | small | `no_launch_take` |
| PDL | none: the kernel has no `griddepcontrol` | | |

- Removed `dstate96` (sizes only), `dst_indices` (the destination slot is `int16_dst_indices`'s) and `philox10`
  (values only); `gpu_only` and the benchmark rows take them on the GPU.
- Changed the large frontier from the base benchmark shape (`large_b64_h64_d64_s128`, 4096 CTAs, 23.2 s) to the
  longest ring on 128 CTAs; the real grid is pressure.
- `no_proxy_fences` removes all three fences: the producer's fence after its empty wait may by itself order the
  consumers' stores before its TMA store, so one removed alone need not be an error. The drain step's wait is the
  steady step's mechanism. Warp shuffles are warp-internal and have no control.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers and the benchmark rows, take every value of every
  parameter and every pair of values of `state_dtype`, `weight_dtype`, `index_dtype`, `has_dst_indices`,
  `index_rank`, `update_state` at least once (`covering`), 7 configurations (was none: the GPU cases were the
  frontiers).
- Controls 2 -> 9: added `source_scale_race` (the warp barrier the port adds), `no_empty_wait`, `no_proxy_fences`,
  `no_store_wait_steady` (S1), `padding_no_full_arrive` (S2, deadlock), `no_barrier_after_init`, `no_launch_take`.
