# FlashInfer selective-state-update STP simple migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/mamba/selective_state_update_stp_simple.py"
sha256 = "238217d2180e32a2d71e7566a4618e51f0c0e74b5167957a3376f9c3899f41f4"
```

## Kernel

A CTA of four warps per (batch row, head, tile of DIM rows): 4 rows per CTA when fewer than twice the SM count of
(batch, head) pairs, otherwise all DIM rows. Every thread reads the head's parameters and the row's state slot
(`state_indices`, `dst_indices`); the four warps then stage x (and the int16 state's scales), B, z and C in shared
memory; `__syncthreads()`; the warps update their rows: each reads the source slot's state row unless the slot is
the padding slot, and writes the destination slot's row when the state is updated, and stores the row's output
partial in `s_out`; `__syncthreads()`; the outputs are stored.

## Decomposition

| Task | Item | Takes from the launch | Gives |
|---|---|---|---|
| `update` | the CTA | the head's parameters and the row's slot indices; after reading the slots, the tile's x, z and output rows, the group's B and C, the shared buffers, R the source slot's state (and scale) rows, W the destination's when updated (W alone when they coincide), none for a padding slot | nothing: its last stores have no barrier after them |

There is no link: the two CTA barriers order the staging and the output partials inside the task.

## Differences from the original

None: the program is the original with task markers.

## Frontiers

Each CTA does one (batch row, head, DIM tile) and ends; no barrier, buffer or state row is used twice, and CTAs share
no synchronization (their state rows are disjoint; the launch takes check it). The synchronization is the two CTA
barriers, the warp barrier before the int16 scale broadcast, warp shuffles and the launch's takes. The tiling (4 rows
per CTA below 296 (batch, head) pairs on 148 SMs, all DIM rows above), int16 state (staged and stored-back scales),
destination indices and the update flag change which bytes cross the barriers; the dtypes of weights and indices,
z, D, dt bias, softplus, Philox, the pool stride and the group ratio change values only.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: one item per CTA, each barrier and buffer used once | unreachable | |
| S2 padding slot (no state read or write), no update (no state write), idle lanes (B/C staging below dstate 256, output stores past a warp's rows) | `whole_pad4`, `tiled_no_update`, every small frontier | small | `no_update_writes_state` |
| S2 int16 state with a padding slot | none: the scale staging reads the padding slot's scales at a negative offset, as FlashInfer's CUDA source does (`kernel_selective_state_update_stp.cuh` f2e04400, line 164); PTX states nothing about it, MK cannot resolve the address (incomplete) | not checked | |
| S3 tails | none: DIM (64, 128, 256) is a multiple of the 4-row tile; dstate 256 has every lane stage B and C (`whole_int16_dstate256`) | | |
| S4 cross-CTA | none: CTAs share no synchronization | unreachable | |
| S5 tiling: 4 rows (a row per warp) / all DIM rows (16-64 rows per warp, lane `l` reads lane 0's partial) | `tiled_base` / `whole_base` | small | `no_barrier_after_loads`; `no_barrier_before_outputs` (clean on `tiled_base`) |
| S5 int16 state x tiling (scales staged, read by every lane, the new one stored by lane 0 after the warp barrier, read back across lanes in the whole tiling) | `tiled_int16`, `whole_int16_dstate256` | small | `no_warp_sync_before_scale`, `no_barrier_before_outputs` |
| S5 destination slot (R source, W destination), 2-D indices | `tiled_dst2d` | small | |
| S6 schedule-dependent distribution | none: the grid is (batch, heads, DIM tiles) | unreachable | |
| S7 benchmark per-CTA work: 256 rows x 128 states, whole tiling | `large_whole_d256_s128` (8 x 40 CTAs; est. 8 s: 4 x `whole_base`) | large | |
| pressure | `pressure_b64_h64_d256_s128_r8` (4096 CTAs, the heaviest per-CTA work; est. 85 s: 4 x the base shape's 21 s), `pressure_b1_h64_d64_s128_r8_tiled` (the tiled row, 1024 CTAs; est. 2 s) | pressure | |
| launch takes | every frontier | small | `no_launch_take` |
| PDL | none: the kernel has no `griddepcontrol` | | |

- Removed `tiled_statef16`, `tiled_statef32`, `tiled_philox10`, `tiled_z_no_bias_no_softplus`, `tiled_no_indices`,
  `tiled_stride2`, `tiled_no_d_dstate64_r1`, `tiled_dim128_dstate256`: their parameters change values or loop
  counts, not the synchronization; `gpu_only` takes them on the GPU.
- Changed `whole_int16` to dstate 256 (`whole_int16_dstate256`): every lane stages B and C.
- Changed the large frontier from the base benchmark shape (`large_b64_h64_d64_s128_r8_base`, 4096 CTAs, 21 s) to the
  heaviest per-CTA work on 320 CTAs; the real grid is pressure.
- Warp shuffles are warp-internal and have no control.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers and the benchmark rows, take every value of every
  parameter and every pair of values of `state_dtype`, `weight_dtype`, `index_dtype`, `has_dst_indices`,
  `index_rank`, `update_state` at least once (`covering`), 6 configurations (was none: the GPU cases were the
  frontiers).
- Controls 2 -> 5: added `no_warp_sync_before_scale` (int16, warp barrier), `no_update_writes_state` (S2),
  `no_launch_take`; `no_barrier_before_outputs` also on `whole_int16_dstate256`.
