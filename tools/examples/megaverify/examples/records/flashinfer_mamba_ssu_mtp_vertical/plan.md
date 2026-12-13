# FlashInfer selective-state-update MTP vertical migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below; `selective_state_update_mtp_simple.py` is the sibling
module it imports (`from . import selective_state_update_mtp_simple`), copied from the same commit.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/mamba/selective_state_update_mtp_vertical.py"
sha256 = "a12cd9eb7a44df494953e6592ea571467d573c8abdf4e086733d52a8194c3cdb"
```

## Kernel

A CTA per (sequence, chunk of three heads), 16 warps: update warps 0-11 (a group of four per head), load warps 12-14
(one per head) and an epilogue warp. Every thread first reads the sequence's state slot. Each head's group meets the
others on its own stage of five barriers, each completing once, with `_mbarrier_arrive_wait` (an arrive that
returns a token, then `try_wait` on it):

- `bar_bc`: the load lane 0 TMA-loads B and C, arms their bytes (`expect_tx.relaxed`) and arrives for its warp
  (`arrive.release.cta`, count 32); the group's 128 update threads meet on it.
- `bar_empty`: the update threads arrive; the 32 load lanes meet on it. The load lane 0 then TMA-loads the state tile
  (unless the slot is padding) and the tokens' x (`arrive.expect_tx`).
- `bar_full`: the update threads, after lane 0 of each warp stored some tokens' dt to `s_dt`, meet on it.
- The update threads compute every token: lane 0 of warp `w` stores rows `w * DIM / 4 ...` of `s_out`, and the
  threads store the new state (the last token, when updating) and the intermediate states directly to global
  memory; they arrive on `bar_out`, where the epilogue lanes meet, and meet on `bar_done`, where the epilogue
  arrives after storing the head's outputs.

## Decomposition

| Task | Item | Takes from the launch | Links |
|---|---|---|---|
| `route` | the CTA (all threads) | the sequence's state index | none |
| `update` | the CTA's update warps | per thread: the head's A, D, dt bias and dt values, the seed, the cache index, the group's `s_dt` and `s_out`, then the intermediate states of the cache slot | gives nothing on `empty`; takes B and C from `bc`; the stage, x and the state tile from `full`; gives `s_out` to `out`; takes nothing from `done` |
| `load` | the CTA's load warps | lane 0: the group's shared B, C, stage and x, the TMA boxes of B, C and x, the state tile (W when updated) | gives B and C to `bc` (armed target, counted arrive); takes nothing from `empty`; gives the stage, x and the state tile to `full` (target) |
| `epilogue` | the CTA's epilogue warp | the heads' z and outputs, every token | takes `s_out` from `out`; arrives on `done` |

The update threads' `s_dt` crosses warps at a `bar.sync` of the group's 128 threads. The state tile
travels with `full`: the update threads' stores of the new state follow the TMA load's completion.

## Differences from the original

The barriers count only their givers: `bc` the load warp's 32 arrivals (instead of 160), `empty` and `out` the
update threads' 128 (instead of 160), `full` the load lane's 1 (instead of 129), `done` the epilogue warp's 32
(instead of 160). In the original every participant arrived on each barrier and then waited on it, so a waiter's
arrival and its wait were in one Tile occurrence; the program drops the waiters' arrivals and waits on the phase.
The update threads' `full` arrivals also ordered the lane-0 `s_dt` stores before the other warps' reads; the program
adds a `bar.sync 1 + group, 128` of the group's update threads after the stores (control `no_dt_exchange`).

Philox: the original passes the raw Philox words to `cvt.rs.f16x2` as `rbits`. PTX 9.3 §9.7.10.24 requires the
3 MSBs of each 16-bit half of `rbits` to be 0, and NumSim rejects the original. The program masks each word with
`0x1FFF1FFF` where it is stored to `row_random`, as the MTP simple port does.

## Frontiers

Each CTA does one (sequence, chunk of three heads) and ends; every barrier stage is one head's and completes once, and
no shared buffer is reused. CTAs share no synchronization: their output and state rows are disjoint, and B, C and the
official sweep's shared slot are only read (the launch takes check it). The synchronization is the `bc`, `empty`,
`full`, `out` and `done` barriers, the group's `s_dt` barrier, the TMA loads' completion (`bc` armed by `expect_tx.relaxed`,
`full` by `arrive.expect_tx`), the CTA barrier after the barriers' initialization, warp shuffles and the launch's
takes. The chunk (idle groups past the last head), padding (no state load: `full` carries x only), intermediate
states and the update flag change the synchronization; the state and weight types, dim, dstate, z, D, dt bias,
softplus, the pool stride and the group ratio change values or sizes only. The GPU runs each frontier's checker
slots (`state_indices`): `padded` pads the first of its two sequences.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: every barrier stage completes once, no buffer is reused | unreachable | |
| S2 padding slot (no state load; `full` carries x's bytes only), no update | `padded`, `no_update`, `intermediate` | small | `padding_no_full_arrive` |
| S2, S3 a partial chunk (4 heads: the second CTA's groups 1 and 2 and the epilogue's turns for them idle); 3 tokens on 4 dt warps; dstate 96 | `partial_chunk`; `intermediate`; `dstate96_grouped` | small | `epilogue_past_last_head` |
| S4 cross-CTA | none: CTAs share no synchronization | unreachable | |
| S5 every barrier of a full chunk | `bf16_two_tokens` | small | `no_full_wait`, `no_out_wait`, `no_bc_wait`, `no_bc_expect_tx`, `no_barrier_after_init` |
| S5 intermediate states without update; two heads per B/C group | `intermediate`; `dstate96_grouped` | small | |
| S5 Philox (the repair) | `philox10` | small | `source_unmasked_rbits` (repair) |
| S6 schedule-dependent distribution | none: the grid is (sequences, head chunks) | unreachable | |
| S7 benchmark per-CTA work: dim 128, dstate 128, 4 tokens, three heads a CTA, at 64 heads | `large_b2_h64_d128_s128_t4` (2 x 22 CTAs; est. 2 s: the base shape's 25.8 s over 1408 CTAs, twice the rows) | large | |
| pressure | `pressure_b64_h64_d128_s128_t4_r8` (the heaviest per-CTA work; est. 50 s), `pressure_b64_h64_d64_s128_t6_r8_statef32_official` (the official sweep: 6 tokens, a shared read-only slot; est. 40 s), 64 x 22 CTAs each | pressure | |
| launch takes | every frontier | small | `no_launch_take` |
| PDL | none: the kernel has no `griddepcontrol` | | |

- Removed `f32_dim128_s128` (the float32 state, dim 128 and z change sizes and values; the large frontier runs
  dim 128, `gpu_only` and the official rows take float32 on the GPU).
- Changed the large frontier from the base benchmark shape (`large_b64_h64_d64_s128_t4`, 1408 CTAs, 25.8 s) to the
  heaviest per-CTA work on 44 CTAs; the real grid is pressure. The official sweep's larger batches have the same
  per-CTA work and are left to the GPU.
- `empty` and `done` order no shared data (every stage completes once and nothing is reused after it): no control.
  Warp shuffles are warp-internal and have no control.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers and the benchmark rows, take every value of every
  parameter and every pair of values of `state_dtype`, `weight_dtype`, `index_dtype`, `has_dst_indices`,
  `has_intermediate_states`, `update_state` at least once (`covering`), 9 configurations (was none: the GPU cases
  were the frontiers).
- Controls 2 -> 9: added `no_bc_wait`, `no_bc_expect_tx`, `padding_no_full_arrive` (S2, deadlock),
  `epilogue_past_last_head` (S2/S3, deadlock), `source_unmasked_rbits` (the repair; the defect names it),
  `no_barrier_after_init`, `no_launch_take`.
