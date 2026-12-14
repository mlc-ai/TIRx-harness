# FlashInfer BF16 ILP4 GDN decode migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/gdn_decode/gdn_decode_bf16_ilp4.py"
sha256 = "347497b938e550c73dc90e0998012c66a7dca96b4c53d4fb81ca4acf42d99865"
```

The pinned source differs from the previously accepted port only in the current host/device ABI,
`backend_config` plumbing, and TIRx-lite spelling.  Its kernel arithmetic and memory/synchronization body are
unchanged, so this migration carries forward that decomposition mechanically.

## Decomposition

`gate_constants` is each source thread's read-only per-head gate input.  For multi-token kernels, each source
prefetch pass maps one token to each warp.  `prefetch_token` owns the thread's four Q/K keys, its four unique
shared slots, and, for T > 2, the gate inputs and lane-zero shared gate pair.  `prefetch_ready` models the
source CTA barrier at the end of each pass: every producer publishes its written shared pieces through the
rendezvous and takes the exact pieces that the same thread will consume later.  Routing those cross-thread
pieces back through the launcher would incorrectly treat the launcher's thread-local ledger as a collective
exchange.  The rendezvous emits the original `cta_sync`; no physical synchronization is added.

For each source-unrolled four-row iteration, `load_state_rows` owns four disjoint four-key state slices.  That
private state remains live across the recurrent token loop.  `update_token_rows` owns the exact source Q/K
values, gate values, four V values, and lane-zero output rows.  Optional checkpoint/scatter stores acquire and
return precisely their four state slices at the source store site; token-scatter metadata stays in that token
item.  `commit_state_rows` owns the final destination fragments after the source token loop.  Separate
input/output pools and flat intermediate aliases are tracked by physical ownership, without rectangular
whole-state shortcuts.

The decomposition preserves dynamic accepted-token bounds, partial unrolling, Q/K normalization trees,
intermediate/scatter layouts, disabled-output/update paths, and every original memory and barrier instruction.
Marker erasure is required to be structurally equal to the pinned source in every structural case.  No source
repair or generated-code difference is approved.

A rendezvous give and its take belong to different Tiles: the publishing Task gives, the next one (`acquire_*`, the same threads) takes at the barrier and returns the reads to the launch.

## Frontiers

Each CTA does one (request, value head, V tile) and ends. For T > 1 each warp stages one token's Q, K (and for
T > 2 its gate pair) in shared memory per prefetch pass, one CTA barrier per pass (the `prefetch_ready` rendezvous),
and every warp then reads every token; no shared slot is written twice. CTAs share no synchronization: their state
rows, cache rows and scatter slots are disjoint (the launch takes check it, also where the flat scatter writes the
pool the CTAs read). The synchronization is the prefetch barrier, warp shuffles and the launch's takes. T (no
staging at T1, gate pairs at T > 2, passes), disabled output (no Q staged), the cache, scatter (flat: onto the
state pool), split pools and the update flag change the synchronization or the written bytes; Q/K normalization,
packed Q/K/V, the head pair and the tile width change values or loop counts only.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: each token has its own shared slot, each pass its own barrier generation | unreachable | |
| S2 accepted-token bound (request 0 accepts one of five prefetched tokens), idle warps in a pass, no output, no final commit (scatter onto the same pool) | `t5_accepted_scatter`, `t2_state_only`, `t3_cache` | small | `no_prefetch_barrier` (idle warps still read the others' tokens) |
| S3 a pass with fewer tokens than warps (T2, T3; T5's second pass) | `t2_state_only`, `t3_cache`, `t5_accepted_scatter` | small | `no_prefetch_barrier` |
| S4 cross-CTA | none: CTAs share no synchronization; the flat scatter writes the pool other CTAs read (disjoint slots) | small | `missing_scatter_store_take` |
| S5 T1 (no staging), 16 rows a warp, final commit | `t1_tile64` | small | `no_launch_take` |
| S5 T > 1 staging: K only (T2, no output), Q, K and gate pairs (T3); two passes (T5) | `t2_state_only`, `t3_cache`, `t5_accepted_scatter` | small | `no_prefetch_barrier` |
| S5 cache, flat scatter, padded scatter, split padded pools | `t3_cache`, `t4_scatter_flat`, `t4_scatter_padded`, `t4_split_padded` | small | `missing_scatter_store_take` |
| S6 schedule-dependent distribution | none: the grid is (requests, value heads, V tiles) | unreachable | |
| S7 benchmark per-CTA work: 8 tokens (two full passes), cache, no update | `large_t8_b1_h2_hv4_tv16` (the benchmark row on 32 CTAs; est. 1.5 s: `large_t8_b16` 23.9 s over 512 CTAs) | large | |
| pressure | `pressure_t8_b16_h2_hv4_tv16` (the heaviest per-CTA work, 512 CTAs; est. 24 s), `pressure_t1_b64_h2_hv4_tv32` (T1, the largest grid, 1024 CTAs; est. 28 s) | pressure | |
| launch takes | every frontier | small | `no_launch_take` |
| PDL | none: the kernel has no `griddepcontrol` | | |

- Removed `t1_update` (the situations of `t1_tile64`; tile 16 at T1 is in the benchmark rows), `t1_l2off` (Q/K
  normalization off removes shuffles and changes values), `t8_accepted` (T8's two full passes are the large
  frontier, the accepted bound is `t5_accepted_scatter`).
- Changed `t5_accepted_scatter` to two requests accepting 1 and 5 tokens (was one request accepting 4).
- Changed the large frontiers from two benchmark rows (512 and 1024 CTAs, 24-28 s) to the heaviest per-CTA work on
  32 CTAs; the two rows are pressure.
- Warp shuffles are warp-internal and have no control.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers and the benchmark rows, take every value of every
  parameter and every pair of values of `seq_len`, `disable_output`, `cache_intermediate_states`,
  `disable_state_update`, `same_pool`, `padded_pool`, `per_token_pool_scatter` (`covering`), 11 configurations,
  labelled `gpu_<label>` (was none).
- Controls 6 -> 3: added `no_prefetch_barrier`, `no_launch_take`; `missing_scatter_store_take` also on `t3_cache`;
  removed `missing_gate_take`, `missing_state_take`, `missing_token_take`, `missing_commit_take`,
  `missing_prefetch_take` (one launch take each; `no_launch_take` stands for them).

NumSim cannot transpile the source's runtime `batch` launch extent before checker inputs are bound.  Only the
cost factory path therefore specializes that extent to the case's identical known batch value.  Structural,
checker, and GPU paths keep the source's dynamic batch ABI; the cost specialization changes neither the launched
thread set nor the kernel body.
