# FlashInfer BF16 wide-vector MTP GDN decode migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/gdn_decode/gdn_decode_bf16_wide_vec_mtp.py"
sha256 = "87655f3bf7de05886231a72adf5533b11693cab907cf27318faf898f0a599364"
```

The pinned source differs from the previously accepted port only in the current host/device ABI,
`backend_config` plumbing, and TIRx-lite spelling.  The arithmetic, memory operations, and source
synchronization are unchanged.

## Decomposition

`gate_constants` owns each thread's read-only head constants.  For `TILE_V=32`, `prefetch_state_row` owns the
source's early eight-key state vector issue; larger tiles use `load_state_rows` at the later source site.
`prefetch_token` owns one source lane's Q/K input, its exact shared destinations, gate inputs, and the lane-zero
gate pair.  `prefetch_ready` represents the source CTA barrier after each pass: producers publish written
shared pieces through the rendezvous, and consumers acquire their later read shares there.  The extra scratch
publication is returned to its producing thread.  This emits the existing `cta_sync`; it adds no physical
synchronization and avoids treating the thread-local launcher as a cross-thread exchange.

`recover_token_rows` and `update_token_rows` follow the source phase-A and phase-B recurrence loops.  Both own
the exact shared K/gate values, V rows, and private four-row state fragment; phase B additionally owns shared Q
and lane-zero output when enabled.  `commit_recovered_rows` and `commit_final_rows` own the precise state
destinations at the source commit sites.  Dense cache and per-token scatter acquire their dynamic destinations
inside the token task, including flat physical aliases.

A rendezvous give and its take belong to different Tiles: the publishing Task gives, the next one (`acquire_*`, the same threads) takes at the barrier and returns the reads to the launch.

## Approved source repair

The source has two half-warps compute and publish identical Q/K vectors to the same shared addresses.  The port
preserves the full-warp instructions but sends the redundant upper-half-warp stores to a separately allocated
scratch copy.  Recurrence reads continue to use the original lower-half copy.  This removes duplicate writers
without changing any value consumed by the kernel.  Marker erasure therefore intentionally differs only in the
larger shared allocation and the upper-half destination offset.

No state-loop fusion, load movement, row-layout change, or additional barrier is approved.  Runtime accepted
bounds, recovery semantics, disabled output/update, source prefetch lifetime, and cache/scatter stores remain at
their original sites.

## Frontiers

Each CTA does one (request, value head, V tile) and ends. Per prefetch pass each warp stages one token's K (Q
when a phase-B token can read it), its gate pair and, from the upper half-warp, the repair's scratch copy; one CTA
barrier per pass (the `prefetch_ready` rendezvous), after which every thread reads every token; no shared slot is
written twice. CTAs share no synchronization: state, cache and scatter rows are disjoint (the launch takes check
it, also where the flat scatter writes the pool the CTAs read). The synchronization is the prefetch barrier, warp
shuffles and the launch's takes. T (passes, idle warps), recovery (passes without Q, the recovered-state commit,
an empty phase B), the accepted bound, tile 32 (the early state-row prefetch), disabled output, the cache,
scatter, split pools and the update flag change the synchronization or the written bytes; Q/K normalization,
packed Q/K/V, negative indices and the head pair change values or addresses only.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: each token has its own shared slot, each pass its own barrier generation | unreachable | |
| S2 empty phase B (every token recovered), a request accepting one of eight tokens, idle warps in a pass, no output | `t4_recovery_all`, `t8_accepted`, `t2_update`, `t4_disabled_output` | small | `no_prefetch_barrier` (idle warps still read the others' tokens) |
| S3 a pass with fewer tokens than warps (T2; T5's second pass) | `t2_update`, `t5_recovery4` | small | `no_prefetch_barrier` |
| S4 cross-CTA | none: CTAs share no synchronization; the flat scatter writes the pool other CTAs read (disjoint slots) | small | `missing_scatter_store_take` |
| S5 staging with the repaired half-warp copy, tile 32 early state prefetch | `t2_update` | small | `source_duplicate_qk_stores` (repair), `no_prefetch_barrier` |
| S5 recovery: a pass staging no Q, the recovered-state commit, one phase-B token | `t5_recovery4` | small | `no_prefetch_barrier`, `no_launch_take` |
| S5 cache, flat scatter, padded scatter, split padded pools, no output | `t4_cache`, `t4_scatter_flat`, `t4_scatter_padded`, `t4_split_padded`, `t4_disabled_output` | small | `missing_scatter_store_take` |
| S6 schedule-dependent distribution | none: the grid is (requests, value heads, V tiles) | unreachable | |
| S7 benchmark per-CTA work: 8 tokens, tile 128, cache, no update | `large_t8_b2_tv128_cache` (8 CTAs; est. 1.5 s: `large_t8_b512` 385 s over 2048 CTAs) | large | |
| pressure | 8 tokens at the benchmark's shape, one row per tile: `pressure_t8_b256_h2_hv4_tv128` (1024 CTAs; est. 193 s), `pressure_t8_b128_h2_hv4_tv64` (1024 CTAs; est. 99 s), `pressure_t8_b32_h2_hv4_tv32` (512 CTAs; est. 25 s) | pressure | |
| launch takes | every frontier | small | `no_launch_take` |
| PDL | none: the kernel has no `griddepcontrol` | | |

- Removed `t3_tail` (one pass with an idle warp and tile 64: `t2_update`, `t5_recovery4`), `t4_l2off` (Q/K
  normalization off removes shuffles and changes values).
- Changed `t5_recovery` (2 recovery tokens) to `t5_recovery4` (pass 0 stages no Q); added `t4_recovery_all`
  (phase B empty); `t8_accepted` now has two requests accepting 1 and 7 tokens (was one accepting 7).
- Changed the large frontiers from two benchmark rows (`large_t8_b512_h2_hv4_tv128`, 2048 CTAs, 385 s, over the
  limit; `large_t8_b128_h2_hv4_tv64`, 1024 CTAs, 99 s) to the heaviest per-CTA work on 8 CTAs; real shapes are
  pressure, the 2048-CTA row is left to the GPU.
- Warp shuffles are warp-internal and have no control.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers and the benchmark rows, take every value of every
  parameter and every pair of values of `seq_len`, `tile_v`, `disable_output`, `cache_intermediate_states`,
  `disable_state_update`, `recovery_steps`, `same_pool`, `padded_pool`, `per_token_pool_scatter` (`covering`), 18
  configurations, labelled `gpu_<label>` (was none).
- Controls 7 -> 4: added `source_duplicate_qk_stores` (the repair), `no_prefetch_barrier`, `no_launch_take`;
  `missing_scatter_store_take` also on `t4_cache`; removed `missing_gate_take`, `missing_prefetch_take`,
  `missing_state_take`, `missing_recover_take`, `missing_update_take`, `missing_commit_take` (one launch take
  each; `no_launch_take` stands for them).

NumSim cannot transpile the source's runtime `batch` launch extent before checker inputs are bound.  Only the
cost factory path specializes that extent to the case's identical known batch value.  Structural, checker, and
GPU paths retain the dynamic source ABI; the analysis binding changes neither the launched thread set nor the
kernel body.
