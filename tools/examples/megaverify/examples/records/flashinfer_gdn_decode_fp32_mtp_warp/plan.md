# FlashInfer FP32-state MTP warp GDN decode migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/gdn_decode/gdn_decode_fp32_mtp_warp.py"
sha256 = "404e9ea946a47a19991a699963efd1f4c43a132731e305eb9bfe9a722ad7a719"
```

## Decomposition

Warp zero produces normalized Q/K and the recurrent gate for every token while worker warps prefetch private
state rows and, on source-selected specializations, stage V in shared memory. Tasks own exact global inputs,
shared publications, recurrent state fragments, output cells, dense checkpoints, scatter destinations, and
final state commits.

The two source CTA barriers are permission rendezvous. The first publishes Q/K/gate and optional shared V to
all recurrent consumers. The second, present only on shared-V specializations, publishes lane-zero shared
output rows to the threads that copy them to global output. Each link emits the existing `cta_sync`; no physical
barrier is added.

A rendezvous give and its take belong to different Tiles: the publishing Task gives, the next one (`acquire_*`, the same threads) takes at the barrier and returns the reads to the launch.

## Approved source repair

Every producer lane computes the same token gate/beta pair and the source lets all 32 lanes overwrite the same
two shared cells. The port preserves the arithmetic and makes the two stores instruction-predicated on lane
zero. Q/K shuffle participation, layouts, barriers, pointer-offset choices, recurrence, recovery, cache/scatter
paths, and final state/output stores are unchanged.

## Frontiers

Each CTA does one (request, value head, V tile) and ends. Warp 0 produces Q/K and the gate pair of every token
(and, with shared V, threads below the tile width stage V); one CTA barrier (`inputs_ready`), after which every
thread reads them. With shared V, lane 0 of each warp writes its output rows to shared memory, a second CTA barrier
(`outputs_ready`), and threads below the tile width copy them out. No shared cell or barrier is used twice. CTAs
share no synchronization: state, cache and scatter rows are disjoint (the launch takes check it). The source picker
chooses tile, ILP and shared V from the work units (batch x value heads > 128), so the smallest grid is 544 CTAs.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: each token has its own shared slot, each barrier completes once | unreachable | |
| S2 the last request's slots clamped to slot 0 (negative indices) | `t4_negative_split` | small | `no_launch_take` |
| S3 tails | none: tokens are produced by one warp in a loop, the tile divides V | unreachable | |
| S4 cross-CTA | none: CTAs share no synchronization; split pools and scatter write other slots (disjoint) | small | `no_launch_take` |
| S5 warp 0 -> every thread (Q/K, the repaired lane-0 gate/beta stores), in-place update | `t2_update` | small | `no_inputs_barrier`, `source_all_lanes_gate_store` (repair) |
| S5 cache, padded scatter, split pools | `t3_cache`, `t2_scatter_padded`, `t4_negative_split` | small | `no_launch_take` |
| S5 ILP 8 (more than 1024 work units, T2, update: no state prefetch) | `large_t2_b129_ilp8_cache` (2064 CTAs; est. 114 s: the 4096-CTA row's 226 s) | large | |
| S5 shared V (the second barrier) | pressure_shared_v_t3_b129: the smallest source-reachable shared-V grid (the picker takes shared V above 1024 work units with 3+ tokens: 129 x 8 units, tile 64, 2064 CTAs); the port's run stopped itself at 80 GiB of checker memory, not a machine limit | pressure | |
| S6 schedule-dependent distribution | none: the grid is (requests, value heads, V tiles) | unreachable | |
| S7 benchmark per-CTA work: 8 tokens, cache, tile 32 | `large_t8_b17_cache` (544 CTAs; est. 74 s: the 4096-CTA row's 554 s) | large | |
| pressure | `pressure_t8_b128_h2_hv8_tv32_ilp4_sv0` (4096 CTAs; 554 s unpinned, over 300 s, so pressure), `pressure_t2_b256_h2_hv8_tv64_ilp8_sv0` (ILP 8, 4096 CTAs; est. 226 s) | pressure | |
| launch takes | every frontier | small | `no_launch_take` |
| PDL | none: the kernel has no `griddepcontrol` | | |

- Changed `t4_scatter_padded` (36 s, over the small limit) to `t2_scatter_padded` (two tokens).
- Changed the large frontiers from two benchmark rows (4096 CTAs each, 226 s and 554 s) to the same per-CTA work on
  the smallest grids; the two rows are pressure.
- Warp shuffles are warp-internal and have no control.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers and the benchmark rows, take every value of every
  parameter and every pair of values of `seq_len`, `tile_v`, `ilp_rows`, `use_smem_v`, `disable_state_update`,
  `cache_intermediate_states`, `same_pool`, `padded_pool`, `per_token_pool_scatter` (`covering`), 12
  configurations, labelled `gpu_<label>` (was none).
- Controls 6 -> 3: added `source_all_lanes_gate_store` (the repair; the defect names it), `no_inputs_barrier`,
  `no_launch_take`; removed `missing_gate_take`, `missing_produce_take`, `missing_prefetch_take`,
  `missing_state_take`, `missing_update_take`, `missing_commit_take` (one launch take each; `no_launch_take`
  stands for them).

The pinned source and marker-erased port both ask upstream Racecheck/Synccheck for review where source register
prefetch/control-flow combinations expose uninitialized local bytes that NumSim materializes as zero. These
verdicts are recorded symmetrically; MK must remain clean on every checker frontier.

The largest cost frontier uses the untruncated B68 grid (2,176 CTAs) and must return `clean`. Floor and
count-only scaling are the controls for kernel/event growth; any full-MK superlinearity is accepted only when
the recorded attribution isolates it to verifier ledger bookkeeping.
