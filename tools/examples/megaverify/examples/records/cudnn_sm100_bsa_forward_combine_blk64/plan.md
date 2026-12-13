# cuDNN SM100 blk64 split-attention forward combine migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/bsa/block_sparse_attention_forward_combine_sm100_blk64.py"
sha256 = "7360f456cd88c3bcc81b98ebf699a9995fe53a809966c04818a3147786e80f36"
```

## Kernel

A 128-thread CTA per (16-row tile, 64-column half of the head dim, batch). The threads `cp.async` the tile's
partial log-sum-exp values into shared memory (one per (split, row), `-inf` stored for an absent split) and prime
three stages of a four-stage ring with their own partial-output fragments; after `wait_group 3` and `bar.sync 0`,
eight threads per row reduce the row's LSE values (shuffles), store the normalized weights back and the row's last
live split to `s_max_valid`, and store the combined LSE (first column half). After a second `bar.sync 0`, each thread
walks the splits up to its rows' last live split, refilling the ring with its own fragments (`cp.async`,
`wait_group 3`), and accumulates its two rows' four columns, which it stores to the output.

## Decomposition

| Task | Item | Takes from the launch |
|---|---|---|
| `combine` | the CTA | R the partial outputs and LSE values (read at data-dependent splits), W the shared arena, each thread's two output fragments and, for a stats thread of the first column half, its row's LSE |

The CTA's `cp.async` groups and CTA barriers stay inside the Task. Tiles write disjoint output rows.

## Differences from the original

None: the program is the original with task markers.

## Frontiers

A CTA is one tile: its rows' LSE values, the weights after the first `bar.sync 0`, and the live splits through the
four-stage `cp.async` ring after the second. No CTA shares memory with another.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 the four-stage ring over 9 and 256 splits | `h2_sq16_s9`, `sq5_s256` | small | `no_ring_wait` (`cp.async` wait_group) |
| S2 every split dead (the ring loop ends at once; the weights barrier still orders `s_max_valid`) | `sq16_s2_all_dead` | small | `no_weights_barrier` |
| S3 a partial tile (17 queries); the 64-column halves | `sq17_s3_tail_tile`, `b2_h3_sq20_s4` | small | `short_out` |
| S4 cross-CTA | none: tiles write disjoint rows | unreachable | |
| S5 split counts 2 / 3 / 4 / 9 / 256 (32 LSE slots a stats thread); batch and heads | `sq16_s2_all_dead` / `sq17_s3_tail_tile` / `b2_h3_sq20_s4` / `h2_sq16_s9` / `sq5_s256` | small | `no_weights_barrier` (`bar.sync`) |
| S6 schedule | none: the tile is the CTA's index | unreachable | |
| S7 depth | none beyond the small frontiers: a CTA's work is one tile over its splits (8 in the heaviest benchmark row) | | |
| pressure | `pressure_h8_sq2048_s8` (the largest benchmark shape, 2048 CTAs; 17 s recorded) | pressure | |
| PDL | none: the kernel has no `griddepcontrol` | | |

Cost: 256, 512 and 1024 queries at 4 heads and 4 splits.

- Moved `large_h8_sq2048_s8` to pressure: its CTAs run 8 splits, fewer than the small frontiers' 9 and 256.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers and the benchmark rows, take every value of every
  parameter and every pair of values of `kv_splits`, `data_pattern` (`covering`), 2 configurations (was none).
- Controls 2 -> 3: added `no_ring_wait` (S1); `no_weights_barrier` also on the all-dead frontier (S2).
