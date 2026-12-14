# cuDNN SM100 CSA compressor forward migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/cudnn/csa/compressor_fwd_sm100.py"
sha256 = "fcae14a7fa3b8b47286f952744b563d6f1eed396300f8a73338357a28472b3ff"
```

## Kernel

A CTA of 64 threads per (compressed block `bb`, 64-column group). Each thread owns `vec` columns (2, or 1 for
head dim 65) of block `bb`: it loads the window's `ape` rows, finds the block's sequence by scanning
`cu_seqlens_comp`, loads the window's `win` score and kv rows (with coff 2, the first four come from the previous
block and only when the block is not its sequence's first), and stores the softmax-weighted sum to
`out[bb * head_dim + column]`. There is no shared memory and no synchronization.

## Decomposition

| Task | Item | Takes from the launch |
|---|---|---|
| `compress` | the thread `(bb, column group, thread)` with `col < ncol` | the `win` ape slices, `cu_seqlens_comp[0 : n_seq + 1]`, `cu_seqlens[0 : n_seq + 1]`, its out slice; once the block's first token is known, the `win` score and kv slices it reads (none of the four previous-block rows for a sequence's first block) |

## Differences from the original

None: the program is the original with task markers.

## Frontiers

The only synchronization is the launch's: each thread takes its window's rows and its out slice. A thread's work is
one block's `vec` columns; there is no loop over items and no shared memory.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: no ring or barrier | unreachable | |
| S2 short (3 tokens: no block) and empty sequences; padding blocks (`bb >= nb_valid`) | `c2_short_and_empty`, `c2_padding_blocks`, `c1_padding_blocks` | small | `short_out` (on both) |
| S3 a sequence's first block (no previous-block rows), its later blocks; head dim 65 (`vec` 1) | `c2_d128_two_seqs`, `c2_d65_vec1`, `c1_d65_vec1` | small | `previous_rows_undeclared`, `no_window_take` |
| S4 cross-CTA | none: blocks write disjoint out rows | unreachable | |
| S5 coff 2 / 1; head dim 128 / 512 (four column groups) / 65 | `c2_*` / `c1_*`; `c2_d128_two_seqs` / `c2_d512_four_col_groups` / `*_d65_vec1` | small | `short_out` (coff 1) |
| S6 schedule | none: the block is the CTA's index | unreachable | |
| S7 depth | none: one block a thread | | |
| pressure | `pressure_b3_s8192_d512_c2` (the largest benchmark shape, 24576 CTAs; 108 s recorded) | pressure | |
| PDL | none: the kernel has no `griddepcontrol` | | |

Cost: one 8192-token-sequence series by count of sequences.

- Moved `large_b3_s8192_d512_c2` to pressure: its threads do the work of the small frontiers' threads.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers and the benchmark rows, take every value of every
  parameter and every pair of values of `head_dim`, `coff`, `capacity_pad` (`covering`), 6 configurations (was none).
- Controls 2 -> 3: added `previous_rows_undeclared` (S3); `short_out` also on the padding and empty-sequence
  frontiers (S2).
