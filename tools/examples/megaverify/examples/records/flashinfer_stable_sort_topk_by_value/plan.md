# FlashInfer stable top-k value sort migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/topk/stable_sort_topk_by_value.py"
sha256 = "a1c80ca3305eb6e99e296df756f5ddff28c5ab2a6086f840beacb8d07dfe1705"
```

## Kernel

One CTA per row re-sorts the row's selected (value, index) pairs by value, descending and stable, in place: each
thread loads its blocked items, one `BlockRadixSort` over the row (ranks, block scans and exchanges through one
static shared union, separated by CTA barriers), and each thread stores its blocked items back.

## Decomposition

| Task | Item | Takes from the launch | Gives |
|---|---|---|---|
| `sort_row` | the row (its CTA) | W the row of indices and of values, W the sort's shared storage | nothing: its last stores have no barrier after them |

There is no link: the sort's CTA barriers order the shared accesses, and each thread writes back only the
positions it loaded, after the first barrier of the sort.

## Differences from the original

None: the program is the original with task markers.

## Frontiers

One CTA per row and no row loop. The synchronization is the block radix sort's CTA barriers (in the shared helper
`block_radix_sort`; a control there rebinds the program's sort entry to a copy of the helper with the barrier
removed), warp shuffles in its scans, and the launch's take. Each digit pass (eight for 32-bit keys, four for
16-bit) reuses the sort's shared union: rank counters, then the key and the value exchange. The rung
(`BLOCK_THREADS`, `ITEMS_PER_THREAD`) follows k; the input pattern changes values only.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 the digit passes over one shared union (eight or four) | every frontier; `f32_r2_k300`, `f16_r2_k256` | small | `no_pass_barrier` |
| S2 padding items (k below the rung's capacity; k = 2 leaves one thread a key) | `f32_r2_k2`, `f32_r2_k300`, `f32_r2_k576`, `bf16_r2_k1024` | small | `writeback_past_k` |
| S3 the last row's padding and the row boundary between CTAs | `f32_r2_k300` | small | `writeback_past_k` |
| S4 cross-CTA | none: a row is one CTA's | unreachable | |
| S5 every rung: (32, 4), (64, 8), (64, 9), (256, 8); (32, 8), (128, 8) | `f32_r2_k2`, `f32_r2_k300`, `f32_r2_k576`, `f32_r2_k2048`; `f16_r2_k256`, `bf16_r2_k1024` | small | `values_read_only` (the launch's take) |
| S6 schedule | none: CTA r takes row r | unreachable | |
| S7 benchmark per-CTA work: one row of 2048 | `f32_r2_k2048`; `large_f32_r64_k2048` (64 CTAs, 1.3 s) | small, large | |
| pressure | `pressure_f32_r256_k256` (256 CTAs, 0.6 s), `pressure_f16_r64_k512` (0.2 s) | pressure | |
| PDL | none: the kernel has no `griddepcontrol` | | |

- Removed `f32_r3_k256_tie_heavy`, `f16_r3_k256_all_equal`, `f32_r3_k256_padded` (the input pattern changes values
  only; `gpu_only` keeps every pattern on the GPU), `f32_r2_k128` (rung (32, 4), as `f32_r2_k2`) and
  `f32_r3_k512_neg` (rung (64, 8), as `f32_r2_k300`).
- Moved `large_f32_r256_k256` and `large_f16_r64_k512` to pressure (the benchmark's largest grid and its 16-bit rows;
  a small frontier already has the widest rung's per-CTA work).
- Warp shuffles are warp-internal and have no control.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, take every value of every parameter and every pair of
  values of `dtype`, `pattern` at least once (`covering`), 15 configurations (was none: the GPU cases
  were the frontiers).
- Controls 2 -> 3: added `no_pass_barrier` (S1) and `writeback_past_k` (S2, S3); removed `no_scan_storage` (the
  sort's scan storage not taken; `values_read_only` stands for the task's declaration).
