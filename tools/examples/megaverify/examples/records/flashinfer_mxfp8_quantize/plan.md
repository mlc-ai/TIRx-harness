# FlashInfer MXFP8 quantization migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/quantization/mxfp8_quantize.py"
sha256 = "06e4abee2f6a9aa24999e368a74c5bfafef6a0f734731a7414186806d53ba660"
```

## Kernel

A 32-element scale block is quantized by `tps` threads: 4 threads of 8 elements below 65536 blocks, 2 threads of
16 elements from there (`_use_2t`). The threads of a block reduce their absolute maxima with shuffles, so they
exchange registers only; each stores its own 8 or 16 FP8 bytes, and the first stores the UE8M0 scale byte.

- `linear`: a flat grid-stride loop over scale blocks, grid `min(blocks / (16 warps * blocks per warp), 4 * SMs)`.
- swizzled (`128x4`, `8x4`): rows padded to the tile, CTAs striding over row batches; one row per batch with a
  column loop when a row has more blocks than the CTA has thread groups. Padding rows and columns get zero scale
  bytes, stored by each group's first thread.

There is no shared memory and no synchronization.

## Decomposition

| Task | Item | Takes from the launch | Gives to the launch |
|---|---|---|---|
| `quantize` | `block * tps + thread_in_unit`, one thread | R its input elements, W its output bytes, W the block's scale byte (first thread; an empty range otherwise) | the same, after its stores |
| `pad_scale` | `row * pad_cols + col`, one thread | W the padding scale byte | the same, after its store |

There is no link.

## Differences from the original

When a CTA has more threads than its whole rows take, the original's extra threads (`row_in_block ==
rows_per_block`) redo the next batch's first row, a write/write race with that row's threads (Racecheck reports
it). The port skips them (`row_in_block < rows_per_block`); `restore_extra_threads` puts the original back.

## Frontiers

The only synchronization is the launch's: each task takes its block's bytes and gives them back; the threads of a
block exchange registers with full-mask shuffles. The SM count (`sms`) sets the grid, `min(work, 4 x sms)`;
`sms = 1` puts every block on 4 CTAs. Dtype, 4 or 2 threads per block (the same code with other fragment sizes)
and the 128x4 / 8x4 layouts change values and addresses, not the synchronization.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: no ring or barrier; grid-stride rounds reuse no resource | | |
| S2 idle threads: past the last block (one block; CTA 0's partial fifth round), past the whole rows of a CTA (116 of 512, repaired), row slots past the padded rows in the last CTA | `fp16_linear_one_block`, `fp16_linear_persistent`; `bf16_128x4_pad_columns` | small | `idle_threads_take_block`, `restore_extra_threads` (the repair), `rows_past_padding_work`, `no_launch_take` (launch) |
| S3 padding rows (128 and 8 row tiles) | `fp16_128x4_persistent`, `bf16_8x4_pad_rows`, the column loop | small | `padding_rows_quantized` |
| S3 padding columns (33 -> 36, 263 -> 264 blocks) | `bf16_128x4_pad_columns`, `fp16_128x4_column_loop` | small | `padding_columns_overlap_last_block` |
| S3 uneven column loop (263 blocks on 128 thread groups) | `fp16_128x4_column_loop` | small | `column_loop_past_row` |
| S4 cross-CTA | none: CTAs share nothing | | |
| S5 bodies: linear loop / swizzled rows / column loop | `fp16_linear_one_block`, `fp16_linear_persistent` / `bf16_128x4_pad_columns`, `fp16_128x4_persistent`, `bf16_8x4_pad_rows` / `fp16_128x4_column_loop` | small | `linear_give_before_scale`, `swizzled_give_before_scale` (give) |
| S5 PDL instruction variant (the launch is not programmatic: `griddepcontrol.wait` is a no-op) | `fp16_linear_one_block_pdl` | small | none: the wait orders nothing |
| S6 every block on 4 CTAs (4 to 5 rounds, 4 row batches per CTA) | `fp16_linear_persistent`, `fp16_128x4_persistent` (sms 1) | small | `grid_stride_overlap` |
| S7 benchmark per-CTA work (2 threads per block): 592 CTAs, three to four rounds | `large_fp16_linear_m4096_k4096`, `large_fp16_128x4_m4096_k4096` (est. 16 s and 20 s: 8 x the m1024 rows) | large | |
| pressure | `pressure_fp16_linear_m16384_k7168`, `pressure_fp16_128x4_m16384_k7168` (the heaviest rows, about 24 rounds per thread; est. 110 s and 140 s) | pressure | |

- Removed `bf16_linear_odd` and its PDL twin (idle threads in a partial last warp: `fp16_linear_one_block`'s; odd k
  and bf16 are values), `fp16_linear_two_threads` (2 threads per block is the large frontiers'),
  `fp16_128x4_pad_rows` (`fp16_128x4_persistent` pads rows with several row batches per CTA),
  `fp16_128x4_two_threads_column_loop` (its uneven column loop and padding column are now `fp16_128x4_column_loop`'s).
- Changed `fp16_linear_persistent` from 64 to 67 rows (2048 blocks were exactly four rounds) and
  `fp16_128x4_column_loop` from k 8448 to 8416 (264 blocks: the loop was even and no column padded).
- Changed the large frontiers from the m1024 rows (one round) to the 4096 x 4096 rows; added pressure.
- `gpu_only`: the original's `CONFIGS` (148 SMs) that, with the frontiers, take every value of every parameter and every
  pair of values of `dtype`, `sf_layout`, `enable_pdl` at least once (`covering`), 6 configurations (was 16: the whole
  matrix less the frontiers).
- Controls 3 -> 10: added every launch take, the idle-thread loop bound and the padded-row bound (S2), the padding
  rows and columns and the column loop bound (S3), the grid stride (S6); the give controls moved to
  `fp16_linear_one_block` and `fp16_128x4_persistent`. Warp shuffles are warp-internal and have no control.

## Programmatic dependent launch

The `enable_pdl=True` specialization adds the `griddepcontrol` pair, but its launch does not carry programmatic
stream serialization (original.py): it is serialized and its wait a no-op. One small frontier and a structural
case check it; the GPU matrices cover both specializations.
