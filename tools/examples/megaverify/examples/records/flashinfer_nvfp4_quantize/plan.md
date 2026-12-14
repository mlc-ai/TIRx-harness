# FlashInfer NVFP4 quantization migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/quantization/nvfp4_quantize.py"
sha256 = "06e1c7f1e9ba3a69c0ba77bdade34a00b9ffb1d2ce0cd5d28f4d0f2f50fe3ddf"
```

## Kernel

Two kernels, chosen by the scale-factor layout. Each thread quantizes one 16-element scale block at a time (two
or, with SwiGLU, four 16-byte loads), storing one scale byte and eight packed bytes.

- `linear`: a flat grid-stride loop over all `m * k / 16` blocks, 512 per CTA per iteration, grid
  `min(blocks / 512, 4 * SMs)`.
- swizzled (`128x4`, `8x4`): rows padded to the tile; CTAs stride over row batches. With `k / 16 <= 512` a CTA
  takes `threads / nsb` rows per batch, one thread per block (`small_body`); otherwise one row per batch and a
  column loop (`col_body`). Padding rows and padding scale columns are zero-filled.

There is no shared memory and no synchronization; every thread writes only its own blocks' bytes.

## Decomposition

| Task | Item | Takes from the launch | Gives to the launch |
|---|---|---|---|
| `quantize` | block `row * nsb + col` (linear: the flat block index), one thread | R its 16 (SwiGLU: 2 x 16) input elements, W its 8 packed bytes, W its scale byte | the same, after its stores |
| `pad_scale` | `row * pad_cols + col`, one thread | W the padding scale byte | the same, after its store |

There is no link. The global-scale load before the loops stays Residual: the scale is never written.

## Differences from the original

None: the program is the original with task markers.

## Frontiers

The only synchronization is the launch's: each task takes its block's bytes and gives them back. The SM count
(`sms`) sets the grid, `min(work, 4 x sms)`; `sms = 1` puts every block on 4 CTAs. Dtype and the 128x4 / 8x4
layouts change values and addresses, not the synchronization; SwiGLU adds a second input span to each task.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: no ring or barrier; grid-stride rounds reuse no resource | | |
| S2 idle threads: past the last block (one block; the persistent third round), past `block_x` in a warp-rounded CTA (455 threads), row slots past the padded rows in the last CTA | `fp16_linear_one_block`, `fp16_linear_persistent`; `bf16_128x4_pad_columns` | small | `idle_threads_take_block`, `threads_past_block_x_work`, `rows_past_padding_work`, `no_launch_take` (launch) |
| S3 padding rows (128 and 8 row tiles) | `fp16_128x4_persistent`, `fp16_128x4_silu`, `bf16_8x4_pad_rows`, the column loop | small | `padding_rows_quantized` |
| S3 padding columns (65 -> 68, 513 -> 516 blocks) | `bf16_128x4_pad_columns`, `fp16_128x4_column_loop` | small | `padding_columns_overlap_last_block` |
| S3 uneven column loop (513 blocks on 512 threads) | `fp16_128x4_column_loop` | small | `column_loop_past_row` |
| S4 cross-CTA | none: CTAs share nothing | | |
| S5 bodies: linear loop / swizzled rows / column loop | `fp16_linear_one_block`, `fp16_linear_persistent` / `bf16_128x4_pad_columns`, `fp16_128x4_persistent`, `bf16_8x4_pad_rows` / `fp16_128x4_column_loop` | small | `linear_give_before_stores`, `swizzled_give_before_stores` (give) |
| S5 SwiGLU (two input spans per task) | `fp16_128x4_silu` | small | as the swizzled rows |
| S5 PDL instruction variant (the launch is not programmatic: `griddepcontrol.wait` is a no-op) | `fp16_linear_one_block_pdl` | small | none: the wait orders nothing |
| S6 every block on 4 CTAs (2 to 3 rounds, 4 row batches per CTA) | `fp16_linear_persistent`, `fp16_128x4_persistent` (sms 1) | small | `grid_stride_overlap` |
| S7 benchmark per-CTA work: 592 CTAs, three to four rounds | `large_fp16_linear_m4096_k4096`, `large_fp16_128x4_m4096_k4096` (19 s each) | large | |
| pressure | `pressure_fp16_linear_m16384_k7168`, `pressure_fp16_128x4_m16384_k7168` (the heaviest rows, about 24 rounds per thread; est. 130 s each), `pressure_fp16_128x4_m4096_k3584_silu` (the SwiGLU row; est. 20 s) | pressure | |

- Removed `bf16_linear_pad65` and its PDL twin (idle threads in a partial CTA: `fp16_linear_one_block`'s; 65 blocks
  per row and bf16 are values), `fp16_linear_silu` (SwiGLU is `fp16_128x4_silu`'s; both kernels declare it in the
  same `block_owns`), `fp16_128x4_pad_rows` (`fp16_128x4_persistent` pads rows with several row batches per CTA).
- Changed `fp16_linear_persistent` from 64 to 67 rows: 4096 blocks were exactly two rounds.
- Removed large `large_fp16_linear_m1024_k2048`, `large_fp16_128x4_m1024_k2048`: one round, below the 4096 x 4096
  rows' per-CTA work. Added pressure.
- `gpu_only`: the original's `CONFIGS` (148 SMs) that, with the frontiers, take every value of every parameter and every
  pair of values of `dtype`, `sf_layout`, `fuse_silu`, `enable_pdl` at least once (`covering`), 6 configurations (was
  20: the whole matrix less the frontiers).
- Controls 2 -> 10: added every launch take, the idle-thread bounds (S2), the padding rows and columns and the column
  loop bound (S3), the grid stride (S6); the give controls moved to `fp16_linear_one_block` and
  `fp16_128x4_persistent`. The global-scale load is Residual (never written) and has no control.

## Programmatic dependent launch

The `enable_pdl=True` specialization adds the `griddepcontrol` pair, but its launch does not carry programmatic
stream serialization (original.py): it is serialized and its wait a no-op. One small frontier and a structural
case check it; the GPU matrices cover both specializations.
