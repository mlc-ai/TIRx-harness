# FlashInfer MXFP4 quantization migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/quantization/mxfp4_quantize.py"
sha256 = "06e59ced786ea4b7f22885393cfce7cfca27ac2d645143b62acf499e48abee36"
```

## Kernel

A 32-element scale block is quantized by one thread (more than 80 SMs) or by four threads of 8 elements (at most
80 SMs, `_use_4t`); the four reduce their absolute maxima with butterfly shuffles, so they exchange registers
only. Each stores its packed output bytes; the block's scale byte is stored by its (leading) thread, in the 4T
mapping as a predicated store executed by all four.

- `linear`: a grid-stride loop over blocks; 4T variants process one batch directly, unroll every batch
  (`m = 1024, k = 2048`), or load two batches before quantizing either (`m = 4096`).
- swizzled (`128x4`, `8x4`): rows padded to the tile, CTAs striding over row batches; one row per batch with a
  column loop when a row has more blocks than the CTA has thread groups (4T: two blocks in flight per thread).
  4T variants without padding process one batch directly or two row batches in flight (`m >= 4096`). Padding rows
  and columns get zero scale bytes.

There is no shared memory and no synchronization.

## Decomposition

| Task | Item | Takes from the launch | Gives to the launch |
|---|---|---|---|
| `quantize` | `block * threads_per_sf + thread_in_sf`, one thread | R its input elements, W its output bytes, W the scale byte (leading thread; an empty range otherwise), for the one or two blocks it has in flight (the second empty past the end) | the same, after its stores |
| `pad_scale` | `row * pad_cols + col`, one thread | W the padding scale byte | the same, after its store |

There is no link. `small_body_static` is unreachable: its condition equals `pipeline_two_rows`, dispatched first.

## Differences from the original

None: the program is the original with task markers.

## Frontiers

The only synchronization is the launch's: each task takes its blocks' bytes and gives them back; the four threads
of a 4T block exchange registers with full-mask shuffles. The SM count (`sms`) picks 1T (more than 80) or 4T (at
most 80) and the grid, `min(work, 4 x sms)`; `sms = 1` puts every block on 4 CTAs. Dtype and the 128x4 / 8x4
layouts change values and scale addresses, not the synchronization.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: no ring or barrier; grid-stride rounds reuse no resource | | |
| S2 idle threads: past the last block (1T, 4T), past `block_x` in a warp-rounded CTA (495 / 396 threads), row slots past the padded rows in the last CTA | `fp16_linear_one_block`, `fp16_linear_4t_loop`; `bf16_128x4_pad_columns`, `fp16_128x4_4t_rows` | small | `idle_threads_take_block`, `threads_past_block_x_work`, `rows_past_padding_work`, `no_launch_take` (launch) |
| S3 padding rows (128 and 8 row tiles) | `fp16_128x4_pad_rows`, `bf16_8x4_pad_rows`, `fp16_128x4_4t_rows`, the column loops | small | `padding_rows_quantized` |
| S3 padding columns (33 -> 36, 517 -> 520, 129 -> 132 blocks); uneven column loop | `bf16_128x4_pad_columns`, `fp16_128x4_column_loop`, `bf16_128x4_4t_column_loop` | small | `padding_columns_overlap_last_block` |
| S3 the second block in flight past the end (column loop, linear, rows) | `bf16_128x4_4t_column_loop`, `fp16_linear_4t_two_in_flight`, `fp16_128x4_4t_two_rows_in_flight` (sms 3) | small | `second_column_block_past_row`, `second_linear_block_past_end` |
| S3 the unrolled batches' tail (65536 blocks, stride 3072) | `fp16_linear_4t_unrolled` (sms 6) | small | `unrolled_tail_past_end` |
| S4 cross-CTA | none: CTAs share nothing | | |
| S5 1T bodies: linear loop / swizzled rows / column loop | `fp16_linear_one_block`, `bf16_linear_odd` / `fp16_128x4_pad_rows`, `bf16_128x4_pad_columns`, `bf16_8x4_pad_rows` / `fp16_128x4_column_loop` | small | `linear_give_before_scale` (give) |
| S5 4T bodies: linear loop / one batch / two in flight / unrolled; swizzled rows / one batch / two rows in flight / column loop with two blocks in flight | `fp16_linear_4t_loop` / `fp16_linear_4t_one_batch` / `fp16_linear_4t_two_in_flight` / `fp16_linear_4t_unrolled`; `fp16_128x4_4t_rows` / `fp16_128x4_4t_one_batch` / `fp16_128x4_4t_two_rows_in_flight` / `bf16_128x4_4t_column_loop` | small | `swizzled_4t_give_before_scale` (give) |
| S5 PDL instruction variant (the launch is not programmatic: `griddepcontrol.wait` is a no-op) | `fp16_linear_one_block_pdl` | small | none: the wait orders nothing |
| S6 every block on 4 CTAs (4 rounds, 11 row batches, 32 rows of column loop per CTA) | `fp16_linear_4t_loop`, `fp16_128x4_4t_rows`, `bf16_128x4_4t_column_loop` (sms 1) | small | `grid_stride_overlap` |
| S7 benchmark per-CTA work: 592 CTAs, a second round for part of them | `large_fp16_linear_m4096_k4096`, `large_fp16_128x4_m4096_k4096` (est. 7 s and 9 s: 8 x the m1024 rows) | large | |
| pressure | `pressure_fp16_linear_m16384_k7168`, `pressure_fp16_128x4_m16384_k7168` (the heaviest rows, about 12 rounds per thread; est. 50 s and 65 s) | pressure | |
| `small_body_static` (its condition equals `pipeline_two_rows`, dispatched first), swizzled `small_body_unrolled` (`unroll_all_batches` is false), Thor `fp16_mode` | none | unreachable | |

- Changed `fp16_linear_4t_loop` from 13 to 47 rows (1551 blocks: four rounds on 4 CTAs, the last partial) and
  removed `fp16_linear_persistent` (its 4T loop on 4 CTAs; it is no 1T case: `sms = 1` selects 4T).
- Removed `fp16_128x4_persistent` (also 4T): `fp16_128x4_4t_rows` runs the same body on 4 CTAs with padding rows and
  columns. Removed `bf16_linear_odd_pdl`: PDL is `fp16_linear_one_block_pdl`'s.
- Changed `fp16_linear_4t_two_in_flight`, `fp16_128x4_4t_two_rows_in_flight` from sms 1 to 3 and
  `fp16_linear_4t_unrolled` from sms 8 to 6: at the old SM counts the work divided evenly, so no second block in
  flight was absent and the unrolled batches had no tail.
- Changed the large frontiers from the m1024 rows (one round) to the 4096 x 4096 rows; added pressure.
- A 1T thread with more than one round is the same loop as 4T (`fp16_linear_4t_loop`); the large frontiers run it.
- `gpu_only`: the original's `CONFIGS` (148 SMs) that, with the frontiers, take every value of every parameter and every
  pair of values of `dtype`, `sf_layout`, `enable_pdl` at least once (`covering`), 3 configurations (was 16: the whole
  matrix less the frontiers).
- Controls 2 -> 12: added every launch take, the idle-thread bounds (S2), the padding rows and columns, the second
  block in flight, the unrolled tail (S3) and the grid stride (S6). Warp shuffles are warp-internal and have no
  control; launch loans have no give control beyond the two kept (the launch end returns every loan).

## Programmatic dependent launch

The `enable_pdl=True` specialization adds the `griddepcontrol` pair, but its launch does not carry programmatic
stream serialization (original.py): it is serialized and its wait a no-op. One small frontier and a structural
case check it; the GPU matrices cover both specializations.
