# FlashInfer NVFP4 per-token quantization migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/quantization/nvfp4_quantize_per_token.py"
sha256 = "c941c3bc58e24bcd56680c3295fd746aff48c3cff10175da46809bce700358f2"
```

## Kernel

One CTA of 128 threads per row (`grid = m`). Each thread reads its 16-element blocks
`sf_col = tx, tx + 128, ...` of the row and reduces their absolute maximum. Lane 0 of each warp stores its warp's
maximum to `red_buf[warp]`; after `bar.sync` lanes 0-3 of every warp read the four values and reduce them again.
Every thread computes the row's encode scale; thread 0 stores the per-token scale; a second `bar.sync` follows.
Then each thread quantizes its blocks again, storing one scale byte and eight packed bytes per block, and, for the
swizzled layouts, zero-fills its padding scale columns.

## Decomposition

| Task | Item | Takes from the launch | Gives to the launch |
|---|---|---|---|
| `row_scale` | `row`, all 128 threads | R the input row, W `red_buf`, W `pts_out[row]`, R `gsi[0]` | the same, after the second `bar.sync` |
| `quantize` | `row * nsb + sf_col`, one thread | R the 16 input elements, W the 8 packed output bytes, W the scale byte | the same, after its stores |
| `pad_scale` | `row * pad_cols + sf_pad`, one thread | W the padding scale byte | the same, after its store |

There is no link. Inside `row_scale` the two CTA barriers order the `red_buf` store and loads; the second barrier
orders every thread's accesses before the joint return to the launch. `quantize` and `pad_scale` are
single-thread tasks returning only what that thread accessed.

The `enable_pdl=True` specialization adds the `griddepcontrol` pair, but its launch does not carry programmatic
stream serialization (original.py): it is serialized and its wait a no-op. One small frontier and a structural
case check it; the GPU matrices cover both specializations.

## Differences from the original

None: the program is the original with task markers.

## Frontiers

One CTA per row (`grid = m`); `red_buf` and its two `bar.sync` are used once per CTA. Dtype, the row's block count
(the trip counts of both loops) and the zero-row path change values; the 128x4 / 8x4 layouts change scale
addresses and add the padding-column loop. Padding rows are the host's (zeroed before the launch).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: one row per CTA | | |
| S2 idle threads (127 of 128 at one block per row) | `fp16_linear_one_block` | small | `idle_threads_quantize_past_row`, `no_launch_take` (launch) |
| S3 uneven loops (516 blocks on 128 threads: four threads run a fifth block) | `fp16_128x4_four_iterations` | small | `row_scale_reads_past_row` |
| S3 padding columns (65 -> 68 blocks), 128x4 and 8x4 | `fp16_128x4_pad_columns`, `fp16_8x4_pad_columns` | small | `padding_columns_overlap_last_block` |
| S4 cross-CTA | none: CTAs share nothing | | |
| S5 the CTA reduction (`red_buf` store, `bar.sync`, load; the closing `bar.sync` before the joint return) | every frontier | small | `no_barrier_after_warp_maxima` (bound to `bf16_linear_128_blocks`) |
| S5 PDL instruction variant (the launch is not programmatic: `griddepcontrol.wait` is a no-op) | `fp16_linear_one_block_pdl` | small | none: the wait orders nothing |
| S6 schedule-dependent distribution | none: static grid, one row per CTA | | |
| S7 benchmark per-CTA work (one row of k = 7168, 3 to 4 blocks per thread) | `large_fp16_linear_m128_k7168`, `large_fp16_128x4_m128_k7168` (est. 3 s each) | large | |
| pressure | `pressure_fp16_linear_m16384_k7168`, `pressure_fp16_128x4_m16384_k7168` (est. 370 s each: 56 x the old m1024 large frontiers) | pressure | |

- Removed `fp16_linear_five_blocks_per_thread` (trip count; the uneven loop is `fp16_128x4_four_iterations`'),
  `fp16_linear_zero_row` (the zero-amax branch changes values only), `bf16_128x4_two_row_tiles` and
  `bf16_8x4_pad_rows` (row tiles and padding rows change addresses only; padding rows are the host's),
  `bf16_linear_128_blocks_pdl` (PDL is `fp16_linear_one_block_pdl`'s).
- Changed the large frontiers from the m1024 k2048 rows to the k7168 rows' per-CTA work on 128 CTAs; added pressure.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, take every value of every parameter and every pair of
  values of `dtype`, `sf_layout`, `zero_row`, `enable_pdl` at least once (`covering`), 7 configurations (was 16: the
  whole matrix less the frontiers).
- Controls 2 -> 5: added every launch take, the quantize loop bound (S2), the amax loop bound and the padding columns
  (S3); removed `no_barrier_before_return` (the closing `bar.sync`, represented by `no_barrier_after_warp_maxima`).
  Warp shuffles are warp-internal and have no control.
