# FlashInfer expert SiLU/multiply NVFP4 quantization migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/activation/silu_and_mul_nvfp4_experts_quantize.py"
sha256 = "d28f3a928d2be9e52dfe640c1e5284ace0de32f7edc8a836121256d5ee679fce"
```

The kernel partitions the global thread grid across experts, optionally applies SiLU and multiplication to
sixteen FP16/BF16 values, derives an E4M3 scale, packs sixteen E2M1 values, and writes one byte into the source's
swizzled scale-factor layout.  Per-expert masks terminate each expert's row schedule.

## Decomposition

The source scheduler computes `expert_idx`, `tid_in_expert`, and `actual_stride`, then advances
`global_idx += actual_stride` within that expert.  Its mask load and early break remain scheduler residuals.

`activate_quantize(global_idx)` is one source chunk.  It owns the exact first 16-element input fragment and,
when SiLU/multiply is enabled, the corresponding second-half fragment.  It temporarily borrows the expert's
single global-scale value, then owns one packed `uint64` output and the exact swizzled scale byte computed by
the source address formula.  Every loan is returned before the source loop counter advances.  Registers and
the local abs-max/packing computation stay within the same task.

The launch link is the only boundary.  There is no source barrier, inter-thread communication, or task-to-task
handoff, so the port adds no synchronization.

## Differences from the original

None: the program is the original with task markers.

## Frontiers

The only synchronization is the launch's: each chunk task takes its input fragments, the expert's scale, its packed
output and its scale byte, and gives them back. The host sizes the grid from the hardware SM count (148 offline):
the grid-doubling rule leaves about half of the threads idle until the work exceeds 4 x 148 CTAs of 512 threads,
so a thread runs a second chunk only past 303104 chunks. Dtype, expert count, SF row and column padding (the host
zeroes them; the kernel writes valid bytes only) and the multi-tile rows change values and addresses, not the
synchronization.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: no ring or barrier | | |
| S2 rows past an expert's mask (the early break), idle threads past the expert's chunks | `fp16_uneven_partition_check` (masks 1 and 2 of 3 rows), `fp16_full_mask_check` | small | `idle_threads_take_chunk`, `missing_input_take` (launch) |
| S2 threads past `block_x` in a warp-rounded CTA (2 and 8 threads) | `fp16_padded_k_subwarp_check`, `fp16_full_mask_check` | small | `threads_past_block_x_work` |
| S3 boundaries | none beyond S2: a chunk is a whole 16-element block; padding is the host's | | |
| S4 cross-CTA | none: CTAs share nothing | | |
| S5 mask: partial rows (break) / full | `fp16_uneven_partition_check` / `fp16_full_mask_check` | small | as S2 |
| S6 a second grid-stride round (the grid capped at 592 CTAs) | `large_fp16_two_rounds` (2 experts of 600 rows, k 4096: 2048 threads per expert run a second chunk; est. 15 s) | large | `grid_stride_overlap` |
| S7 benchmark rows at their real shape | `large_decode_fp16` (8 experts, 16 rows), `large_k4096` (512-thread CTAs) | large | |
| pressure | `pressure_fp16_b128_m2048_k2048` (the source's largest test shape: up to 44 rounds per thread; est. 300 s) | pressure | |
| `part_rem > 0` (threads not divisible by experts) | none: the host rounds the grid to a multiple of the expert count | unreachable | |
| null mask, scale or scale-output pointers; `use_silu_and_mul = 0` | none: the entry always passes them and enables SiLU | unreachable | |

- Removed `bf16_three_experts_check`, `bf16_padded_m_check`, `bf16_padded_k_check`: value-only (expert count,
  dtype, padding addresses, a 6-thread CTA). Removed large `large_decode_bf16`: `large_decode_fp16`'s work.
- Added large `large_fp16_two_rounds`: no frontier had a thread with a second chunk. Added pressure.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, take every value of every parameter and every pair of
  values of `dtype`, `mask_mode` at least once (`covering`), 5 configurations (was 10: the whole matrix less the
  frontiers).
- The GPU runs each frontier (and pressure case) with the checker's expert masks (`gpu_inputs` overwrites the
  original's draws), so the experts' loops break where MK checked.
- Controls 4 -> 4: added the `block_x` guard, the expert loop bound (S2) and the grid stride (S6); removed
  `missing_second_input_take` (represented by `missing_input_take`), `scale_output_declared_read_only`,
  `packed_output_declared_read_only` (launch declarations). Launch loans have no give control.
