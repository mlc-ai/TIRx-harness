# FlashInfer activation-and-multiply migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "14c672dbbf038dcaee001e1777ae888cf7b78277"
source = "tirx_kernels/ported/flashinfer/activation/act_and_mul.py"
sha256 = "4156d8459af694148638c4e8fd5cd457162da5df018962ff2abe9e207bd54aa6"
```

The kernel applies SiLU, GELU, or tanh-GELU to the first half of each token row, multiplies by the second
half, and narrows to FP16 or BF16.  The public dispatch requires `d >= 8` and `d % 8 == 0`.

## Decomposition

One CTA owns one token.  Each thread walks vector indices `idx = tid, tid + block_size, ...`.  One
`activate_vector(token * n_vec + idx)` task owns the two exact eight-element input fragments and the exact
eight-element output fragment.  It takes those fragments from the launch link, performs the source vector
loads, activation, multiplication, and store, then returns them before advancing the source loop counter.
Registers remain private to the issuing thread.  There is no synchronization or inter-task handoff.

`griddepcontrol.wait` and `griddepcontrol.launch_dependents` remain source residual instructions.  The public
FlashInfer reference is launched with `enable_pdl=False`, matching the established acceptance scope; the pinned
TIRx source itself does not expose an `enable_pdl` specialization key.

## Defect of the original

The vector loop uses `n_vec = d / 8` and already covers every complete vector, but the pinned source computes
`rem = d % (block_size * 8)` and then scalar-writes that suffix again.  For `d=11008`, the scalar loop repeats
the final 2,816 elements and races with vector stores from other threads.

The port defines the remainder after the last complete vector: `rem_off = n_vec * 8` and
`rem = d - rem_off`.  Since every supported `d` is divisible by eight, the scalar loop is empty.  This retains
all complete vector work and removes only duplicate stores.  Structural cases declare this difference, source
Racecheck must find it, erased-port Racecheck must be clean, and a fault control restores the source formula.

## Frontiers

One CTA per token, one task per vector, no handoff between tasks. Activation, dtype, block size and the number of
vectors per thread change values, not the synchronization. The vector loop stays rolled, so host IR is independent
of token count and trip count.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: no ring or barrier | | |
| S2 idle lanes (16 of the 32 launched at d = 128) | `silu_fp16_subwarp_check` | small | `idle_lanes_take_vector`, `missing_vector_take` (launch) |
| S3 uneven grid-stride loop (d = 11008: some threads two vectors, some one) and the source's scalar remainder (repaired) | `silu_fp16_remainder_race_check` | small | `restore_source_remainder` (the repair) |
| S4 cross-CTA | none: tokens share nothing | | |
| S5 configuration | none changes the synchronization | | |
| S6 schedule-dependent distribution | none: static grid | | |
| S7 benchmark per-CTA work, d = 4096 / 11008 / 16384 | `large_silu_fp16_d{4096,11008,16384}_t128` | large | |
| pressure | `pressure_silu_fp16_d16384_t32768` (heaviest row, largest grid), `pressure_silu_fp16_d11008_t8192` (uneven loop) | pressure (est. ~1700 s: 256 x the d16384 large frontier) | |
| `griddepcontrol.wait` | every frontier | small | `no_pdl_wait` (the launch is not programmatic: may be accepted) |
| port's scalar remainder loop (`rem > 0`) | none: every supported d is a multiple of 8, so `rem = 0` | unreachable | |
| `thor_bf16` compact offsets | none: sm_110a only | unreachable | |

- Removed `gelu_fp16_warp_check`, `gelu_tanh_fp16_standard_check`, `silu_bf16_standard_check`,
  `gelu_bf16_block_cap_check`, `gelu_tanh_bf16_rolled_exact_check`: value-only (activation, dtype, block size,
  vectors per thread); `gpu_only` still compares gelu, gelu_tanh and bf16 on the GPU.
- Added large `large_silu_fp16_d11008_t128`: the benchmark's d = 11008 rows (uneven loop) had no large frontier.
- Removed large `large_silu_bf16_d16384_t128`, `large_gelu_tanh_bf16_d16384_t128` (the per-CTA work of
  `large_silu_fp16_d16384_t128`) and `large_gelu_fp16_d8192_t128` (d = 8192 is no benchmark size).
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, take every value of every parameter and every pair of
  values of `act`, `dtype` at least once (`covering`), 8 configurations (was 12: the whole matrix less the frontiers).
- Controls 3 -> 4: added the idle-lane loop bound (S2) and the PDL wait; removed `output_declared_read_only` (a launch
  declaration; represented by `missing_vector_take`). `launch_dependents` has no control (removing it only delays
  the dependent launch); launch loans have no give control (the launch end returns every loan).
