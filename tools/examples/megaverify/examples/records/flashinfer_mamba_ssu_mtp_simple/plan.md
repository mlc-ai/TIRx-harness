# FlashInfer selective-state-update MTP simple migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/mamba/selective_state_update_mtp_simple.py"
sha256 = "d5a684dc54a4a42f5759398f1d2b8bfff2e378d1c67fef6571cbd07b8a348f12"
```

## Kernel

A CTA of four warps per (sequence, head, DIM partition of `DIM_PER_CTA` rows; 1, 2 or 4 per head). Every thread
reads the sequence bounds (`cu_seqlens`), the accepted-token count and the source state slot; warps 0 and 1
cp.async-stage every token's B and C, all warps stage the tokens' x and the first 16 state rows, compute dt and
each token's destination slot into shared memory; `cp.async.wait_group 0`, `bar.sync`. Each pass of 16 rows
loads them into registers and runs the token recurrence: each token writes its output partial to `s_out` and, when
it has a destination (a `dst_indices` slot, an intermediate-state cache slot, or the source slot at the last token
when the state is updated), the rows' state (and the int16 state's scale). The next pass's rows are cp.async-staged
behind a `bar.sync`. A final `bar.sync` precedes the output loop, which reads `s_out` (and z) and stores the outputs.

## Decomposition

| Task | Item | Takes from the launch | Gives |
|---|---|---|---|
| `update` | the CTA | first what every thread reads before the slot is known (the bounds, the accepted count, the index rows, A, D, dt bias, the seed); after reading the slot, each token's x, dt, B, C, z and output rows, the shared buffers, R the source slot's state (and scale) rows unless a token rewrites them or the slot is the padding slot, and W each token's destination rows (a slot several tokens rewrite is held once) | nothing: its last stores have no barrier after them |

There is no link: the CTA barriers and the cp.async waits order the staging, the passes and the outputs inside the
task. The destination slots are computed in the permission by the kernel's own rule (`s_dst_slots`).

## Differences from the original

- Repair: `cvt.rs.f16x2.f32` (Philox stochastic rounding of float16 state) receives the Philox word masked with
  `0x1FFF1FFF`. PTX ISA 9.3, 9.7.10.24: "When converting to `.f16x2`, two 16-bit values are provided from `rbits`
  where 13 LSBs from upper 16-bits are used as random bits for operand `a` with 3 MSBs are 0 and 13 LSBs from lower
  16-bits are used as random bits for operand `b` with 3 MSBs are 0." The source passes the unmasked word; NumSim
  rejects it. The two 13-bit random fields are unchanged. The STP simple source masks its random halfword the same
  way. Only `philox_rounds=10` specializations differ.
- Repair: with `DIM_PER_CTA` 128 the source reads each lane's four `s_out` words with one `ld.shared.v4.b32`, but
  `s_out` follows the 128-byte-aligned x tile and `NTOKENS` float32 dt words, so it is 16-byte aligned only when
  `NTOKENS % 4 == 0`. PTX ISA 9.3, 6.4.1: "The address must be naturally aligned to a multiple of the access size.
  If an address is not properly aligned, the resulting behavior is undefined." On the B200 the source faults
  (misaligned address; dim 128 on one CTA a head, which its SM-derived split picks at batch x heads >= 741). The
  port reads two `v2` when `NTOKENS` is even and four `b32` otherwise; FlashInfer's nvcc build reads two `LDS.64`
  at `NTOKENS` 2 and one `LDS.128` at 4. MK does not check access alignment (checker gap, `.coord/checker_gaps_plan.md` G7).

## Frontiers

Each CTA does one (sequence, head, DIM partition) and ends; its passes of 16 rows reuse a 2-stage shared ring (one
stage for a single pass), so reuse is within the CTA. CTAs share no synchronization: their output and state rows are
disjoint, and B, C (shared by a head group's CTAs) and the official sweep's shared slot are only read (the launch
takes check it). The synchronization is the preparation phase's and each pass's `cp.async.wait_group 0` and
`bar.sync`, the barrier before the outputs, warp shuffles and the launch's takes. CTAs per head (passes per CTA and
stages), variable and empty sequences (`cu_seqlens`), padding, destination slots, intermediate states, int16 scales
and the update flag change which bytes cross the barriers; the other state and weight types, z, D, dt bias, softplus,
the pool stride and the group ratio change values or sizes only. The GPU runs each frontier's checker slots
(`state_indices`, and `dst_indices` where the kernel reads them): `padded` pads the first of its two sequences,
varlen sequence i reads slot i.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 each ring stage used four times (8 passes on one CTA) | `f32_deep_passes` | small | `no_barrier_after_next_pass`, `no_cp_async_wait_next_pass` |
| S2 an empty sequence (the task skips everything), a padding slot (no state copy or store), threads past the tokens (dt staging, output warps) | `varlen_empty`, `padded`, `varlen_variable` | small | none: the skips have no synchronization of their own; undone, an empty sequence accesses nothing and a padding row addresses slot -1 (unresolvable, incomplete) |
| S3 variable lengths (1 and 2 of 3 tokens), 3 tokens on 4 output warps | `varlen_variable`, `varlen_empty` | small | `output_past_sequence` |
| S4 cross-CTA | none: CTAs share no synchronization | unreachable | |
| S5 1 / 2 / 4 CTAs a head (1 or more passes; 1 or 2 stages), two heads per B/C group | `bf16_two_tokens`, `f32_deep_passes` / `two_ctas_grouped` / `four_ctas_int16_dest` | small | `no_barrier_after_staging`, `no_barrier_before_outputs` |
| S5 int16 scales, intermediate states, destination slots (rank 2) with accepted counts, no update | `int16_intermediate`, `four_ctas_int16_dest`, `rank2_dest`, `varlen_variable`, `varlen_empty` | small | |
| S5 Philox (the repair) | `philox10` | small | `source_unmasked_rbits` (repair) |
| S6 schedule-dependent distribution | none: the grid is (sequences, heads, CTAs a head) | unreachable | |
| S7 benchmark per-CTA work: dim 128 on one CTA a head (8 passes, 4 tokens) at 64 heads | `large_b2_h64_d128_s128_t4` (128 CTAs; est. 3 s: the old large's 40.5 s over 8192 two-pass CTAs, four times the passes) | large | |
| pressure | `pressure_b64_h64_d128_s128_t4_r8` (the heaviest per-CTA work; est. 80 s), `pressure_b64_h64_d64_s128_t6_r8_statef32_official` (the official sweep: 6 tokens, a shared read-only slot; est. 60 s), 4096 CTAs each | pressure | |
| launch takes | every frontier | small | `no_launch_take` |
| PDL | none: the kernel has no `griddepcontrol` | | |

- Changed `f32_passes` (dim 64: 4 passes, each stage twice) to `f32_deep_passes` (dim 128: 8 passes).
- Changed the large frontier from `large_b64_h64_d64_s128_t4` (the base shape at 2 CTAs a head, 8192 CTAs, 40.5 s; at
  148 SMs the original runs it at one CTA a head) to the heaviest per-CTA work on 128 CTAs; the real grid is pressure.
  The official sweep's larger batches (up to 2048 sequences, 131072 CTAs) have the same per-CTA work as the pressure
  row at 64 and are left to the GPU.
- `checker_inputs` points every sequence at slot 0 for `shared_state_slot` (the official sweep), as `prepare_data`
  does.
- Warp shuffles are warp-internal and have no control.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers and the benchmark rows, take every value of every
  parameter and every pair of values of `state_dtype`, `weight_dtype`, `index_dtype`, `accepted_dtype`, `mode`,
  `has_dst_indices`, `has_intermediate_states`, `update_state` at least once (`covering`), 11 configurations (was
  none: the GPU cases were the frontiers).
- Controls 2 -> 7: added `no_barrier_after_next_pass`, `no_cp_async_wait_next_pass` (S1), `output_past_sequence`
  (S3), `source_unmasked_rbits` (the repair; the defect names it), `no_launch_take`.
