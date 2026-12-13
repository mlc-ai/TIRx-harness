# FlashInfer grouped-CTA recurrent-KDA decode migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below; `recurrent_kda_decode_one_warp.py` is the pinned sibling
it imports (`from . import recurrent_kda_decode_one_warp`), copied unchanged (SHA-256
`eaa792c715dba513ac54af07cecfb51c963e9827375ef422e319677233d465f7`).

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/kda/recurrent_kda_decode_grouped.py"
sha256 = "3e174c6241221f6842ed65134fe390389bb78dcbaca9d86515a84f282a136027"
```

## Kernel

A CTA per (value head, sequence row, V split of `CPB` rows); 128 threads for decode (T = 1), 64 for verify
(T > 1). Each thread loads its granules of the row's initial state slot (`slot0`, the index clamped to 0), then
phase A stages every token's gate, key and query in shared memory and the warps' L2 partial sums in `s_red`; one
`__syncthreads()`; phase B runs the recurrence over the tokens in registers, reading the staged values, storing
each active token's output (part 0 lanes) and state slot (`slots[t]`), or zeroing an inactive in-row token's
output. Afterwards the CTAs with `n == 0, vz == 0` zero the output positions past `cu[N]` (decode only).

## Decomposition

| Task | Item | Takes from the launch | Gives |
|---|---|---|---|
| `decode` | the CTA | the row's metadata (`cu`, its slot indices, `nat`); after reading `slot0`, every token's q, k, g, v, beta rows, A_log, dt_bias, the shared buffers, the in-row tokens' output rows and `slot0`'s tile (W when token `ic` updates it, R when the row is empty); after reading the slots, W the other tokens' state tiles | nothing: its last stores have no barrier after them |
| `zero_orphans` | the value head (CTA `n == 0, vz == 0`) | `cu[N]`, then W the orphan output rows of the head | nothing |

There is no link: the one CTA barrier orders phase A's shared stores before phase B's loads inside `decode`.

## Differences from the original

- Repair: a padding row (negative slot) loads the first 16 bytes of its first token's q row in place of state (its
  registers are don't-care); only the load address is selected, arithmetically, so every row issues the source's
  loads (a branch around them cost 8-11% in the one-warp port). The original clamps the slot to
  0 and loads slot 0's tile, which the CTA of the row owning slot 0 (decode: its committed slot; verify: its token
  0 scratch slot) writes back in place with no order: a cross-CTA read/write data race (PTX ISA 9.3 §8.7.1). The
  values are unused. FlashInfer's `_grouped_kda_kernel` (f2e04400, `recurrent_kda.py:551-574`) loads the same way.
  The slot load is split into `raw0` and the clamp (the same instructions).

## Frontiers

Each CTA does one (value head, sequence row, V split) and ends; nothing is reused. CTAs share no synchronization:
output rows, the committed slots (decode) and the scratch slots (verify) are disjoint once a padding row no longer
loads slot 0 (the repair), and the orphan suffix is zeroed by one CTA per head (the launch takes check it). The
synchronization is the one CTA barrier between phase A (staging) and phase B, warp shuffles and the launch's takes.
Decode (T = 1, 128 threads) and verify (T > 1, 64 threads) change the thread mapping and the written slots; padding
rows, an empty decode row and orphan tokens are the empty-work paths. The gate, the head count, T within verify and
the scratch stride change values, loop counts or addresses only.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: one row tile per CTA, nothing reused | unreachable | |
| S2 padding rows (decode, verify: no state load since the repair) | `dec_hv16_b7_padded`, `ver_t8_hv16_b4_padded` | small | `restore_padding_load` (repair) |
| S2 a zero-length decode row (its token position is the next row's) | `dec_hv16_b6_empty` | small | `empty_row_zeroes_next_row` |
| S2, S3 orphan tokens past `cu[N]` (decode) | `dec_hv16_b4_orphan` | small | `orphans_from_first_token` |
| S4 cross-CTA: a padding row and the row owning slot 0 (the repaired race); the orphan zeroing CTA and the rows | `dec_hv16_b7_padded`, `ver_t8_hv16_b4_padded`, `dec_hv16_b4_orphan` | small | `restore_padding_load`, `orphans_from_first_token`, `no_launch_take` |
| S5 decode (128 threads) / verify (64 threads, per-token scratch slots): phase A -> phase B | `dec_hv16_b4` / `ver_t8_hv16_b4` | small | `no_phase_barrier` |
| S6 schedule-dependent distribution | none: the grid is (value heads, rows, V splits) | unreachable | |
| S7 benchmark per-CTA work: verify T = 8 | `ver_t8_hv16_b4` (a benchmark row) | small | |
| pressure | `pressure_ver_t8_hv16_b128` (8192 CTAs, the largest grid; est. 104 s: 4 x the 2048-CTA large frontier's 26 s) | pressure | |
| launch takes | every frontier | small | `no_launch_take` |
| PDL | none: the kernel has no `griddepcontrol` | | |

The decode pool has exactly the rows' slots (the pool size changes only the buffer length). Cost: verify T = 8, 4,
16 and 64 rows.

- Removed `dec_hv16_b4_sp`, `ver_t2_hv16_b8_sp` (the softplus gate changes values; T = 2 the token loop count),
  `dec_hv12_b8` (12 heads change the grid and values), `ver_t4_hv16_b8_s6` (the scratch stride changes addresses);
  `gpu_only` takes them on the GPU.
- Removed the large frontier `large_ver_t8_hv16_b32` (2048 CTAs, 26 s): its per-CTA work is `ver_t8_hv16_b4`'s;
  the benchmark's largest grid is pressure.
- Warp shuffles are warp-internal and have no control.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers and the benchmark rows, take every value of every
  parameter and every pair of values of `mode`, `num_tokens`, `lower_bound`, `num_value_heads`, `padded_slots`
  (`covering`; the seed and the pool size are not parameters), 4 configurations, labelled `gpu_<label>` (was
  none).
- Controls 1 -> 5: added `no_phase_barrier`, `empty_row_zeroes_next_row` (S2), `orphans_from_first_token` (S2/S3),
  `no_launch_take`.
