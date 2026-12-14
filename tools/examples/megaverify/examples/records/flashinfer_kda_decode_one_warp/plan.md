# FlashInfer one-warp recurrent-KDA decode migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/kda/recurrent_kda_decode_one_warp.py"
sha256 = "eaa792c715dba513ac54af07cecfb51c963e9827375ef422e319677233d465f7"
```

## Kernel

One CTA of one warp per (sequence, value head, V tile of `TILE_ROWS` rows); no shared memory, no barrier. The warp
zeroes its output rows, `__syncwarp`, reads its sequence's state slot (`ssm_state_indices`, a negative padding slot
clamped to 0), loads the tile of the in-place state pool into registers, computes the gate, the L2-normalized q
and k (shuffles), the delta rule and the output, stores the output predicated on an active slot, and writes the
tile back to the same slot when active.

## Decomposition

| Task | Item | Takes from the launch | Gives |
|---|---|---|---|
| `decode` | the CTA, its 32 lanes | first the sequence metadata (`cu_seqlens`, the slot) and W its output rows; after reading the slot, R q, k, g, beta, v, A_log, dt_bias and, for an active slot, W the state tile | nothing: its last stores have no barrier after them, so the bytes stay with it until the launch ends |

There is no link. The `__syncwarp` after the output zeroing orders it before the predicated output stores of other
lanes, inside the task.

## Differences from the original

- Repair: a padding row (negative slot) loads the first 16 bytes of its own q row in place of state (its
  registers are don't-care); only the load address is selected, arithmetically, so every row issues the
  source's loads (a branch or a predicated load around them cost 8-11% on KCoral). The original
  clamps the slot to 0 and loads slot 0's tile, which the CTA of an active sequence on slot 0 writes back in
  place with no order: a read/write data race (PTX ISA 9.3 §8.7.1) across CTAs. The loaded values are unused
  (the padding row's output is predicated off and its write-back skipped). FlashInfer's `recurrent_kda.py`
  (f2e04400, lines 257-300) loads the clamped slot the same way.

## Frontiers

Each CTA (one warp) does one (sequence, value head, V tile) and ends; nothing is reused. CTAs share no
synchronization: their output rows and state slots are disjoint once a padding row no longer loads slot 0 (the
repair; the launch takes check it). The synchronization is the `__syncwarp` after the output zeroing, warp shuffles
and the launch's takes. The sequence-head count selects TILE_ROWS 8 (tree reduction) or 16 (dual accumulation);
padding rows skip the state load, the output and the write-back. The gate (lower bound or softplus), the head count
and the slot stride change values or addresses only.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: one tile per CTA, nothing reused | unreachable | |
| S2 padding rows (no state load since the repair, output zeroed only, no write-back) | `hv16_b16_tr16_lb_padded` | small | `restore_padding_load` (repair) |
| S3 tails | none: the tile divides the head dimension | unreachable | |
| S4 cross-CTA: a padding row and the active sequence on slot 0 (the repaired race); disjoint slots | `hv16_b16_tr16_lb_padded`, every frontier | small | `restore_padding_load`, `no_launch_take` |
| S5 TILE_ROWS 8 / 16 (the zeroing lanes differ from the output lanes) | `hv16_b8_tr8_lb` / `hv16_b12_tr16_lb` | small | `no_warp_sync_after_zero` |
| S6 schedule-dependent distribution | none: the grid is (sequences, value heads, V tiles) | unreachable | |
| S7 benchmark per-CTA work: one TILE_ROWS 16 tile | `hv16_b12_tr16_lb` | small | |
| pressure | `pressure_hv16_b128_tr16_lb` (16384 CTAs, the largest grid; est. 24 s: 2 x the 8192-CTA large frontier's 12 s); the TILE_ROWS 8 row is `hv16_b8_tr8_lb` at its real shape | pressure | |
| launch takes | every frontier | small | `no_launch_take` |
| PDL | none: the kernel has no `griddepcontrol` | | |

The state pool has exactly the sequences' slots (the pool size changes only the buffer length). Cost: 16, 32, 64
sequences.

- Removed `hv16_b8_tr8_sp` (the softplus gate changes values), `hv12_b16_tr16_lb` (12 heads change the grid and
  values), `hv16_b16_tr16_lb_strided` (the slot stride changes addresses); `gpu_only` takes them on the GPU.
- Removed the large frontier `large_hv16_b64_tr16_lb` (8192 CTAs, 12 s): its per-CTA work is `hv16_b12_tr16_lb`'s;
  the benchmark's largest grid is pressure.
- Warp shuffles are warp-internal and have no control.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers and the benchmark rows, take every value of every
  parameter and every pair of values of TILE_ROWS, `lower_bound`, `num_value_heads`, `padded_slots`,
  `slot_stride_pad` (`covering`; the seed and the pool size are not parameters), 4 configurations, labelled
  `gpu_<label>` (was none).
- Controls 1 -> 3: added `no_warp_sync_after_zero`, `no_launch_take`.
