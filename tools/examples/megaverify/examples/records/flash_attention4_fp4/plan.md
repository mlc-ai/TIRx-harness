# FlashAttention-4 FP4 / MXFP8 forward migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashattention/flash_attention4_fp4.py"
sha256 = "318ed8a613e33e8d0514974e6589099bf231c4e6a33a589a057ef6553d05f5d9"
```

An earlier port of an older release of the same kernel used the old marker API. The port starts from this source and follows `examples/flash_attention4` (the BF16 kernel's
port); the scale-column handoffs follow the earlier port.

## Kernel

Attention forward on SM103 (`sm_103a`: `tcgen05.ld.red` exists only from `sm_103f`), head dim 128 (64 for NVFP4 QK
with BF16 or FP8 V), Q/K in NVFP4 or MXFP8, V in BF16, FP8, NVFP4 or MXFP8 (the last two quantize P on the fly),
output BF16, optional causal mask, unpacked GQA. A tile is one (batch, head, M block) of two 128-row Q tiles
(`stage` 0 and 1). Non-causal launches persist: min(SMs, tiles) CTAs, each looping over every grid-th tile (linear
scheduler); causal launches run one CTA a tile (LPT order). Every role runs its own scheduler loop.

- Warp 14 (`load`) TMA-loads the tile's two Q stages with their scales (`q_load.full`, armed before the copies),
  then for each KV block K with its scales, then V (with its scales when quantized), into one K/V ring of `kv_stage`
  slots (`kv_load.full`). K and V alias one byte slot.
- Warp 12 (`mma`) allocates Tensor Memory. Per tile: for each stage, it copies the Q/K scales into the low columns
  of the other stage's score region (`tcgen05.cp`, after `sfqk_load[stage]`) and issues QK into `S[stage]`
  (`S_full[stage]` by commit). Per later KV block and stage: after `P_full_O_rescaled[stage]` it copies the P/V scales
  (quantized V) into the low columns of `S[stage]`, issues PV from `P[stage]` into `O[stage]` (`P_full_2[stage]`
  before the second part), then the next QK. It releases K/V slots and Q stages by commit (`kv_load.empty`,
  `q_load.empty`) and, after the last block, commits `O_full[stage]`.
- Softmax warpgroup `stage` (warps 0-3, 4-7) waits `S_full`, loads `S[stage]` with the row-max reduction and waits
  for the loads; it frees the low columns for the other stage's scale copy (`sfqk_load[1 - stage]`), writes the
  rescale factor of its row to `sScale` (`softmax_corr.full`), computes P (and, quantized, its scales into `sSFP`,
  proxy-fenced), stores P into the upper columns of `S[stage]` in two parts (`P_full_O_rescaled`, `P_full_2`), and
  waits for its cell (`softmax_corr.empty`). After the last block it publishes the row sum in the same cell.
  Warpgroup 1 arrives `sfqk_load[0]` once before its loop.
- Correction warpgroup (warps 8-11) arrives `P_full_O_rescaled` for both stages once before its loop. Per later KV
  block and stage it reads the rescale factor, rescales `O[stage]` when a lane of the warp needs it, and arrives
  `P_full_O_rescaled`; it frees the cells (`softmax_corr.empty`). After the last block it reads the row sum, waits
  `O_full` and `corr_epi.empty`, normalizes `O[stage]` into the BF16 staging `sO[stage]` (proxy-fenced,
  `corr_epi.full`) and arrives `P_full_O_rescaled` for the next tile's first PV.
- Warp 13 (`epilogue`) TMA-stores each staged tile and releases the staging after its bulk read
  (`wait_group.read`, `corr_epi.empty`).
- Teardown: softmax and correction arrive `tmem_dealloc` after their loops; the MMA warp relinquishes, waits it and
  deallocates.

Tensor Memory (512 columns, base asserted 0): `S[s]` columns `128 s .. +128`, `O[s]` columns `256 + DV s .. +DV`.
In `S[s]`: `SL[s]` = `[128 s, 128 s + SFQK)` (SFQK = 4 QK_KT + 4 SF_TILE_K) receives the Q/K scales of stage
`1 - s` and the P/V scales of stage `s`; `P[s]` = `[128 s + 64, + P_COLS)`, split at `P_SPLIT * P_REP` into `P1[s]`
and `P2[s]`; `SM[s]` is the rest.

## Decomposition

| Task | Instance | Takes / gives |
|---|---|---|
| `load_query` | warp 14, per (tile, stage) | `q_load.empty` (init) -> the Q stage and its scale stage; the Q and SFQ boxes from the launch; `q_load.full` armed (target, tx, no bytes) before the copies, the stage given (target) after them |
| `load_key_value` | warp 14, per (tile, block, K or V) | `kv_load.empty` (init) -> the slot (K/V bytes, SFK, SFV); the boxes from the launch; `kv_load.full` armed, then the slot |
| `attention_mma` | warp 12, one instance a CTA (`deepgemm_sm100_fp4_mqa_logits`'s scale columns) | the launch, once -> `S[0]`, `S[1]` and `sSFP`; `q_load.full`, `kv_load.full` -> Q, K, V; `sfqk_load[s]` -> `SL[1 - s]` (nothing in a tile's first QK); `S_full` (commit) gives `S[s]` (+ `O[s]` after a PV, + `sSFP[s]`); `P_full_O_rescaled` -> `P1[s]`, `O[s]`, `sSFP[s]` (+ `SL[1]` on the last block); `P_full_2` -> `P2[s]`, `SM[s]`; `kv_load.empty`, `q_load.empty` (commit); `O_full` (commit) gives `O[s]` |
| `softmax` | warpgroup `stage`, per tile | `softmax_corr.empty` -> its `sScale` cell; per block `S_full` -> its lane quarter of `S[stage]` (+ `O[stage]` after the first block, + `sSFP[stage]`); gives `SL[stage]` on `sfqk_load[1 - stage]`, the cell (+ `O`) on `softmax_corr.full`, `P1` + `sSFP` on `P_full_O_rescaled`, `P2` + `SM` on `P_full_2`; `softmax_corr.empty` -> the cell; the row sum on `softmax_corr.full` |
| `correction` | warpgroup 2, per tile | `softmax_corr.full` -> the cells (+ `O[s]` quarters); gives `O[s]` on `P_full_O_rescaled`, the cells on `softmax_corr.empty`; the epilogue: `O_full` -> `O[s]`, `corr_epi.empty` -> `sO[s]` -> `corr_epi.full`, `O[s]` on `P_full_O_rescaled` |
| `store_output` | warp 13, per tile | `corr_epi.full` -> `sO[s]`; the O boxes from the launch (kept: only read waits follow); `sO[s]` on `corr_epi.empty` after `wait_group.read` |
| `seed_output` | correction warp, once | the launch -> its quarter of `O[0]`, `O[1]` -> `P_full_O_rescaled` (the source's first arrivals) |
| `seed_scale_columns` | softmax warpgroup 1, once | nothing on `sfqk_load[0]` (the source's first arrival) |

Handoff ids are the barrier index (the hardware generation tells reuses apart); `at=` repeats the source's index
and phase.

- `SL[1]` on the last block (block 0), as in the legacy port. The source's last `sfqk_load[0]` arrival of a tile is
  consumed by the next tile's first QK, but the tail PV of stage 1 follows `P_full_O_rescaled[1]` in this tile (and
  with quantized V writes `SL[1]`, its P/V scale copy). So softmax warpgroup 1 gives `SL[1]` on `P_full_O_rescaled`
  at block 0 and nothing on that `sfqk_load[0]` arrival; the MMA keeps the columns, and its first `sfqk_load[0]` wait
  of a tile takes nothing. The seed arrival carries nothing; the MMA took `SL[1]` from the launch.
- `O[s]` reaches correction through softmax: the commit after QK covers the PV before it, softmax relays it on
  `softmax_corr.full` (as in `flash_attention4`).
- `sSFP[s]` (quantized V) travels with `S[s]`: written by the 128 softmax threads (a collective piece of the stage,
  like `flash_attention4`'s output staging), read by the MMA's `tcgen05.cp`, released by the next QK's commit.
- The K/V slot is handed whole (its K/V bytes, SFK and SFV): which operand a load wrote alternates in one ring.
- TMA source boxes stay with the issuing task (the copy reads them after the issue); the O boxes stay with the store
  task (only `wait_group.read` follows a store).
- Residual: the prologue, the TMA L2 prefetches (no shared memory), the schedulers, TMEM allocation, and the
  `tmem_dealloc` teardown, kept verbatim.

## Differences from the original

The links spell the source's waits, arrives and commits. Three changes, as in `flash_attention4`:
1. **`tcgen05.wait::ld` before Tensor Memory a thread loaded is handed on.** PTX 9.7.17.6.4.5: "To enforce such
   memory orderings and avoiding anti-dependency hazards around tcgen05.ld, tcgen05.wait::ld must be used." The
   correction epilogue returns `O[s]` on `P_full_O_rescaled` for the next tile's PV, and its loads precede the
   deallocation (the original's verdict: Tensor Memory lifetime, M-life); it now waits first. The rescale needs no
   wait: each load is followed by a `tcgen05.st` to the same columns (the pipelined pair `tcgen05.ld` ->
   `tcgen05.st`, 9.7.18.6.2), completed by its `tcgen05.wait::st`. Softmax already waits after its score loads.
2. **`tcgen05.fence::before_thread_sync` before each thread arrival that hands Tensor Memory on** (`sfqk_load`,
   `P_full_O_rescaled` and `P_full_2` in softmax; the rescale's and the epilogue's `P_full_O_rescaled`).
3. **`tcgen05.fence::after_thread_sync` after each wait that precedes tcgen05 accesses**: softmax's `S_full`, the
   MMA's `P_full_O_rescaled` and `P_full_2`, the correction's rescale after `softmax_corr.full` and its `O_full`.
   The MMA's own fence moves from before the `sfqk_load` wait to after it (still after the K wait). PTX 9.7.17.6.3:
   "The tcgen05.fence::before_thread_sync and tcgen05.fence::after_thread_sync composes with execution ordering
   instructions ... to establish an ordering between the tcgen05 operations across threads."

Nothing else differs; the arithmetic is the source's.

## Frontiers

Non-causal launches run min(SMs, tiles) persistent CTAs; the `sms` key sets the SM count the launch plan reads
(`TIRX_PREPARE_NUM_SMS`) while the kernel is built, to put several tiles on one CTA. Causal launches run one CTA a
tile. A tile turns the Q ring and the output staging once, the K/V ring twice a block, the score/P columns, the
scale columns and the statistics cells once a block; Q, the staging, O and the scale columns wrap across tiles.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| Rings within and across tiles, every V format (4, 13 and 7 K/V slots), even and odd block counts | the six `*_sms1` small frontiers | small | `no_kv_empty_take`, `no_q_full_take`, `q_release_by_thread`, `no_scale_free_take`, `no_p_last_take`, `no_p_wait_st`, `no_stats_free_take` |
| The scale columns across tiles: the tail's `SL[1]` through the P publication | every multi-tile frontier | small | `no_scale_return_fence`, `no_scale_column_fence` |
| Quantized P (the source's proxy fence before the P/V scale copy) | `nvfp4_nvfp4_q512_kv1024_sms1`, `nvfp4_mxfp8_s512_h2_sms1` | small | `no_p_scale_proxy_fence` |
| The correction's rescale and epilogue, the output staging | `nvfp4_bf16_s512_h2kv1_sms1` | small | `no_epilogue_wait_ld` (repair), `no_p_fence`, `no_rescale_return_fence`, `no_rescale_fence`, `no_epilogue_fence`, `no_score_fence`, `no_output_fence`, `no_p_take_fence`, `no_output_full_take`, `no_stage_empty_take`, `no_store_wait_group`, `no_epilogue_proxy_fence` |
| Head dim 64; causal (masked and unmasked loops, sq < sk); a Q stage past the sequence | `nvfp4_bf16_d64_s1024_sms1`, `nvfp4_fp8_d64_s512_h2kv1_causal`, `nvfp4_bf16_s384_causal`, `nvfp4_nvfp4_q256_kv1024_causal`, `mxfp8_fp8_s384_sms1` | small | `no_epilogue_wait_ld` (causal) |
| The benchmark's per-CTA work: 14 tiles of 32 blocks (b4 s4096 h32 on 148 SMs), unquantized and quantized P; the longest causal tile (256 blocks) | `large_nvfp4_bf16_q3584_kv4096_sms1` (24.8 s), `large_nvfp4_nvfp4_q3584_kv4096_sms1` (28.5 s), `large_nvfp4_bf16_q256_kv32768_causal` (11.5 s) | large | |
| 14 tiles of 256 blocks on one CTA (b1 s32768 h16); the largest non-causal grid at its shape | `pressure_nvfp4_bf16_q3584_kv32768_sms1` (228 s), `pressure_nvfp4_bf16_b4_s4096_h32_sms148` (245 s) | pressure | |

Times: MK, unpinned, 16 workers, machine load about 50.

## Known gaps

- No GPU runs the original (`sm_103a`; the local GPUs and KCoral are B200, `sm_100a`). The comparison is the
  generated CUDA of the two kernels (marker-erased program against the original) and `ptxas` for `sm_103a`.
