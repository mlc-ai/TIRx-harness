# FlashMLA sparse decode head64 migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashmla/sparse_decode_head64.py"
sha256 = "e48f6db5bd69abab31aa395a4e968db740c955b5028f74a99ebf1b509c1e5ab6"
```

The legacy port (since removed) ports the PyPI 0.1.2.post1 release of this kernel. The kernel bodies
are not equal after normalizing the API: the current source changes the scheduler unpacking, the per-role scheduler
expansion, descriptor arithmetic (`_desc_add_16B_offset`), the MMA predicates, the V32 scale conversion and the
combine's prefetch. The legacy program uses the old Tile/Impl spelling. This port starts from the current source.

## Kernels

`get_kernel` returns two kernels, launched in this order on one stream: the main kernel, then the split combine.
`use_pdl` (`b == 2`) adds `griddepcontrol.launch_dependents` to the main kernel and programmatic stream
serialization with `griddepcontrol.wait` to the combine.

### Main kernel

Grid `(s_q, num_sm_parts)`, 12 warps, one CTA per (query, SM partition). Each partition reads its schedule
(`tile_scheduler_metadata[partition]`: first and last request, first and last block, first split, split flags) and
walks requests `begin_req .. end_req`; request `r` covers blocks `[start_block, end_block)` of 64 top-k tokens
(the original top-k padded to 64, then the extra top-k). The kernel is persistent over requests: every role keeps
its two-stage data ring (`rs_buf`, stage `j mod 2` of the CTA's j-th block) and four-stage index ring (`rs_index`)
across requests, and all 384 threads meet at the source's `barrier.sync 12, 384` after each request.

Roles (`txl.specialize`, 1981-2010):
- Warps 0-3, `scale_exp_output` (579-1066): per block wait `valid_ready` and `qk_done`, load P (TMEM 400-463),
  exchange half rows between warp pairs through `p_exchange` (named barriers 10/11, 64 threads), mask invalid
  tokens, exchange row maxima through `rowwise_buf` (named barrier 9, 128 threads), arrive `valid_free`, write S
  (bf16) to `s_smem_gemm`, rescale O (TMEM 0-255) when the maximum rose by more than 6, arrive `so_ready`. After the
  request: exchange row sums, store `lse` (no split) or `lse_accum` (split), wait the last `sv_done`, write the
  output to `o_smem` (no split: bf16, then 8 TMA stores by warps 0 and 1) or to `o_accum_storage` (split: fp32,
  then 16 bulk copies per warp). At the start of the next request `cp.async.bulk.wait_group.read 0` and arrive
  `last_store_done`. Warp 0 deallocates TMEM after the last request.
- Warp 4, elected lane (1133-1305): per request, 8 Q TMA boxes (+1 tail box for V32) to `q_sw128`/`q_sw64`,
  `arrive.expect_tx` and wait `q_tma`, 16 (+2) `tcgen05.cp` into TMEM 256-399, commit and wait `q_utccp`. Per block:
  (V32: wait `rope_ready`, 2 RoPE MMAs) wait `nope_ready` (MODEL1: both), 16 QK MMAs into P, commit `qk_done`;
  wait `so_ready`, 8 PV MMAs into O, commit `sv_done`.
- Warp 5, elected lane (1306-1382): per request wait `q_utccp` and `last_store_done`; per block wait `valid_ready`
  and `raw_free`, 16 `gather4` TMAs of raw FP8 NoPE rows into `raw_nope[stage]`, `arrive.expect_tx` on
  `raw_ready`, arrive `valid_free`.
- Warp 6, elected lane (1383-1492): per request wait `q_utccp` and `last_store_done`; per block wait `valid_ready`
  and the previous user of the stage's RoPE columns (V32 `qk_done`, MODEL1 `sv_done`), `gather4` TMAs of bf16 RoPE
  into the K stage, `arrive.expect_tx` on `rope_ready`, arrive `valid_free`.
- Warp 7, all lanes (1493-1787): per block wait `valid_free`, load two indices per lane, compute TMA row
  coordinates, load the token scales from the KV cache (V32: a float4 per token, token 0's for an invalid token;
  MODEL1: 8 bytes, only for a valid token), store coordinates, scales and the validity byte, arrive `valid_ready`.
- Warps 8-11, `dequant` (1810-1979): per request wait `q_utccp`; per block wait `valid_ready`, `raw_ready` and
  `sv_done` of the stage's previous use, convert FP8 x8 with the bf16 scale to bf16 and store the K stage's NoPE
  columns, `fence.proxy.async`, arrive `nope_ready`, `raw_free`, `valid_free`.

Non-elected lanes of warps 4-6 run the empty role: they only reach the per-request `barrier.sync` (the source's
unaligned spelling, 1061, 1789, 1978).

Barriers (initialized 535-567):

| Barrier | Count | Arrive | Wait | Orders |
|---|---|---|---|---|
| `last_store_done` | 128 | WG0 per request after `wait_group.read 0` | warps 5, 6 per request | output staging reads before the producers overwrite it |
| `q_tma` | 1 | warp 4 `arrive.expect_tx` + Q TMAs | warp 4 | Q in shared memory |
| `q_utccp` | 1 | warp 4 commit | warps 4, 5, 6, 8-11 per request | Q copy read before K reuses Q's shared memory |
| `rope_ready[2]` | 1 | warp 6 `arrive.expect_tx` + TMAs | warp 4 | K RoPE |
| `nope_ready[2]` | 128 | dequant | warp 4 | K NoPE |
| `raw_ready[2]` | 1 | warp 5 `arrive.expect_tx` + TMAs | dequant | raw FP8 |
| `raw_free[2]` | 128 | dequant | warp 5 (`phase ^ 1`) | raw reads before reuse |
| `valid_ready[4]` | 32 | warp 7 | WG0, warps 5, 6, dequant | coordinates, scales, validity |
| `valid_free[4]` | 258 | WG0 (128), dequant (128), warps 5, 6 | warp 7 (`phase ^ 1`) | index stage reads before reuse |
| `qk_done[2]` | 1 | warp 4 commit | WG0; V32 warp 6 (`phase ^ 1`) | P; V32 K RoPE reads |
| `so_ready[2]` | 128 | WG0 | warp 4 | S, rescaled O, P reads |
| `sv_done[2]` | 1 | warp 4 commit | dequant (`phase ^ 1`), MODEL1 warp 6, WG0 (last block) | K reads, O |
| named 9 (128), 10/11 (64) | | WG0 | WG0 | row statistics, P halves |
| named 12 (384, `barrier.sync`) | | all threads per request | all | request boundary |

Shared memory (offsets from the generated CUDA; V32 / MODEL1):

| Buffer | V32 | MODEL1 |
|---|---|---|
| K stage 0 (`k_full[0]`: NoPE, then RoPE columns) | [0, 73728): NoPE [0, 65536), RoPE [65536, 73728) | [0, 65536): NoPE [0, 57344), RoPE [57344, 65536) |
| K stage 1 | [73728, 147456) | [65536, 131072) |
| `raw_nope[2]` | [147456, 212992) | [131072, 188416) |
| `q_sw128` (+ V32 `q_sw64`) | [0, 73728) | [0, 65536) |
| `o_smem` (no split) | [73728, 139264) | [65536, 131072) |
| `o_accum_storage` (split) | [73728, 206816) | [65536, 198624) |
| `p_exchange` | [212992, 229376) | [198624, 215008) |
| `s_smem_gemm` | [212992, 221184) | [198656, 206848) |

So Q is exactly K stage 0 (`R_Q`), and the output staging `R_O` (the `o_accum_storage` span, which contains
`o_smem`) covers K stage 1, both raw stages (V32: raw stage 1 up to 206816) and, for MODEL1, 10208 free bytes.
Tensor Memory: O columns 0-255, Q 256-383 (V32 RoPE Q 384-399), P 400-463.

### Combine kernel

Grid `(b * s_q, 1, h_q / 8)`, 8 warps, one head per warp. A warp returns early for an inactive head or a request
with one split. Otherwise each lane loads the first split's O slice, the split LSEs, reduces max and sum with
shuffles, lane 0 stores `lse`, each lane stores its splits' weights to `lse_scales[warp]`, `__syncwarp`, then every
lane accumulates every split's O slice (prefetching the next) and stores its bf16 output.

## Decomposition

### Main kernel

Every role but warp 7 keeps one task instance per CTA (item 0), re-entered per block and per request, because each
role holds memory across requests (the staging regions below); warp 7's instances are its lanes, which share no
bytes. Handoff ids are ring stages, at the source's `(stage, phase)`; per-request barriers use id 0 at
`(0, batch_epoch.phase)`. Launch loans of bytes several lanes read use one id per lane, or stay held (below).

For block `j` of request `[start, end)`, at stage `s`:
`first = j < start + 2` (first use of stage `s` in the request), `last = j + 2 >= end` (last use),
`final = j == end - 1`, `single = end - start == 1` (the other stage is unused in this request).

The aliases decide the route of each region across a request boundary:
- `R_Q` (K stage 0) is written by the next request's Q TMA. Within a request it circulates on the rings; after its
  last use the MMA task keeps it and gives it on the request's last `sv_done` commit, which `pv_drain` takes after
  the block loop (difference 2) and returns to the launch; the next request's `load_query` takes it.
- `R_O` pieces (K stage 1, raw O-parts) are written by WG0's epilogue. After their last use in a request they go to
  the MMA task (raw parts by `nope_ready`), which gives them all on the last `sv_done` to WG0. At the next request
  WG0 gives them on `last_store_done` to warp 5 (raw parts, K stage 1 NoPE) and warp 6 (K stage 1 RoPE). Warp 5 passes
  K stage 1 NoPE on its first `raw_ready` to the dequant warps.
- A ring handoff from the last use of a stage to its first use in the next request carries nothing; the V32 raw
  stage 1 tail [206816, 212992) is the only bytes that stay on a ring.
- In a request with one block, the unused stage's pieces are passed on as each producer's last give.

Links (Mbarrier unless stated): `last_store_done`, `q_tma`, `q_utccp`, `rope_ready`, `nope_ready`, `raw_ready`,
`raw_free`, `valid_ready`, `valid_free`, `qk_done`, `so_ready`, `sv_done`, and the launch. Named barriers 9-11
and `barrier.sync 12` stay native: the first three order threads of the WG0 task, the last is Residual (an
unaligned barrier reached from divergent lanes cannot be a `NamedBarrier` take, which is `bar.sync`).

| Task | Instance | Takes / gives |
|---|---|---|
| `load_query` | warp 4, per request | `R_Q` (W) and the Q boxes (R, kept) from the launch → Q TMAs → `q_tma` (target) |
| `copy_query` | warp 4, per request | Q TMEM from the launch; arms and takes `q_tma` (`R_Q`) → `tcgen05.cp` → `q_utccp` (commit): Q TMEM, `R_Q` |
| `qk_pv` | warp 4, one per CTA | per request: takes `q_utccp` (Q TMEM). Per block: `rope_ready`, `nope_ready` (K stage, pass-through pieces) → QK → `qk_done`: P, and O and S unless `j == start`, V32 RoPE of `s` unless `last`; `so_ready` (P, O, S) → PV → `sv_done`: K stage `s` (MODEL1 with RoPE) unless `last`; on `final` O, S, every `R_O` piece, `R_Q` and Q TMEM. P is taken from the launch once |
| `pv_drain` | warp 4, one per CTA | after each request's blocks: the last `sv_done` (`R_Q`, Q TMEM) → both to the launch |
| `gather_raw` | warp 5 lane 0, one per CTA | per request `q_utccp` (nothing), `last_store_done` (raw O-parts, K stage 1 NoPE); per block `valid_ready` (coordinates, R), `raw_free` (raw stage unless `first`; V32 tail), KV source rows (R, kept) → TMAs → `raw_ready` (target, tx): raw stage, on `j == start` K stage 1 NoPE and, if `single`, the other raw O-part; `valid_free` |
| `gather_rope` | warp 6 lane 0, one per CTA | per request `q_utccp` (`R_Q` RoPE), `last_store_done` (K stage 1 RoPE); per block `valid_ready`, V32 `qk_done` / MODEL1 `sv_done` (RoPE of `s` unless `first`), KV rows → TMAs → `rope_ready` (target, tx): RoPE of `s`, on `final` and `single` the other stage's RoPE; `valid_free` |
| `prepare_indices` | warp 7, per lane | per block its two index cells and scale bytes (R, from and back to the launch); `valid_free` → its coordinates, scale word and validity byte (W) → `valid_ready` |
| `dequantize` | warps 8-11, one per CTA | per request `q_utccp` (`R_Q` NoPE); per block `valid_ready` (scale rows, R), `raw_ready`, `sv_done` (K NoPE unless `first`) → stores → `nope_ready`: K NoPE of `s`, the raw O-part if `last`, on `final` and `single` the other stage's NoPE and raw O-part; `raw_free`: raw stage unless `last` (V32 tail always); `valid_free` |
| `softmax` | warps 0-3, one per CTA | first request: `R_O`, S/`p_exchange`, `rowwise_buf`, O rows from the launch. Per request: `wait_group.read` → `last_store_done` (`R_O` producer pieces). Per block: `valid_ready` (validity word), `qk_done` (P rows; O rows and S unless `j == start`) → `valid_free`, `so_ready` (P rows, O rows, S). Epilogue: `lse`/`lse_accum` cells from and back to the launch; last `sv_done` (O rows, S, `R_O` pieces) → staging → store boxes / `o_accum` rows (W, kept: the stores may still write at launch end) |

Checks of decomposition.md §1.3: every handoff is a source wait/arrive pair; ids are the ring stages the source
keeps; every region a reuse depends on is named on the boundary that orders it, including pieces the passing task
does not access (K stage 1 NoPE through warp 5, raw O-parts through the MMA task).

### Combine kernel

One task `combine` per warp (head), after the early returns and the PDL wait. Each lane takes from the launch, and
returns at the end, its splits' LSE cells and O slices (R) and its output slices and, lane 0, the head's LSE cell
(W). The warp's `lse_scales` row (W) and `attn_sink` cell (R) are one loan of the warp, kept to the end: every lane
reads every weight after the warp's last `__syncwarp`. `__syncwarp` stays native inside the task. The `num_splits`
reads before the early returns are Residual; with PDL they precede `griddepcontrol.wait` and `num_splits` is
declared launch-available (TIRx-harness tools/docs/megaverify/checker-design.md §3.17).

## Differences from the original

The links spell the source's waits, arrives and commits; the generated CUDA (both models, both kernels) otherwise
differs by an unused `phys` pointer (the byte view the permissions name), empty `if` blocks left by erased markers,
and two instructions in the main kernel. The combine kernel is unchanged.

1. **Fence before the deallocation's barrier** (defect of the original). Warp 0 deallocates Tensor Memory after the
   last request's `barrier.sync`; the other WG0 warps' last `tcgen05.ld` (the epilogue) were not fenced. Each WG0
   thread now issues `tcgen05.fence::before_thread_sync` at the end of each request's epilogue, before that barrier.
   PTX 9.7.17 (`.fence::*`): "A thread needs to fence all its accesses to the tensor memory that it wants to order
   with other accesses to the tensor memory from other threads." Same repair as the accepted prefill head64 port;
   MK does not require `tcgen05.fence::after_thread_sync` before the deallocation, so none is added.
2. **The MMA warp waits its last PV** (model gap, not a defect). The next request's Q TMA overwrites K stage 0, which
   the last PV of the stage read. The source orders them by WG0's wait of the last `sv_done` and the 384-thread
   `barrier.sync`, which MK cannot take as a link (Known gaps), so the MMA task's own history never observes the PV's
   completion. Warp 4 now waits the request's last `sv_done` phase after its block loop (`pv_drain`'s `mk.take` of `R_Q`,
   which the last commit gives); the phase has completed or completes with the same PV before WG0 reaches the barrier. One
   `mbarrier.try_wait` per request, in warp 4 only.
   Upstream Racecheck does not relay that completion through the barrier either: on the original it reports the pair
   on `v32_split_b4` ("an asynchronous access is not completed before the conflicting reuse": the PV's read of K
   stage 0, the next request's Q TMA). On the port it reports no such pair where it runs to the end (the large
   frontiers).

## Frontiers

The main kernel is persistent over the requests of its partition: the host builds the schedule
(`tile_scheduler_metadata`) from the SM count (`sms`) and the per-request lengths before the launch; a CTA keeps its
two-stage data ring and four-stage index ring across requests and meets its threads at the request barrier. CTAs of
one launch share nothing; a split request's partial results meet in the combine kernel (stream order; PDL at batch 2).
On the GPU every frontier runs its checker data (the CPU draws: lengths, indices, Q, KV and the schedule built from
them) through the checker's build of both kernels (`_kernel_pair`, global symbols renamed).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 the data ring (2 stages) and the index ring (4 stages) over nine blocks on one CTA; eleven on `v32_split_b4`'s first CTA | `v32_persistent_b3_t192`, `v32_split_b4`, `model1_extra_split` | small | `qk_done_no_p` (commit), `so_ready_no_s` (thread arrive), `rope_ready_no_rope` (TMA), `raw_free_no_stage`, `valid_free_no_word` (the rings' releases), `no_nope_proxy_fence` (proxy fence), `no_rescale_fence` (tcgen05 fence; Q scaled so that O rescales) |
| S1, S6 across requests: Q over K stage 0, the output staging over K stage 1 and the raw stages, the per-request barriers (three requests on one CTA) | `v32_persistent_b3_t192`, `model1_all_invalid`, `model1_extra_split` | small | `no_last_pv_wait` (change 2), `sv_done_no_staging` (commit), `last_store_done_no_staging` (thread arrive), `raw_ready_no_k1` (TMA at a request's first block) |
| S2 invalid indices, every index invalid (rows without a valid key), inactive partitions, one-block requests | `v32_pdl_invalid`, `model1_all_invalid`, `v32_pdl_inactive`, `v32_lengths_nosink` | small | none: no special case in the synchronization (validity is data; an inactive CTA skips the request loop) |
| S3 the request's last block and the deallocation; per-request top-k lengths (33, 46 tokens); first and last splits | every main frontier; `v32_lengths_split`, `v32_lengths_nosink`; `v32_split_b4` | small | `no_last_load_fence` (change 1) |
| S4 split requests: the combine after the main kernel (stream order), PDL's `griddepcontrol.wait` | `combine_v32_split`, `combine_pdl`, `combine_pdl_sink` | small | `combine_no_pdl_wait`, `combine_no_warp_sync` (the combine's `__syncwarp`) |
| S5 V32 and MODEL1; the extra cache (2- and 64-token pages, its per-request length); attention sink or not; PDL (batch 2); split (bulk copies to `o_accum`) or not (TMA stores) | `model1_extra_split`, `model1_pdl_xp64`, `v32_lengths_nosink`, `v32_pdl_invalid`, the others by their comments | small | the S1 controls on both models (`no_last_pv_wait`, `no_rescale_fence` on `model1_extra_split`) |
| S7 the benchmark's per-CTA work: about 512 blocks (the top-k 16384 rows) | `large_v32_b2_topk16384_sms1`, `large_model1_b2_topk16384_sms1` (one CTA, two requests of 256 blocks; est. 20 s each) | large | |
| pressure | `pressure_deepseek_v4_v32_b128_sq2_sk32768_topk2048_p64` (446 s recorded), `pressure_model1_b64_..._xtopk512_xp64` (45 s recorded as a large frontier), `pressure_model1_b256_..._xtopk1024_xp2_xtopklen` (est. 300 s) | pressure | |

Estimates from the recorded cost (about 0.04 s a block).

- `v32_persistent_b3` -> `v32_persistent_b3_t192` (top-k 192: three blocks a request): with two blocks a request one
  CTA walked six blocks, under the index ring's 2 x 4 + 1; requests now also start on stage 1.
- Replaced the large `large_model1_b64_xtopk512_sms148` (a benchmark row at its shape: moved to pressure) and
  `large_v32_b32_topk2048_sms148` (14 blocks a CTA; the V32 row at its shape is now a pressure frontier) by the two
  one-CTA frontiers with the top-k 16384 rows' per-CTA blocks. The top-k 16384 rows themselves (75776 blocks) stay
  GPU-only benchmark rows.
- `gpu_only`: every `CONFIGS` row is a benchmark row (`covering` chooses none).
- Controls 20 -> 14. Kept every repair's (changes 1-2) and the combine's. Removed by class: `no_so_ready_proxy_fence`
  (`no_nope_proxy_fence`: generic stores read by the MMA, per block), `nope_ready_no_stage`, `valid_ready_no_lane`
  (`so_ready_no_s`: a thread-arrived handoff per block), `q_utccp_no_q` (`sv_done_no_staging`: a commit-arrived
  handoff at the request boundary).
- Repair controls: one site each (changes 1, 2 have one site).

## Known gaps

- The per-request `barrier.sync 12, 384` is the source's unaligned spelling: elected lanes of warps 4-6 reach it
  from their roles, the others from the empty role. A `NamedBarrier` take is the aligned `bar.sync`, and the engine
  supports a divergent raw `barrier.sync` only outside tasks, so it stays Residual; difference 2 replaces the one
  ordering MK needs from it.
- Upstream checkers. Synccheck reports a deadlock on every frontier with more than one request in a CTA, on the
  original and on the marker-erased program, and Racecheck reports the same deadlock on the erased program (the
  barrier completes with 291 of 384 arrivals counted per thread: its count of the divergent `barrier.sync` disagrees
  with PTX's "marks warps' arrival at barrier"; the GPU runs every frontier). On the two large frontiers both run
  to the end: Synccheck is clean on both programs, Racecheck reports the original's proxy race and asks for review
  on the port (reads through the pool's aliases). On `combine_v32_split` both stop with "bar.warp.sync has no active
  lane" on both programs (warps that returned early). Recorded in `expected_verdicts`.
