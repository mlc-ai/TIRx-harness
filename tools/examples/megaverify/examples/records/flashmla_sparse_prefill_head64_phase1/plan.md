# FlashMLA sparse prefill head64 phase-1 migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashmla/sparse_prefill_head64_phase1.py"
sha256 = "a07218eac15bc48c6842674f32644b8151df8baccd458b9649f752126f133e65"
```

## Kernel

One CTA per query (64 heads), 12 warps, over the query's top-k keys in 64-key blocks. D_QK is 512 or 576 (with
RoPE), D_V 512.
- Warp 0 TMA-loads the query's Q NoPE and Q RoPE (`qn_full`, `qr_full`).
- Warp 8 copies them into TMEM with `tcgen05.cp` (`qn_copied`, `qr_copied`, by commit). It then runs the block
  loop: QK NoPE and RoPE MMAs into the P columns (`p_full`, and `kr_empty` for the RoPE stage, by commit), and,
  once softmax published S, the PV MMA into O (`pv_done`, by commit).
- Warps 4-7 gather each block's K NoPE rows with `tile::gather4` TMA into a three-stage ring. Each warp gathers
  16 rows into both column halves. The source's MMA warp arms each half's barrier (`kn_full[0]`, `kn_full[1]`) with
  `arrive.expect_tx` and waits for it; the port's warp 4 arms them (change 4). A block whose rows are all invalid skips the copies and completes the bytes
  with `mbarrier.complete_tx`.
- Warps 10-11 load the block's K RoPE rows with `cp.async` into one stage (`kr_full`, by `cp.async.mbarrier.arrive`).
- Warp 9 packs the block's valid-row mask into a three-stage ring (`valid_full`, `valid_empty`).
- Warps 0-3 run softmax on P (`p_empty` back to the MMA warp), write S to shared memory and rescale O (`so_full`).
  After the last block they normalize O, stage it over the front of the K arena, and TMA-store it to global
  memory. They also store the max-logit and log-sum-exp rows.

Aliases: Q NoPE is K NoPE stage two (filled only after `qn_copied`); Q RoPE is S; the output staging is K stage
zero. TMEM: O columns 0-255, Q NoPE 256-383, Q RoPE 384-399, P 400-463, of a 512-column allocation.

## Decomposition

| Task | Instance | Takes / gives |
|---|---|---|
| `query-tma` | warp 0, per query | Q boxes from the launch → `qr_full`, `qn_full` (target) |
| `copy-q-nope`, `copy-q-rope`, `finish-q-rope-copy` | warp 8, per query | `qr_full`/`qn_full` → Q → `tcgen05.cp` → `qr_copied`, `qn_copied` (commit), with Q's shared bytes |
| `k_load` | warps 4-7, one per CTA | per block `pv_done` (init for stages 0-1; stage two after `qn_copied`) → the warp's 16 rows of each half; the rows' boxes from the launch → `kn_full[0]`, `kn_full[1]` (target) |
| `load-k-rope` | warps 10-11, per block | `kr_empty` → the RoPE stage → `kr_full` (cp.async) |
| `valid-mask-block` | warp 9, per block | `valid_empty` → the lane's mask word → `valid_full` |
| `gather_qk_pv` | warp 8, one per CTA | per block `kn_full` halves, `kr_full`, `p_empty` → QK → `p_full`, `kr_empty`; `so_full` → PV → `pv_done` with the K stage, S and O |
| `softmax` | warps 0-3, one per CTA | per block `p_full`, `valid_full` → `p_empty`, `valid_empty`, `so_full`; the final `pv_done` → the staging over K stage zero; the output rows from the launch, returned after the stores |

Inside `softmax`, the warp pairs' P exchange and the row maximum and sum exchanges are the source's named barriers,
checked by happens-before (one instance: no link gives and takes there).

Each handoff id is the block index `k`; ring positions are `(k mod 3, parity)`. A target give claims the issuing
thread's earlier payloads that write the bytes it gives: each loader gives both halves after all its copies.

## Differences from the original

The links spell the source's waits, arrives and commits. The generated CUDA also declares two unused pointers (the
physical views of the K arena and the output staging). Three changes:
1. **K RoPE proxy crossings.** The RoPE stage is written by `cp.async` (generic proxy) and read by `tcgen05.mma`
   (async proxy), every block. The MMA warp now issues `fence.proxy.async` after its `kr_full` wait, before the
   MMAs. PTX 9.7.9.26.2: "Accessing the same memory location across multiple proxies needs a cross-proxy fence."
2. **Output stores.** The original issues the eight TMA stores without a bulk async-group and exits. Each store now
   commits a group, and warps 0 and 1 wait for all of them (`cp.async.bulk.wait_group 0`) before the output
   returns to the launch. PTX states no requirement for the issuing thread to wait before exit; the checker
   requires the writes to complete before the launch observes the output.
3. **Tensor Memory deallocation.** Warp 0 deallocates after the last epilogue barrier, but the four warps' last
   `tcgen05.ld` were not fenced. Each thread now issues `tcgen05.fence::before_thread_sync` after its last load,
   before that barrier. Warp 0 issues `tcgen05.fence::after_thread_sync` before `tcgen05.dealloc`. PTX
   9.7.17 (`.fence::*`): "A thread needs to fence all its accesses to the tensor memory that it wants to order with
   other accesses to the tensor memory from other threads."
4. **The K NoPE halves armed by the loader** (port difference). The source's MMA warp executes each half's
   `mbarrier.arrive.expect_tx` and then waits on it; an arrival and its wait in one Tile occurrence are a give and its
   take there (decomposition.md §1.3), and the MMAs still in flight at that point keep the MMA's memory from crossing
   a cut. Warp 4 (the first loader warp) arms both halves, with the block's whole byte count, after its stage wait and
   before its copies; the MMA only waits. Same arrival count (one) and bytes; the other warps' `complete_tx` may land
   before the arm, as before.

## Frontiers

One CTA a query, not persistent: a CTA walks its query's top-k blocks (eight at the benchmark's top-k 512) through
the three-stage K NoPE and mask rings, the one-stage RoPE stage and the P columns. CTAs share nothing.
On the GPU every frontier runs its checker data (Q, KV, indices, sink, lengths).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 the three-stage rings over eight blocks (each stage three times), the RoPE stage and P eight times | `dqk576_rope_topk512`, `dqk512_sink_topk512` | small | `no_k_stage_wait` (commit), `no_kn_full_take` (TMA), `no_kr_full_take` (cp.async arrive), `no_valid_empty_take` (thread arrive), `row_max_after_exchange` (named barrier), `no_rope_mma_fence` (change 1), `no_part0_give` (a loader's target give) |
| S2 a block whose rows are all invalid (the loaders' `complete_tx`); invalid indices; a top-k length of zero | `dqk576_skip_last_block`; `dqk576_topk_length_invalid` | small | `skip_whole_half_take`, `skip_rows_released` (a skipping warp's rows stay with the MMA warp) |
| S3 the last block, the epilogue (staging over K stage zero, TMA stores, max-logit and LSE rows), the deallocation; per-query top-k lengths | every frontier; `dqk576_topk_length_invalid` | small | `no_output_wait` (change 2, bulk `wait_group`), `no_dealloc_fence` (change 3), `no_max_logit` |
| S4 cross-CTA | none: one CTA a query, no shared state | unreachable | |
| S5 D_QK 576 (the RoPE stage and its loaders) and 512; attention sink; per-query top-k length | `dqk576_rope_topk512`, `dqk512_sink_topk512`, `dqk576_topk_length_invalid` | small | the RoPE controls on D_QK 576 |
| S6 schedule | none: a CTA's query is its launch index | unreachable | |
| S7 the benchmark's per-CTA work (eight blocks) | the two `_topk512` frontiers | small | |
| pressure | `pressure_dqk576_hq64_s4096_kv8192_topk512`, `pressure_dqk512_hq64_s4096_kv8192_topk512` (4096 CTAs; est. 750 s each from the recorded 64-query frontier, 12 s) | pressure | |
| PDL | none: no `griddepcontrol` | | |

- `dqk576_rope` -> `dqk576_rope_topk512`, `dqk512_sink` -> `dqk512_sink_topk512`: top-k 256 (four blocks) reused a
  three-stage ring's first stage once; 512 is the benchmark's per-CTA work.
- Removed the large `large_sq64_kv8192_topk512` (64 CTAs of the small frontiers' eight blocks, no shared state);
  added the two benchmark rows as pressure frontiers.
- `gpu_only`: every `CONFIGS` row is a benchmark row (`covering` chooses none).
- Controls 6 -> 10. Kept every repair's (changes 1-3; one site each). Added the sentinels `no_k_stage_wait`,
  `no_kn_full_take`, `no_kr_full_take`, `no_valid_empty_take`, `row_max_after_exchange`.
- Repair controls: change 1 `no_rope_mma_fence`; change 2 `no_output_wait`; change 3 `no_dealloc_fence`.
