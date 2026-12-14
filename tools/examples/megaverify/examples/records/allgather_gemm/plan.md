# AllGather + GEMM port plan

## Pinned original

`original.py` is the source below, byte for byte. Its package `utils/` (`__init__.py`, `_baselines.py`,
`_model_shapes.py`, `_runtime.py`, `_specialize.py`, imported at module load) is copied unchanged from the same
revision.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "e4fde5bfa1f5ceee2c5c9f0e22f5a669fb09deec"
source = "tirx_kernels/gemm/allgather_gemm.py"
sha256 = "fb90b904ce118b0d56651cf9e74f109354a1c5b624ab076906491a98aedc3f49"
utils_init_sha256 = "51d9b37cce1f5ce37b9723f5398e8c919fd9c70547503422e234bb0c1156bea4"
utils_baselines_sha256 = "86ad3b78fb1b6d62373c917764ada3b0a476197fb7ead54c7938f42273238edc"
utils_model_shapes_sha256 = "105567a170e963a4c0ebc457b7dec8025854627af9cb0c9c143cd98e30e535a3"
utils_runtime_sha256 = "ceb982e07a10f18b6cccd6234760c424c116451de7267dc5e6e6139644cbf1f9"
utils_specialize_sha256 = "5f3586032314c6c8a3667b250267c7b36bff821a8328542607a9d0960d6d14b0"
```

An earlier port of the same kernel used the old marker API;
its decomposition and its defect are translated here. The GEMM's structure is that of `examples/gemm` (the same
2-CTA FP16 kernel family): its links and tasks are the precedent.

## Scope

One rank. The host all-gather (`runtime.disco.transfer_to_peers_all_gather` on the communication stream) is an
external producer: it writes the peers' rows of `ag_out` and sets their `semaphore` words. A frontier at
`world_size = 4` gives the kernel an initialized `ag_out` and semaphores already set, so the remote-A tasks read
gathered rows; `world_size = 1` runs only local tasks. The kernel's NVSHMEM call is `nvshmem_my_pe` (the checker's
`execution_context`).

## Kernel

A cluster of two CTAs computes one 512x256 output tile of `[A gathered] x B^T` (FP16 in and out, FP32 accumulate)
per task. 148 persistent CTAs dequeue tasks from a global queue: CTA 0's warp 11 lane 0 takes the next queue slot
(`atom.add`), waits the rank's semaphore for a remote-A task, publishes the task into CTA 0's `packed_buf` (cluster
store) and arrives `sch_pipe.full` in both CTAs; every thread of both CTAs reads it and arrives CTA 0's
`sch_pipe.empty` (768 arrivals). Per task:

- Warp 11 (both CTAs, elected lane) loads, per 64-wide K stage, its CTA's two 128-row A panels (from `A` for a
  local task, `ag_out` otherwise) and its 128-row B panel into a 4-slot ring; the copies complete on CTA 0's
  `ab_full` (`cta_group::2`), CTA 0 arms it with both CTAs' bytes. With K/64 not a multiple of 4 the last cycle
  is padded with no-op stages: CTA 0 arrives `ab_full` without bytes, CTA 1 only waits `ab_empty`.
- Warps 8 and 9 of CTA 0 (elected lane) each issue the 256x256 MMA of one A panel into TMEM columns
  `256 warp .. +256` of both CTAs, after `out_empty[warp]`; each stage is released by a commit to `ab_empty` of both
  CTAs (`cta_mask` 3), the accumulator by a commit to `out_full[warp]` of both CTAs.
- Warpgroup `wg` (warps 0-3, 4-7) of each CTA waits `out_full[wg]`, loads its CTA's 128 rows of slot `wg` in four
  64-column chunks, arrives CTA 0's `out_empty[wg]` after the last chunk's `wait::ld`, converts, stages each chunk
  in its 128x64 `D_smem` rows (warpgroup barriers around the stores, the elected thread's `wait_group 0` before
  the next chunk's stores) and TMA-stores it.

## Decomposition

| Task | Instance | Takes / gives |
|---|---|---|
| `load` | warp 11, elected lane, one instance a CTA | per task the task's source rows (`A` or `ag_out`, `B`) from the launch, kept (the copies read them after the issue); per loaded stage `ab_empty` -> its CTA's slot (A 256 rows, B 128 rows), the slot on `ab_full` (target; CTA 0 with both CTAs' bytes); per no-op stage `ab_empty` -> the slot (from the last cycle's MMA), kept, and a count-only give on `ab_full` (CTA 0; CTA 1: the repair below) |
| `mma` | warp 8 or 9 of CTA 0, elected lane, per (task, warp) | `out_empty[warp]` -> slot `warp` of both CTAs; per loaded stage `ab_full` -> its A panel and B of both CTAs (read), given on `ab_empty` (tcgen05); per no-op stage a count-only take and give; the slot on `out_full[warp]` (tcgen05) |
| `output` | warpgroup `wg` of a CTA, one instance a CTA (`flash_attention4_fp4`'s MMA) | the launch, once -> its `D_smem` rows; per task `out_full[wg]` -> its CTA's slot `wg`, the output box from the launch; the slot on `out_empty[wg]` after the last `wait::ld`; the box back to the launch after the last `wait_group 0` |

Handoff ids are the barrier index (the hardware generation tells reuses apart); `at=` repeats the source's index
and parity. The init gives are the slots (`ab_empty`) and the accumulators (`out_empty`) of both CTAs.

- An MMA warp takes only its A panel and a read of B; the two warps' commits return the whole slot (`examples/gemm`).
- No-op stages carry no slot (the legacy port's count-only credits): an MMA commit with no MMA since its take
  completes with the last tracked MMA, before the take, so it cannot return a slot. The slots of the padded stages
  (`PIPE_REMAIN_NUM .. 3`) start with the `load` instance (from the launch, not the init gives) and stay there
  across each task's no-op stages; the first full cycle of the next task takes nothing from `ab_empty` for them
  (the `held` rows: zero when `ks >= PIPE_REMAIN_NUM` in cycle 0). With K/64 a multiple of 4 none of this applies.
- The staging barriers (`warpgroup_sync`) and the store's `wait_group` stay inside the `output` instance.
- Residual: the prologue (barrier init, TMEM allocation, cluster barrier), the queue, the semaphore wait, the
  scheduler's publication and reads (`sch_pipe`, `packed_buf`), and the teardown (cluster barrier, deallocation),
  kept verbatim.

## Defect of the original

With K/64 not a multiple of 4, the no-op stages deadlock. There CTA 0's producer arrives `ab_full` without bytes
and the MMA commits to `ab_empty` of both CTAs, but CTA 1's producer contributes nothing to that `ab_full`
generation: its wait for the previous `ab_empty` generation is not ordered before the commit that completes the
next one. If it lags, both generations complete before its wait, whose parity then names the phase two back. PTX
9.7.15.16.19 (`mbarrier.test_wait` / `mbarrier.try_wait`): "The test_wait and try_wait operations are valid only
for: the current incomplete phase, ... the immediately preceding phase". On the GPU the wait then needs a
generation that needs CTA 1's own next copies: a deadlock. Every model shape has K/64 a multiple
of 4; the internal specializations (`load_specialized_module`) do not.

Repair (only when K/64 is not a multiple of 4): `ab_full` counts two arrivals, and CTA 1's producer arrives on
CTA 0's copy too: after its copies in a loaded stage (`arrive.expect_tx` of 0 bytes), after its `ab_empty` wait in a
no-op stage. The MMA's commit then follows both producers' waits. Shapes with K/64 a multiple of 4 compile to the
original's code. Control: `no_cta1_noop_arrival` (the source's arrivals), on `tp1_one_task_k448`: "asynchronous
completion on mbarrier ... (CTA 1's `ab_empty`) joins generation 1, but no wait that consumed generation 0 happens
before it: the program does not fix which generation this arrival joins". With one task and no full cycle
(`tp1_one_task_k64`) no slot is reused, and the control is clean there.

## Differences from the original

1. The repair above.
2. **`fence.mbarrier_init` before the cluster barrier** (the source fences after it). CTA 0's scheduler then
   arrives on CTA 1's `sch_pipe.full`. MegaVerify's M-init rule (design H4) requires the initializer's
   `fence.mbarrier_init.release.cluster` before the cluster barrier that publishes the initialization; the source
   is reported (`init_fence_after_cluster_barrier`). The PTX text does not call the source's order an error: the
   `mbarrier.test_wait` examples (9.7.15.16.19, Example 4) initialize, run `barrier.cluster.arrive` /
   `barrier.cluster.wait` (release / acquire by default) and arrive remotely with no `fence.mbarrier_init`.
   Decided (Dec 4): not a defect of the source; the M-init rule is stricter than PTX here. The port keeps the
   fence before the cluster barrier as a recorded deviation (no measurable cost); the control stays as a witness
   of the rule.
3. **A producer warpgroup barrier (`bar.sync 2, 128`) before each `setmaxnreg`.** The source executes `setmaxnreg`
   once per task in every warpgroup. PTX 9.7.21.5: "After executing a setmaxnreg instruction, all warps in the
   warpgroup must synchronize explicitly before executing subsequent setmaxnreg instructions." The epilogue
   warpgroups synchronize at the end of each task (`warpgroup_sync(wg)`); warps 8-11 do not. The legacy port's
   repair (`flash_attention4` restructured its roles instead). Control: `no_producer_warpgroup_sync`.
4. `tcgen05.fence::before_thread_sync` before each epilogue thread's `out_empty` arrival (PTX 9.7.18.6), as in
   `examples/gemm`. Control: `no_out_empty_fence` (W-tcgen).
5. The `out_empty` arrival is the link's `mapa.shared::cluster.u32` + `mbarrier.arrive.shared::cluster.b64`; the
   source maps the generic address (`mapa.shared::cluster.u64`) and arrives with `mbarrier.arrive.b64 _, [addr], 1`.
6. `get_kernel` specializes `program.py` under its own stem (`allgather_gemm_program`): the pinned helper keys a
   specialization by package and shape, and would return the original's module for the program.

On the model shapes (K/64 a multiple of 4) the CUDA differs from the source's only by 2-5: ptxas gives both 100
registers, no spills; 4104 SASS instructions against 4112 (`bench_tp1_qwen3_8b`).

## Frontiers

A frontier is an internal specialization (`frontier._specialized`: the source under the specialization
environment; `derive_config` accepts only model shapes). `sms` is the checker's SM count; `execution_context` gives
`nvshmem_my_pe` = 0.

| Frontier | Covers | Tier | Controls |
|---|---|---|---|
| `tp1_one_task_k64` | one loaded stage, three no-op stages, no full cycle | small | |
| `tp1_one_task_k256`, `tp1_four_tasks_k512` | full cycles only (the model shapes' code) | small | the ring, accumulator and store controls |
| `tp1_one_task_k448`, `tp1_four_tasks_k320` | full cycles, then loaded and no-op stages; four tasks on one cluster | small | `no_cta1_noop_arrival` |
| `tp4_rank0_k320`, `tp4_rank0_k256` | a local task, then three gathered (remote) tasks behind their semaphores | small | as above |
| `large_tp1_m1024_n512_k16384`, `large_tp4_m2048_n1024_k4096` | the model shapes' K depths, four tasks on one cluster | large | |
| `pressure_tp4_m8192_n24576_k4096_sms148` | qwen3_8b at TP4: 384 tasks on 74 clusters | pressure | |

Cost: series `k` (K 1024, 2048, 4096, one task) and `tasks` (4, 8, 16 tasks, K 512), on one cluster.

## Known gaps

- The host all-gather and the peers are not modeled (one rank; `ag_out` and the semaphores are inputs).
- GPU runs are local (B200, one GPU): KCoral has no NVSHMEM to link the kernel's `nvshmem_my_pe`, and the local
  precompile for it links through the CUDA driver, which needs a device.
- Open: twice a whole `gpu --local` run (all 13 cases in one worker process) stopped making progress during timing
  with the GPU busy; once it completed. One case per process (`timeout 180`) never stopped, nor did 20000 direct
  launches per case of either kernel. Which kernel spins in the whole run is not known.
- On the GPU NVSHMEM is not initialized: `nvshmem_my_pe` reads the device state's zero, PE 0, the rank every GPU
  case runs as. TP4 rows run one rank's GEMM with the gathered rows and semaphores given, without the all-gather.
