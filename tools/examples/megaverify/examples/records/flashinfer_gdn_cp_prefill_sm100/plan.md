# FlashInfer SM100 chunk-parallel GDN prefill port plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/gdn_prefill/gdn_cp_prefill_sm100.py"
sha256 = "d50c0d3ce5deeaa611e95927a4fc79a4839b9d6d743a9a20b96f086e7a9e6461"
```

All device code is in this file; it imports only `tirx_kernels.tirx_lite` (the language) and, in host code,
`tirx_kernels.runner` and the FlashInfer oracle. No helper module is pinned.

The legacy port (since removed) annotated an older copy (0.1.2.post1) with the retired Tile API. The current
source differs from it only in API spelling and formatting; the legacy markers do not exist in the current API, so the
program is written anew from the current source. The legacy port's added fences and waits are the same sites as
changes 1-4 below (it found them without recording a defect).

`flashinfer_gdn_prefill_sm100` ports a different FlashInfer source (the persistent single-kernel prefill): the two
files share no code. The CP prefill kernel has the same twelve-warp role map and the same pipeline names, so its
decomposition, its repairs and its controls are followed where the code matches (cited below).

## Kernels

The entry (`get_kernel`) returns six kernels from five factories; `run_test`/`run_bench` launch four of them in order,
the fixup selected by `_specialization` from the SM count (148 on the B200, also the default without CUDA):

| Kernel | Grid, block | Item of a CTA | Roles |
|---|---|---|---|
| `t_precompute` | `(H * max_t_blocks, sequences)`, 4 warps | one 64-token block of one state head | warp 1 K TMA, warp 2 beta, all 4 warps KK, triangular inverse, T store |
| `mn_precompute` | `(H * max_cp_chunks, sequences)`, 12 warps | one CP chunk of one head, its 64-token blocks in order | CG0 0-3 (X, M), CG1 4-7 (Y, N), MMA-M 8, TMA 9, alpha 10, MMA-N 11 |
| `fixup_simt` (rows 4/2/1) | `sequences * H * 128/rows`, 4 warps | rows of one (sequence, head) state, its chunks in order | all 4 warps |
| `fixup_utcmma` (64 rows, 2 M stages; 128 rows, 1) | `sequences * H * 128/rows`, 8 warps | as above | compute 0-3, MMA 4, TMA 5, idle 6-7 |
| `prefill` | `(H * max_cp_chunks, sequences)`, 12 warps | one CP chunk of one head, its 64-token blocks (padded to even) | CG0 0-3, CG1 4-7, MMA0 8, TMA 9, MMA1 10, aux 11 |

No kernel is persistent: a CTA does one item. The chain is checked as one ordered launch sequence over one memory.

## Synchronization of the original and its decomposition

Task items: the CTA's item (`item = seq_idx * grid_x + bx`, or the T block, or the fixup CTA index) and, inside a
CTA, the 64-token block or chunk index the source loops over. Every link is one source barrier (`Mbarrier` on the
`txl.Pipeline`/`MBarrier`/`TMABar` object); ids are stages; takes stand at the source's `wait(stage, phase)`, gives at
its `arrive`/`arrive(tx_count=)`/commit. A ring's empty barrier gives its first cycle at init (`completion="init"`).
The commits inside the source's MMA helpers are the links' tcgen05 gives; the program calls copies of those helpers
without the trailing commit (same instructions). Named barriers between the threads of one task, `__syncwarp`,
shuffles, `mma.sync`, `ldmatrix`/`stmatrix`, bulk-group commit/wait in the issuing thread stay native. TMEM
allocation, the allocation barrier, its mailbox read, deallocation and the producers' and consumers' final drain
waits are Residual.

### T precompute

| Task | Threads | Takes | Gives |
|---|---|---|---|
| `load_k` | warp 1, elected | launch: K tile W, K box R | `k_ready` (target, 16384 B): K tile and box |
| `load_beta` | warp 2 | launch: beta tile W, beta rows R | `beta_ready` (32 arrivals): beta tile |
| `invert_t` | 4 warps | `k_ready` K tile R, `beta_ready` beta R, launch: inverse tile W, T block W | (kept to the launch's end) |

The six `__syncthreads` of KK, staging and the hierarchical inverse are internal to `invert_t`.

### Fixup SIMT

One task `fixup_rows` per CTA: its rows of the shared state, of the chunks' local states and fixed states, the
full transfer matrices, the seed (initial state or first local state), the gap slots and the final state, taken from
the launch. Its `__syncthreads` are internal.

### Fixup UTC

| Link | Giver -> taker | Memory |
|---|---|---|
| `m_full`/`m_empty` (`m_stages`) | `load_transfer` (target) -> `compose` -> (commit) | M stage (4 TMA boxes), transfer box |
| `n_full`/`n_empty` (1, 4 arrivals) | `load_local_state` (target) -> compute (lane 0 per warp) | N tile, local-state box |
| `ready_full` (128, TMEM) | compute -> `compose` | accumulator W, TF32 operand W -> R |
| `ready_empty` (commit) | `compose` -> compute | nothing (the operand returns with `done_full`) |
| `done_full` (commit, TMEM) | `compose` -> compute | accumulator, operand |
| `done_empty` (128) | compute -> `compose` | nothing (the accumulator goes with `ready_full`) |

Compute tasks: `seed_state` (initial state, or the first local state through `n_full`), `compose_chunk` per chunk,
`store_final_state`; each compute warp keeps its TMEM quadrant between them through the launch; a thread's fixed-state
rows likewise (the final store rewrites the last chunk's rows). MMA: `compose` per chunk. TMA: `load_local_state`,
`load_transfer` per chunk.

### M/N precompute

TMEM: M 0-127, N 128-255, Z scratch 256-319, M input 320-383, N input 384-447, X/Y 448-511.

| Link | Giver -> taker | Memory |
|---|---|---|
| `k`, `v`, `t` (3 stages) | `load_block` (target) -> MMA-M and MMA-N (K), CG1 (V), MMA-N (T); empties: 2 commits, 4 lane-0 arrives, 1 commit | stages, boxes |
| `alpha` (4, 32 / 256) | `scan_alpha` -> CG0 and CG1 | the three alpha planes |
| `m_init_full` (TMEM) | `initialize_m` -> `accept_m` | M |
| `n_init_full` | `initialize_n` -> `accept_n` | nothing (N stays with CG1 until `y_ready_full`) |
| `x_acc_full` (commit, TMEM) | `update_n` -> `transfer_block` | X/Y R |
| `x_ready` (2, 128 / 2 commits) | `transfer_block` -> both MMA warps | X stage; X/Y back to MMA-N |
| `m_input_full` (TMEM) | CG0 -> MMA-M | M, M input |
| `z_acc_full` (commit) / `z_acc_empty` (TMEM) | MMA-M -> CG0 -> MMA-M | Z scratch; M input back |
| `z_ready_full` (TMEM) | CG0 -> MMA-M | M input (holding Z) |
| `m_acc_full` (commit, TMEM) | MMA-M -> CG0 | M, M input |
| `n_input_full` (TMEM) | CG1 -> MMA-N | N input |
| `y_acc_full` (commit, TMEM) | MMA-N -> CG1 | X/Y R, N input |
| `y_ready_full` (TMEM) | CG1 -> MMA-N | N, N input, X/Y |
| `n_acc_full` (commit, TMEM) | MMA-N -> CG1 | N, N input |
| `m_init_empty`, `n_init_empty`, `x_acc_empty`, `m_input_empty`, `z_ready_empty`, `m_acc_empty`, `n_input_empty`, `y_acc_empty`, `y_ready_empty`, `n_acc_empty`, `done` | | nothing: each orders what a TMEM link above already hands over |

Tasks: CG0 `initialize_m`, `transfer_block` per block, `store_transfer`; CG1 `initialize_n`, `state_block` per
block, `store_local_state`; MMA-M `accept_m`, `update_m`; MMA-N `accept_n`, `update_n`; TMA `load_block`; alpha
`scan_alpha`. CG0 keeps M and M input, CG1 N and N input, MMA-M M (block 0), MMA-N X/Y between blocks (launch).

### Prefill

TMEM: state 0-127, Q*S 128-191, state input 192-255, QK stages 256-383, CG1 accumulator 384-447, VKS/NV 448-479,
decayed V 480-511.

| Link | Giver -> taker | Memory |
|---|---|---|
| `k` (3), `q` (2) | `load_k`/`load_q` (target) -> MMA0 and MMA1 (2 commits) | stages, rows |
| `v` (3), `t` (2) | `load_v` -> CG1 (lane-0 arrives), `load_t` -> CG0 (lane-0 arrives after `bar.sync 2`) | stages, rows / box |
| `gate` (5, 32 / 256) | `load_gate` -> CG0 (cumsumlog) and CG1 (both) | gate stage |
| `cg0` (2, commit / 128) | `form_qk` -> `transform_chunk` | QK accumulator stage (lanes 0-15 of each quarter) |
| `ainv` (3), `qk` (2) (128 / commit) | `transform_chunk` -> `update_chunk` | Ainv, QK stages |
| `state_input` (1) | CG1 -> MMA1 (K*S and Q*S) | state input |
| `cg1` (1, commit / 128) | MMA1 -> CG1, twice a chunk (K*S, then NV) | CG1 accumulator; VKS/NV back after NV |
| `qstate` (1, commit / 128) | MMA1 -> CG1, twice a chunk (Q*S, then QKV) | Q*S; VKS/NV back after QKV |
| `vks`, `nv`, `decay` (128) | CG1 -> MMA1 | VKS/NV, decayed V |
| `kv` (1) | MMA1's state update (commit) -> CG1; CG1 -> MMA1 (128) | state, decayed V back |
| `o` (2, 128 / 32) | CG1 -> `store_o` | output stage |

The first `kv_full` generation is CG1 thread 0's `tcgen05.commit` after the initial-state stores and `bar.sync 4`:
the seeded state stays with the threads that wrote it (through the launch) and that generation hands over nothing
(an empty commit publishes nothing; checker-design §3.4).

Descriptors: `prepare_descriptors` (TMA warp) and `prepare_output_descriptor` (aux) copy the launch's TensorMaps into
the CTA's workspace slots, rewrite them with `tensormap.replace` and release them; the elected lane that wrote them
acquires and issues every TMA (program order of that thread, as `flashinfer_gdn_prefill_sm100`). The load tasks
keep their slot (R) to the launch's end. Output rows stay with `store_o` (bulk store, `wait_group.read`).

Checks of decomposition.md §1.3: every task is a role's item; every link is one source barrier and every take/give
stands at the source's wait/arrive/commit; ids are stages.

## Differences from the original

The links spell the source's own waits (`mbarrier_wait`, the try-wait loop with the suspend hint), arrives
(`mbarrier.arrive.shared.b64`), `arrive.expect_tx` and elected commits. Changes 1-4 repair defects of the original
(PTX ISA 9.5); 5 is a port difference.

1. **TMEM fences and load waits** (as `cudnn_sm100_gdn_recompute_f16` changes 1-3, `flashinfer_gdn_prefill_sm100`
   defect 3). `tcgen05.fence::after_thread_sync` after every wait that observes a commit or another thread's
   `tcgen05.ld/st` (after the Tensor Memory takes); `tcgen05.fence::before_thread_sync`, preceded by `tcgen05.wait::ld` where
   the source has none, before every thread arrive that releases TMEM the thread loaded or stored. PTX ISA 9.5
   §9.7.18.6.4.2: "As tcgen05.ld is an asynchronous operation, the instruction tcgen05.fence::after_thread_sync is
   needed"; §9.7.18.6.4.4: "the producer threads that issue the asynchronous tcgen05 instructions must explicitly wait
   for the instructions' completion before synchronizing with the consumer threads".
2. **Fixup UTC N-tile release.** Every compute lane reads the N tile with `ld.shared`; lane 0 of each warp arrives
   `n_empty`, after which the TMA rewrites the tile through the async proxy. Repaired: `__syncwarp()` and
   `fence.proxy.async.shared::cta` before the lane-0 arrive (as recompute change 9 and gdn2 prefill change 4:
   §9.7.14.2 `bar.warp.sync` "also guarantee[s] memory ordering among threads participating in barrier";
   §9.7.9.26.2 "Accessing the same memory location across multiple proxies needs a cross-proxy fence").
3. **Tensor Memory deallocation.** Fixup UTC: warp 0 deallocates after its own loads while warps 1-3 may still load;
   repaired by `tcgen05.fence::before_thread_sync` and `bar.sync 2, 128` of the four compute warps (the source's own
   pattern in `mn_precompute`, `warpgroup_sync` before its deallocation). M/N and prefill: the last `tcgen05.ld`
   (the matrix stores, the prefill state drain) has no `tcgen05.wait::ld` before the deallocation's synchronization;
   repaired by `wait::ld; fence::before_thread_sync` (as `flashinfer_gdn_prefill_sm100` "terminal tensor-memory load").
   PTX ISA 9.5 §9.7.18.5: "Before attempting to deallocate Tensor Memory, it suffices to ensure that there are no
   concurrent Tensor Memory accesses"; §9.7.18.6.4.4 as in change 1.
4. **Proxy fences.** V stages read with `ldmatrix` and rewritten by TMA (M/N and prefill), with no proxy fence
   between. Repaired: `fence.proxy.async.shared::cta` before the lane-0 `v_empty` arrive (as
   `flashinfer_gdn_prefill_sm100` defects 1-2; §9.7.9.26.2).
5. **Port difference: the seeded state's first `kv_full`.** No instruction changes; see Prefill above.
6. **One fence after consecutive TMEM waits.** Where a role waits on two TMEM links in a row (MMA1: `cg1_empty` and
   `state_input_full`, `cg1_empty` and `vks`, `qstate_empty` and `nv`, `kv_empty` and `decay`; CG1: `kv_full` and
   `state_input_empty`; MMA-N: `x_ready_full` and `n_input_full`; MMA-M: `m_input_full` and `z_acc_empty`), one
   `tcgen05.fence::after_thread_sync` follows the last wait (§9.7.18.6.3: the fence orders later tcgen05 operations
   after every earlier synchronization of the thread).

## Frontiers

Each frontier is an entry configuration (`_CONFIG_FIELDS`; the fixup kernel and the CP chunk length as `_specialization`
selects them on 148 SMs, or the configuration's own `cp_chunk_len`). No kernel is persistent and the launches are
ordered, so a CTA's reuse is the loop over its item: the 64-token blocks of a CP chunk (M/N: K, V, T 3 stages, alpha
4; prefill: K, V 3, Q, T, QK 2, gate 5, Ainv 3, the one-stage TMEM rings) and the chunks of a fixup chain (UTC: M 2
stages at 64 rows, 1 at 128; N 1). `simt_rows2_gva_ring` gives an M/N and prefill CTA 12 blocks (2 x 5 + 1 for the
gate ring), `utc64_empty_gqa` a UTC 64 chain of 5 chunks, `utc128_gva_final` a UTC 128 chain of 3.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 M/N and prefill: every ring over a 12-block CP chunk | `simt_rows2_gva_ring` | small | `mn_m_input_no_fence` (change 1), `mn_v_no_proxy_fence`, `pre_v_no_proxy_fence` (change 4); `no_take_k_full` (TMA), `no_take_k_empty` (commit-freed stage), `no_take_v_empty` (thread-freed stage), `no_take_alpha_full`, `no_take_gate_full` (thread-filled stages), `no_take_m_input_full` (TMEM handed to the MMA), `no_give_k_full` (TMA arming), `no_give_k_empty` (commits), `no_give_v_empty` (arrivals); `pre_no_store_read_wait` (bulk `wait_group.read`) |
| S1 M/N and prefill per block (two blocks, one CTA each): the TMEM handoffs | `bf16_q1_k1_v1_s96_c128_tail_i64` | small | change 1 (`mn_y_ready_no_wait_ld`, `mn_x_acc_take_no_fence`, `mn_y_ready_take_no_fence`, `pre_cg1_empty_no_fence`, `pre_cg1_empty_no_wait_ld`, `pre_cg1_take_no_fence`, `pre_state_input_take_no_fence`); `no_take_x_acc_full`, `no_take_cg1_full` (commit into TMEM), `no_take_state_input_full` (TMEM handed to the MMA), `no_take_nv` (one-way signal); `mn_scale_no_store_wait` (wait::st), `mn_materialize_no_load_wait`, `pre_no_cg0_wait_ld` (wait::ld), `mn_materialize_no_proxy_fence`, `pre_no_ainv_publish_fence` (proxy fences) |
| S1 fixup chains: UTC M ring over 5 (64 rows) and 3 (128 rows) chunks; SIMT rows over a chain of 3 and 6 | `utc64_empty_gqa`, `utc128_gva_final`, `fp16_q4_k1_v1_s64+192_c64_initfinal_f32_i32` | small | `utc_ready_no_fence`, `utc_done_take_no_fence`, `utc_ready_take_no_fence` (change 1); `no_take_m_full` (TMA), `no_take_m_empty` (commit-freed), `no_take_n_empty` (thread-freed), `no_take_ready_full`, `no_take_done_full` (TMEM); `utc_no_store_wait` (wait::st), `simt_no_read_sync` (CTA barrier) |
| S1 T: one block a CTA (no reuse) | every frontier | small | `no_take_k_ready` (TMA), `no_take_beta_ready` (thread-filled), `t_no_staging_sync` (CTA barrier) |
| S2 empty sequences: invalid CTAs in every kernel, the UTC empty path, SIMT gap slots | `utc64_empty_gqa` (in the middle), `bf16_q1_k1_v1_s256+0_c128_final_f32_i64` (trailing) | small | `simt_gap_undeclared` |
| S3 tails (a 96-token chunk, 1-token chunks), the first block (M/N's initial M and N, the seeds), the last (the M/N stores, the drain, deallocation) | `bf16_q1_k1_v1_s96_c128_tail_i64`, `simt_rows2_gva_ring`, `fp16_q1_k1_v1_s2048_none_i32` | small | `prefill_box_short`, `mn_m_init_no_fence` (change 1), `simt_no_seed_sync`; change 3 (`utc_dealloc_no_join`, `utc_dealloc_no_fence`, `mn_store_no_wait_ld`, `mn_store_no_fence`, `pre_drain_no_wait_ld`), `mn_no_dealloc_sync`, `pre_no_dealloc_sync` |
| S4 cross-CTA | none inside a launch (a CTA's item is its own); the four launches are ordered and meet in global memory; prefill's descriptors are per CTA (tensormap release and acquire) | small | `pre_no_descriptor_release`, `pre_no_k_descriptor_acquire` |
| S5 fixup kernels (SIMT rows 1, 2, 4; UTC 64; UTC 128), state modes (none, initial, final, both; bf16, f16, f32), indexed states, GQA and GVA, both dtypes and `cu_seqlens` widths | the small frontiers by their comments | small | `utc_n_no_warp_sync`, `utc_n_no_proxy_fence` (change 2, UTC 128's N tile) |
| S6 schedule | none: no kernel is persistent; every item is its CTA's | | |
| S7 the benchmark rows' per-CTA work: 32-block CP chunks, a 32-chunk SIMT chain, UTC 64's 8-block chunks and 4-chunk chain | `large_cp2048_rows4`, `large_chain32_rows4`, `large_utc64_cp512` (23-61 s recorded) | large | |
| pressure | one benchmark row per fixup kernel at its real shape: `pressure_bf16_q1_k1_v4_s9999+65530_initfinal_bf16_i32` (SIMT, the largest grid; est. 420 s: `large_cp2048_rows4` x 18), `pressure_fp16_q16_k16_v16_s4096+4096_init_f16_i64` (UTC 64; est. 100 s), `pressure_fp16_q16_k16_v64_s192+64_initfinal_f16_i64` (UTC 128; est. 25 s) | pressure | |
| PDL | none: no `griddepcontrol` | | |

- Changed `simt_rows2_gva_ring` from an 8-block to a 12-block CP chunk (769 tokens, `cp_chunk_len` 768: the gate ring
  5 x 2 + 1), `utc64_empty_gqa` from chains of 2 and 3 to 2 and 5 (the third sequence 320 tokens: the UTC 64 M ring
  2 x 2 + 1), `utc128_gva_final` from a chain of 2 to 3 (129 tokens: the UTC 128 M ring 2 x 1 + 1). Same fixup kernels.
- Added `pressure` (was none).
- `gpu_only`: none; the original's three `CONFIGS` are frontiers (`covering` picks none).
- Controls 210 -> 57. Added `simt_gap_undeclared` (S2), `prefill_box_short` (S3). Removed the 11 controls MK accepts
  (Known gaps; a clean control shows no sensitivity). Removed by class the 136 link controls but 20 (above), each
  standing for the takes of its kernel and mechanism: UTC's `n_full` (`no_take_m_full`),
  `ready_empty`, `done_empty` (no memory: `no_take_m_empty`, `no_take_n_empty`); M/N and prefill's `v_full`, `t_full`,
  `q_full` (`no_take_k_full`), `t_empty`, `q_empty` (`no_take_k_empty`), `o_empty`, `alpha_empty`, `gate_empty`
  (`no_take_v_empty`); M/N's `m_acc_full`, `y_acc_full`, `n_acc_full`, `z_acc_full` (`no_take_x_acc_full`),
  `x_ready_full`, `z_ready_full`, `n_input_full`, `y_ready_full`, `z_acc_empty`, `m_init_full`, `n_init_full` and the
  empties that hand nothing (`no_take_m_input_full`); prefill's `qstate_full`, `kv_full`, `cg0_full`
  (`no_take_cg1_full`), `qstate_empty`, `kv_empty`, `cg0_empty`, `cg1_empty`, `state_input_empty`, `ainv_*`, `qk_*`,
  `o_full` (`no_take_state_input_full`, `no_take_gate_full`), `vks`, `decay` (`no_take_nv`); every other give
  (`no_give_k_full`: TMA, `no_give_k_empty`: commits, `no_give_v_empty`: arrivals). The original's own: T's other
  CTA barriers `t_no_diag_sync`, `t_no_16_sync`, `t_no_32_sync`, `t_inverse64_no_first_sync`,
  `t_inverse64_no_second_sync` (`t_no_staging_sync`), `simt_no_write_sync` (`simt_no_read_sync`),
  `mn_initialize_no_store_wait`, `mn_to_input_no_store_wait`, `mn_scratch_no_store_wait` (`mn_scale_no_store_wait`),
  `pre_no_qk_publish_fence`, `pre_no_o_publish_fence` (`pre_no_ainv_publish_fence`),
  `pre_no_output_descriptor_release` (`pre_no_descriptor_release`), `pre_no_output_descriptor_acquire`
  (`pre_no_k_descriptor_acquire`).
- Repair controls: one per (kernel, situation, mechanism) of each change. Change 1, a fence before a thread release:
  UTC `utc_ready_no_fence`, M/N's first block `mn_m_init_no_fence`, M/N per block `mn_m_input_no_fence` (for
  `mn_x_ready_no_fence`, `mn_z_acc_empty_no_fence`, `mn_n_input_no_fence`, `mn_y_ready_no_fence`), prefill
  `pre_cg1_empty_no_fence` (for `pre_state_input_no_fence`, `pre_kv_empty_no_fence`, `pre_vks_no_fence`,
  `pre_qstate_empty_no_fence`, `pre_nv_no_fence`, `pre_cg0_empty_no_fence`); the wait::ld before it: M/N
  `mn_y_ready_no_wait_ld` (for `mn_m_input_no_wait_ld`, `mn_z_acc_empty_no_wait_ld`), prefill
  `pre_cg1_empty_no_wait_ld` (for `pre_qstate_empty_no_wait_ld`); the fence after a commit's wait: UTC
  `utc_done_take_no_fence`, M/N `mn_x_acc_take_no_fence` (for `mn_m_acc_take_no_fence`, `mn_y_acc_take_no_fence`),
  prefill `pre_cg1_take_no_fence` (for `pre_cg0_take_no_fence`); after a thread release's wait: UTC
  `utc_ready_take_no_fence`, M/N `mn_y_ready_take_no_fence` (for `mn_z_acc_empty_take_no_fence`), prefill
  `pre_state_input_take_no_fence` (for `pre_decay_take_no_fence`). Change 2: `utc_n_no_warp_sync`,
  `utc_n_no_proxy_fence`. Change 3: all five. Change 4: M/N `mn_v_no_proxy_fence`, prefill
  `pre_v_no_proxy_fence`.
- Cost: the first benchmark row (one head, no state) at 2048, 4096 and 8192 tokens. Timed: the seven
  `BENCH_CONFIGS` as the four-launch chain.

## Known gaps

- **Upstream checkers, one launch at a time**: each launch on the chain's inputs (values do not change control flow).
- **Controls MK accepts.** Removing these is clean, because they order nothing that changes hands between threads in
  this decomposition: T's `fence.proxy.async` before the beta arrive and M/N's before the alpha arrive (both tiles are
  read through the generic proxy only); T's `__syncthreads` after KK (KK reads the K tile, the staging writes the
  inverse tile) and after the last inverse step (each warp reads back the rows it wrote); prefill's `bar.sync 2`
  before the lane-0 `t_empty` arrives (each warp releases its own collective `ldmatrix` reads), its `bar.sync 4` and
  the `tcgen05.wait::st` before it (the seeded state stays with the threads that wrote it); the M/N init handshakes'
  `m_init_empty`, `n_init_empty` and the `n_init_full` wait (single-phase, ordering nothing a TMEM link does not);
  in the original's helpers, `_fixup_acc_to_tf32`'s `tcgen05.wait::ld` and `wait::st` and `_mn_opt_process_y`'s
  `wait::st` (a later wait of the same warp completes the operation before any release).
  Removing T's `__syncthreads` after the barrier initialization is also clean: on this schedule no warp arrives
  before thread 0's `mbarrier.init`, so MK does not judge the initialization's visibility there.
