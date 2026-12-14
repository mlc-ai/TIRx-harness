# MoE fp8 migration plan

## Pinned original

`original.py` is `tirx_kernels/agent_evolved/moe_fp8_blockscale_dsv3.py` of TIRx-kernels `d11cb9e`, named in its
header (this repository's main no longer has it), translated to the current tirx-lite API. The hash below is the
hash of the translated file.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "d11cb9e8657eaa8ae641e2d4f2819668bf7f6639"
source = "tirx_kernels/agent_evolved/moe_fp8_blockscale_dsv3.py (translated to tirx-lite device_entry/Tensor API)"
sha256 = "6028b5b9d43c96da31f31806795d54ec735a3de2c17143a1b6b03c054189ae8d"
```

The translation changes only the API spelling. In the parameter list, `gptr` became `Tensor`, and `TensorMap`
became `Ptr(TensorMap)`. `P` is a shared symbolic size. The launch is now `device_entry(LaunchConfig(cluster=(2,)),
KernelAttributes(min_blocks_per_sm=1))`. The other changes are:

- `cluster_cta_id("x")` replaces `cta_id_in_cluster`;
- `SwizzleMode` replaces the swizzle constants;
- the host encoder is called through `tvm_ffi`.

The CUDA instruction stream is the same as the old original's, apart from the name of the cluster-rank read.

## Decomposition

The decomposition is the one from before the API change, unchanged. The API changes are:

- `tile` became `task` and `boundary` became `link`;
- the link contracts moved to `mk.contracts`;
- the three Mbarrier links completed by `tcgen05.commit` declare `cta_group=2`, as the kernel's other tcgen05
  instructions do. The old toolchain inferred this group at trace time.

The CUDA instruction stream of the port is the same as the old port's.

The scale-factor copies (`tcgen05.cp`) are ordered before the next copy of the same columns only through the MMA
that reads them, which relies on the assumption that scale-factor reads pipeline like A reads
(`TIRx-harness tools/docs/megaverify/impl-contracts.md` G4).


No link gives and takes the same bytes in one instance: grid round 1 reaches every thread of `gemm_begin` through
the round's trailing CTA barrier inside that Task, after thread 0's take.

## Post-rebase checker audit

The standalone engine releases a give at its real release point. The old
accepted annotation gave every math warp the same full accumulator and scale
TMEM region, so the first warp to give `acc_free` released bytes that peer
warps were still loading. The migration partitions the accumulator into the
actual 32-row by 32-column warp fragments. For a half-width task, the same
warps carry the corresponding unused upper-half fragments; the scale columns
are partitioned by warp group and row. Their union is the original complete
TMEM payload, with no overlap between gives.

The exit Counter's word 3 is zero at every launch: the host zeros the first
launch and the elected last CTA resets it for the next launch. An initial
`completion="init"` give now declares that launch value explicitly. It emits
no device instruction and does not replace the source reset.

Erasing markers before and after these two annotation repairs is structurally
equal for 2-, 4-, and 148-CTA kernels. No source synchronization or GPU
instruction was added.

## Frontiers

Per cluster (a CTA pair, `num_ctas / 2` clusters): route, reorder and combine are whole-CTA phases separated by a
sense-reversing grid counter (rounds 0-2); the GEMM phase is persistent: the leader producer claims a global ticket
per record and publishes it into two record slots in both CTAs (`record`, `record_peer` with `st.async`;
`record_free`: 22 consumer arrivals on the leader), the producers fill 6 A/B sub-stages (`stage_full`: the
pair's TMA; `stage_free`: the MMA's commit), the aux warps 3 scale stages (`sfa_loaded`: bulk copy, task `sfa` issues it and `sfa_forward` takes the stage once it landed;
`scales_ready`: four arrivals on CTA 0; `scales_free`: commit), the MMA
one accumulator (`acc_full`: commit; `acc_free`: 16 math warps after `wait::ld` and tcgen05 fences). A GEMM-2 record
waits for its m-tile's 32 GEMM-1 arrivals on the `done` counter, then fences the global proxy; the last CTA resets
the counters after the exit counter. An m-tile is 44 records (16 GEMM-1, 28 GEMM-2); a valid row count of at most
128 is a half m-tile (64-row boxes per CTA), above 128 a full one. The routing logits of a frontier are drawn from
N(0, 1) with the case's seed (`numpy`); `routing = "hot"` sets local experts 0 and 1 to +8 and the other local
experts to -8, so every token selects experts 0 and 1. The GPU runs each frontier (and pressure case) with the same
logits (`gpu_inputs` overwrites the original's draws; any logits are a valid input).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 record slots (2), A/B sub-stages (6: 1344 K-block halves), scale stages (3), the accumulator (1): 44 records on one cluster | `t1_seed1_ctas2` (est. 7 s: 4.8 ms a K block, from `t16_ctas4`), `hot_t129_ctas2` | small | `no_record_free_wait`, `no_stage_free_wait`, `no_scales_free_wait`, `no_acc_free_wait`, `no_before_fence_at_acc_free`, `no_acc_load_wait` |
| S2 no local expert: the GEMM phase has only end records; combine zeroes every token | `t1_ctas2` | small | (the end records take the record controls' path) |
| S3 the m-tile's tail rows (1 of 256; 129 of 256), tokens past `T` in the last route chunk | every frontier | small | `no_stage_full_wait` |
| S4 the pair: `record_free`, `scales_ready` at the source's `.cta` scope (W-scope), `record_peer` at cluster scope (the source's `.release.cluster` arrive; its wait `.acquire.cluster`, the source's `.acquire.cta`), the pair's commits | `t1_seed1_ctas2` | small | `record_peer_cta_scope` |
| S4 grid counter rounds, the `done` counter across clusters, the exit counter and reset, the route's cluster barrier | `t1_seed1_ctas4` (est. 7 s), `t1_seed1_ctas2` | small | `no_grid_round1_wait`, `no_done_wait`, `no_exit_acquire` (change 3), `no_route_cluster_barrier` |
| S5 full m-tiles (128-row boxes, the GEMM-1 scale split off) | `hot_t129_ctas2` (est. 15-30 s) | small | `no_stage_full_wait` |
| S5 GEMM-1 epilogue (row maxima through a named barrier, generic `act` stores read by GEMM-2's TMA) | `t1_seed1_ctas2` | small | `no_amax_barrier`, `no_first_use_proxy_fence` (change 5) |
| S6 the ticket: every record on one cluster; over two clusters | `t1_seed1_ctas2`, `hot_t129_ctas2`; `t1_seed1_ctas4` | small | (the S1, S4 controls) |
| S7 benchmark per-cluster work: t32768 on 74 clusters is about 95 records a cluster, mostly full m-tiles | `hot_t129_ctas2` (88 records, full m-tiles) | small | |
| pressure | `pressure_t901_ctas148` (61 s unpinned: was the large frontier), `pressure_t14107_ctas148` (full m-tiles at the real shape; est. 120-400 s) | pressure | |
| completion of the MMA (`acc_full`), the weight scales' shared proxy fence | `t1_seed1_ctas2` | small | `no_acc_full_wait`, `no_sfb_proxy_fence` |

- Removed `t16_ctas4` (108 s) and `t129_ctas4` (204 s): over the small limit (17 and 31 half m-tiles on two
  clusters); `t1_seed1_ctas2`, `t1_seed1_ctas4` and `hot_t129_ctas2` take their situations with one or two m-tiles.
- Added `t1_seed1_ctas2`, `t1_seed1_ctas4` (seed 1: one local route, from the routing replicated in numpy) and
  `hot_t129_ctas2` (no frontier had a full m-tile).
- Moved `large_t901_ctas148` to pressure (a benchmark shape), added `pressure_t14107_ctas148`. The large tier is
  empty: one cluster's benchmark work (88 records) is a small frontier.
- `gpu_only`: none (`t7_correctness` takes the values of the bench row `t7`).
- Controls 4 -> 19, converted to the standard `faults` table (`fault_kernel` keeps the Mbarrier fence patch for
  `scales_ready_relaxed_without_fence`). Added `record_free_cta_scope` (the record_free defect had no control),
  `no_first_use_proxy_fence` (change 5), `no_exit_acquire` (change 3), the S4 counters and cluster barrier, the
  S1 waits of each ring, the completion waits, `no_acc_load_wait`, `no_amax_barrier`, `no_sfb_proxy_fence`.
- Change 4 (cluster scope of remote mbarriers) is undone: the source's `.cta` scope, accepted with a warning
  (W-scope). Repair controls: change 3 (exit election) `no_exit_acquire`;
  change 5 (first-use proxy fences) `no_first_use_proxy_fence` (it stands for the four roles' fences). Changes 1
  and 2 (the grid split, the counter resets as release stores) keep the source's instructions: no control.
- Not controlled (represented): `sfa_loaded` (bulk copy completion: `no_stage_full_wait`), the scale producer's
  `scales_free` (`no_scales_free_wait`), the done wait's global proxy fence (`no_first_use_proxy_fence`), the
  record's `warp_sync` before `record_free`, the CTA barriers of the grid rounds (`no_grid_round1_wait`), the
  closing cluster barrier, the Residual ticket atomics.

## Acceptance protocol

1. Verify the pinned source hash and the documented structural difference.
2. Check the frontiers of "## Frontiers" (MK; upstream racecheck and synccheck on the original and the marker-erased
   program), pressure last.
3. Run the controls of `faults`; each mutant must change the traced program and MK must report it.
4. GPU: every frontier, pressure case and benchmark row byte-identical to the pinned original.
5. Use KCoral on port 8901 only for GPU timing. Time `t1`, `t32`, `t62`,
   `t901`, and `t14107` on an exclusive 148-SM B200, ten rounds and 50 calls
   per measurement, with an original/original self control for every case.
