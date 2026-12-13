# FlashInfer LayerNorm migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the pinned source.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/norm/layernorm.py"
sha256 = "435327e9a2cbcfbfa9c061b69ccce8079292fa4a308d339226bd4dfaaf652a09"
```

The accepted source in `examples/flashinfer_layernorm` predates the pinned frontend API. Normalizing its kernel
declaration, scalar/type spellings, and backend-config propagation gives the pinned body with the same arithmetic,
indexing, PTX operations, and statement order. The existing two-task decomposition is migrated onto that body.

## Decomposition

One CTA processes one source row. `statistics(row_raw)` loads that row's input fragments, computes mean and
variance through the source warp/CTA reductions, and produces each thread's local `diff` fragments and `rstd`.
Its final source `bar.sync 0` closes the CTA-wide phase. `affine(row_raw)` loads the same threads' gamma and beta
fragments, applies the affine transform to the retained local values, and stores their output fragments.

| Task | Item | Takes | Gives |
|---|---|---|---|
| `statistics` | source CTA/row `row_raw` | each source thread's exact input fragments; the row's complete shared reduction scratch | every input fragment to launch by source-thread item; the shared scratch collectively after the closing barrier |
| `affine` | source CTA/row `row_raw` | each source thread's exact gamma, beta, and output fragments | the same fragments to launch after that thread's last load/store |

| Boundary | Contract/resource | Giver → taker | Owned memory |
|---|---|---|---|
| launch | `mk.link()`, no instruction | launch ↔ both tasks | exact per-thread global fragments and, for multi-warp rows, the row's shared scratch |

`thread_item = row_raw * threads + tid` keeps independent launcher loans for every source thread. The shared
reduction scratch is intentionally a row-wide collective loan because multiple warps write and read it around the
source barriers. `diff` and `rstd` are thread-local registers retained by the same source thread across the task
boundary; they are not shared-memory handoffs.

## Source synchronization classification

| Source construct | Classification |
|---|---|
| row/thread IDs, vector/stride calculations, dispatch constants | control code |
| PDL wait and launch-dependents | residual launch scheduling |
| warp shuffles | task-internal statistics reduction |
| first and second `bar.sync 0` in multi-warp rows | task-internal sum and variance reductions |
| final `bar.sync 0` | closes `statistics` before the CTA enters `affine` |
| input, affine parameters, output, and shared scratch | exact launch takes/gives |

Merging the tasks would erase the source's closing CTA boundary. Splitting either phase would invent a memory
handoff absent from the source. Every shared byte remains inside `statistics`; all launch loans are returned only
after their source accesses.

## Frontiers

One CTA per row; no cluster, no ring, no `cp.async`. Vector width, thread count and values per thread change values
and fragment shapes, not the synchronization; one warp or several decides whether the reductions use shared
partials and `bar.sync`.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: one row per CTA | | |
| S2 empty work | none: the grid is M | | |
| S3 columns past H | `strided_tail_check` (H 500, 512 columns) | small | `store_past_columns`, `missing_affine_take` |
| S4 cross-CTA | none: CTAs share nothing | | |
| S5 one warp (shuffles only) / several warps (shared partials, two block barriers, the closing barrier) | `one_warp_full_check` / `strided_tail_check` | small | `no_mean_reduce_bar_sync`, `missing_statistics_close_barrier`, `missing_statistics_take` |
| S5 PDL | `one_warp_full_check_pdl` | small | `missing_pdl_wait` |
| S6 schedule-dependent distribution | none: static grid | | |
| S7 benchmark per-CTA work | `large_bf16_m128_h128_xc_yc_pdl0_eps1e6` (one warp), `large_bf16_m128_h16384_xc_yc_pdl0_eps1e6` (32 warps, two vector blocks); the heaviest benchmark rows at their real shape | large | |
| pressure | none: the large frontiers are the heaviest benchmark rows at their real shape (M 128 is the largest grid), each under 6 s | | |
| Thor vector affine | none: sm_110a only | unreachable | |

- Removed `one_warp_vec8_tail_check` and its PDL twin, `vec2_tail_check`, `vec1_tail_check`, `multiwarp_full_check`,
  `vec1_two_blocks_check`, `max_hidden_check`: value-only variants (vector widths 1 / 2 / 8, 2 to 32 warps, two
  vector blocks, the mixed bf16 sum) of the one-warp and several-warp synchronization; columns past H are
  `strided_tail_check`'s. Their controls moved to `strided_tail_check` and `one_warp_full_check_pdl`.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, take every value of every parameter and every pair of
  values of both layouts, `enable_pdl` at least once (`covering`), 9 configurations (was 20: the whole matrix less the
  frontiers).
- Controls 4 -> 6: added a block-reduction `bar.sync` and the column store guard. Not added: the variance
  reduction's `bar.sync` (`no_mean_reduce_bar_sync`). `launch_dependents` has no control (removing it only delays
  the dependent launch); launch loans have no give control (the launch end returns every loan).

## Differences and known gaps

Marker erasure is structurally equal to the pinned original for every accepted structural case. The decomposition
adds no instruction and contains no repair of the original.

The `enable_pdl=True` specialization launches with programmatic stream serialization; MK checks it for this
kernel alone (TIRx-harness tools/docs/megaverify/checker-design.md §3.17). Every thread executes `griddepcontrol.wait` before its first global access, so
nothing is declared launch-available. One small frontier, a structural case and the `missing_pdl_wait` control
cover it; the GPU matrices cover both specializations; cost series stay `enable_pdl=False`.

The source launch extent is `cast(runtime_M, int32)`. NumSim's analysis-capable checker supports it, but the
non-analysis cost floor requires a constant extent. For `COST_CASES` only, `frontier.py` binds the launch to the
equivalent constant `M`; every cost input passes `runtime_M == M`, and the device body and runtime argument remain
unchanged.
