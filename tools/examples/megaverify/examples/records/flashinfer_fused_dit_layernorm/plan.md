# FlashInfer fused DIT LayerNorm migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the pinned source.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/norm/fused_dit_layernorm.py"
sha256 = "579e77429c14c4bd64ddc071955a82e6f9f728650af3bbdabef114826142432c"
```

The older accepted source under `examples/flashinfer_fused_dit_layernorm` has the same fixed 3072-channel
arithmetic, indexing, PTX operations, modes, and output formats. The pinned source changes the frontend tensor
annotations, conditionals, reinterpret calls, launch construction, backend propagation, and test/benchmark
plumbing. Its body is retained, with the old port's duplicate-scale-writer repair migrated to the current API.

## Computation and execution

One 384-thread CTA handles one source row and loops over `runtime_batch_size`. Each lane owns eight channels.
The prelude loads persistent bias/gamma/beta values and the optional input scale. For every batch item, the CTA
applies the selected `grgb`, `rss`, or `grss` gate/residual transform, writes the BF16 residual output, reduces
sum and sum-of-squares through 12 warps, broadcasts mean and inverse standard deviation, applies the selected
affine transform, and stores BF16, packed NVFP4, or packed MXFP8 output and scale bytes.

## Decomposition

`parameters(thread_item)` loads only the persistent per-thread parameter fragments. For each batch item,
`statistics(global_row)` owns the exact per-thread input/residual/gate fragments, residual output, and the one
eight-byte reduction fragment written by each warp leader. `reduce(global_row)` starts at the first source
`bar.sync 0`: it aggregates those 12 fragments into thread 0, recovers exclusive moment storage, and writes the
broadcast values. `normalize(thread_item)` starts at the second source `bar.sync 0`: it receives each warp
leader's scratch fragment back, receives one read share of the moments per thread, and owns the exact
scale/shift, output, and elected scale-byte fragments.

| Task | Item | Takes | Gives |
|---|---|---|---|
| `parameters` | `row * 384 + tid` | exact persistent parameter reads and optional input-scale read from launch | the same reads after their loads |
| `statistics` | `global_row` | exact per-thread row fragments, one scratch fragment per warp leader, and initial moment storage only for batch zero/thread zero | all holdings through the first CTA rendezvous |
| `reduce` | `global_row` | per-thread row fragments, all scratch fragments aggregated at thread zero, and moment write ownership through the first rendezvous | row fragments, scratch, and written moments through the second rendezvous |
| `normalize` | `global_row * 384 + tid` | per-thread row/scratch fragments and moment read shares through the second rendezvous; exact affine/output fragments from launch | ordinary fragments to launch; moment reads to the next first rendezvous or launch after the terminal batch |

| Boundary | Contract/resource | Giver → taker | Owned memory |
|---|---|---|---|
| launch | `mk.link()`, no instruction | launch ↔ all tasks | exact global fragments; terminal shared read shares |
| `cta_join`, even ID | `NamedBarrier(count=384, rendezvous=True, spelling="bar_sync")` | `statistics` plus the previous `normalize` → `reduce` | row fragments, 12 reduction pieces, and initial/recycled moments |
| `cta_join`, odd ID | the same source barrier, next physical generation | `reduce` → `normalize` | row fragments, scratch redistributed to its warp leaders, and moments split into read shares |

Both handoffs use the source's physical barrier name zero. Logical IDs are `2 * global_row` and
`2 * global_row + 1`, so every reuse observes its real hardware generation. A nonterminal `normalize` gives its
moment read share to the next even ID; those gives and the next `statistics` gives are committed by the same
first barrier, which the joint-rendezvous contract explicitly supports. Thread-local values remain in the same
source thread across tasks and need no memory handoff.

## Source synchronization classification

| Source construct | Classification |
|---|---|
| CTA/thread IDs, runtime batch loop, format/mode dispatch | control |
| parameter loads before the batch loop | `parameters` launch loan |
| warp shuffles | `statistics`-internal reduction |
| first `bar.sync 0` | even `cta_join`: scratch aggregation and previous-moment reclamation |
| second `bar.sync 0` | odd `cta_join`: scratch redistribution and moment publication |
| quantization max shuffles | `normalize`-internal scale-group reduction |
| global inputs, outputs, parameters, scratch, and moments | exact link or launch takes/gives |

Merging the three row phases would hide both real cross-warp handoffs. Splitting inside a phase would invent a
handoff not present in the source. Each task returns every permission it acquired.

## Frontiers

One CTA per row; the CTA loops over the batch, and every item reuses the two `bar.sync 0` generations and the
moment storage (`cta_join` ids `2 * global_row` and `+ 1`). Mode, residual, input scale and the auxiliary layouts
change which values are loaded, not the synchronization; the output format adds the scale-group shuffles and the
elected scale-byte writer.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 barrier generations and moment storage reused: 4 items per CTA | `grss_bf16_b4_aux2_bias1_check` (one CTA) | small | `missing_next_moments_give` (bar.sync), `missing_statistics_take` (launch) |
| S2 empty work | none: batch and rows are positive | | |
| S3 a single item (first is last: moments return to launch) | `grgb_bf16_single_check` | small | `missing_first_handoff_take` |
| S4 cross-CTA | none: CTAs share nothing | | |
| S5 output bf16 / nvfp4 (two-lane scale groups) / mxfp8 (four-lane groups) | `grgb_bf16_single_check` / `grgb_nvfp4_b2_check` / `rss_mxfp8_b2_check` | small | `restore_nvfp4_duplicate_writer` / `restore_mxfp8_duplicate_writer` (the repairs) |
| S6 schedule-dependent distribution | none: static grid, one row per CTA | | |
| S7 benchmark per-CTA work (four batch items) | `large_grgb_bf16_b4_r192` (est. 15 s) | large | |
| pressure | `pressure_grgb_bf16_b4_r1920` (four items per CTA on 1920 CTAs; est. 150 s), `pressure_grgb_nvfp4_b1_r768`, `pressure_rss_mxfp8_b1_r768` (the quantized formats' benchmark rows; est. 20 s each) | pressure | |

- Removed `grgb_bf16_persistent_inputscale_check`, `rss_bf16_noresidual_check`, `rss_nvfp4_noresidual_b2_check`,
  `grss_mxfp8_inputscale_b2_check`, `grss_nvfp4_b2_check`: value-only variants (mode, residual, input scale) of the
  kept formats and batch loop; `rss_mxfp8_padding_r129_check`: scale rows past a 128-row tile change only addresses.
  Their controls moved to `grss_bf16_b4_aux2_bias1_check`.
- Changed the large frontier `large_grgb_bf16_b1_r768` to `large_grgb_bf16_b4_r192`: the benchmark's b4 rows run
  four batch items per CTA; one item per CTA reused no barrier generation or moment slot.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, take every value of every parameter and every pair of
  values of `mode`, `output_format`, `has_residual`, `use_input_sf_scale`, `destination_passing`, `auxiliary_ndim`,
  `bias_ndim` at least once (`covering`), 11 configurations (was 39: the whole matrix less the frontiers).
- Controls 6 -> 5: added the first handoff's take (S3); removed `missing_first_handoff_give`,
  `missing_second_handoff_take` (`bar.sync` handoffs of the reused generations, represented by
  `missing_next_moments_give`). Warp shuffles are warp-internal and have no control; launch loans have no give
  control (the launch end returns every loan). The kernel has no PDL path.

## Differences, original defect, and known gaps

The pinned TIRx source and pinned FlashInfer commit
`f2e04400e330fb2debe0bf8730d9424a1d37927f` let every lane in each two-lane NVFP4 or four-lane MXFP8 scale
group store the same scale byte. The addresses overlap, so this is a write/write race even though the values are
identical. The port keeps the old minimal repair: only `tid % 2 == 0` stores NVFP4 scale bytes and only
`tid % 4 == 0` stores MXFP8 scale bytes. The group shuffle already gives every lane the same scale, no barrier
or extra work is added, and numerical output is unchanged.

Marker erasure restores both source `bar.sync 0` instructions. The terminal metadata choice between recycling
moment reads and returning them to launch leaves an empty `if/else` shell after marker erasure; it contains no
operation and emits no device instruction. Structural cases declare this metadata-only control difference, and
quantized cases additionally declare the elected-writer repair.

This kernel has no PDL path.

The source grid is `runtime_num_rows`. For cost only, `frontier.py` binds it to the equal static `num_rows`
required by NumSim's non-analysis floor. Checker and GPU kernels retain the dynamic source grid.
