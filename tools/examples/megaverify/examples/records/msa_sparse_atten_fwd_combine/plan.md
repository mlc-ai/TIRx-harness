# MSA sparse-attention forward combine migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/msa/sparse_atten_fwd_combine.py"
sha256 = "647042d30555be20327f3cb6da3171b214c721db8379e940e17baac88d3cdbf3"
```

## Kernel

The second kernel of MSA's sparse forward: one CTA of 256 threads per (row tile of 64 flattened query-head rows,
128-column block of the head dimension, batch) merges each row's per-split log-sum-exps and rescales and sums the
split outputs, which the forward kernel wrote in a permuted column order, through a cp.async ring of partial tiles
and CTA barriers, and un-permutes the columns through shared memory before its 128-bit output stores.

It always launches with programmatic stream serialization (the source's `use_pdl=True` call sites): each thread
first reads the batch's varlen bounds (`cu_seqlens`, or `seqused_q`), and a CTA with rows then executes
`griddepcontrol.wait` before it reads anything the forward wrote.

## Decomposition

| Task | Instance | Takes |
|---|---|---|
| `combine` | one per CTA | from the launch: the batch's bounds, the partials, split counts and optional temperature and output scale (R), the CTA's shared buffers (W), then each thread's output fragments and LSE cells (W) |

The cp.async ring, its waits and the CTA barriers stay inside the Task. The varlen bounds are declared
launch-available (`mk.launch_available`): no grid of the stream writes them, so the threads may read them before
their `griddepcontrol.wait`. MK checks the launch for this kernel alone (TIRx-harness tools/docs/megaverify/checker-design.md §3.17) and reports that as a
warning; whether the forward grid leaves the bounds unwritten is assumed, not checked.

## Differences from the original

None: the marker-erased program equals the original.

## Frontiers

The kernel is not persistent: a CTA owns one tile of 64 rows and one column block. Its threads stage the LSEs
(cp.async, `bar.sync 0` before the transposed reads), publish the scales (`bar.sync 0`), then each thread walks its
rows' live splits through a two-stage cp.async ring of its own copies (`wait_group 1`, no barrier), and the CTA
un-permutes the columns through `sO_perm` (`bar.sync 0` on each side). Before the partials it waits for the forward
grid (`griddepcontrol.wait`); the varlen bounds are read before the wait.
The GPU runs each frontier's checker inputs (batch lengths `seqlens`, split counts, partials).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 the partial ring: up to 32 splits on two stages (topk 4, 8, 32) | `fp32_topk32`, `fp16_temperature` | small | `ring_wait_one_short` (cp.async wait_group) |
| S2 rows without a live split (degree 0: zero-trip loop), `-inf` LSEs, rows past the batch | every frontier (random degrees from 0) | small | none: the zero-trip loop and the guards change values only |
| S3 a partial row tile (every frontier), the output fragments of the last rows | every frontier; `bf16_output_scale` | small | `short_out`, `no_perm_barrier` (bar.sync) |
| S4 cross-CTA | none: the CTAs share nothing | | |
| S5 partial dtype (FP32, FP16, BF16, FP8: the fake-column map and staging widths), temperature (a second reduction), output scale, `seqused` (the bounds' source), multiple batches | one frontier each | small | `undeclared_varlen` (`seqused`) |
| S6 schedule-dependent distribution | none: a CTA per tile, static | | |
| S7 the benchmark's per-CTA work (topk 16, 64 rows) | the small frontiers (topk up to 32) | small | |
| PDL: the forward grid's partials | every frontier | small | `no_pdl_wait`, `undeclared_varlen` |
| pressure | `pressure_ring_tenth_qh16_t16` (the former large frontier, 50 s recorded), `pressure_fp8p_s16384_qh8_t8` (4096 CTAs; est. 100 s), `pressure_scale_bf16p_temp_s16384_qh4_t16` (2048 CTAs; est. 80 s) | pressure | |

Estimates from the cost cases (about 0.025 s a CTA at topk 8).

- `large_qh16_t16` -> pressure `pressure_ring_tenth_qh16_t16`: its CTAs' work is the small frontiers' (not
  persistent); added the FP8 and the BF16-temperature-scale benchmark rows at their shape. The ring row at its length
  needs 6.4 GB of FP32 partials.
- `gpu_only`: `covering` over `CONFIGS`, pairs over partial dtype, temperature and `seqused`: `corr_fp16p_s4096_qh8_t8`,
  `corr_seqused_s4096_qh4_t16`, `corr_topk32_s2048_qh16_t32`, `corr_tiny_b2_s512_qh1_t4`.
- Controls 4 -> 5: added `ring_wait_one_short` (S1). No repair, no defect.
- Cost: 256, 512, 1024 queries at four heads, topk 8.
