# RMSNorm migration plan

## Pinned original

This migration starts from the following pinned `tirx-kernels` original.
`original.py` is a byte-for-byte source snapshot.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/norm/rmsnorm.py"
sha256 = "348838176a32ca80d39c20c87133c5b1ccdf5f45c45333c22a4861a02358d4ca"
```

The accepted decomposition in `examples/rmsnorm/plan.md` is the reference: this
is a migration to the standalone TIRx API and the task/link terminology, not a
new decomposition.

## Review of the new original

The upstream change is an API migration. The kernel's algorithm and schedule are
unchanged:

- 152 persistent CTAs still process rows `bx, bx + 152, ...`.
- Each thread still handles eight fp16 values per step in both passes.
- `x_smem[hidden_size]` and `sum_sq_smem[bdy]` have the same shapes and uses.
- The same shuffle reduction and two `bar.sync 0` operations produce and publish
  the sum of squares; the same `bar.sync 1` protects scratch reuse across rows.
- Raw load/store, packed multiply, conversion operations, predicates, and their
  lexical order are unchanged.

The source-facing changes that the migrated program must retain are:

| Old source API | Pinned original API | Migration consequence |
|---|---|---|
| decorator launch arguments | `txl.device_entry(LaunchConfig(...))` | preserve the new entry statement |
| `txl.gptr[...]` parameters | `txl.Tensor(..., dtype)` parameters | construct permissions from current Tensor views |
| `While` / `If` / `Then` / `Else` | `while_` / `if_` / `then_` / `else_` | use the new control API verbatim |
| old cast/reinterpret signatures | value-first `cast` and `reinterpret` | use the new signatures verbatim |
| no backend parameter | `backend_config` propagated through compile/run | preserve propagation in both files |

## Inherited task and link plan

There are two tasks for each dynamic `row`, both executed by the whole CTA. All
handoffs use `launch = mk.link()`; RMSNorm has no device link and therefore uses
no member of the link contract library.

| Task | Takes from launch | Work retained from original | Gives to launch |
|---|---|---|---|
| `stats(row)` | `W(x_smem)`, `W(sum_sq_smem)`, `R(inp[row])` | load/convert input, stage fp32 values, reduce squares through the second `bar.sync 0` | the same permissions |
| `normalize(row)` | `W(x_smem)`, `W(sum_sq_smem)`, `R(wgt)`, `W(out[row])` | read total, normalize, weight, store output, then `bar.sync 1` | the same permissions |

The boundary after the second `bar.sync 0` remains meaningful: warp 0 writes the
total and every thread later reads it. The boundary after `bar.sync 1` remains
meaningful because the next row reuses both shared buffers. The first
`bar.sync 0` stays within `stats`; it connects two steps of the same reduction
and does not transfer a new responsibility.

The row loop and `gidx` remain control/helper code outside the task scopes. Task
annotations and launch-link events must erase before lowering and add no GPU
instruction.

## Frontiers

A fixed grid of 152 CTAs strides over the rows; per row, `stats` and `normalize` reuse the same shared scratch
(`bar.sync 0` twice, `bar.sync 1` before the next row). Hidden sizes change the tiles per thread, not the
synchronization; one warp (H 128) or eight decides whether warp 0 reduces partials of other warps.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 scratch reused by a CTA's 2nd and 3rd rows | `h128_b305`, `h4096_b305` (305 rows: CTA 0 runs three, the others two) | small | `remove_bar1` (cross-row reuse), `remove_second_bar0` (stats to normalize) |
| S2 CTAs with no row (batch under 152) | `h128_b1` | small | `empty_ctas_take_row` |
| S3 tail tile (`st < hidden`: 16 of 32 threads idle at H 128); uneven rows per CTA | `h128_b1`, `h128_b305` | small | `no_launch_take` (launch) |
| S4 cross-CTA | none: CTAs share nothing | | |
| S5 one warp / eight warps (warp 0 sums the warps' partials) | `h128_b305` / `h4096_b305` | small | `remove_first_bar0` (clean at H 128, error at H 4096) |
| S6 schedule-dependent distribution | none: a static grid-stride loop; the grid is fixed at 152, so the deepest reuse is S1's three rows | | |
| S7 benchmark per-CTA work (16384 rows: about 108 per CTA) | `h128_b16384`, `h8192_b16384` (the real shape; est. 10 s and 60 s) | large | |
| pressure | none: the large frontiers are the benchmark rows at their real shape (the grid is fixed at 152 CTAs; H 8192 is the heaviest row) | | |
| hidden sizes not a multiple of 8 | none: `make_kernel` rejects them (the v4 shape) | unbuildable | |

- Changed `h128_b160`, `h4096_b160` to 305 rows: 160 rows gave a CTA at most two rows (one reuse of the scratch).
- Removed `h5120_b160`, `h8192_b160`: value-only (three and four tiles per thread of the eight-warp path); their
  hidden sizes are benchmark rows on the GPU and `h8192_b16384`.
- Added large `h128_b16384`, `h8192_b16384`: there was no large frontier. The grid is fixed at 152 CTAs, so the
  benchmark's per-CTA work (about 108 rows) is its real shape.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers, take every value of every parameter at least once
  (`covering`), 8 configurations (was 35: the whole matrix less the frontiers).
- Controls 3 -> 5: added the empty-CTA loop bound (S2) and every launch take. Warp shuffles are warp-internal and
  have no control; launch loans have no give control (the launch end returns every loan).

## Acceptance sequence

The structured matrices and fault definitions live in `frontier.py`. They are
executed by the repository-level runner, rather than by kernel-specific runner
code:

```bash
python -m mvtools.example check rmsnorm; python -m mvtools.example faults rmsnorm
```

1. Confirm `original.py` provenance and compare the original/program generated
   source for representative hidden sizes.
2. Preliminary validation on `h128_b305` and `h4096_b305`: compile, MK checker,
   GPU correctness, and paired timing where a compatible GPU is available.
3. Formal checker frontiers (## Frontiers), recording clean verdicts and timings.
4. Re-run the historical negative controls at h128 and h4096:
   removing the first `bar.sync 0` must expose the multi-warp reduction error;
   removing the second `bar.sync 0` must expose the stats/normalize handoff
   error; removing `bar.sync 1` must expose cross-row scratch reuse.
5. On KCoral, run the accepted correctness/performance matrix and source mode,
   retaining evidence under `.scratch/release-results`. Update the migration
   report only from recorded results.

The accepted KCoral matrix is reproducible with `python -m mvtools.example gpu rmsnorm`.
