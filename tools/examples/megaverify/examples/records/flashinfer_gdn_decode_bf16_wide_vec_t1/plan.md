# FlashInfer BF16 wide-vector T1 GDN decode migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/gdn_decode/gdn_decode_bf16_wide_vec_t1.py"
sha256 = "f7cbcb1acd7c464e8acf9599445ecc717b1b8c0010da87eb8651d493e4d045a0"
```

The pinned source differs from the previously accepted port only in the current host/device ABI,
`backend_config` plumbing, and TIRx-lite spelling.  Its arithmetic, state layout, and source synchronization are
unchanged.

## Decomposition

The source assigns normalized Q, normalized K, the recurrent gate, and beta to four producer warps.
`normalize_query`, `normalize_key`, `compute_gate`, and `compute_beta` own their exact inputs and shared
destinations.  `inputs_ready` models the source CTA barrier: producers publish their shared fragments there (`publish_inputs`)
and every source thread acquires the Q/K/gate shares in `load_normalized_inputs`, which copies them to private
registers (a give and its take belong to different Tiles).  The
rendezvous emits the original `cta_sync`; it adds no physical barrier and avoids using the thread-local launcher
as a cross-thread exchange.

Each `update_state_rows` item is one source-unrolled four-row iteration for one thread.  It owns the exact four
eight-key state fragments, four V scalars, and lane-zero output.  In-place update uses write ownership on the
input state; disabled/cache paths use read ownership; split-pool update additionally owns the output-state
fragments.  Dense cache stores own only their four physical intermediate fragments.  State carries and all
arithmetic remain private.

## Approved source repair

Within each Q/K producer warp, the source's lower and upper sixteen lanes compute identical eight-element
vectors and store both copies to the same shared cells.  The port preserves every shuffle participant and
partitions the publication: lower-half lanes store elements 0--3 and upper-half lanes store elements 4--7.
Each shared cell consequently has one writer, with four full-warp scalar stores instead of eight.  The shared
layout and every value consumed after the barrier are unchanged.

No state load/store movement, recurrent-loop fusion, layout change, or synchronization addition is approved.
Marker-erased differences are limited to the four unique Q stores and four unique K stores.

## Frontiers

Each CTA does one (request, value head, V tile) for one token and ends. Warps 0-3 produce normalized Q, normalized
K, the gate and beta into shared memory, one CTA barrier (the `inputs_ready` rendezvous), and every thread reads
them; no shared cell or barrier is used twice. CTAs share no synchronization: their state, output and cache rows
are disjoint (the launch takes check it, also where split pools write another slot). The synchronization is the
CTA barrier, warp shuffles and the launch's takes. Split pools, the cache and the update flag change the written
bytes; the tile width, Q/K normalization, packed Q/K/V, negative indices (clamped to slot 0) and the head pair
change values, addresses or loop counts only.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 ring / phase reuse | none: one token, every cell and the barrier used once | unreachable | |
| S2 no update (the state only read) | `tile64_disabled` | small | |
| S3 tails | none: the tile (64, 128) divides V, every group has whole ILP4 row groups | unreachable | |
| S4 cross-CTA | none: CTAs share no synchronization; split pools write other slots (disjoint) | small | `no_launch_take` |
| S5 producer warps -> every thread (Q, K, gate, beta), the repaired half-warp Q/K stores | `tile64_update` | small | `no_inputs_barrier`, `source_duplicate_q_stores` (repair) |
| S5 in-place update, split padded pools, cache, no update | `tile64_update`, `tile64_split_padded`, `tile128_cache`, `tile64_disabled` | small | `no_launch_take` |
| S6 schedule-dependent distribution | none: the grid is (requests, value heads, V tiles) | unreachable | |
| S7 benchmark per-CTA work: tile 128 (16 rows a group), one token | `tile128_cache` (4 CTAs) | small | |
| pressure | `pressure_b512_h4_hv8_tv128` (tile 128, 4096 CTAs; est. 134 s), `pressure_b16_h16_hv32_tv64` (tile 64, 1024 CTAs; est. 34 s) | pressure | |
| launch takes | every frontier | small | `no_launch_take` |
| PDL | none: the kernel has no `griddepcontrol` | | |

- Removed `tile128_update` (the situations of `tile128_cache`), `tile64_l2off` (Q/K normalization off removes
  shuffles and changes values).
- Removed the large tier: its two benchmark rows (`large_b512_h2_hv4_tv128`, 2048 CTAs, 61 s;
  `large_b512_h4_hv8_tv128`, 4096 CTAs, 134 s) have the per-CTA work of `tile128_cache`; the 4096-CTA row is
  pressure. The 8192- and 16384-CTA rows (est. 268 s and 535 s) are left to the GPU.
- Warp shuffles are warp-internal and have no control.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers and the benchmark rows, take every value of every
  parameter and every pair of values of `same_pool`, `padded_pool`, `disable_state_update`,
  `cache_intermediate_states`, `packed_qkv`, `negative_read_index`, `negative_write_index` (`covering`; the seed is
  not a parameter), 7 configurations, labelled `gpu_<label>` (was none).
- Controls 6 -> 3: added `source_duplicate_q_stores` (the repair; the defect names it), `no_inputs_barrier`,
  `no_launch_take`; removed `missing_query_take`, `missing_key_take`, `missing_gate_take`, `missing_beta_take`,
  `missing_load_take`, `missing_update_take` (one launch take each; `no_launch_take` stands for them).

NumSim cannot transpile the source's runtime `batch` launch extent before checker inputs are bound.  It also
cannot prove the byte bounds of the runtime-sized `uint32x4` state view once the BF16 owner is concretized from
checker inputs.  Checker and cost factories therefore specialize only the launch extent and that view extent to
the case's identical known batch and state stride.  The source remains pinned and records the two upstream
checkers' alias-frontend limitation as `incomplete`; MK and the marker-erased port analyze the specialized view.
Structural and GPU paths retain the dynamic production ABI, and the bindings change neither the launched thread
set nor any accessed byte.
