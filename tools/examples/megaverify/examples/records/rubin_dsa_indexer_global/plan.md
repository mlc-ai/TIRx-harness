# Rubin DSA indexer, global path, port plan

## Pinned original

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "14c672dbbf038dcaee001e1777ae888cf7b78277"
source = "tirx_kernels/dsa_indexer/rubin_dsa_indexer.py"
sha256 = "53dfabbfe8750fd270b9c33140f777d3f817a3f2ab99b677cbbcb807360610a2"
```

`_make_global(N, B, S, R)` scores 16 query rows against `N` keys and writes each row's top `B` keys with their
scores. The host takes this path when `N > 128` and `_d1_layout` is none; `R = _rows_per_cta(N, B)`. CTA
`cta = grp * NT + tile` (`NT = ceil(N / 128)`, `NG = 16 / R` groups, grid `G = NT * NG`, 512 threads) scores the
`R` rows of group `grp` against the 128 keys of tile `tile`:

1. Thread 32 initializes the barriers and TMA-loads the key tile and the group's queries (two halves of the head
   dimension, one barrier each). Warp 1 allocates Tensor Memory; thread 32 issues the MMAs and commits per half
   of the rows (`HALVES`).
2. Thread 0 reads and increments the CTA's launch counter `counter[cta]` (the epoch); threads 64.. load the
   head weights; threads 128..143 compute each row's key range (`base`, `count`). They and warp 1 arrive on
   the meta barrier (count 160).
3. Every warp (`part = warp / 4`, `quad = warp % 4`) loads its rows' accumulators, frees them (one arrive per
   warp), and computes the score of key `tile * 128 + quad * 32 + lane` for each of its rows.
4. Publish, per row: lanes 0..7 write sentinels into the row's records of the other parity
   (`scratch[row + (1 - par) * NQ]`, `par = epoch & 1`). If `count > B + 1`, lanes 0..7 gather four scores each
   by shuffle and store them with one `st.relaxed.gpu.b128` into `scratch[row + par * NQ, c0]`, for records inside
   the row's range. If `count <= B`, the CTA writes its keys' `ids` and `scores` directly.
5. With `SMAP` (`NT >= R`), the four warps of the row this CTA will select publish the min, max and count of
   their scores (sampling barrier, count 4).
6. Select: a CTA with `tile < R * SPR` selects row `grp * R + tile % R`, slice `tile / R`; without `SMAP`, CTA
   `cta` selects rows `[cta * 16 / G, (cta + 1) * 16 / G)`. For a row with `count > B + 1`, each warp polls its
   `CH` elements of the row from `scratch` into the query buffer with a validity-reporting bulk copy until no
   16-byte chunk holds a sentinel. The CTA then finds the threshold (linear histogram, min/max, bisection) and
   writes its slice of `ids` and `scores`.

The host fills `scratch` with sentinels once and zeroes `counter`; each launch flips the parity.

## Scope

By the user's decision (Dec 13), the selection path (`SEL`, `N > B + 1`) with the full Task decomposition,
CPU only (sm_107a: no GPU). Not ported to links, and no frontier executes them: rows with `count == B + 1` (the
drop-one path: `tmin` / `tmin1`, epoch-tagged 64-bit words polled with relaxed loads, and the `bar.sync 1 + part`
relay of `dsel`). The code stays the source's.

## Classification of the source's synchronization

| Construct | Class |
|---|---|
| `mbarrier.init` (thread 32, thread 64), `fence.mbarrier_init`, hist zeroing's `fence.proxy.async.shared::cta`, the prologue `cta_sync` | Residual, kept |
| TMA `expect_tx` + copies on `bars[0]`, `bars[5]` | `loaded`: Mbarrier, target give per half (armed after the copies) |
| `tcgen05.alloc`, `relinquish_alloc_permit`, `fence::before_thread_sync`, `warp_sync` | kept, in Task `allocate` |
| MMA waits on `bars[0]`, `bars[5]` | `loaded` takes |
| `tcgen05.commit` to `bars[1 + h]`; the epilogue's and the poll's waits | `scored`: Mbarrier, tcgen05 give; takes |
| arrivals on `bars[3]` (warp 1 after allocation; warps 0, 2, 3, 4 after the epoch, weights, row ranges); the epilogue's wait | `meta`: Mbarrier, 160 thread gives; takes |
| `tmem_done` arrive on `bars[4]`; `dealloc_after`'s wait | `freed`: Mbarrier, thread gives (lane 0 of each warp); take |
| arrive on `sbar` (SMAP sample); the select's wait | `sampled`: Mbarrier, thread gives; takes |
| `st.global.v4.b32` of sentinels into the other parity | `Lamport` init |
| `add.rn.f32 cv, res, 0`, shuffles, `mov.b128`, `st.relaxed.gpu.global.b128` | `Lamport` give, id `epoch * 16 + row`; the canonicalization moves into the give |
| the poll loop on `pbar[warp]` (expect_tx, report copy, wait, `test_wait.phase_type::primary`) | `Lamport` take, `report=pbar`, same id |
| `cta_sync` inside the selection | kept, inside Task `select` |
| `counter[cta]` relaxed load and store | thread 0's own word, Task `meta` |

## Tasks

| Task | Instance | Takes | Gives |
|---|---|---|---|
| `load` | thread 32 | the key tile and the group's queries from the launch | `loaded` (target) per half: the K and Q halves |
| `allocate` | warp 1 | `tslot` from the launch | `meta`: `tslot` |
| `mma` | thread 32 | the accumulator columns from the launch; `loaded` per half | `scored` (tcgen05) per row half: its columns, the Q buffer |
| `meta` | warps 0, 2, 3, 4 | from the launch: `counter[cta]` and the epoch word (thread 0), the weights (threads 64..), the segment tables and the row-range words (threads 128..143) | `meta`: each lane's words (other lanes: nothing) |
| `score` | each warp | `scored` (its rows' columns), `meta`; `ids`, `scores` rows (APPEND) | `freed` (lane 0): the columns, `tslot`; Lamport gives and inits; the row ranges back to the launch |
| `release` | warp 1 | `freed` (the columns, `tslot`) | (dealloc) |
| `sample` | the four warps of the selected row (SMAP) | their sample words from the launch | `sampled` |
| `select` | the CTA (all its selected rows) | the hist and the selection words from the launch (SMAP: in the prologue, where the source zeroes the hist); the row ranges from the launch; `sampled`; `scored` (the Q buffer); Lamport takes; `ids`, `scores` rows (APPEND) | |

A row's `ids` and `scores` are APPEND: the CTAs of a row (one per tile when `count <= B`, `SPR` slices when
selected) write disjoint elements, which the checker verifies.

The Lamport id names the epoch and the row: a take of row `row` in epoch `e` accepts only the gives of row `row`
in epoch `e`. Every record of the row carries the id, so one copy take covers a warp's whole chunk.

## Differences from the original

1. The TMA barriers are armed after their copies (a spelling MK needs; the same phase completes).
2. The Lamport give canonicalizes after the shuffles (`add.rn.f32 0.0` of each gathered value) instead of before
   them; -0.0 + 0.0 = +0.0, the shuffles move bits, so the stored values are the same.
3. Repair: `fence.proxy.async.global` after each give and each init (the contract's, with `report=`). The
   records are written through the generic proxy and read by the bulk copy through the async proxy: "Accessing
   the same memory location across multiple proxies needs a cross-proxy fence" (PTX 9.7.10.28.2). The original
   has no proxy fence between them (cross-proxy RAW).
4. Thread 32 reads `tslot` in `allocate`, before warp 1's `meta` arrive, instead of at the start of the MMAs (it
   gives `tslot` away with the arrive).
5. Every lane waits for the MMA commits once, at the start of the CTA's selection (source: lane 0 of each warp
   with records, for every row). Warps without records still load their part of the Q buffer into `vb` (masked
   to NaN later), so they need the buffer's permission too; a CTA that selects two rows holds it for both.
6. Each warp synchronizes (`__syncwarp`) before returning the row ranges to the launch: the return releases
   every lane's reads of them.
7. Repair: without `SMAP`, when a CTA selects more than one row (`G < 16`), `fence.proxy.async.shared::cta`
   before the `cta_sync` that ends a row. The row's `vb` loads read the Q buffer through the generic proxy; the
   next row's copy writes it through the async proxy (PTX 9.7.10.28.2; the Nov 23 rule: generic read, then async
   write, is an error).

## Frontiers

| Situation | Frontier(s) |
|---|---|
| E1 parity reuse: three epochs, epoch 2 gives into records epoch 1 reset | every frontier (fill, then epochs 0, 1, 2) |
| E2 one selecting CTA per row (`SMAP`, `SPR = 1`); sampled threshold | `n512` |
| E3 no `SMAP`: a CTA selects two rows in turn, reusing the Q buffer and hist | `n256-s2` |
| E4 rows with `count <= B` (including `count = 0`) written directly by every tile; a second segment with `base > 0` | `n256-s2` |
| E5 two CTAs take each record (`SPR = 2`) and write disjoint slices | large `n1024` |
| E6 data: ties (`n512-ties`), signed (the others) | |
| E7 the benchmark's workload: `R = 8`, two row halves, two rows a warp, `SPR = 4`, 128 CTAs | pressure `bench-n8192` |

The sequence starts with a fill launch (the host's sentinel fill of both parities). `counter` starts at zero;
the same `scratch` and `counter` arrays carry through the sequence.

## Faults

Every control on every small frontier unless noted.

| Control | Change | Expected |
|---|---|---|
| `no_proxy_fence` | gives and inits through a link without `report=` (the original's stores; difference 3) | error (cross-proxy RAW) |
| `no_reuse_fence` | the original's row end (difference 7); `n256-s2` only | error (cross-proxy) |
| `reset_same_parity` | the init writes `par` instead of `1 - par` | error (L-order) |
| `no_reset` | no init | error (L-once in epoch 2) |
| `stale_epoch` | the take's id uses `epoch - 1` | error (L-id) |
| `raw_give` | the source's `st.relaxed.gpu.b128` outside the contract | error (no permission covers it) |
| `poll_before_mma` | no `scored` take before the selection | error (no permission covers the copy or the `vb` loads) |
| `no_freed_wait` | dealloc without the `freed` take | error (`tslot` is still given away) |
