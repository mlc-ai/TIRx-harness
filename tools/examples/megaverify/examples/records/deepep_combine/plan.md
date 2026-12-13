# DeepEP combine port plan

## Pinned original

`original.py` is the source below, byte for byte. Its sibling `utils/_buffer.py` (imported at module load for
`get_theoretical_num_sms`) and `utils/__init__.py` are copied unchanged from the same revision.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/deepep/combine.py"
sha256 = "6637ebd49af3d83faecf2dcffaf4529c8e36a5a6606d0a8d877a0ec5130ef72a"
utils_buffer_sha256 = "0ef0ca1b3b6a5c63c3afd11420b8286fb7a9f25f5c13f77055c69b4b8bdfc401"
utils_init_sha256 = "0da2eaa184a46a9394106f63129170e60c19e78e704822c677855d869827a01a"
```

## Scope

The entry returns a launch pair: the combine kernel (`_build_combine_kernel`) and the reduce epilogue
(`_build_reduce_epilogue_kernel`, programmatic dependent launch). The checker runs one rank only:

- **self-peer**: `world_size = 1`, the peer tables `peer_ws` and `peer_buf` hold this rank's own workspace and
  receive window, so each send is a store into the own window and the NVLink barrier has one peer. The pair runs
  as one ordered launch sequence over one memory.
- **external epilogue**: the epilogue alone at `world_size = 8`, its receive window an initialized input, so the
  deduplication over several destination ranks and both reduction paths run.

The eight-rank exchange itself is not checked: the NVLink barrier is Residual code (below), and no frontier has a
second rank.

## Classification of the source's synchronization

Combine kernel, top to bottom:

| Construct | Class |
|---|---|
| `shfl.sync` of the warp index | control |
| `ld.global.nc` of `psum_rank`, the metadata, the peer tables | Residual reads of launch inputs |
| per-warp `mbarrier.init`, `fence.mbarrier_init`, `__syncwarp` | Residual setup; the barrier word is the `loaded` link's |
| `nvlink_barrier(4)`, `nvlink_barrier(5)` (SM 0: peer `red.release.sys`, `bar.sync`, counter add, `ld.acquire.sys` poll) | Residual, verbatim: cross-rank publication, a model gap (one peer: the own signal) |
| `grid_barrier(0)` (entry) | Residual, verbatim: it orders the window's reuse against the peers' previous reads, which no frontier has |
| elected lane's `wait_group 0` before a token's load | `BulkGroup` take `stored` of the warp's previous token (plain wait on its first token: it completes nothing) |
| `cp.async.bulk` load + `arrive.expect_tx` | `Mbarrier` target give `loaded` |
| `mbarrier` wait | `Mbarrier` take `loaded` |
| `cp.async.bulk` store + `commit_group` | `BulkGroup` give `stored` |
| `__syncwarp` around the top-k weight stores | Tile-internal |
| exit `commit_group`, `wait_group 0`, `__syncwarp` | Tile-internal (`sends`): the warp's last stores complete |
| `grid_barrier(1)` (exit) | `Counter` boundary `sent`: every CTA's thread 0 gives the CTA's sends, SM 0's thread 0 takes them |

Reduce epilogue:

| Construct | Class |
|---|---|
| `griddepcontrol.wait` | kept: every global access follows it |
| `__syncwarp`, `match.any`, `bfind`, `vote.ballot` | control / Tile-internal |
| `wait_group 0` + `__syncwarp` at chunk 0 | `BulkGroup` take `stored` of the warp's previous token (plain wait on its first token) |
| `fence.proxy.async.shared::cta`, `__syncwarp` | Tile-internal: the lanes' shared stores before the elected lane's bulk store |
| `cp.async.bulk` store + `commit_group` | `BulkGroup` give `stored` |

## Tasks

| Task | Item | Lanes | Takes | Gives |
|---|---|---|---|---|
| `load` | (warp, token) | elected | the warp's slot `W` from `stored` (first token: from the launch); the token's row of `x` `R` from the launch (kept: the TMA's read-only source) | the slot to `loaded` (target) |
| `sends` | CTA | all | thread 0: the CTA's `APPEND` share of every peer window from the launch, before the entry grid barrier's `bar.sync`; the elected lane: the slot from `loaded`; lanes 0-5: their top-k weight `R` from the launch (returned) | the slot to `stored` at each commit; thread 0: the window share to `sent` |
| `sends_acquire` | CTA | thread 0 | SM 0: `W` of every peer window from `sent`; other CTAs: nothing | the same to the launch |
| `reduce` | (warp, token) | all | the slot from `stored` (first token: the launch); `R` of the selected window rows (one loan per warp); lanes 0-5: the top-k index word, the master's weight word, their output weight `W` | the slot and the output row to `stored` at the commit; the rest to the launch |

A `sends` occurrence is the CTA's: every window write of the CTA (the elected lanes' bulk stores, lanes 0-5's weight
stores) runs in it under its `APPEND` share, as the epilogue scatter of `mega_moe` does. Thread 0 gives the share at
the exit round, so every such write must be ordered before thread 0's release.

`sent` is a sense-reversing `Counter` on the low 32-bit word of the exit site's slot (impl-contracts §8), one round
per launch, CTA 0 the flipper. Its acquire takes in `sends_acquire` (a different occurrence from the give).

## Defect of the original

At the exit, each warp completes its own stores (`wait_group 0`, `__syncwarp`), then thread 0 releases the grid
counter. No CTA barrier orders the other 15 warps' window writes (bulk stores and top-k weight stores) before that
release: the source's `bar.sync` follows the counter wait. SM 0 then signals the peers, which read the window while a
warp of another CTA may still be writing it (PTX 8.7.1: conflicting accesses not in causality order). DeepEP's own
`gpu_barrier` uses `cooperative_groups::this_grid().sync()`, which joins the CTA first; the TIRx grid-barrier
substitution dropped that join.

Repair: one `bar.sync 0, 512` before thread 0's exit arrival. Control `no_exit_join` removes it.

## Differences from the original

1. The exit join above (the repair).
2. The exit grid barrier is the `Counter`'s sense-reversing round on the low word of the site's slot: one
   `atom.release.gpu.add.u32` (CTA 0 adds the flip, the others 1) and a relaxed poll of bit 31 closed by an acquire
   load, instead of `ld.acquire.gpu.u64`, a `red.release.gpu.add.u64` and a poll for the next multiple of `num_sms`.
   The source's epoch-relative 64-bit target is not in the link vocabulary; both forms count one arrival per CTA and
   need no reset across launches. The two forms are not interchangeable on one workspace mid-stream, so the GPU
   comparison zeroes the barrier words before each launch. The word lies at a raw address argument
   (`workspace_addr`): the checker binds such a link resource at launch to the allocation holding it
   (`[shared]` commit, `TIRx-harness tools/tests/analysis_tools/megaverify/counter/test_counter_raw_address.py`).
3. The first `wait_group 0` of each warp (kernel 1: its first token; epilogue: its first token's chunk 0) stays a plain
   wait in its own branch: it completes no group, so it is no take.

## Frontiers

| Situation | Frontier(s) |
|---|---|
| S1 slot reuse across tokens (more tokens per warp than the one slot) | `self-sm2-t33`, `self-sm1-t40-r37`, `external-t40` |
| S2 the exit round: every CTA's window writes to SM 0 | every self-peer frontier: one CTA, two (a cluster of two), three (no cluster) |
| S3 received tokens fewer than the bound (`psum_rank` read) | `self-sm1-t40-r37` |
| S4 epilogue paths: no destination, one source (bf16), two (bf16), three and six (fp32) | `external-t40`: 0, 1, 2, 3, 6 destination ranks by token |
| S5 master slot selection per token | self-peer routing varies the valid top-k lanes per token |
| S6 per-warp work at scale | large `self-sm1-t288` (18 tokens a warp); pressure `pressure-self-sm64-t4096` (the benchmark row at one rank) |

## Known gaps

- Cross-rank: the NVLink barrier and the peers' reads are not modeled; the frontiers have one rank.
- The entry grid barrier is Residual (no frontier reuses a window across launches).
