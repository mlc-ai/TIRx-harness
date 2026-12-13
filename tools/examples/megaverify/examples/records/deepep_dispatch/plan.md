# DeepEP dispatch port plan

## Pinned original

`original.py` is the source below, byte for byte. Its sibling `utils/_buffer.py` (imported at module load for
`get_theoretical_num_sms`) and `utils/__init__.py` are copied unchanged from the same revision.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/deepep/dispatch.py"
sha256 = "4f31efdb65f9d0d00c87f34d0c7f85fb3a05e3428bca923d21fb173d80758553"
utils_buffer_sha256 = "0ef0ca1b3b6a5c63c3afd11420b8286fb7a9f25f5c13f77055c69b4b8bdfc401"
utils_init_sha256 = "0da2eaa184a46a9394106f63129170e60c19e78e704822c677855d869827a01a"
```

## Scope

The entry returns a launch pair: the dispatch kernel (`_build_dispatch_kernel`, cooperative launch) and the copy
epilogue (`_build_epilogue_kernel`, programmatic dependent launch). The checker runs one rank only:

- **self-peer**: `world_size = 1`, the peer tables `peer_ws_ptrs` and `peer_buf_ptrs` hold this rank's own workspace
  and receive window, so every token goes to the own window and the NVLink barrier has one peer. The pair runs as
  one ordered launch sequence over one memory.
- **external epilogue**: the epilogue alone at `world_size = 8`, its window an initialized input holding tokens
  from several source ranks, so the rank search over `psum_rank` and the expert range check run.

The eight-rank exchange itself is not checked: the NVLink barrier and the count publication to peers are Residual
code (below), and no frontier has a second rank.

## Classification of the source's synchronization

Dispatch kernel, top to bottom:

| Construct | Class |
|---|---|
| `shfl.sync` of the warp index | control |
| SM 0's reset of the sender counters, `nvlink_barrier(2)`, `grid.sync` | Residual, verbatim but for the reset store (difference 2) |
| notify warps: shared histogram (`atom.shared`, `bar.sync 1, 128`), `red.gpu.add.u64` into the reduction words, SM 0's poll, decode and reset, the count publication to the peers' receive words, their poll and reset, the expert reduction, the prefix sums into `psum_rank`, `psum_expert`, `num_unaligned` | Residual, verbatim but for the reduction reset store (difference 1): the counts travel in the words themselves (a packed count and payload; see Known gaps) |
| per-warp `mbarrier.init`, `fence.mbarrier_init`, `__syncwarp` | Residual setup; the barrier word is the `loaded` link's |
| `wait_group.read 0` before a token | `BulkGroup` take `stored` of the warp's previous token by the lane that stored it, source-read milestone (the first token, or one after a token nobody stored: a plain wait, it completes nothing) |
| `__syncwarp` after it | `WarpSync` handoff `handed`: the slot's hidden bytes from the token's `send` to its `load` |
| elected lane's `cp.async.bulk` load | the `load` Task's payload |
| `__syncwarp`s around the metadata stores, `fence.proxy.async.shared::cta` | Tile-internal (`send`) |
| `match.any`, `bfind`, the master lane's `atom.global.add` on the sender counter | Residual: the slot claim decides where the token goes, before the store that uses it |
| elected lane's `arrive.expect_tx` | `Mbarrier` target give `loaded` (in `load`) |
| elected lane's `mbarrier` wait | `Mbarrier` take `loaded` (in `send`) |
| master lane's `cp.async.bulk` store and `commit_group` | `BulkGroup` give `stored` (the other lanes' `commit_group` commits nothing: kept as is) |
| exit `commit_group`, `wait_group 0`, `__syncwarp`, `grid.sync`, `nvlink_barrier(3)`, `griddepcontrol.launch_dependents` | Residual: retires the last stores; the epilogue reads the window after this grid completes |

Copy epilogue:

| Construct | Class |
|---|---|
| per-warp `mbarrier.init`, `fence.mbarrier_init`, `__syncwarp` | Residual setup |
| `griddepcontrol.wait`; the `psum_rank` reads and the rank search | Residual (read-only) |
| the previous token's last `__syncwarp` | `WarpSync` handoff `handed`: the slot's metadata bytes from the previous token's `copy` to this `load` |
| `wait_group.read 0` before a token, `__syncwarp` | `BulkGroup` take `stored` of the warp's previous token (first token: a plain wait); the join orders lane 0's take before the load |
| elected lane's `cp.async.bulk` load + `arrive.expect_tx` | `Mbarrier` target give `loaded` |
| `__syncwarp`s, `vote.ballot`, `match.any`, `bfind` | control / Tile-internal (`copy`) |
| elected lane's `mbarrier` wait | `Mbarrier` take `loaded` |
| elected lane's `cp.async.bulk` store + `commit_group` | `BulkGroup` give `stored` |

## Tasks

Dispatch kernel (dispatch warps only; the notify warps run Residual code):

| Task | Item | Lanes | Takes | Gives |
|---|---|---|---|---|
| `send` | (dispatch warp, token) | all | the slot from `stored` (the lane that stored the previous token) or from the launch (lane 0: the first token, or after a token nobody stored); lanes 0-5: their top-k index and weight `R`, `copied_topk_idx` and `dst_slot_idx` words `W` (returned); elected lane: the hidden bytes from `loaded`; the storing lane: its peer table entry `R` (returned) and its destination slot in the window `W` (kept: written once, the exit's full wait retires the store) | the hidden bytes to `handed`; the slot to `stored` (the storing lane) or to the launch (lane 0, when nobody stores) |
| `load` | (dispatch warp, token) | elected | the hidden bytes from `handed`; the token's row of `x` `R` (kept: the TMA's read-only source) | the hidden bytes to `loaded` (target) |

The slot's holder at a token's end is the lane that issued its store (the master lane of its destination rank), or
lane 0 when no lane issues (every top-k entry masked; lane 0's `match.any` mask is then full), which returns it to
the launch and takes it back at the next token. A register per lane, `held`, remembers which for the next token's
drain, and a warp-uniform register, `drains`, whether any lane stored (every lane's destination is -1 otherwise).

Copy epilogue:

| Task | Item | Lanes | Takes | Gives |
|---|---|---|---|---|
| `load` | (warp, received token) | all | lane 0: the slot's metadata bytes from `handed` and its hidden bytes from `stored` (first token: the whole slot from the launch); the received window slot `R` (kept: the TMA's source) | the slot to `loaded` (target) |
| `copy` | (warp, received token) | all | lanes 0-5: their window expert word `R` (returned), `recv_topk_idx` and `recv_topk_weights` words `W` (returned); elected lane: the slot from `loaded`, its `recv_src_metadata` words `W` (returned), its output row `W` (kept: written once; the epilogue, like the source, ends without a full wait) | lane 0: the hidden bytes to `stored`, the metadata bytes to `handed` |

## Defect of the original

The copy epilogue reads each token's top-k weights and source index from the shared slot with `ld.shared` (lanes
0-5, then the elected lane), and the next token's `cp.async.bulk` load overwrites the same bytes through the async
proxy. Between them the warp has `wait_group.read 0` and `__syncwarp`, but no `fence.proxy.async`. PTX 9.7.9.26.2
(`cp.async.bulk`) treats it as a weak memory operation in the async proxy, and a generic-proxy access followed by an
async-proxy access to the same memory needs a proxy fence. Without one the overwrite is unordered with the reads
(user decision Nov 23: generic read, then async write, is an error).

Repair: the elected lane executes `fence.proxy.async.shared::cta` before each token's load (after the `handed`
take). Control `no_meta_proxy_fence` removes it.

## Differences from the original

1. The notify reduction words' reset: `st.relaxed.gpu.global.u64` instead of the weak `st.global.u64`. The source
   is correct: PTX §8.10 (Causality order) has X precede Y "for some operation Z, X precedes Z in observation order,
   and Z precedes Y in proxy-preserved base causality order", and "a write W precedes a read R in observation order
   if R and W are morally strong and R reads the value written by W, or for some atomic operation Z, W precedes Z
   and Z precedes R in observation order". Every CTA's `red.gpu.add.u64` precedes SM 0's last `ld.volatile` in
   observation order (through the chain of reductions), and that read precedes the reset in program order, so the
   reset is in causality order after every reduction: no data race (§8.7.1). MegaVerify has no observation-order edge
   from a relaxed read, and a count packed with data into one 64-bit reduction is not a `Counter` (checker gap).
   The strong store makes the reset morally strong with the reductions, which the Residual accepts.
2. The sender counters' reset (`WS_SENDER_COUNTER`, SM 0, before the entry `grid.sync`): `st.relaxed.gpu.global.s32`
   instead of the weak `st.global.s32`. The `grid.sync` orders the reset before every CTA's slot claims, so the source
   is correct; the checker does not model Residual bytes shared across clusters with a weak write (checker-design
   §3.9: incomplete), except strong GPU-scope accesses of exactly the same bytes, which this store and the claims'
   `atom.global.add.s32` are.
3. The epilogue's proxy fence (the repair above).
4. A `wait_group.read 0` that completes no group stays a plain wait in its own branch, so it is no take: the
   warp's first token (both kernels), and in the dispatch kernel a token after one that nobody stored.
5. Dispatch kernel: the registers `held` (where the lane returned the slot) and `drains` (difference 4). Markers
   read `held`, ptxas removes it; `drains` selects between the two arms of difference 4, the same instruction. The
   peer table load of the store's destination is named (`peer`) before the store instead of inside its address
   expression: the same load. SASS: dispatch 1856 instructions (the original's 1840), epilogue 304 (296).
6. Dispatch kernel: `commit_group` is the storing lane's `stored` give, in a branch; the other lanes execute the
   same `commit_group` in the other branch (a `BulkGroup` give must commit an operation).

The generated CUDA differs from the original's in exactly these lines: the two strong stores (1, 2), the fence (3),
the `if`/`else` around the token's `wait_group.read 0` (4) and around `commit_group` (6), both branches the same
instruction, and the registers `held` and `drains` (5).

## Frontiers

| Situation | Frontier(s) |
|---|---|
| S1 slot reuse across tokens (more tokens per warp than the one slot), both kernels | `self-sm2-t33`, `self-sm1-t40`, `self-sm4-t130-a128`, `external-t40` |
| S2 slot claims and notify reductions from several clusters | `self-sm4-t130-a128` (two clusters of two), `self-sm3-t7` (three CTAs, no cluster) |
| S3 masked top-k entries: the master lane varies, a fully masked token issues no store (lane 0 returns the slot to the launch), received tokens fewer than sent | every self-peer frontier |
| S4 expert alignment 128 in the notify prefix sums | `self-sm4-t130-a128` |
| S5 epilogue at eight ranks: the rank search, experts out of range | `external-t40` |
| S6 per-warp work at scale | large `self-sm1-t300` (20 tokens a dispatch warp, 19 an epilogue warp); pressure `pressure-self-sm26-t4096` (the benchmark row at one rank) |

## GPU comparison

- The slot claims are atomic, so the order of received tokens within a source rank is the schedule's. The receive
  buffers compare after sorting rows by the source token index (as the original's test does), `dst_slot_idx` as a
  sorted set; the other outputs byte for byte.
- The epilogue's `psum_expert` argument is the dispatch's `psum_expert[1:]`, 4 bytes past a 64-byte boundary, which
  both compiled entries refuse ("expected data alignment=64 bytes"). It reaches the epilogue as an aligned copy,
  made on the stream between the two kernels; both programs get the same launch sequence.

## Known gaps

- Cross-rank: the NVLink barrier, the count publication to the peers and the peers' window reads are not modeled;
  the frontiers have one rank.
- At several destination ranks several lanes store the same slot; each would give it to `stored` (the frontiers
  have at most one issuing lane a token).
- The dispatch exit's full `wait_group 0` orders the last window stores before the NVLink barrier's signal to the
  peers, whose epilogues read them: cross-rank, not modeled. At one rank the epilogue's `griddepcontrol.wait` (the
  dispatch grid's completion) orders them, so deleting that wait is clean, and it has no control.
- The notify role is Residual: its counts travel in packed 64-bit reduction words (difference 1).
