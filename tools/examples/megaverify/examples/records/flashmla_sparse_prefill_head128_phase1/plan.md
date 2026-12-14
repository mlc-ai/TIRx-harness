# FlashMLA sparse prefill head128 phase-1 migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashmla/sparse_prefill_head128_phase1.py"
sha256 = "a98da0296f541e2e3adb678abab40c7ee90371dbe632544a73b13f4656dd1841"
```

The legacy port (since removed) ports an older release of this kernel with the old marker
API. After normalizing the old spelling (`If/Then/Else`, `SW128B`, `reinterpret(ty, v)`, three-argument
`ptr_byte_offset`, `thread_id_in_wg`), the kernel bodies are equal statement for statement. The only difference is
the launch declaration: the old `txl.cta_id_in_cluster([2], preferred=[2])` and `txl.kernel(warps=16, ...,
grid=2 * s_q)` became `txl.device_entry(LaunchConfig(block=512, grid=2 * s_q, cluster=[2], preferred_cluster=[2]))`.
The legacy program relied on launcher relays that the current checker rejects, and it repaired nothing. The
decomposition below follows the accepted head64 port (`examples/flashmla_sparse_prefill_head64_phase1`) where
the structure matches; it is not a mechanical migration of the legacy program.

## Kernel

One cluster of two CTAs per query (`grid = 2 * s_q`, `cluster = [2]`, 16 warps, lines 458-464); `cta_idx` is the
rank in the pair, `s_q_idx` the query (476-477). CTA `c` holds heads `64c .. 64c+63` and, for K, the block's top-k
half `64c .. 64c+63`. The pair runs `tcgen05.*.cta_group::2`: CTA 0's MMA warp issues every MMA on both CTAs' shared
memory and Tensor Memory. A query walks `num_k_blocks = max(ceil(topk_len / 128), 1)` blocks of 128 keys (487-492).
D_QK is 512 or 576 (`d_sq = d_qk - 384` channels of Q stay in shared memory), D_V 512. The kernel is not
persistent: a CTA serves one query.

Roles (1562-1580):
- Warps 0-3, `softmax` (724-1019). Per block: wait `qk_done`, load P from Tensor Memory, arrive `p_free` on CTA 0;
  read the valid mask (`k_valid_ready`, `k_valid_free`); exchange row maxima with the other half of the warpgroup
  through `rowwise_max_buf` between two `bar.sync 0, 128` (782, 784); wait `sv_done` of the previous block (827),
  write S to `s_smem_gemm` (833-846), rescale O in Tensor Memory when the maximum rose by more than 6 (848-865);
  arrive `so_ready` on CTA 0 (868). After the last block: exchange row sums through `rowwise_li_buf` (876-880), store
  `max_logits`/`lse` (threads 0-63, 882-904), wait the last `sv_done` (909), normalize O into `o_smem` in four
  64-column steps, each followed by `bar.sync 0, 128` (985) and two TMA stores (warp 0: channels 0-255, warp 1:
  256-511; 986-1013); warp 0 deallocates Tensor Memory (1015-1018).
- Warps 4-7, `k_loader` (1021-1117), elected lane of each warp, both CTAs. Per block it loads its 16 indices of this
  CTA's half (1033-1050) and `tile::gather4`-copies the 16 rows into the single K buffer: part 0 (column tiles
  below `d_sq`) after `qk_part_done` of the previous block (1100-1104), part 1 (the last 384 columns) after
  `qk_done` (1106-1116). The copies complete on CTA 0's `k_part0_ready`/`k_part1_ready` (`leader_mbar`, 1084-1086).
  From block 2 on, a warp whose 16 indices are all `-1` or all `>= s_kv` skips the copies and credits the bytes with
  `mbarrier.complete_tx.relaxed.cluster` on CTA 0's barrier (1057-1058, 1089-1098).
- Warps 8-11, `v_loader` (1119-1194), elected lanes, both CTAs. After `prologue_utccp` (1124), per block: part 0
  (tokens 0-63) after `sv_part_done` of the previous block, part 1 (tokens 64-127) after `sv_done`; each CTA gathers
  its 256-channel half (`src0 = 256 * cta_idx`) of all 128 tokens into the single V buffer, completing on CTA 0's
  `v_part0_ready`/`v_part1_ready`.
- Warp 12 of CTA 0, `mma` (1196-1526), elected lane. Arms and waits `prologue_q` (1203-1204), copies the Q tail
  (384 channels) of both CTAs into Tensor Memory with 48 `tcgen05.cp.cta_group::2.64x128b.warpx2::02_13`
  (1206-1218), commits `prologue_utccp` to both CTAs (1219-1222). Then loop `k = 0 .. num_k_blocks` (1224): QK of
  block k (1225-1468) and PV of block k-1 (1470-1525). QK: arm and wait `k_part0_ready`, wait `p_free` of k-1,
  part-0 MMAs (A = Q front in shared memory) and commit `qk_part_done`; arm and wait `k_part1_ready`, part-1 MMAs
  (A = Q tail in Tensor Memory) and commit `qk_done`. PV: wait `so_ready` of k-1, arm and wait `v_part0_ready`, PV
  over tokens 0-63, commit `sv_part_done`; arm and wait `v_part1_ready`, PV over tokens 64-127, commit `sv_done`.
  Every commit multicasts to both CTAs (`cta_mask = 3`).
- Warp 13, `valid` (1528-1560), both CTAs, lanes 0-15: per block each lane packs the validity of 8 indices
  (`pack_valid_mask8`: `0 <= idx < s_kv` and position `< topk_len`) into byte `lane` of `is_k_valid[stage]`.
- Warp 12 of CTA 1 and warps 14-15 are idle. Warp 0 also issues the Q TMA and the allocation (547-618).

Setup (Residual): warp 0 initializes the barriers, `fence.mbarrier_init.release.cluster` (550-591); `cluster_sync`
(593); warp 0's elected lane issues this CTA's Q TMA (4-D box: 64 channels x 64 heads x `d_qk / 64` tiles, to CTA
0's `prologue_q`, 598-607); warp 0 allocates 512 columns `cta_group::2` and relinquishes (609-615); `cta_sync` (618).

Barriers (declared 524-537, initialized 550-590; stage `k % 2`, phase `(k // 2) & 1` from `ring_stage`/`ring_phase`,
350-354). The rings have two generations but K, V, S, P and O each have one physical buffer.

| Barrier | Count | Arrive | Wait | Orders |
|---|---|---|---|---|
| `bar_prologue_q` (CTA 0's copy) | 1 | both CTAs' Q TMA (598-607); MMA `arrive.expect_tx` of both CTAs' bytes (1203) | MMA (1204) | Q of both CTAs before the copy and QK |
| `bar_prologue_utccp` | 1 | MMA commit, multicast (1219) | each CTA's V loaders (1124) | the Q-tail copy before V overwrites it |
| `bar_qk_part_done[2]` | 1 | MMA commit (1373) | K loaders (1103) | QK part 0 before K part 0 is reloaded |
| `bar_qk_done[2]` | 1 | MMA commit (1468) | softmax (736), K loaders (1109) | P before softmax; QK part 1 before K part 1 is reloaded |
| `bar_sv_part_done[2]` | 1 | MMA commit (1499) | V loaders (1130) | PV part 0 before V part 0 is reloaded |
| `bar_sv_done[2]` | 1 | MMA commit (1525) | V loaders (1185), softmax (827, 909) | PV before V part 1 reload, before S rewrite and O rescale, before the epilogue |
| `bar_k_part{0,1}_ready[2]` (CTA 0's copy) | 1 | MMA `arrive.expect_tx` (1229, 1375); gathers of both CTAs; skip branch `complete_tx` | MMA (1232, 1378) | K rows before QK |
| `bar_v_part{0,1}_ready[2]` (CTA 0's copy) | 1 | MMA `arrive.expect_tx` (1475, 1501); gathers of both CTAs | MMA (1478, 1504) | V rows before PV |
| `bar_p_free[2]` (CTA 0's copy) | 256 | each softmax thread of both CTAs, `remote=0` (744) | MMA (1236) | P loads before the next QK overwrites P |
| `bar_so_ready[2]` (CTA 0's copy) | 256 | each softmax thread of both CTAs, `remote=0` (868) | MMA (1473) | S stores and O rescale before PV |
| `bar_k_valid_ready[2]` | 16 | valid lanes 0-15 (1559) | softmax (746) | the mask bytes |
| `bar_k_valid_free[2]` | 128 | softmax (780) | valid warp, `phase ^ 1` (1554) | mask reads before the next write; stages start complete |
| named barrier 0, 128 threads | | softmax warpgroup (782, 784, 877, 985) | same | row max/sum cells; `o_smem` rows before the stores |

The remote arrives are `mapa.shared::cluster.u32` + `mbarrier.arrive.shared::cluster.b64` (no `.sem`/`.scope`);
every wait is `mbarrier.try_wait.parity` without qualifiers.

Shared memory per CTA (byte offsets from `u_base`, 507-541; `d_sq` = 128 or 192):

| Buffer | Bytes | Layout | Written by | Read by |
|---|---|---|---|---|
| `q_full` | `[0, 128 d_qk)` | tile `t` (64 ch) at `8192 t`, head row `128 h` | Q TMA | QK part-0 MMAs (front `[0, 128 d_sq)`), `tcgen05.cp` (tail) |
| `v_smem` | `[128 d_sq, +65536)` | column atom `a` at `16384 a`, part at `8192 p`, row `128 r` | V gathers | PV MMAs |
| `k_smem` | `[128 d_sq + 65536, +128 d_qk)` | column tile `t` at `8192 t`, row `128 r` | K gathers | QK MMAs |
| `o_smem` | `[0, 65536)` | thread `t`, step `e`: row at `32768 (t // 64) + 8192 e + 128 (t % 64)` | softmax epilogue | TMA stores |
| `s_smem_gemm` | 16 KB after K | thread `t`: 16 B at `8192 (t // 64) + 16 (t % 64) + 1024 i` | softmax | PV MMAs |
| `is_k_valid[2][16]` | | byte per lane | valid lanes | softmax (bytes `8 (t >= 64) .. +8`) |
| `rowwise_max_buf`, `rowwise_li_buf` | 128 floats each | cell per thread | softmax | the thread `t ^ 64` |

Aliases: the Q tail `[128 d_sq, 128 d_qk)` is V `[0, 49152)` (free once `prologue_utccp` completes); `o_smem` covers
the Q front and V `[0, 65536 - 128 d_sq)` (V column atoms 0-2 at D_QK 512; atoms 0-1 and atom 2's part 0 at D_QK 576)
and not K. The Q front stays live for every QK. Tensor Memory per CTA, 128 lanes (softmax warp `w` uses lanes
`32w .. 32w+31`): O columns 0-255 (lanes 0-63 channels 0-255, lanes 64-127 channels 256-511), P 256-319, Q tail
320-511 (622-624).

Sparse index path: the K loader reads 16 indices of its CTA's half per block (`ld.global.nc.v4`, rows
`4w + 16i + j`), uses them as `gather4` row coordinates and for the skip test; the V loader reads the same rows of
each 64-token part for both CTAs; the valid warp reads all 128 (`ld.global.nc ... v8`), and `topk_len` (read by
every thread, 487-492) bounds the block count and the mask. Invalid rows are fetched out of bounds (zero fill) and
masked to `-inf` in P (761-774). The MMA descriptor form is chosen at specialization (334-342): `recompute` (D_QK 512,
KV 8192), `local_hoist` (576, KV != 65536), `hoist` (512 with 32768, 576 with 65536), `encode` (512 with 65536).

## Decomposition

Links, named after the source's barriers (`Mbarrier` unless stated):

| Link | Declaration |
|---|---|
| `prologue_q`, `k_part0_ready`, `k_part1_ready`, `v_part0_ready`, `v_part1_ready` | CTA 0's barrier, `domain="cluster"`: armed by the MMA (target give with `tx`), completed by the gathers of both CTAs (target gives without an instruction) |
| `prologue_utccp`, `qk_part_done`, `qk_done`, `sv_part_done`, `sv_done` | `cta_group=2`, `cta_mask=3` (TCGen commit, both copies) |
| `p_free` | `remote=0` |
| `so_ready` | `remote=0` (S and O) |
| `k_valid_ready`, `k_valid_free` | local |
| `row_max_exchange`, `row_sum_exchange`, `output_exchange` | `NamedBarrier`, barrier 0, count 128, rendezvous |
| `launcher` | `mk.link()` |

Tasks (both CTAs unless stated; "both CTAs' X" is `ctas=(0, 2)`):

| Task | Instance | Takes / gives |
|---|---|---|
| `query-topk-length` | every thread, per query (`have_topk_length`) | `topk_length[s_q_idx]` (R) from and back to the launch |
| `query-tma` | warp 0, per CTA | the Q box (R, kept: the TMA reads it) and this CTA's `q_full` (W) from the launch → `prologue_q` (target) |
| `copy-q` | warp 12 of CTA 0, per query | the Q Tensor Memory of both CTAs (W) from the launch; arms `prologue_q`, takes both CTAs' Q; copies the tail; gives the Q tail (to the V loaders), the Q front and the Q Tensor Memory (to `mma`) on `prologue_utccp` (commit) |
| `mma` | warp 12 of CTA 0, one per cluster, re-entered per block | first entry: `prologue_utccp` → the Q front and the Q Tensor Memory (change 5), kept until the last block. QK(k): P from the launch at k = 0, else from `p_free` (k-1); arms/takes `k_part0_ready` (both CTAs' K part 0) → `qk_part_done` (commit) gives it; arms/takes `k_part1_ready` → `qk_done` (commit) gives P and K part 1. PV(k-1): `so_ready` → both CTAs' S and O; arms/takes `v_part0_ready` → `sv_part_done` gives V part 0 (empty on the last block); arms/takes `v_part1_ready` → `sv_done` gives V part 1, S and O, and on the last block also V part 0, the Q front and the Q Tensor Memory |
| `k_load` | warps 4-7, one per CTA, re-entered per block | its 16 index cells (R, returned) and the 16 rows' source boxes (R, clipped to the tensor, kept); its rows of part 0: launch at k = 0, else `qk_part_done` (k-1) → `k_part0_ready` (target); part 1 likewise from `qk_done` → `k_part1_ready` |
| `v_load` | warps 8-11, one per CTA, re-entered per block | first entry: its V pieces inside the Q tail from `prologue_utccp`, the rest from the launch; per block its rows of part 0 from `sv_part_done` (k-1) → `v_part0_ready` (target), of part 1 from `sv_done` (k-1) → `v_part1_ready`; index cells and source boxes as `k_load` |
| `valid-mask-block` | warp 13 lanes 0-15, per block | its 8 index cells (R, returned); `k_valid_free` (k-2; init for k < 2) → its mask byte → `k_valid_ready` |
| `softmax` | warps 0-3, one per CTA, re-entered per block | per block: `qk_done` → the warp's P lanes → `p_free`; `k_valid_ready` → its 8 mask bytes (R) → `k_valid_free`; `row_max_exchange` ids `2k` (the peer's cell back, its own cell taken) and `2k+1` (own cell given, peer's cell taken); S fragment and O lanes from the launch at k = 0, else from `sv_done` (k-1) → `so_ready` (k). Epilogue: `row_sum_exchange`; `max_logits`/`lse` cells (threads < 64) and the `attn_sink` cell from and back to the launch; last `sv_done` → O lanes, S fragment (back to the launch), its 4 `o_smem` rows (over Q front and V); per step `output_exchange` gives its row, warp 0/1's elected lane takes the step's staging block (W) and the output box (W) from the launch; after change 2 both return to the launch; O lanes and the peer's sum cell return to the launch |

Launcher ids: a lane's own cells use its thread id; a warp's Tensor Memory lanes use one id for the whole warp
(the 32 lanes' takes form one collective loan). Each block handoff id is the block index `k`, at `(k % 2, (k // 2) & 1)` exactly as the source computes it; the
softmax's `sv_done` take of block k-1 and the MMA's `p_free`/`so_ready` takes use the source's `k - 1` positions. A
target give claims the issuing lane's earlier gathers of the bytes it gives (per warp: 4 row groups x the part's
column atoms, 4 rows x 64 columns each). Gives nobody takes are the last block's (`qk_part_done`, `qk_done`,
`p_free`, `k_valid_*`); none of their bytes is touched again.

Checks of decomposition.md §1.3: every handoff is a source wait/arrive pair; every take/give uses `k`, which every
role already keeps. V part 0 of the last block and the Q front move to the last `sv_done` because the softmax waits
only that barrier before writing `o_smem` over them (the legacy plan's "final PV completion must remain visible
across these aliases"). Merging the two K parts (or V parts) would lose `qk_part_done` (`sv_part_done`); merging
softmax and MMA would lose `p_free`/`so_ready`. Memory is declared at its physical byte offsets through raw `pool.alloc`
views of the union region (`q_phys`, `v_phys`, `k_phys`, `o_phys`, as the legacy and head64 ports); a `.view()` of a
swizzled buffer is logical, not physical.

Differences from head64: two CTAs and `cta_group::2` (every permission of the MMA covers both CTAs; four links cross
the pair); one physical K, V and S buffer with a two-generation ring (head64: a three-stage K arena reused as V); K
and V loaded separately, each in two parts with their own completion; the Q tail copied once into Tensor Memory and
aliased by V (head64 copies Q NoPE and RoPE and aliases Q NoPE with K stage two); no `cp.async` K RoPE path (RoPE
columns are part of K); one warpgroup-wide max exchange (head64 has an extra pair exchange).

## Differences from the original

The links spell the source's waits, arrives, commits and arms; the CUDA also declares the four unused physical alias
pointers (`q_phys`, `v_phys`, `k_phys`, `o_phys`). Five changes; 3, 4 and 5 repair defects (1 is kept as in the original) of the original (frontier.py
`defects`):

1. **Cluster scope on `p_free` and `so_ready`.** CTA 1's softmax threads arrive on CTA 0's barriers with
   `mbarrier.arrive.shared::cluster.b64`, and CTA 0's MMA waits with an unqualified `try_wait.parity`. PTX ISA 9.3
   §9.7.14.16.16 (`mbarrier.arrive`): "If the `.sem` qualifier is absent, `.release` is assumed by default ... If
   the `.scope` qualifier is not specified then it defaults to `.cta`." §8.7: two operations are morally strong only
   if "each operation is strong and specifies a scope that includes the thread executing the other operation";
   §8.7.1: conflicting accesses "not related in causality order and ... not morally strong" are a data race. So
   nothing orders CTA 1's S stores and O rescale before CTA 0's PV, or its P loads before the next QK. Same defect
   as the accepted 1d1d (`with_sf`, `tmem_empty`) and swiglu (`acc_empty`) ports; FlashMLA's `phase1.cuh` (180,
   284: `arrive(0u)`) arrives the same way. Kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).
2. **Output stores.** The eight TMA stores (989, 1003) are issued without a bulk async-group and never waited on.
   Each store commits a group and warps 0 and 1 wait `cp.async.bulk.wait_group 0` after the epilogue loop, before
   the output returns to the launch (head64 change 2). PTX states no requirement for the issuing thread to wait
   before exit; the checker requires the writes to complete before the launch observes the output. Not a defect.
3. **Tensor Memory deallocation fences.** The four warps' last `tcgen05.ld` (939-944) are not fenced before the
   deallocation. Each softmax thread issues `tcgen05.fence::before_thread_sync` after the epilogue loop, before the
   pair synchronization of change 4 (the synchronization that reaches both deallocating warps; inside the unrolled
   loop it would need a branch on the last step). PTX 9.3 §9.7.17.5: "A thread needs to fence all its accesses to the
   tensor memory that it wants to order with other accesses to the tensor memory from other threads." No
   `tcgen05.fence::after_thread_sync` before the synchronous deallocation (impl-contracts M-life).
4. **Pair synchronization before the `cta_group::2` deallocation.** Each CTA's warp 0 deallocates after its own
   warpgroup barrier only; nothing orders the peer CTA's epilogue loads before it. PTX 9.3 §9.7.17.7.1: "If
   `.cta_group::2` is specified, issuing warp and peer CTA warp must synchronize Tensor Memory accesses before
   attempting to collectively deallocate the Tensor Memory". FlashMLA (`phase1.cuh` 384-386) is the same. Repair,
   inside the softmax role (the other roles still exit as in the source): after change 3's fence the warpgroup
   joins at named barrier `BAR_TMEM_FIN` (1; the source uses only 0), warp 0's elected lane arrives
   `.relaxed.cluster` on the peer CTA's `tmem_fin` (a new one-arrival mbarrier), warp 0 waits `.relaxed.cluster`
   on its own, then deallocates (M-tcgen, as the gemm overlap teardown). A `barrier.cluster` of every thread after
   the role dispatch also repairs it, but keeps every role alive to the end: ptxas then no longer keeps the MMA
   loop's descriptors uniform (`R2UR` before `UTCHMMA` 83 to 179) and the kernel ran 1.10x.
5. **The Q-tail copies complete before the MMAs read them.** The MMA warp copies the Q tail with 48
   `tcgen05.cp.64x128b.warpx2::02_13` of 4 columns each (1206-1218) and its part-1 MMAs read A from 8-column groups
   (1406), with no wait. PTX ISA 9.5 §9.7.18.6.2 pipelines "tcgen05.cp.<not .4x256b>.cta_group::N (writes) ->
   tcgen05.mma.cta_group::N (A and metadata reads) (same N and address)": the copy at column 324 does not have the
   address of the MMA operand at 320 that reads it, so nothing orders it before the read (MK: unordered write/read
   on the Q Tensor Memory). FlashMLA (`phase1.cuh` 520) is the same. Repair: the MMA warp waits `prologue_utccp`
   (its own commit, phase 0) once after issuing it; the existing `tcgen05.fence::after_thread_sync` after the K
   waits orders the MMAs after it. PTX 9.3's table has no address condition; this follows 9.5.
6. **The K part-1 and V halves armed by the loaders** (port difference). The source's MMA warp executes
   `mbarrier.arrive.expect_tx` on `k_part1_ready`, `v_part0_ready` and `v_part1_ready` (1375, 1475, 1501) and then waits
   on each, with the block's earlier MMAs still in flight: an arrival and its wait in one Tile occurrence are a give
   and its take there (decomposition.md §1.3), and those MMAs keep the MMA's memory from crossing a cut. CTA 0's first
   K (or V) loader warp arms the barrier, with the same byte count, after its stage wait and before its copies; the MMA
   only waits. Same arrival count (one) and bytes. `k_part0_ready` keeps the source's arm, in a Task of its own.

## Frontiers

Not persistent: a CTA pair serves one query. Reuse is across blocks inside a pair: the two-stage barrier ring and the
single K, V, S, P and O buffers. Block k = 2 reuses stage 0 at phase 1; k = 4 returns to stage 0, phase 0. The main
small frontiers therefore use topk 640 (5 blocks); D_QK 576 mode frontiers use topk 384 (3 blocks). D_QK 512
frontiers use topk 1408 (11 blocks): the smallest multiple of 128 above 1280, so that FlashMLA's dispatch
(`_flashmla_regular_dispatch_reason`, 195-200; at most 1280 goes to the small-topk kernel) selects this kernel.
The pair meets through CTA 0's barriers (both CTAs' gathers and Q TMA, both CTAs' `p_free` and `so_ready`), the
multicast commits and the deallocation handshake; pairs share nothing.
On the GPU every frontier runs its checker data (Q, KV and indices at the frontier's strides, sink, lengths).

| Frontier | Shape | Reaches |
|---|---|---|
| `dqk576_kv8192_sink_rescale` | s_q 2, topk 640, sink | `local_hoist`; both rescale branches: block 2's keys scaled so the row maximum rises by more than 6 (log2) at k > 0, flat elsewhere (790-804, 848) |
| `dqk512_kv8192` | s_q 2, topk 1408, no sink | `recompute`; the `-inf` sink path (921) |
| `dqk512_kv32768`, `dqk576_kv65536` | s_q 1, topk 1408 and 384 | both `hoist` forms |
| `dqk512_kv65536` | s_q 1, topk 1408 | `encode` |
| `dqk576_topk_length_invalid` | s_q 4, topk 640, `have_topk_length` with lengths 0, 1, 129, 640, `inject_invalid_indices` | 1 to 5 blocks per query; length 0: all masked, `real_mi = -inf`, zero-output path without O loads (872-874, 932-938); out-of-bounds gather rows |
| `dqk576_skip_block2` | s_q 2, topk 640 | k = 2: CTA 0's half all `-1`, CTA 1's half all `s_kv` (both skip tests, both parts) |
| `dqk576_padded_strides` | s_q 2, topk 512, `stride_kv_s_kv = d_qk + 32`, `stride_indices_s_q = topk + 32` | the strided TensorMaps and index rows (the strides are `get_kernel` arguments; `Example.arguments` passes them) |
| `large_dqk576_kv8192_sq2_topk2048` | s_q 2, topk 2048 (16 blocks), sink | the benchmark's per-pair blocks, `local_hoist` |
| `large_dqk512_kv65536_sq2_topk2048` | s_q 2, KV 65536, topk 2048, D_QK 512, sink | the same on the D_QK 512 path (`encode`) |

(FlashMLA's `flash_mla_sparse_fwd` dispatcher only selects among this
kernel, head64 and small-topk; it has no device code and is covered by the three ports.)

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 the two-stage ring and the single K, V, S, P, O buffers over 5 and 11 blocks | `dqk576_kv8192_sink_rescale`, `dqk512_kv8192` | small | `no_k_part0_give` (TMA gathers on CTA 0's barrier), `no_k_part0_return` (commit), `no_s_give` (cross-CTA thread arrive), `no_valid_return` (local ring release), `no_row_max_publish` (named barrier), `no_s_proxy_fence` (proxy fence; O rescaled) |
| S2 top-k length 0 (one fully masked block, the zero-output path), out-of-bounds gather rows; a block whose rows are all invalid (`complete_tx` credit) | `dqk576_topk_length_invalid`; `dqk576_skip_block2` | small | `skip_whole_part_take`, `skip_rows_released` (a skipping warp's rows stay with the MMA warp) |
| S3 the prologue (Q TMA of both CTAs, the Q-tail copy, its alias with V), the last block (V part 0 and the Q front on the last `sv_done`), the epilogue and the deallocation; per-query lengths 1, 129; strided rows | every frontier; `dqk576_topk_length_invalid`, `dqk576_padded_strides` | small | `no_copy_wait` (change 5), `no_q_tail_give`, `last_v_part0_on_part_done`, `no_output_row_give` (named barrier in the epilogue), `no_output_wait` (change 2, bulk `wait_group`), `no_dealloc_fence` (change 3), `no_max_logit` |
| S4 the pair: CTA 1's arrivals on CTA 0's `so_ready`, `p_free` (the source's `.cta` scope, W-scope); the deallocation handshake; CTA 1's gathers on CTA 0's barriers (an assumption, Known gaps) | every frontier | small | `no_pair_sync` (change 4) |
| S5 D_QK 576 and 512; the four descriptor forms; attention sink or not (the `-inf` sink path); per-query top-k length; padded strides | the mode frontiers in the table above | small | the S1 controls on both D_QK (`cta_scope_so_ready`, `no_s_proxy_fence` on 576) |
| S6 schedule | none: a pair's query is its launch index | unreachable | |
| S7 the benchmark's per-pair work (16 blocks) | `large_dqk576_kv8192_sq2_topk2048`, `large_dqk512_kv65536_sq2_topk2048` (est. 1 s each) | large | |
| pressure | `pressure_regular_dqk576_hq128_s4096_kv8192_topk2048`, `pressure_regular_dqk512_hq128_s4096_kv65536_topk2048` (4096 pairs; est. 1350 s each from the recorded 64-query frontiers, 21 s) | pressure | |
| PDL | none: no `griddepcontrol` | | |

- Replaced the large `large_dqk576_kv8192_sq64_topk2048`, `large_dqk512_kv65536_sq64_topk2048` (64 pairs; pairs
  share nothing) by the same top-k at two queries; added the two benchmark rows as pressure frontiers.
- `gpu_only`: every `CONFIGS` row is a benchmark row (`covering` chooses none).
- Controls 26 -> 16. Kept every repair's (changes 1-5) and every control a `Defect` names. Removed by class:
  `no_k_part1_give`, `no_v_part0_give`, `no_v_part1_give`, `no_q_give` (`no_k_part0_give`: a loader's target give
  on CTA 0's barrier), `no_k_part1_return`, `no_v_part0_return` (`no_k_part0_return`: a commit returning a buffer
  part), `no_p_return` (`no_s_give`: a cross-CTA thread-arrived handoff per block), `no_valid_give`
  (`no_valid_return`: the local mask ring), `no_row_max_return` (`no_row_max_publish`), `no_row_sum_give`
  (`no_output_row_give`: the epilogue's named barrier).
- Repair controls: one site each.

Cost series (D_QK 576, KV 8192, sink): `queries` s_q 4, 8, 16 at topk 2048; `topk` 512, 1024, 2048 at s_q 4.
GPU and bench cases: `CONFIGS` (164-176: s_q 4096, topk 2048, KV 8192/32768/65536, D_QK 512/576, sink).

Structural cases: every small frontier, `approved_difference` = the changes above.

## Known gaps

- **Asynchronous arrivals across the pair.** CTA 1's gathers and Q TMA complete on CTA 0's barriers, and the
  multicast commits on CTA 1's, observed by CTA-scope waits. MK accepts this as an assumption (impl-contracts
  M-scope: PTX "does not state which waits observe it"). M-life does not check multicast asynchronous arrivals
  against the target's exit (impl-contracts §4).
- **`barrier.cluster` and exited threads.** PTX 9.3 §9.7.14.2: `barrier.cluster.wait` waits for "all non-exited
  threads of the cluster". MK counts every warp of the cluster, so a barrier only some roles execute deadlocks in
  MK (change 4 therefore uses an mbarrier handshake instead).
- **Upstream checkers.** Racecheck and Synccheck (an interface of `mvtools.example`, not run yet) have no verdicts
  for this original; head64's Racecheck asked for review of reads through its output-staging alias, and `o_smem`
  over the Q front and V may do the same.
