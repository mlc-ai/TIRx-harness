# FlashMLA sparse prefill head128 small-topk phase-1 migration plan

## Pinned original

`original.py` is a byte-for-byte snapshot of the source below.

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashmla/sparse_prefill_head128_small_topk_phase1.py"
sha256 = "5707a43152e408e3f8d84b5d6c6580478b67fd7f73e6c482c2a2b28ff2d61465"
```

The legacy port (since removed) ports an older release of the same kernel with
the old marker API (`mk.boundary`, `mk.tile`). Its original, normalized to the current spelling and compared by AST,
equals this kernel body and its `prepare_host`. The normalization: `If/Then/Else/While` to `if_/then_/else_/while_`,
`Cast(ty, x)` to `cast(x, ty)`, `reinterpret(ty, x)` to `reinterpret(x, ty=ty)`, `decl_buffer` to `decl_tensor`
without `elem_offset` (the 0.1.0 data pointer carries the allocation offset: 32768 and 55552 are the offsets of
`k_smem` and `is_k_valid`), `SW128B`, the `ptr_byte_offset` type argument, `thread_id_in_wg`, and the launch
declaration. The legacy program is a reference for its declarations only. The port starts from this source.

## Kernel

FP32-accumulated BF16 sparse attention, D_QK = D_V = 512, 128 heads, top-k ≤ 1280 in 64-key blocks. A cluster of two
CTAs (16 warps each, `cta_group::2`) computes one query: CTA `c` holds heads `64c..64c+63` of Q and columns
`256c..256c+255` of every gathered K row. The grid is `2·s_q` CTAs (l. 351-357); clusters are persistent: each role
walks the cluster launch control (CLC) job stream itself (`CLCJobScheduler`, l. 425-472), so a cluster computes
more than one query when not all clusters are resident. The launch sets `programmatic_stream_serialization`
(l. 356).

"Small top-k" is a different kernel from the regular head128 one: persistent with CLC, one four-stage K ring whose
stage is also the PV's V operand, Q copied into Tensor Memory and used as the QK's A operand, and the output of
query `j-1` written while query `j` runs, through the Q staging buffer.

Roles (l. 1471-1494):
- Warps 0-3 (`q_load_output`, l. 663-788). Warp 0's elected lane TMA-loads the CTA's Q into `q_smem`
  (l. 675-690), completing on CTA 0's `q_full`. In CTA 0 it then arms `q_full` (131072 bytes, l. 697-700), waits
  it (l. 701), waits `tq_ready` (l. 702), copies both CTAs' Q into TMEM with 16 `tcgen05.cp.cta_group::2`
  (l. 712-740) and commits `q_consumed` to both CTAs (l. 741-746). From the second query on, all 128 threads write
  the previous query's output (`store_output`, l. 549-661): wait `li_full` and read the row scale, arrive
  `li_empty`; wait `q_released` and load O from TMEM in four chunks; at the first chunk wait `q_consumed` (Q is in
  TMEM, so `q_smem` is free) and acknowledge it on CTA 0's `tq_consumed` (one lane per warp); at the last chunk
  arrive on CTA 0's `t_out_empty`; write the scaled BF16 rows into `q_smem`; `bar.sync 0, 128`; warp 0's lane
  TMA-stores `q_smem` and commits a bulk group. Before the next Q load the same lane waits that group (l. 673). On
  the first query the threads only wait `q_consumed` and acknowledge (l. 758-766). After the last job: wait the
  group (l. 774), `bar.sync 0, 128` (l. 775), write the last output the same way with the second tensor map, and
  `griddepcontrol.launch_dependents` (l. 564-566). Warp 0 then deallocates TMEM (l. 784-787).
- Warps 4-7 (`kv_gather`, l. 790-863), one elected lane each. Per block: load 16 indices (l. 805-815), wait the
  stage's `k_empty` (l. 816-819), issue 16 `tile::gather4` TMAs (4 rows × 64 columns each) into the stage, completing
  on CTA 0's `k_ready` (l. 821-860).
- Warp 8, CTA 0 only (`qk_pv_issue`, l. 868-1067), elected lane. Per query: wait `q_consumed` (l. 880). Per block
  `k`: wait `p_empty` (l. 885-888), arm `k_ready` (65536 bytes, l. 889-894; the port's loader arms it, change 6), wait it (l. 895-897), fence, 16 QK MMAs
  (A = Q TMEM columns 256.., B = the K stage, D = P columns 384..447), commit `umma_ready` to both CTAs, and after
  the last block `tq_ready` (l. 943-958). For block `k-1`: wait `so_full` (l. 963-966) and, for the query's first
  PV, `t_out_empty` (l. 967-971), fence, 8 PV MMAs (A = S in shared memory, B = the same K stage, D = O columns 0..255)
  (l. 981-1039), commit `softmax_ready` and `k_empty[stage]` to both CTAs (l. 1041-1056). After the query:
  `tcgen05.fence::before_thread_sync` and commit `q_released` to both CTAs (l. 1059-1065).
- Warp 9 lanes 0-7 (`valid_mask`, l. 1071-1140). Per block each lane loads 8 indices, packs the valid bits into one
  byte, waits `valid_empty`, stores `is_k_valid[stage, lane]` and arrives `valid_full` (l. 1124-1137).
- Warp 10 (`clc`, l. 1143-1157), elected lane: in CTA 0 waits `clc_empty` and issues
  `clusterlaunchcontrol.try_cancel ... multicast::cluster::all` (l. 438-448); in both CTAs arms its own
  `clc_response_ready` with 16 bytes (l. 449-452). Warp 11 is idle; warp 8 of CTA 1 has no role.
- Warps 12-15 (`softmax`, l. 1159-1469). Per block: wait `valid_full` and `umma_ready`, fence, load 32 own and 32
  peer P columns (l. 1191-1211), `wait::ld`, `fence::before_thread_sync`, arrive on CTA 0's `p_empty`
  (l. 1212-1220). Lanes `l` and `l ^ 64` hold the two partial products of one head: each warp stores its peer half
  into `p_exchange[w ^ 2]`, `bar.sync 2 + (w & 1), 64`, adds the peer's half (l. 1239-1300); exchanges the row
  maximum through `rowwise_max_buf` around the second `bar.sync` (l. 1305-1312). It then waits `softmax_ready`
  (l. 1358-1361), `fence.proxy.async`, writes its S stripes (l. 1363-1380), rescales O in TMEM when the maximum
  grew by more than 6 and `k > 0` (l. 1381-1405), `fence.proxy.async`, arrives on CTA 0's `so_full` and on
  `valid_empty` (l. 1406-1419). Per query: wait `li_empty`, exchange the row sums through `rowwise_li_buf` around
  `bar.sync 1, 128`, the threads `< 64` read the attention sink, store the row scale and arrive `li_full`, and store
  `max_logits` and `lse` (l. 1424-1467).

Barriers (allocation l. 395-412, counts l. 479-494 and 518-543; initialized by warps 1 and 3, `fence.mbarrier_init`,
`cluster_sync` at l. 545):

| Barrier | Count | Arrivals | Waits | Orders |
|---|---|---|---|---|
| `q_full` (CTA 0) | 1 | Q TMA of both CTAs, CTA 0's arm | CTA 0 Q copier | Q TMA → `tcgen05.cp` |
| `q_consumed` | 1 | copier's commit, multicast | MMA (Q TMEM); warps 0-3 of both CTAs (`q_smem`) | Q copied → QK; → output staging |
| `tq_consumed` (CTA 0) | 8 | one lane per warp 0-3 of both CTAs | CTA 0 Q copier, before the next arm | `q_consumed`'s generation (no data) |
| `tq_ready` (CTA 0) | 1 | MMA commit after the last QK | Q copier | Q TMEM free → next `tcgen05.cp` |
| `k_ready[4]` (CTA 0) | 1 | gathers of both CTAs, MMA's arm | MMA | K stage full |
| `k_empty[4]` | 1 | MMA commit after the stage's PV, multicast | gather lanes of each CTA | K stage free |
| `p_empty` (CTA 0) | 256 | softmax threads of both CTAs | MMA, before the next QK | P TMEM free |
| `umma_ready` | 1 | MMA commit after QK, multicast | softmax | P TMEM written |
| `so_full` (CTA 0) | 256 | softmax threads of both CTAs | MMA, before PV | S written, O rescaled (change 1) |
| `softmax_ready` | 1 | MMA commit after PV, multicast | softmax, before writing S | S read; O written |
| `q_released` | 1 | MMA commit after the last PV, multicast | warps 0-3 | O final |
| `t_out_empty` (CTA 0) | 256 | warps 0-3 of both CTAs, after the last O chunk | MMA, before a query's first PV | O TMEM free |
| `li_full` | 64 | softmax threads `< 64` | warps 0-3 | row scales written |
| `li_empty` | 128 | warps 0-3 | softmax | row scales read |
| `valid_full[4]` | 8 | warp 9 lanes 0-7 | softmax | mask stage written |
| `valid_empty[4]` | 128 | softmax | warp 9 | mask stage read |
| `clc_response_ready` | 1 | `try_cancel` multicast, local arm | every role's scheduler | CLC response written |
| `clc_empty` (CTA 0) | 539 | every scheduler reader of both CTAs | CTA 0 CLC issuer | response read → next `try_cancel` |

539 = 2 × (128 + 4 + 8 + 1 + 128) + 1: warps 0-3, the four gather lanes, the eight mask lanes, the CLC lane and the
softmax threads of each CTA, and CTA 0's MMA lane. Named barriers: 0 (128, warps 0-3; l. 650, 775), 1 (128, softmax;
l. 1430), 2 and 3 (64, softmax warps 0/2 and 1/3; l. 1253, 1306). Bulk groups: warp 0 commits each output store
(l. 661) and its elected lane waits all groups at the next Q load (l. 673) and before the final drain (l. 774); the
final store's group is never waited. `cluster_sync` at l. 545 and l. 1496.

TMEM (512 columns, `tcgen05.alloc.cta_group::2` by warp 2, l. 507-514): O columns 0-255 (two N halves), Q 256-383,
P 384-447.

Shared memory (`assert pool.offset == 222500`, l. 416): `q_smem` 64×512 BF16 (Q, then output staging),
`k_smem` 4 stages × 64 rows × 256 columns BF16 (K and V), `s_smem_gemm` 64×64 BF16 (S), `p_exchange` 4×1024 words,
`rowwise_max_buf` and `rowwise_li_buf` 128 floats each, `is_k_valid` 4×8 bytes, `clc_response` 16 bytes.

Sparse index path: per block, warps 4-7 and warp 9 read the same 64 indices of `indices[s_q·stride + 64k ..]`. The
gather issues every row: an index outside `[0, s_kv)` is a TMA row outside the tensor map, filled with zeros, with
its bytes still counted, so `k_ready` always completes on 65536 bytes (there is no `complete_tx` path). The mask
marks a key valid when `0 ≤ index < s_kv` and its position is below the query's `topk_length` (when present); the
softmax replaces invalid logits with `-inf` bits. A query with length 0 still runs one all-invalid block
(`max(ceil(len/64), 1)`, l. 801, 879, 1083, 1169).

## Decomposition

A role's item is a query (`jobs.block_idx // 2`) or a block `k` of it. The CLC walk between items is two tasks:
`clc_issue` (CTA 0's issuer takes both CTAs' response from `clc_empty`, `try_cancel` gives it on
`clc_response_ready`; CTA 1's lane only arms) and `clc_response` (every reader takes its CTA's response from
`clc_response_ready` and returns it on `clc_empty`, the 539 arrivals). Each role keeps one task occurrence per CTA,
which it re-enters for every query and leaves for the CLC step; only the Q copy is one occurrence per query. The
per-CTA occurrences are forced by memory that crosses queries without a handoff the source keys on its own counters:
- warps 0-3: the store of query `j-1`'s output completes at the `wait_group` before query `j+1`'s Q load (l. 673), by
  the same lane, and nothing the source keeps says there whether a store is outstanding (the first two queries have
  none);
- softmax: the row-sum cells 64-127 a thread `< 64` writes are read by its partner after `bar.sync 1` and come back
  only at the next query's first pair barrier;
- the MMA keeps each K stage from its QK to the matching PV, one iteration later.

| Task | Instance | Takes / gives |
|---|---|---|
| `query_output` | warps 0-3, one per CTA | Q load (warp 0's elected lane): `q_smem` from the launch on the first query, afterwards held; the Q box from the launch (kept: the lane never observes the copy) → `q_full` (target). First query: `q_consumed` → the lane keeps `q_smem`; one lane per warp gives `tq_consumed`. Output of query `j-1`: `li_full` → its scale cell (R) → `li_empty`; `q_released` → its O rows; `q_consumed` → its four 128-byte staging rows; one lane per warp gives `tq_consumed`; O rows on `t_out_empty`; `output_sync` hands the rows to warp 0's lane; the out box from the launch (collected); store, `commit_group`; the next Q load's `wait_group 0` completes it inside the occurrence. Drain: `wait_group`, `output_sync` (l. 775) hands the rows out, the same output step without `tq_consumed` (its `q_consumed` take holds nothing); after the last store `wait_group 0` and every out box and `q_smem` back to the launch |
| `copy_query` | CTA 0 warp 0's elected lane, per query | `tq_consumed` (previous query, count-only); arms `q_full` (`tx` 131072, no memory); `q_full` → both CTAs' `q_smem`; `tq_ready` (init on the first query) → Q TMEM; `tcgen05.cp` → `q_consumed` (commit, CTAs 0-1): `q_smem` and Q TMEM |
| `gather_kv` | warps 4-7's elected lanes, one per CTA | per block: 16 indices from the launch and back; `k_empty` (init on the first cycle) → its 16 pieces of 4×64; the clamped source windows from the launch (kept) → `k_ready` (target) |
| `attention_mma` | CTA 0 warp 8's elected lane, one per CTA | per query `q_consumed` → Q TMEM; per block `p_empty` (init first) → P; arms `k_ready` (`tx` 65536); `k_ready` → the K stage of both CTAs; `umma_ready` (commit) gives P; `tq_ready` (commit, last block) gives Q TMEM; `so_full` → S and O (after the first block); `t_out_empty` (init on the first query) → O for the first PV; `softmax_ready` (commit) gives S, and O except after the last block; `k_empty` (commit) gives the stage; `q_released` (commit) gives O |
| `mask` | warp 9 lanes 0-7, one per CTA | per block 8 indices from the launch and back; `valid_empty` (init first) → `is_k_valid[stage, lane]` → `valid_full` |
| `softmax` | warps 12-15, one per CTA | from the launch at the start, back at the end: its `p_exchange[w ^ 2]` slots, `rowwise_max_buf[idx ^ 64]`, and for `idx ≥ 64` `rowwise_li_buf[idx]`. Per block: `valid_full` → its mask word (R) → `valid_empty`; `umma_ready` → its warp's P rows → `p_empty`; `pair_exchange` twice (slots and maximum cells; on the first block also the row-sum cell `idx + 64` from the partner); `softmax_ready` (init on the first block) → its S stripes, and O when `k > 0` → `so_full`. Per query: `li_empty` → cell `idx - 64` (threads `≥ 64`); `li_exchange`; threads `< 64` give their cell on `li_full`; the sink cell from the launch (kept), `max_logits` and `lse` cells from the launch and back |
| every role | per query | the query's `topk_length` cell from the launch, kept (a read-only input, as head64's) |

Links, each on the source's barrier:

| Link | Contract | Notes |
|---|---|---|
| `launcher` | `mk.link()` | |
| `q_full`, `k_ready` | `Mbarrier`, `domain="cluster"` | both CTAs' copies complete on CTA 0's barrier; CTA 0 arms it locally |
| `q_consumed`, `softmax_ready`, `k_empty` | `Mbarrier`, `cta_group=2`, `cta_mask=3` | commits to both CTAs |
| `umma_ready`, `q_released` | `Mbarrier`, `cta_group=2`, `cta_mask=3` | |
| `tq_ready` | `Mbarrier`, `cta_group=2` | CTA 0 only |
| `p_empty`, `t_out_empty` | `Mbarrier`, `remote=0` | |
| `so_full` | `Mbarrier`, `remote=0` | S and O |
| `clc_ready_l` | `Mbarrier` on `clc_response_ready` | the response, a multicast target give |
| `clc_empty_l` | `Mbarrier`, `remote=0` | the response back to CTA 0 |
| `tq_consumed` | `Mbarrier`, `remote=0` | count-only, the source's CTA scope |
| `valid_full`, `valid_empty`, `li_full`, `li_empty` | `Mbarrier` | local |
| `output_sync`, `li_exchange` | `NamedBarrier(count=128, rendezvous=True)` | barriers 0 and 1 |
| `pair_exchange` | `NamedBarrier(count=64, rendezvous=True)` | barrier `2 + (w & 1)` |

`q_consumed`, `q_released`, `umma_ready` and `softmax_ready` are plain `MBarrier`s in the source that receive
commits; the links use the same barrier typed as a `TCGen05Bar` (no code). Takes whose source already fences keep the
source's fence (none is added). Init gives, after the barriers' initialization: on CTA 0's `p_empty`,
`t_out_empty` and `tq_ready` (waited only there) the pair's Tensor Memory, given once by CTA 0; on each CTA's
`k_empty` and `valid_empty` per stage, `softmax_ready` and `li_empty` that CTA's own shared memory. Permissions name the
physical bytes of `q_smem` and `k_smem` through flat views allocated over them after the source's `pool.offset`
assert.

## Differences from the original

The links spell the source's waits, arrives and commits. Changes 2-4 repair defects of the original (1 is kept as in the original) (frontier.py
`defects`, each with the control that restores the original); change 5 is a port difference.

1. **Cluster scope for cross-CTA thread arrivals.** CTA 1's threads arrive on CTA 0's `p_empty` (l. 1214-1220),
   `so_full` (l. 1407-1413), `t_out_empty` (l. 591-597) and `clc_empty` (l. 458-466) with the default
   `.release.cta`, and CTA 0 waits with `.acquire.cta`. PTX 8.7: operations are morally strong only if "each
   operation is *strong* and specifies a *scope* that includes the thread executing the other operation"; 8.7.1:
   conflicting operations "are in a *data-race* if they are not related in *causality order* and they are not
   *morally strong*". Kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope).
2. **`tcgen05.fence::after_thread_sync` after `q_released`.** Warps 0-3 load O (l. 573) right after the wait
   (l. 563). PTX 9.7.17.6.4.2: "As `tcgen05.ld` is an asynchronous operation, the instruction
   `tcgen05.fence::after_thread_sync` is needed." The take emits it.
3. **`tcgen05.fence::before_thread_sync` before `t_out_empty`.** Each thread of warps 0-3 arrives (l. 597) after its
   last O load with only `tcgen05.wait::ld`. PTX 9.7.17.6.4.4: "the producer threads that issue the asynchronous
   `tcgen05` instructions must explicitly wait for the instructions' completion before synchronizing with the
   consumer threads", with the example `tcgen05.ld; tcgen05.wait::ld; tcgen05.fence::before_thread_sync;
   mbarrier.arrive.relaxed.cluster`. In the drain the fence also orders the last loads before the deallocation.
4. **Tensor Memory deallocation.** Warp 0 of each CTA deallocates (l. 784-787) with no synchronization with the
   peer CTA's TMEM accesses. PTX 9.7.17.7.1: "If `.cta_group::2` is specified, issuing warp and peer CTA warp must
   synchronize Tensor Memory accesses before attempting to collectively deallocate the Tensor Memory". The
   deallocation moves after the final `cluster_sync` (l. 1496).
5. **Final output store.** The last store's bulk group is never waited. Warp 0's elected lane now executes
   `cp.async.bulk.wait_group 0` after the final commit, before the output and `q_smem` return to the launch. PTX
   states no requirement for the issuing thread to wait before exit; the checker requires the writes to complete
   before the launch observes the output (as head64's change 2).
6. **`k_ready` armed by the loader** (port difference). The source's MMA warp arms `k_ready` (l. 889-894) and then
   waits on it (l. 895-897), with the previous block's MMAs still in flight: an arrival and its wait in one Tile
   occurrence are a give and its take there (decomposition.md §1.3), and those MMAs keep the MMA's memory from crossing
   a cut. CTA 0's first gather warp arms it (65536 bytes) after its `k_empty` wait and before its copies; the MMA only
   waits. Same arrival count (one) and bytes.

The generated CUDA also differs where the contracts spell an instruction differently with no effect: waits carry a
`^ 0` on their parity, the two flat views are declared, unused.

## Warnings

- **Programmatic dependent launch.** The launch sets `programmatic_stream_serialization` and the kernel calls
  `griddepcontrol.launch_dependents` (l. 566), but no thread executes `griddepcontrol.wait`. PTX 9.7.14.14: "If the
  prerequisite grid is using `griddepcontrol.launch_dependents`, then the dependent grid must use
  `griddepcontrol.wait` to ensure correct functional execution." This applies when the preceding grid triggers
  early, which includes this kernel following itself. Which grid precedes is the host's stream order; MK checks a
  kernel alone (TIRx-harness tools/docs/megaverify/checker-design.md §3.17). `program.py` exposes the source's mode (`enable_pdl`, default true, as the
  source). The checker and structural cases use `enable_pdl=False`, compared with a transient specialization of the
  snapshot with the attribute off (`original.py` stays unchanged); the PDL launch path is not checked. GPU cases use
  the source's mode on both sides.

## Frontiers

Every case on `sm_100a`, `h_q` 128, `d_qk` 512; `num_sm` limits resident clusters in NumSim (`checker_options`), so
`num_sm=2` makes one cluster compute every query through CLC. `pattern="rescale"` makes Q and K constant with key
rows 64-127 large (block 1 raises the maximum by about 8 in log2 units: the rescale branch; later blocks do not).
Clusters are persistent: CLC hands queries out at run time; a cluster keeps its four-stage K and mask rings and its
per-query barriers across queries, and writes query `j-1`'s output while `j` runs. The pair meets through CTA 0's
barriers (both CTAs' gathers and Q TMA, their `p_empty`, `so_full`, `t_out_empty`, `tq_consumed`, `clc_empty`
arrivals) and the multicast commits; clusters meet only in the CLC.

Small:
- `one_query_topk64`: `s_q` 1, `s_kv` 256, sink. One block; the first-query path and the drain only.
- `persistent_sq4_topk320_sms2`: four queries, 20 blocks on one cluster: steady output with `tq_consumed`, every
  depth-1 barrier reused four times, the K and mask rings wrapped five times, five CLC responses; O rescales.
- `persistent_lengths_strides_sms2`: `s_q` 4, topk 512, `topk_length` `[0, 1, 129, 385]` (an all-invalid single
  block, partial blocks), `stride_kv_s_kv` and `stride_indices_s_q` 544, sink.
- `persistent_invalid_nosink_sms2`: `s_q` 4, topk 320, no sink: one query all `-7`, indices `≥ s_kv` and `-7` from
  key 256, a single `-1`.
- `invalid_flag_sms2`: the source's `inject_invalid_indices` with random `topk_length`, three queries.
- `two_clusters_sq5_sms4`: five queries on two clusters.

Structural cases: the small ones plus `one_query_topk64_kv8192`, each `approved_difference` "the changes of plan.md".

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 the K ring (4 stages) and the mask ring over 20 blocks; the P, S, O handoffs per block | `persistent_sq4_topk320_sms2`; `one_query_topk64` | small | `k_empty_no_stage` (commit, ring release), `valid_empty_no_word` (thread arrive, ring release), `no_k_ready_give` (TMA gathers on CTA 0's barrier), `pair_exchange_no_slots` (named barrier) |
| S1, S6 across queries (CLC, one cluster): Q over the output staging, Q TMEM, O, the row scales, the CLC response | `persistent_sq4_topk320_sms2`, `persistent_lengths_strides_sms2` | small | `q_consumed_no_rows` (commit), `li_empty_no_cell` (thread arrive), `no_tq_consumed_take` (count-only pair), `no_t_out_empty_fence` (change 3), `no_q_released_fence` (change 2) |
| S2 a query of length 0 (one all-invalid block), all-invalid queries, invalid indices | `persistent_lengths_strides_sms2`, `persistent_invalid_nosink_sms2`, `invalid_flag_sms2` | small | none: no special case (invalid rows are zero-filled with their bytes counted, masked as data) |
| S3 one block (first and last), the drain (the last output, its store wait, the deallocation); partial blocks (lengths 1, 129, 385); strided rows | `one_query_topk64`; `persistent_lengths_strides_sms2` | small | `no_final_store_wait` (change 5, bulk `wait_group`), `dealloc_before_cluster_sync` (change 4), `short_output_sync` (named barrier before the store), `no_max_logit` |
| S4 the pair (every frontier); two clusters sharing the CLC stream | every frontier; `two_clusters_sq5_sms4` | small | |
| S5 sink or not; `topk_length`; `inject_invalid_indices`; strides | the small frontiers by their comments | small | |
| S7 the benchmark's per-cluster work: 55 queries of 20 blocks (4096 queries over 74 clusters) | `large_sq55_topk1280_sms2` (one cluster; est. 180 s, an upper bound from the small frontiers' 0.16 s a block) | large | |
| pressure | `pressure_smalltopk_dqk512_hq128_s4096_kv8192_topk1280` (74 resident clusters, 81920 blocks; est. 1400 s from the recorded 80-query frontier, 28 s) | pressure | |
| PDL | the launch sets `programmatic_stream_serialization` and the kernel triggers `launch_dependents` without `griddepcontrol.wait` (a warning, below): checked with `enable_pdl=False`; the GPU cases run the source's mode | | |

- Removed `one_query_topk320_rescale` (one query of five blocks, rescaled): `persistent_sq4_topk320_sms2` has the
  same queries, four of them, on one cluster.
- Replaced the large `large_sq80_kv65536_topk1280_sms148` (74 clusters with one or two queries each) by
  `large_sq55_topk1280_sms2` (the benchmark's queries a cluster) and the pressure row at its shape.
- `gpu_only`: every `CONFIGS` row is a benchmark row (`covering` chooses none).
- Controls 24 -> 17. Kept every repair's (changes 1-5) and every control a `Defect` names. Removed by class:
  `q_full_no_payload` (`no_k_ready_give`: a target give on CTA 0's barrier), `umma_ready_no_p`,
  `softmax_ready_no_s` (`k_empty_no_stage`: a commit per block), `tq_ready_no_q` (`q_consumed_no_rows`: a commit per
  query), `li_full_no_cell` (`li_empty_no_cell`: a thread-arrived handoff per query), `valid_full_no_byte`
  (`valid_empty_no_word`: the mask ring), `li_exchange_no_cell` (`short_output_sync`: a named barrier per query).
- Repair controls: one site each.

Cost (`num_sm=2`, sink, `s_kv` 8192): series `queries`, `s_q` 4, 8, 16 at topk 512; series `topk`, topk 256, 640,
1280 at `s_q` 4.

GPU: every frontier and the pressure frontier on their checker data (Q, KV and indices at the frontier's strides,
sink, lengths), and the `CONFIGS` rows (correctness and timing).

## Known gaps

- `tq_consumed` is a count-only cross-CTA pair at CTA scope.
- Head64's `skip_last_block` gap (`complete_tx` without ordering, `"mk": "incomplete"`) does not apply: this kernel
  has no `complete_tx`.
