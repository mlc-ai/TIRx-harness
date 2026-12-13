# AlphaMoE Qwen3-Next FP8 block scaling migration

## Pinned original

`original.py` is the complete AlphaMoE module from the standalone
`apache/tvm-tirx` kernel collection.  It is copied
without edits from `tirx_kernels/moe/alphamoe_fp8_blockscale_qwen3next.py`.

```toml
[provenance]
repository = "https://github.com/apache/tvm-tirx"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/moe/alphamoe_fp8_blockscale_qwen3next.py"
sha256 = "479414f2c88cfa542153d205adeb726e59331002971b4b5b73a3a927ad5992d5"
```

## Migration scope

This is a migration of the previously accepted decomposition, not a new
decomposition.  The task/link annotations, exact permission regions, approved
source repairs, bounded checker schedules, and negative controls below are
carried forward from `examples/alphamoe_fp8_blockscale_qwen3next`.

The executable source is rebased onto the current standalone-TIRx API:
`device_entry` and `Tensor` parameters, current control-flow spellings,
standalone descriptor encoding, and the repository-local `mk.task`, `mk.link`,
and `mk.contracts` interfaces.  The upstream module's current runner and GPU
configuration surface is retained.

The current checker enforces launcher gives at their real, immediate release
point.  This exposed one latent annotation-lifetime defect in the accepted M1
cut: each thread returned its disjoint activation-padding fragment after hidden
quantization and reacquired it for activation quantization, while sibling warps
of the same collective task could still be writing.  The migration keeps that
fragment in the same persistent task role across the two lexical scopes.  The
existing four-arrival activation-ready link then transfers the complete
activation buffer, including those fragments, after every producer warp has
arrived.  This changes only metadata; marker erasure and generated GPU code are
unchanged.

The same release-point audit applies to the M1 four-warp `input_ready` and
`activation_ready` publications.  All four source arrivals remain exactly
where the kernel executes them.  Each arrival now carries only the exact rows,
columns, input scales, and padding written by its warp; their disjoint union is
the complete input or activation payload acquired by the consumer after the
fourth arrival.  The four activation-AMAX scratch words are not MMA inputs:
every producer warp reads all four before quantizing, so they remain in the
persistent quantizer task until the existing post-drain four-warp named join,
then each warp returns its own disjoint word to the launcher.  This
avoids repeating a whole-buffer give four times from one collective task
occurrence and lets every access be ordered before its own warp's arrival.

The sections below are the accepted design record.  Historical uses of
“Tile” and “boundary” describe what are now named a task and a link contract.

## Acceptance protocol

Checker, upstream-checker, fault-injection, source, and GPU correctness stages
run locally.  Checker cells are isolated, use eight workers, and have a 300 s
hard wall-time limit.  KCoral is used only for paired GPU kernel timing.

Correctness and timing reuse the packaged `original._launcher` and
`program._launcher`; they do not reconstruct the persistent workspace or epoch
protocol in the test adapter.  Correctness completes the original before
launching the migrated persistent grid.  Timing likewise serializes PDL
launches while the profiler records only CUDA kernel device time.

## Accepted design record

### Global task payload without early token publication

1. Computation: preserve M64/M128 token compaction, route selection, scale
   loads, padding stores and all consumer scalar reads exactly.
2. Execution: keep the scheduler warp, four math warps and four quantizer
   warps, their original task ring and original warp/named joins.
3. Synchronization basis: acquire the full record payload at task-empty;
   token compaction stores are joined by the original warp synchronization;
   scheduler token reads finish before the original second warp synchronization
   preceding the complete payload stores. Task-full publishes all payload words.
4. Decomposition: each scheduler token store/read owns its exact scalar slice;
   each final payload writer takes its W slices only after the existing join.
   Each consuming warp retains its R payload under one task-slot role until
   its existing task-empty arrival. Only four scheduler control words remain
   in the separately tested Residual protocol.
5. Difference from source: metadata only. Do not extend this cut to M16/M32's
   distinct task-token publication; those paths remain an explicit obligation.

### Variable-width rank exchange ownership probe

1. Computation: retain the rank-exchange distinction between remotely copied
   prefix rows and locally zeroed padding rows; exercise widths 4 and 16.
2. Execution: the two CTA math roles cooperate on one activation item; reader
   and slot-return roles stay separate and use two reused physical slots.
3. Basis: a peer's actual AMAX target completion follows its acquisition of
   the outgoing slot reservation. Thus the other CTA's later padding stores
   follow that acquisition through the real AMAX wait, without an invented
   synchronization edge. Actual activation target completion publishes only
   the copied prefix, and the source's reader completion orders slot reuse.
4. Decomposition: test a cluster-scoped activation Tile with complete remote
   reservation, exact target-published prefixes and owned local padding.
   Cluster scope shares owner identity only; all memory ordering still comes
   from the real waits and arrivals. The idle role can return full reservations
   without reading a task token count it never actually loads.
5. Difference: this is initially a standalone ownership probe, not a main
   kernel change. Preserve the frozen main candidates while validating it.

## Frontiers

The frontiers are the original's official rows (`num_tokens`, TOPK 10, 512 experts: what `get_kernel` and the
packaged launcher build) instead of the accepted example's `build_kernel(G, M, TOPK=2, E=4)` cases, which no GPU
entry can run (their GPU cases all ran the M=128 row). The checker routes every token to experts 0-9 (the GPU runs
the frontiers with this routing, `_prepare`): at M >= 8 a
chunk is one expert's 16-token block, 10 chunks at M <= 16, 20 at 32, 40 at 64, 80 at 128. Per cluster (two CTAs):
a four-slot task ring (`task_empty`, header / token / full arrivals), 6-8 weight stages (`full_bar`: TMA;
`empty_bar`: commit), a 32-slot TMEM ring released every fourth result (`tfull`; `tempty` after `wait::ld`), one or
two input / activation buffers (`bq_full` / `bq_empty`, `aq_full`, the rank exchange's cluster-scope `afull`,
`actfull`, `xchg_free`), global input rows published by an equality counter (M >= 16), the route output through a
producers' counter (M >= 64) or tagged 64-bit records (M <= 32, Residual). M=1 is the wide kernel: one 8-CTA cluster
per route, a cluster reduction (`red_full`). The persistent grid is the shape-only table `_SHAPE_GRID` (M=16: the
SM count: the device's on the GPU, min(SMs, 148) in the checker, 148 for both on a B200); the `ctas` key sets the
case's entry while the kernels are built and launched (`ctas = 2`: every chunk on one cluster).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 task ring (4), weight stages, TMEM ring, activation buffers: 10-20 chunks on one cluster | `m8_one_cluster`, `m16_one_cluster`, `m32_one_cluster` (est. 5-10 s, 10 s, 20 s: 0.7-1 s a chunk, from the four-item frontiers) | small | `no_task_free_wait`, `no_weight_free_wait`, `no_accumulator_free_wait`, `missing_accumulator_load_wait` |
| S1 input buffers reused by the gather (M >= 16) | `m32_one_cluster` | small | |
| S2 idle clusters (terminal tasks only: 30 of 40 at M=8) | `m8_official` | small | (the task ring's terminal records) |
| S3 a chunk of fewer than 16 tokens (M=8), partial 16-token blocks | `m8_official`, `m8_one_cluster` | small | |
| S4 the rank activation exchange (cluster bulk-copy slices, `st.async` AMAX, slot return) | `m8_one_cluster` | small | `no_activation_exchange_wait`, `missing_rank_exchange_join` |
| S4 global input rows published by other clusters' CTAs (equality counter) | `m16_two_clusters` (est. 10 s) | small | `no_global_row_wait` |
| S4 M=1: the 8-CTA cluster's reduction rows, the last route's reduction | `m1_official` (est. 5 s) | small | `no_reduce_ready_wait`, `missing_final_tmem_load_wait`, `missing_input_proxy_fence` |
| S4 untagged route output (M >= 64): the producers' counter, the CTA join | `m64_two_clusters` | large | `no_routes_done_wait`, `missing_route_acquire_join` |
| S5 M = 1, 8, 16, 32 (shared / global input, tagged output, 2D / 3D down weights, paired down weights) | the small frontiers | small | |
| S5 M = 64, 128 (at least 40 and 80 chunks) | `m64_two_clusters`, `m128_two_clusters` (est. 40 s, 60 s) | large | |
| S6 shape-only round-robin chunk ownership: every chunk on one cluster; over two | the `*_one_cluster`, `*_two_clusters` | small, large | (the S1, S4 controls) |
| S7 benchmark per-cluster work: about 7 chunks a cluster (M=128 on 67 clusters, the original's routing) | below the one-cluster frontiers' 10-40 | small | |
| pressure | `pressure_m128_official` (134 CTAs, 80 chunks), `pressure_m16_official` (148 CTAs) (est. 40-80 s, 10 s: from the release-grid frontiers at TOPK 2) | pressure | |
| completion: weight TMA, the MMA's commit every fourth result | `m8_one_cluster` | small | `no_weight_ready_wait`, `no_accumulator_ready_wait` |

- Replaced the ten `build_kernel` frontiers (TOPK 2, 4 or 8 experts, any grid) by the official rows: `m1_official`,
  `m8_official` (their release grids), `m8_one_cluster`, `m16_one_cluster`, `m32_one_cluster`, `m16_two_clusters`
  (small), `m64_two_clusters`, `m128_two_clusters` (large). The release grids at M >= 16 (1-2 chunks a cluster) are
  pressure (`m128`, `m16`) or GPU bench rows.
- `gpu_only`: `m128_hot_expert` (`covering`: its seed, scaling factor and balancedness); `m1_hot_expert` takes no
  value the others do not.
- Controls 6 -> 15. Added the S1 waits (`no_task_free_wait`, `no_weight_free_wait`, `no_accumulator_free_wait`),
  the completion waits (`no_weight_ready_wait`, `no_accumulator_ready_wait`), the S4 protocols (`no_reduce_ready_wait`,
  `no_activation_exchange_wait`, `no_global_row_wait`, `no_routes_done_wait`). The six existing controls moved to
  the frontiers above (`missing_route_acquire_join` from the M=64 release grid to `m64_two_clusters`, a large
  frontier: M=64 has no small frontier).
- The refinements change markers only.
- Not controlled: the legacy FP32 exchange (M=32, 128), the header / token barriers of the task ring
  (`no_task_free_wait` stands for the ring), `prod_empty` / `bq_full` (scale products, input;
  `no_weight_free_wait`), the tagged 64-bit polling (Residual), the setup barriers and drains.

## Computation

The complete 3,246-line pinned standalone-TIRx source is original.py. Preserve supplied top-10 routes, block-128 FP32 scales, BF16 input and output, FP8 E4M3 weights, input and activation quantization, gate/up projections, SwiGLU, down projection, per-expert BF16 rounding, and ordered FP32 weighted reduction. Preserve cancellation and subnormal behavior, six official token counts and the two hot-expert correctness cases. Both public device factories and their launcher interfaces remain available.

## Execution structure

M=1 uses ten eight-CTA clusters, six warps per CTA: warp 0 loads six weight stages and the expert id, warp 1 issues MMA, warps 2–5 quantize, read TMEM, exchange FP32 gate/up partials across all eight CTAs, quantize activation, drain down results and publish packed BF16 pairs with an atomic generation tag. The last route reduces all ten records.

M>=8 uses persistent two-CTA clusters and twelve warps. Warp 0 loads weights through a six/seven/eight-stage shared ring; warp 1 issues MMA into a 32-slot TMEM ring; warp 2 publishes a four-slot task ring; warp 3 publishes input rows and releases peer activation slots; warps 4–7 consume gate/up and down results; warps 8–11 prepare quantized input tiles and scale products. Two buffers hold input/activation payloads. Preserve source role register caps, scheduling, lookahead, cluster rank mapping and paired down-weight transfers.

## Basis

The A-stage full barrier orders real TMA writes; empty is a TCGen05 completion before reuse. TMEM-full commits every fourth result and the math role releases four individual slots after the source TMEM load wait. Task header, token-list and full barriers publish distinct portions of task records; ten consumer arrivals return a slot. Quantized input and scale-product buffers have separate MMA and math returns. Rank activation exchange uses peer AMAX and FP8 target-completion barriers; other shapes exchange FP32 slices. Slot releases are actual cluster arrivals after local publication and optional down-MMA completion. Named barriers retain exact participating warps. Packed global records use the original scalar relaxed 64-bit payload/tag protocol; larger shapes use release producer counts followed by acquire and CTA publication. Allocation, barrier initialization, table construction and teardown remain explicit lifecycle work, with owned payload phases where memory is accessed.

## Decomposition

Use weight-load Tiles per physical TMA transfer, operand/MMA Tiles per four-result publication group, TMEM-drain Tiles per group, task-publish and task-consume Tiles per persistent expert chunk, input-quantize/gather Tiles per source buffer, scale-product Tiles per expert chunk, activation-exchange Tiles per item and rank, and output/reduction Tiles per actual route slice. Permissions name actual shared byte slices and TMEM rows/columns. TMA input permissions name the actual descriptor coordinate boxes. Per-lane shared writes hand off only their own fragments; elected arrivals follow the source warp/named joins. Preserve generation identity across persistent reuse and initially empty rings; no whole-kernel Tile or empty ownership substitute for payload work.

## Where the split differs from the original

Existing mk Mbarrier/NamedBarrier/Counter implementations replace their corresponding synchronization sites, using original storage and physical positions. Metadata may split one source role into several item phases. Native same-role fences, TMEM load waits and asynchronous payload instructions remain at their original sites. No new synchronization primitive is introduced. Any necessary real source repair will have an exact-source witness and a deletion control, separate from annotation/lowering changes. Host numerical code and runner allocation/order remain unchanged.

The paired weight loads (`mma_pair`, `mma_pair_d`) are one TMA transfer for two ring stages: the MMA waits on the
first stage's `full_bar`, arrives on the second's itself and then waits on it (the source). The first `weight_ready`
take holds both stages; the MMA's own give on the second stage (in `persistent_weight_pair_arrive`) and its take carry
no bytes, so no link has its giver and its taker in one instance (decomposition.md §1.3).

### Persistent shared-input refinement

For the shared-B specialization, own the entire initialized B allocation in a
collective zero-fill payload Tile, then transfer it through the source's first
CTA rendezvous to the threads which later quantize it. Retain the eight math
and quantizer warps' original input quantization, generic-to-async fence, warp
joins, and eight bready arrivals. Publish B and its complete scale array through
that real bready generation, and acquire B in the MMA role at its original wait.
No new synchronization is inserted. The scope is the actual initialized and
quantized input storage; task-scale and activation protocols remain separately
unaccepted until their own producer and consumer Tiles are connected.

For shared-B scale products, preserve the producer's one prod_empty wait,
quantizer named join and four bq_full arrivals, and the math role's bq_full
wait and four prod_empty returns. Quantizer output ownership is per actual
strided thread element, elected publication covers each warp's union, and math
loads own their actual four-float fragments. The original task scale loads
remain the separately identified task-record ownership obligation.

For the shared-input rank-activation specialization (M8), keep one payload
Tile per original SwiGLU item, with the original math Named joins inside it.
Own only the used up-value scratch rows, AMAX columns and scale rows. Local
activation bytes and peer-targeted bytes have separate ownership: local reuse
waits on the existing down-TCGEN completion; remote reuse waits on the existing
idle-role slot release. Keep STASYNC AMAX and bulk FP8 exchanges attached to
their real target barriers. The idle role acquires the original activation-ready
and down-completion barriers and returns precisely the peer-originated rows to
the peer's original slot barrier. No source arithmetic or new wait is added.

### Persistent task-header ownership refinement

For the shared-input specialization, name the four scheduler header words as
one ring-slot payload. Preserve the original task-empty wait, early task-hdr
arrival, later task-full arrival, all consumer waits, and ten consumer returns.
The header writer forks two read shares for those two existing publications;
header peeks, normal task reads and the epilogue mask read use exact read-only
slices. Only the real task-empty arrival releases each consumer's header read
responsibility. No task token/scale field is inferred initialized from this
header proof. The packed result protocol remains a separate model obligation.

Extend that same ring handoff to the remaining token, route and W1/W2 scale
words. The scheduler's 32 lanes own their precise stores and original global
scale reads; the original warp join lets its elected lane publish their union
at task-full. Only the eight math/quantizer consumer warps acquire and return
these fields. Producer and MMA roles retain their original header-only waits.
Terminal tasks carry unused storage permission without inventing writes or
reading stale payload. Actual scale and route loads are separate lane items,
so returning one lane's read cannot claim another lane has finished.

The six-task frontier exposes an ownership gap in the earlier scale-product
cut: quantizers write all NT columns while math reads only M columns for M8.
Return the unused [M, NT) capacity too. Exactly one warp in each gate/up half
acquires that disjoint unused region as W and returns it at its original
prod-empty arrival; both warps keep their existing R shares of the used rows.
This adds no access or synchronization and makes the whole physical slot
available for the next producer generation.

### Global row-quantization ownership refinement

For M16 and larger, each original quantization call owns exactly the hidden
BF16 words read by its lane, the FP8 output words it writes, and the one scale
word written only by subgroup lane zero. Return those fragments before the
source's existing writer warp or named join and release-store publication.
Keep that raw release/acquire protocol intact: it is not a Counter, and no
new synchronization or host-zero assumption is introduced. The future gather
Tiles must acquire the corresponding read fragments only after the original
successful acquire loads and quantizer named join. The marked row fixture
currently exposes a difference between Residual acquire ordering and Launcher
permission ordering; preserve that failure while the checker contract is
audited. This partial step is not a claim of complete global row publication.

### Tagged final reduction payload refinement

Keep the packed scalar64 publication/poll sequence in its audited Residual
word protocol. After the successful poll, consume its same register values
inside a reduction payload Tile that owns the exact route-weight inputs and
two BF16 final-output addresses. For the wide M1 path the original weight
loads precede polling, so those reads are their own payload Tile; the later
reduction owns only its two output words and consumes retained registers.
This does not grant ordinary R ownership of a concurrently published packed
record, turn the tag into an acquire, or re-read its payload. Packed64 protocol
validation remains a separate required checker capability.

The attempted warp-wide final-reduction ownership cohort is rejected: the
source has no lane-order join after the independent route-weight loads, so
lane zero cannot return the other lanes' reads. Preserve that failed candidate
and use the proved per-lane payload items, each owning exactly its own two
BF16 output words. No source synchronization is added to shorten checker time.

### Global-input task-header refinement

Apply the same exact four-word header ownership to every persistent shape.
The M16/M32 first-item path reads headers after the source's earlier task_tok
publication, so fork a third readonly header share and carry it on that real
barrier, including terminal records. Preserve all original early/full/token
arrivals, waits, and consumer returns. The non-header token and scale payload
for global-input shapes remains a separate obligation: its early token writes
and later padding writes must not be falsely included in the shared-input
payload handoff. Restrict that existing payload helper to shared-input shapes
while enabling actual header reads/writes for the other shapes.

### Untagged route-output refinement

For M64/M128, wrap each original predicated BF16 route store with exact
per-lane output ownership (zero extent for the original inactive predicate).
The reducer's payload item owns exactly the two BF16 words read from each route
and the two final output words written. M64 route-weight prefetch remains a
separate exact readonly payload item before the completion wait.

A Launcher return reaches only the CTA that returned it, so the stores reach
other CTAs' reducers through the original completion counter as a Counter
boundary on `sync_ctr[PRODUCERS_DONE]`:

- Each store Tile returns its fragment to the Launcher and collects it into
  the CTA's collection (checker-design §1.7), a metavariable.
- After the original math Named join, `tm == 0`'s publication Tile takes the
  collection from the Launcher and gives it at the original release RMW,
  target `epoch * G`. The pieces depend on the routing; the collection names
  them without re-deriving it.
- An initial give declares the word's launch value `(epoch - 1) * G`: ordered
  launches with consecutive epochs leave it there, and the word is never reset.
- Each CTA's thread 0 takes the pieces its reducers read, at the original
  relaxed poll and acquire load (impl-contracts, relaxed equality polling),
  returns them to the Launcher, and the original CTA join orders the reducers'
  takes after it.

Instructions and their order are unchanged; only markers move.

### First global-input chunk payload refinement

The global-input specialization directly quantizes its first expert chunk into
shared buffer zero. Make each original quant_unit_T call one real payload item
owning its hidden-input words, exact swizzled FP8 output byte stripe, and the
scale word written only by subgroup lane zero. Keep all conversion, shuffle,
store, proxy-fence and original quantizer Named/barrier publication sites.
This first-use cut does not claim later gather-buffer reuse is complete; that
separate handoff still must consume the real bq_empty generation.

### Unsigned row publication ownership refinement

The original global FP8 rows use one fixed writer per physical uint32 epoch
word. FIRST_TILE writers publish only after the source warp join; the larger
shape writer waits on the source 160-thread row barrier. Take the complete FP8
and scale row back from Launcher after that existing join, then give it through
Counter(publication="eq"). Preserve the actual st.release.gpu.global.u32 and
unsigned ld.acquire.gpu.global.b32 equality predicate, including high-bit epochs
and the stale-launch rejection. No reset, additive RMW, or extra payload fence
is introduced. Readers acquire the complete row and return it to Launcher before
the original 128-thread quantizer join; the existing fragment consumers then
hold the permission delivered by that real publication.

Counter currently requires a uniform implementation word/id per active warp.
The minimal uint32 controls therefore issue each row's take in a distinct static
masked-lane branch. Applying this decomposition to the actual parallel row waits
is a schedule change and requires new CUDA identity and paired/self timing; it is
not covered by the previous five-row performance bridge. Keep the prior source
and evidence immutable, and reject missing producer/consumer joins, stale epochs,
foreign writers, wrong release stores, and weakened acquire predicates.

Each row's take polls with relaxed loads and then acquires once (the default
Counter take), where the original polls with acquire loads.

### Global-input shared initialization refinement

The first non-shared-input quantization Tile exposed that the source's initial
zero-fill still owned the reusable B storage as Residual memory. Put that exact
zero-fill in an initialization Tile for these shapes and carry each thread's
actual byte fragments through the existing all-thread CTA rendezvous. Return
those fragments to Launcher after the join, so the quantizer acquires real
initialized storage without overlapping Residual ownership. The M1/M8 branches
retain their prior decomposition; non-shared-input shapes require renewed CUDA
and performance evidence for the NamedBarrier lowering of the existing join.

### Non-shared scale and gather payload refinement

Complete the first-item scale-padding stores, every subsequent gathered FP8
shared stripe and scale store, and each non-shared scale product/read as actual
payload Tiles. Keep their existing register staging, named joins, full/empty
barrier waits and proxy fences in source order. Each permission covers the exact
scalar or 16-byte stripe accessed; scale-product reads remain within their
original warp and return before its existing completion join. This removes
Residual accesses overlapping the newly owned first-input scales without adding
GPU synchronization or broadening permissions to unrelated storage.

### Gather-buffer reclaim fence

The gather rewrites a B buffer that the gate/up MMAs read through the async proxy. The reclaim Tile takes
the buffer at the original bq_empty wait, executes the proxy fence and returns the buffer to the Launcher,
where the gather's Tiles take it. A Tile holds no raw synchronization, and the original's next wait, on
prod_empty, is Residual. So the fence now precedes that wait; in the original it follows it. Either way
the fence follows the bq_empty wait and precedes the gather's generic writes. prod_empty orders only
generic-proxy scale-product reads.

### Retain initialized padding through the original proxy fence

The full M16 frontier now reaches the first MMA and rejects the original
zero-filled padding's proxy handoff. Before the existing quantizer proxy fence,
acquire each quantizer lane's exact 16-byte B stripe across all NT rows, including
initialized padding. Return those same fragments after that unchanged fence,
before the unchanged quantizer join and publication. This carries the initialized
bytes through the thread that executes the real fence and adds no GPU operation.

### preserve each consumer's task-payload ownership

1. Exact frontier: the Residual scheduler refinement exposes 129 live scale/route
   read shares on ring reuse. These are real data, so they remain MK-owned.
2. Role: acquire, scalar loads and final return belong to one task-consumer warp
   at a physical task slot. Give all three scopes that same Tile name and item
   `(stage, warp)`, allowing its own read region to split and rejoin across calls.
3. Protocol: keep every permission and all physical waits, scalar reads, original
   warp joins and single elected consumer arrival. No count or reader is dropped.
4. Minimal check: preserve the old distinct-reader failure and explicit-count
   proof. Test the role decomposition on two slots/five items, two readers, both
   worker schedules, and deletion of the actual warp join.
5. Full check: freeze and run the full six-task M8; compare emitted CUDA with the
   immediately prior immutable candidate. A minimal pass is not acceptance.
6. Scope: only task payload roles change; original files, all arithmetic, global
   input publication and activation synchronization are untouched.

The first same-role minimal candidate still returned each scalar piece to the
Launcher before the source warp join; native correctly rejected that give as
unjoined peer-lane access. Retain the role's acquired read permission across its
lexical scopes instead. Scalar-load scopes now only read under that same role;
only the original post-warp-join scope gives the complete payload to task_empty.
This uses persistent Tile identity, with no early give and no synthetic join.
The failing v1 minimal and main candidates remain frozen.

### Scheduler field handoffs at the warp's `__syncwarp`

The scheduler warp's lanes hand task fields to each other across the original `__syncwarp`s: compacted
token entries to the decoding lanes, decoded entries back to their writers, and every written field to
lane 0 for publication. These handoffs went through the Launcher between different lanes, which the
separated checker rejects. They now go through a `WarpSync` link, whose give publishes at the next
`__syncwarp` of its lanes and whose take acquires at the last one. Fields no lane touched since the
reserve stay with the Launcher and return to the same lanes. Metadata only; the GPU code is unchanged.

### Quantizer item Tile and the `bq_full` / `prod_empty` links (non-shared B)

Between the quantizer's `bar.sync BAR_QUANT`s different threads touch the same bytes: the first item
writes rows with the T-lane mapping and the gather with the 16-byte-stripe mapping, the scale products
read scales other threads wrote, and the rows one thread acquired are read by all. These went through
the Launcher between threads, which the separated checker rejects. Now each item is one Tile of the four
quantizer warps, keyed by the item count. It takes the item's B buffer, scales and scale products from
the Launcher (returned by the same warps at the initial join or by the reclaims), and its lanes' accesses
are ordered by the `BAR_QUANT` syncs inside it. A gathered row stays with it after its acquire.

`bq_full` and `prod_empty` are now declared as Mbarrier links in both modes, as the shared-B path already
does. At the last `BAR_QUANT`, lane 0 of each quantizer warp gives its quarter of the B buffer and of the
scale products to `bq_full`. The MMA lane takes the B buffer read-only there. The math warps take the scale
products and return them to `prod_empty` exactly as in the shared-B path. The quantizer takes them back
at its `prod_empty` wait, before the gather, and the scales return to the Launcher. Metadata only; the
GPU code is unchanged.
