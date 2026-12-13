# MegaMoE release port

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/deepgemm/sm100_fp8_fp4_mega_moe.py"
sha256 = "44f282825697e63b33b866410f3567581fbb29251af9f914918c2da498b1c591"
implementation = "tirx_kernels/ported/deepgemm/_sm100_fp8_fp4_mega_moe/"
```

### BF16 second-projection output staging

1. Computation: preserve all TMEM drains, BF16 packing, transposed STMatrix
   stores, shared reads, destination metadata and symmetric sixteen-byte stores.
2. Execution: retain each original epilogue warpgroup and its shared L2 stage;
   a payload Tile spans that task's store iterations through separate lexical
   store/read scopes with one owner identity.
3. Basis: the preceding real completed L1 bulk stores and original epilogue
   joins order reuse of the shared CD allocation. Existing per-warpgroup joins
   order STMatrix stores before reads and later store iterations. The final
   existing full epilogue join orders the return of that shared stage.
4. Decomposition: own each complete physical warpgroup stage while it is
   reused within the task. Metadata readers own their exact three-word row;
   global output writers own the actual sixteen bytes at the computed peer
   address. No permission is inferred merely from scheduler task availability.
5. Difference: annotations only, with no new barrier, fence, load or store.
   Existing routed/shared branches and the pointer arithmetic remain exact.

## 1. Computation

The fused kernel dispatches routed FP8 tokens to FP4 expert gate/up and down
projections, applies clamped SwiGLU with source rounding, and combines BF16
route contributions. Optional FP8 shared experts contribute one unweighted
rank-local result. The numerical reference is the release's pinned DeepGEMM
559d79fb implementation, including cumulative expert statistics.

Read the complete release 0.1.2.post1 public module (429 lines), actual kernel
(4301 lines), spec (1723 lines), data harness (830 lines), and package initializer
(11 lines) before writing this plan or the port. The original is
these exact bytes; provenance records the entry's SHA256.
The public entry includes every CONFIGS/BENCH_CONFIGS case, one/two/four/six
GPU configurations, both statistics variants, six BLOCK_M heuristic buckets,
and zero/one/two shared experts. The actual implementation, spec compile path,
and prepared libraries must resolve to the copied port, with separate original
and program caches/environment bindings. A modified registry wrapper alone is
not a port.

## 2. Execution structure

Preserve the source cluster of two CTAs, dispatch warps, load-A warp, load-B
warp, MMA warp, scheduler warp, and epilogue warp groups. Payload Tiles follow
dispatch token, scheduler task-ring generation, A/SFA stage, B/SFB stage, MMA
task/K block, TMEM accumulator stage, L1 activation store, L2 combine store,
and combine token/chunk/route. Split actual TMA arm and target publication when
the original order requires it; do not move the arm or issue instructions.
Keep the FP4 routed and FP8 shared paths and all source rounding unchanged.

## 3. Basis

| Source construct | Classification and payload |
| --- | --- |
| `prologue` cluster barrier, TMEM allocation, mbarrier init | Residual lifecycle; empty ring init gives at each initialized slot |
| `workspace_grid_sync` / `grid_sync_done_u32` | Grid phase publication; requires weighted/toggled Counter capability |
| NVLink two-sign barriers and peer sys release atomics | Cross-rank publication; preserve source and record current model gap |
| Scheduler global task atomics, wait-before-claim, sentinel | Residual control; no arithmetic payload may borrow its storage |
| Task-info full/empty mbarriers and STASYNC | Scheduler control record publication; local register copies stay outside payload Tiles |
| Dispatch pull mbarriers | TMA token chunk to shared staging; Mbarrier target completion |
| Dispatch TMA store wait/commit and warp sync | Internal chunk completion before L1 global publication |
| L1 full/empty counters, L2 full/empty counters | Counter boundary for actual ring token/scale/metadata bytes; weighted arrivals need model audit |
| Shared-L2 full counter | Counter boundary from shared-L1 epilogues to shared-L2 A loader |
| Load-A global proxy fence | Native visibility bridge after acquired global publication |
| A/B full barriers (four arrivals) | Mbarrier join for two CTA A/SFA and B/SFB transfers |
| A/B empty multicast TCGEN commit | Mbarrier return of read operand stages to both CTA loaders |
| TMEM full multicast commit and empty remote arrivals | Accumulator producer/epilogue ownership across both CTAs |
| Fixed scale-column TCGEN fence between inner blocks | Internal pipeline order before overwrite by UTCCP |
| Epilogue TMEM LD wait | Internal register-read completion; retain exact instruction |
| Epilogue WG/full named barriers | Native internal joins for CD and AMAX; cross-role handoffs use NamedBarrier |
| Dispatch+epilogue and dispatch+load-A rendezvous | Native lifecycle storage-reuse synchronization with exact participant counts |
| Combine global/shared proxy fences | Visibility bridge before TMA and shared pool alias reuse |
| Combine load mbarriers | Mbarrier target publication of one route chunk |
| Combine conditional fence/warp sync, store bulk-group wait | Native same-role stage reuse and store completion |

## 4. Decomposition

| Boundary | Giving item | Taking item | Owned region |
| --- | --- | --- | --- |
| AB empty/full | MMA K stage / A or B loader K stage | Loader / MMA | Actual A/SFA or packed B/SFB stage, per CTA |
| TMEM empty/full | Epilogue task / MMA task | MMA / epilogue | Accumulator columns and physical reader rows |
| Dispatch chunk ready | Token pull | Token shared-to-global store | One warp's pull chunk |
| L1/L2 ready/free | Token or epilogue item | Next projection or reuse | One ring block's exact token, SF and metadata regions |
| Shared-L2 ready | Shared-L1 epilogue | Shared-L2 A loader | Absolute shared token/SF block |
| Combine ready | Route chunk TMA | Route chunk reducer | One warp's double-buffered chunk |
| L1 ring free | L1 epilogue's elected thread | Next wave's dispatch warp | The ring block's token rows, SF rows and top-k weights |
| L2 ring free | L2 epilogue's elected thread | Next wave's L1 epilogue | The ring block's L1 output columns and SF bytes |
| Epilogue join | Every epilogue thread | Publisher and next holders | What each warp hands on at the full epilogue barrier |
| Launcher | Launch | First user / last user | Memory no Tile wrote before the take, or no Tile takes after the give |

The Launcher holds only memory that no Tile wrote before its take (host inputs, the first use of a scratch
buffer) and memory that no Tile takes after its give (final output, last use). Memory that changes hands during
the launch crosses the source's synchronization at that point; see "Launcher use". Task-info full/empty mbarriers carry the exact 32-byte task slot to
both CTAs and return it after all epilogue readers finish. AB full mbarriers
join four producer arrivals and exact A/SFA/B/SFB payloads; TCGEN completion
returns those stage regions to producers. TMEM full/empty handoffs carry the
actual accumulator columns and per-warp reader rows. Keep fixed SF TMEM column
reuse ordered by the existing TCGEN fence.

Dispatch, shared-L1, routed-L1/L2 ring counters need precise token/scale/
metadata regions, their actual release/acquire operations and proxy fences.
Epilogue named barriers join shared CD/amax fragments, while TMA store wait
orders stage reuse and global publication. Combine mbarriers carry precisely
one route chunk; each lane retains its private output fragment until the
original warp join publishes the full chunk for TMA.

The grid phase counter and the NVLink two-sign protocol are not ordinary
monotonic counted barriers. Preserve their exact atomic/load/fence sequences;
audit the current Counter model before encoding them. Never substitute a
stronger operation or invent happens-before edges. Record any unsupported
publication protocol as incomplete modeling, not a performance deferral.

### Source schedule invariants

Preserve persistent task claim order (wait before claim), scheduler warmup,
shared-L1 first and shared-L2 last, pipeline stage/phase arithmetic, ring
capacity, TMA descriptors, scale layouts, hardware barriers, launch grid,
register budgets and shared storage aliasing. Cleanup must retain the source
dispatch/load-A grid rendezvous. Combine must retain global and shared proxy
fences and conditional warp join before stage reuse. Raw barrier operations
inside a payload Tile must become matching boundary operations without
silently changing instruction order; lifecycle initialization may remain
outside Tiles.

## 5. Where the split differs from the original

Boundary metadata replaces only the original wait/arrival sites. The closed
Mbarrier lowering may spell mapped remote addresses or explicit shared scopes
differently; generated CUDA comparisons must identify each difference before
timing. No source arithmetic, schedule, storage size, or instruction order is
intentionally changed. Compile paths and prepared-library environment names
are isolated solely to ensure original and port execute their own factories.

### Verification and negative controls

Compile every public case and both stats variants on CPU to CUDA, preserving
per-case source/CUDA hashes. Run bounded strict checker frontiers covering
each stage wrap, routed and shared phases, both CTAs, scheduler sentinel,
partial rows, and ring reuse; then delete actual completion waits/proxy fences
individually and require diagnostic failures on those same frontiers. Keep
raw positive/negative repros for unsupported model paths. Neither a bounded
CLEAN nor byte-identical generated CUDA alone implies full acceptance.

### Remote correctness and performance

Only kcoral at localhost:9000 may execute GPU work. Use immutable source
snapshots and record remote requests/results without replaying unknown POSTs.
Run the full public numerical matrix against the exact release and its
DeepGEMM reference, including repeated launches and cumulative statistics.
Use the existing distributed rank assignment and synchronized MegaMoE timing
protocol; ordinary per-rank adaptive timers can deadlock. Paired original/
program and original/original controls must use matching data and hardware,
all benchmark cases, and demonstrate no more than 1% regression. Investigate
primitive lowering only after schedule/code differences are understood. An
unfinished port or unavailable model is reported separately from proven
primitive overhead after tuning.

### AMAX source-item refinement

Keep the first AMAX named-barrier acquisition, paired-warp LDS, FP8 conversion,
CD stmatrix stores, exact SF byte stores, and second AMAX return barrier in one
quantization payload Tile. The isolated same-item AMAX protocol passes all six
atom-count/schedule checks. The earlier acquisition-only Tile forwarding R
through Launcher failed before the next LDS; it is retained as an audit witness,
not a supported decomposition. CD TMA publication/reuse and global L2 SF
publication remain explicit subsequent integration work; returning their bytes
to Launcher does not authorize a different role to acquire them.

### L1 weighted publication candidate

The final dispatch token item owns its exact SF writes, top-k weight, source
metadata and final TMA store chunk. Earlier chunks return only to that same
issuing thread until the token's actual release RMW publishes their union.
Use the exact padded weight and batch target; acquire only valid token/SF
rows from this handoff, never claim padding was written. The source ordinary
cleanup stores remain unchanged. The default Counter reset obligation is
currently unmet: this is an explicitly unaccepted candidate, with no fake
host-zero or stronger release reset. Ring reuse, padding inheritance and
multi-rank prologue metadata still need their actual protocol ownership.

### Load-A publication and proxy refinement

Keep each task's actual counter acquire, existing global proxy fence, and K
stage TMA issues in one load-A payload Tile. The temporary split through a
Launcher read and a fence outside both Tiles loses the proxy proof in the
current checker; the isolated joined form is CLEAN and deleting its real
fence is ERROR. This cut changes only metadata boundaries. Each K stage still
takes its own empty operand slot and publishes exactly its A/SFA target bytes;
no synchronization instruction is added, removed, strengthened, or moved.
Global input permissions remain exact valid token/SF publications, with TMA
padding and ring-reuse obligations explicitly checked rather than fabricated.

The operand-free boundary is one cluster handoff whose real TCGEN commit uses
mask 3. Its launch reservation therefore explicitly names both CTAs' allocated
A/B/SFA/SFB stage capacity with ctas=(0,2), matching that later completion.
This initial reservation is storage availability, not initialized padding or
payload data. Payload publications keep the exact FP4 8-byte stripes. The
initial declaration adds no instructions or happens-before edges; each loader
still executes the original wait on its own initialized barrier word.

### L1 top-k reader refinement

Carry the exact valid top-k weight rows with the existing L1 release/acquire,
last-K operand-ready completion, and accumulator-ready TCGEN completion. These
read permissions accompany the original completion chain; they do not add an
acquire or treat generic weights as TMA-written output. Each epilogue's actual
weight gather is a payload Tile and acquires only its scalar address. Source
loads in inactive lanes still occur: those padding addresses are separately
initial-storage reads, not alleged dispatch publications. This first-use
decomposition does not by itself prove ring reuse or ordered cross-launch
reset. Retain all existing wait predicates, count arithmetic, load guards and
warp shuffles, and compare emitted CUDA before claiming zero device overhead.

### CD TMA issue ownership refinement

The original elected epilogue thread takes the exact shared CD stage as R
and the selected routed/shared output descriptor box as W, then executes its
unchanged proxy fence, two-dimensional store, and bulk-group commit. Returning
those permissions to Launcher retains the outstanding bulk-group access; it
does not claim the destination is ready. Keep the original wait-group(1)
before stage reuse and wait-group(0) before the final epilogue join and L2
release RMW. A separate two-slot/four-store fixture confirms this retained
asynchronous lifetime is supported and deleting the real reuse wait is an
error. Global L2 publication and relaxed completion reuse remain separate
obligations; the new Tile neither replaces their atomics nor invents reset.

### Per-lane accumulator acquisition refinement

The epilogue's barrier wait and returned TMEM fragment are independent per
lane. Give each physical CTA/lane its own acquisition item, rather than
merging all epilogue lanes' overlapping readonly top-k shares into one Tile
occurrence. Each item retains only that lane's exact TMEM fragment and its
readonly task weight share; no lane claims completion of another lane. Keep
the original barrier wait, TCGEN fence, loads and GPU code unchanged. Preserve
the previous mixed-cohort failure before testing this stricter decomposition.

### Combine-chunk payload refinement

Each existing combine warp reduces one token/chunk using two input load slots
and one output store slot. Give that logical chunk a payload Tile owning the
three exact warp-local shared slots, only the ballot-selected global route
fragments, and its exact final-output interval. Keep the source's pipelined
TMA loads, original completion waits, read-reuse fences, output-store wait,
warp joins and TMA store commit at their original locations. Route metadata
loads become exact per-lane readonly items before the ballot. The original
grid publication and shared-pool lifetime transition remain required proof
obligations; this cut does not manufacture a publication for either.

### L2 release-count publication refinement

After each L1 epilogue's existing bulk wait(0) and full epilogue Named join,
one elected thread publishes that CTA's actual FP8 output columns and the two
scale bytes per stored token. Use the additive Counter's `>= target` wait
with exactly `2 * intermediate_hidden / block_n` real release increments per
ring generation, retaining the source atomic instruction and relaxed L1-empty
increment. Shared-expert L2 has its own full-size counter and a single generation.

The published CD coordinates stop at the source's rounded store-block row count;
scale permissions enumerate the actual transformed SF row and two-byte column
positions. The load-A task acquires the published rows before its original global
async-proxy fence and forwards those reads to the descriptor payload loads. The
initial padding and counter-reset lifecycle remain separate obligations. Retain
the original ordinary end-of-launch zero stores; do not claim host clearing or
inject release resets. The original unhandled raw L2 wait remains frozen in the
4e33 candidate report, and all changed GPU code requires new numerical/performance
evidence unless complete CUDA and launch identity establish an exact bridge.

### Preserve each L2 publisher's column identity

Represent the load-A acquisition as the original epilogue CTA column partitions,
rather than immediately merging independent publishers' completed asynchronous
histories into one whole-width CD permission. The same single counter wait
acquires all partitions, followed by the same source proxy fence; later TMA loads
still name their true descriptor boxes. This is a permission decomposition only,
with no additional synchronization or logical ordering claim.

### preserve L2 publisher pieces through TMA-source reacquisition

1. Frozen gdb run of e9f4bf3e reaches14188 accesses and returns strict ERROR. The
   Counter acquisition now succeeds; the later same-Tile Launcher take joins the
   exact64-column CD publishers back into a256-column source, triggering the mixed
   retired-async-history restriction. Preserve the failing artifact/report.
2. Keep that actual source permission split at its original64-column publisher
   cuts through the later Launcher reacquisition and give. Source is a tuple of
   exact nonoverlapping CD pieces plus the unchanged SF descriptor image.
3. Keep original TMA descriptors, addresses, instructions, waits, proxy fence,
   counts and all GPU arithmetic exactly unchanged. No invented publication/HB.
4. Native owner investigates mixed async histories independently; do not run a
   third unexplained crash. The next candidate changes this precise metadata cut.
5. Verify emitted CUDA and fresh bounded full case0 after owner coordination;
   all public CPU builds and remote numerical/performance still required.
6. This is not a performance deferral and does not claim current full acceptance.

### TMA sources return at the MMA

A load item's TMA reads its descriptor boxes asynchronously, so the load cannot return them when it issues the
copy.

The weights are written by no one during the launch. Each load-B item takes `R` of the whole weight maps once per
task and keeps them, as moe_fp8's loads keep theirs: no writer reclaims them.

A ring block's inputs come with their publication (`dispatched_l1`, `routed_l2_ready`) as one rectangle of rows
and one of scale rows, the whole block over all its columns. A load-A item gives them to `operand_ready` with its
last k block's stage: the leader MMA takes that stage after its waits on every earlier stage, so it has observed
every copy. Shared L1 reads the host's tokens, from the Launcher. Instructions and their order are unchanged.

### Launcher use

A Launcher take is for memory no Tile wrote before it; a Launcher give is for memory no Tile takes after it. A
Tile that reuses memory across its own synchronization is split per item, so that every reuse crosses a boundary
at the source's synchronization. Within one item, a warp's wait for its own TMA load is Tile-internal.

| Memory | Path |
| --- | --- |
| Host inputs (weights, peer tokens, SF, top-k weights and indices) | `R` from the Launcher, returned when the role is done |
| L1 ring block | wave 0 from the Launcher, later waves from `l1_freed`; dispatch → `dispatched_l1` → load-A → `operand_ready` → MMA → `accumulator_ready` (the block to warp 0, the top-k weights to every warp) → `epilogue_joined` → the publisher → `l1_freed` |
| L2 ring block | the launch's init give on each L2-empty word roots wave 0; the L1 epilogue's store items → `epilogue_joined` → the publisher → `routed_l2_ready` → L2 load-A → MMA → L2 epilogue warp 0 → `l2_freed` |
| Dispatch staging | the warp's dispatch occurrence; each chunk's store is an item that takes the staging, source and destination chunk from `dispatch_loaded` and returns them through `dispatch_stored` at the warp's `wait_group 0` |
| Expert counts | one item per thread and phase: counting (`ADD`), the thread's own counts (`W`), slot claims (`ADD`), handed over at the two dispatch `bar.sync`s (`dispatch_turn`) |
| L1 epilogue stages, amax slots, output rows | one item per store and warpgroup. A store's TMA is issued by the next item and completed by the item two stores later (`cd_stored`); `store_turn` at the warpgroup barrier after a store's reads hands the stage, amax slots, SF bytes and the other output rows to the next item. The first barrier of a store, between the amax writes and the partner warp's reads, is internal to the item. A drain item takes the last two stores at `wait_group 0`. |
| L2 epilogue stage | one item per store; `store_turn` at the barrier before the next store's writes |
| End of a task | at the full epilogue barrier each thread gives from every occurrence that still holds something; the next task's `epilogue_cd` item takes the amax slots, the CD region and (L1) the publication |
| CD region between tasks | one `epilogue_cd` item per task and CTA, entered by every epilogue thread (below) |
| Combine tokens | the epilogue's scatter occurrence holds the CTA's `APPEND` share across tasks; the pre-combine grid round runs in that occurrence, so its leading barrier is the occurrence's own join before thread 0 releases the share on the grid Counter; thread 0's take is in the round's acquire Tile (`epilogue_scatter_bf16_acquire`), whose closing barrier (`epilogue_joined`) hands each warp its routes' reads |
| Source-token table | the slot claims' peer stores run in one `dispatch_routes` item per CTA holding an `APPEND` share; the grid round after the claims publishes it, thread 0 takes it in `dispatch_routes_acquire`, and its closing barrier (`dispatch_turn`) hands every pull warp the `R` of its rank's table |
| Combine's shared buffer | it covers the expert counts, the dispatch staging, the CD region and operand stages; their last holders give them to `combine_reuse` at the source's unaligned dispatch-and-epilogue `barrier.sync`, and each combine warp takes its slots |

Remaining Launcher handoffs inside the launch, each ordered by the source's synchronization that no boundary
expresses:

- Data written before the prologue's cluster barrier (rank bases).
- Combine's load stages, reused across chunks after `__syncwarp` and a proxy fence.

### CD region between tasks

Which warpgroup uses a CD byte next depends on the next task's kind: warpgroup 0's L2 stage covers warpgroup 1's
L1 stages. The full epilogue barrier is the only synchronization between the warpgroups there, and the kind is
read after it. So the CTA's epilogue holds the whole region in one `epilogue_cd` item per task: at the barrier the
item takes the region (every store item, drain and the previous `epilogue_cd` item give what they hold), and once
the task's kind is known it returns to the Launcher what each warpgroup's store items take this task (the stages
of its first two stores, or its L2 stage), from which they take it (same threads). It keeps the rest and gives it
at the next barrier. The last item hands the region to combine.

`l1_freed` and `l2_freed` are additive Counters on the source's empty words. The source increments them with a
relaxed `red.gpu.add` and no release fence, so a ring block's readers are not ordered before the next wave's
writers (PTX memory model, release patterns). The original is incorrect. The port's give is the Counter's
`red.release.gpu.add`. The source's L2-empty wait tests `==`; the Counter take tests `>=`, which observes the same
value because no increment of the next wave precedes the take. Frontier `rank1-sm2-token512` wraps the ring.

### Cross-CTA arrivals

A release and an acquire synchronize only when each one's scope contains the other thread (PTX memory model).
Each arrival keeps the narrowest scope that orders what it hands over.

- CTA 0's load warps arm CTA 0's full barrier with the source's local `.release.cta` arrive. The taking MMA
  runs in CTA 0, and the arrive also forwards global readonly route data, so it must be a full release.
- CTA 1's load warps arrive on CTA 0's full barrier only to count; their stage data completes through the
  TMA's complete-tx. `operand_ready` keeps the source's `Mbarrier(remote=0)` pair: `.release.cta` arrives
  and the MMA's `.acquire.cta` wait. Across CTAs this pair orders no memory (PTX 9.7.15.16.16: the scope is
  the set of threads that observe the release). The source also relies on it to order CTA 1's read of its
  task slot before the scheduler's next `st.async` into that slot. Kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope). The MMA's per-k-block wait
  stays `.acquire.cta`.
- Epilogue threads release a task slot on CTA 0's empty barrier (`task_free`, below). Every thread uses the source's `.cta` arrive (W-scope
  from CTA 1); the scheduler's empty wait is the source's.
- The scheduler's task-slot publication keeps the source's arrive and the consumers' `.cta` waits: the slot
  data is completed by `st.async`, and the arrive hands over nothing else.
- Epilogue threads return TMEM on CTA 0's `tmem_empty` barrier, read by the leader's MMA. The source arrives
  with `.cta` from CTA 1; kept as in the original: the checker accepts the `.cta` scope with a warning (W-scope). `accumulator_free` is
  `Mbarrier(remote=0)`. TMEM accesses are ordered by the tcgen05 fences around the pair, so each give
  follows `tcgen05.fence::before_thread_sync`; the source has none there. The same fences carry the completion
  of the MMA's scale-column copies, which the epilogue observed through `tmem_full`, back to the MMA: the
  MMA's last wait lets it return those columns (impl-contracts M-tcgen).

### Stage reclaim before combine

Combine reuses the operand stages. The last `num_stages` MMA commits release stages that no later load takes.
After its task loop, each CTA's epilogue thread 0 waits on each stage's last `operand_free` phase and returns the
stage to its Launcher; it takes the stages back and gives them to `combine_reuse`.

### Expert counts before combine

Combine's chunk buffer starts at shared offset 0 and so covers the dispatch expert counts and their alignment
padding. Every access to the counts is therefore a Tile access. Each dispatch warp gives its count share and its
staging to `combine_reuse` (`dispatch_pull`) and takes the epilogue's counter words in the next occurrence
(`dispatch_reuse`); the epilogue gives the padding, which nothing else uses, from the Launcher.

### Combine loads and stores

A combine chunk's loads are issued in `combine_token_chunk` and read in `combine_token_reduce` (same item): each
`combine_loaded` give (the source's `arrive.expect_tx`) carries the load stage and the route slot's chunk its TMA
reads, the take (the source's wait, naming the slot recorded for that stage) brings them to the reads. A stage that is loaded again goes back to `combine_token_chunk` through `combine_stage_free`, a
WarpSync link on the `__syncwarp` after the reads. At the chunk's end each Task returns the stages it holds to the
Launcher.

A chunk's output store is waited by the next chunk's first `wait_group 0`, in the next Tile. The store therefore
gives its staging slot and output interval to a `BulkGroup` boundary with its commit, and that wait takes them
back. A warp's first chunk has no earlier store and its source wait completes nothing; the port issues that wait
only when an earlier store exists. The source exits with the warp's last store in flight, although the store still
reads its staging slot. The port adds one `wait_group 0` after the warp's combine loop, which completes it.

### No give and take in one instance

Each grid round gives in the Tile that holds the published memory and takes in the round's acquire Tile
(`<tile>_acquire`; a round without a Tile, `grid_sync` / `grid_sync_acquire`), so the Counter's give and its take are in different occurrences (decomposition.md §1.3); a CTA's
own published bytes come back to it through the round like every other CTA's. The combine's own TMA loads
(`combine_loaded`) are issued and read in different Tiles (Combine loads and stores).

### Counter resets

The cleanup's zeroing stores of the L1 and L2 full and empty counts (and the shared-L2 full counts when present)
reset Counter words, so they are `mk.init` of their Counters: a `st.relaxed.gpu` of zero (the source stores the
empty counts with a plain `st.global`). The reset publishes nothing. Every give and successful take of a reset
word precedes the cleanup through the grid barrier before it; the checker sees that order through permissions
(C-reset-order): a reset at the end of a segment is valid under a W of the word whose epoch is later than every
share the segment's gives and takes held.

- Each role that gives or takes the words holds an ADD share of all of them: the `epilogue_cd` item (it runs the
  L2-empty wait, the publications and the L2 block frees; the share moves with the item at each full epilogue
  barrier), each dispatch warp's lane 0 for its pull loop, and the load-A warp's lane 0 around its waits.
- At the end the epilogue's share goes to dispatch warp 0 at `combine_reuse`. The cleanup round's leading barrier
  is a rendezvous (`cleanup_join`) that hands thread 0 its CTA's six shares; thread 0 gives them on the round,
  and CTA 0's thread 0 takes the words' W in the round's acquire Tile (`cleanup_round_acquire`), which keeps it.
- CTA 0 resets every ring block's words in the acquire Tile. The source resets each used block's words from the
  CTA of its expert, the same word from two CTAs when the ring wraps; one CTA cannot share a W, so the port
  moves the resets (4 x ring blocks stores over 128 threads, once per launch).

### Per-warp accumulator Tile

Each epilogue warp waits for its accumulator, loads its TMEM rows and returns them on `accumulator_free`, all for
one task. Its Tile key is `(task, epilogue warp)`, and one occurrence spans the acquisition, the drains and the
release, so the warp's TMEM loads are Tile accesses of the warp that releases them.

The MMA's last `tmem_empty` wait, after its task loop, is a `take` of `accumulator_free` that returns the last
accumulator to its Launcher.

### L2 stage return

Each warpgroup's L2 stage overlaps the other warpgroup's L1 stages. The last store item gives the stage to the next
`epilogue_cd` item at the full epilogue barrier, which orders every lane's last reads before the other warpgroup's
next writes; no warpgroup join is added (the source has none).

### Scale-factor copies and the L1 drain

The source copies every SFA chunk each k block. A chunk past the task's N is read by no MMA, and PTX does not
pipeline two `tcgen05.cp` of the same columns (PTX ISA 9.7.18.6.2), so consecutive copies race: the original is
incorrect, harmlessly, since the columns are rewritten before any later read. The port copies only the chunks the
MMA reads. Each copy is then ordered before the next through that MMA's read of the scale factors, which relies on
the assumption that scale-factor reads pipeline like A reads (`TIRx-harness tools/docs/megaverify/impl-contracts.md` G4).

The source's drain completes the last two stores with one `wait_group 0`. A take binds one bulk group, so the port
waits `wait_group 1` for the older store and `wait_group 0` for the last.

### Task-slot ring

The 32-byte task slot of each CTA is permission memory, as moe_fp8's record ring, rather than Residual storage.
At the 148-SM grid its Residual reads dominate the checker (every consumer warp of every CTA, every task).

| Boundary | Physical | Giver to taker | Owned |
| --- | --- | --- | --- |
| `task_published` | `Mbarrier(task_info_full, remote=lane, scope="cluster")` | scheduler lane r arms CTA r's barrier and `st.async`es the slot: arming give with tx 32, target-completed give | CTA r's slot `W`, taken as `R` shares |
| `task_free` | `Mbarrier(task_info_empty, remote=0)` | every epilogue thread of both CTAs and one MMA thread (count 513) to the scheduler's next use of the stage | the stage's `R` shares, restored to `W` of both slots |

Each consumer warp takes one `R` share of its CTA's slot with its `task_info_full` wait and reads it. Epilogue
threads give their warp's share to `task_free`. The load warps' reads reach the MMA through the pipeline:

- each CTA's load-A and load-B give their share with the task's last `operand_ready` arrive: CTA 0's with its
  arming give, CTA 1's with its counting arrive (the source's `.cta` pair across CTAs, W-scope);
- the MMA takes the four shares with that take. After its k-loop, one MMA thread gives them, with its own, to
  `task_free`.

A `tcgen05.commit` releases no thread access, so the shares cannot travel with `accumulator_ready`. The MMA's
arrival is new: the source has none, and the barrier's count grows from 512 to 513. Each share is its own
handle, so its give names CTA 0's slot three times and CTA 1's twice.

The scheduler's `task_free` take recovers every share as `W` of both slots; the launch init-gives both stages.
Its global task claim stays Scheduler code between its Tile's take and its stores. A role's sentinel share returns
to its Launcher when the role leaves its loop.

## Frontiers

Per cluster (a CTA pair): the dispatch warps pull routed tokens into the L1 ring (`dispatched_l1` counter, released
by the L1 epilogue through `l1_freed`), the scheduler claims tasks from a global count and publishes each into the
task-slot ring of both CTAs (`task_published`; `task_free`: 513 arrivals), load-A / load-B fill the
operand stages (`operand_ready`: TMA and four arrivals; `operand_free`: the pair's commit), the MMA fills two TMEM
accumulator stages (`accumulator_ready`: commit; `accumulator_free`: every epilogue thread after the tcgen05 fence), the epilogue stores through two bulk-group stages per warpgroup (`store_turn`, `cd_stored`) and
publishes L2 blocks (`routed_l2_ready`, `l2_freed`), combine reuses the shared pool after the dispatch-and-epilogue
barrier (`combine_reuse`) and loads route chunks (`combine_loaded`, `combine_stored`). Grid phases meet on the
sense-reversing `grid_sync` counter. The SM count the launch plan reads is pinned (`sms`: 2 = one cluster takes
every task), on the GPU too (and DeepGEMM's, which sizes the ring and runs the reference). The GPU runs each
frontier's routing (`_topk_idx`) and the checker's build (`emit_nvl_barrier_timeout_printf=False`).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 task slots, operand stages, TMEM stages, store stages: 32 tasks on one cluster | `rank1-sm2-token97` (3.7 s), `rank1-sm2-token1` (0.9 s) | small | `no_operand_free_wait`, `missing_l1_tmem_load_wait`, `missing_l2_store_turn`, `missing_last_store_wait`, `no_tmem_release_fence` (repair) |
| S1 L1 / L2 ring blocks reused (512 tokens over a 768-token ring at two SMs) | `rank1-sm2-token512-wrap` (15.6 s) | small | `l1_l2_freed_relaxed_red` (repair) |
| S2 clusters without a task (74 clusters, 32 tasks); a token per expert | `rank1-sm148-token97`, `rank1-sm2-token1` | small | `no_dispatched_l1_wait` |
| S3 partial blocks (1 of 16 rows, 97 of 192: the SFA chunk past the rows) | `rank1-sm2-token1`, `rank1-sm2-token97` | small | `copy_unread_sfa_chunks` (repair) |
| S4 the pair: CTA 1's `accumulator_free` and `task_free` arrivals, the pair's commits | `rank1-sm2-token97` | small | |
| S4 dispatch, ring counters and the grid barrier across clusters; load-A's global proxy fence after the counters | `rank1-sm148-token97` (3.4 s), `rank1-sm2-token97` | small | `no_dispatched_l1_wait`, `no_load_a_proxy_fence` |
| S5 the FP8 shared expert (shared L1 first, shared L2 last) | `rank1-sm2-token97-shared1` (5.8 s) | small | |
| S5 combine: the pool reuse barrier, the last store's wait at exit | `rank1-sm2-token1`, `rank1-sm2-token97` | small | `missing_combine_reuse_join`, `no_combine_last_store_wait` (repair) |
| S6 the dynamic task count: every task on one cluster; over 74 | `rank1-sm2-*`; `rank1-sm148-token97` | small | (the S1, S4 controls) |
| S7 benchmark per-cluster work (t8192: about 350 tasks of 24-56 K blocks a cluster) | unreachable within 300 s on one cluster: no large tier | | |
| pressure | `rank1-sm148-t64-e384` (the bench row t64_m64; est. 125 s), `rank1-sm148-t4096-e384` (all 384 experts; est. over 300 s) | pressure | |

- Kept the five small frontiers. Moved `rank1-sm148-t64-e384` and `rank1-sm148-t4096-e384` to pressure (the release
  model's sizes; no verdict yet), removed `rank1-sm148-t32-e384` (the same class as t64) and
  `rank1-sm148-t64-e384-shared1` (the shared expert is `rank1-sm2-token97-shared1`).
- The GPU builds, prepares and launches each frontier at its `sms` (the kernel MK checked; before, the GPU ran its
  own SM count).
- `gpu_only`: the single-rank `CONFIGS` x statistics that, with the frontiers, pressure and benchmark rows, take
  every value of every parameter and every pair of statistics and shared experts (`covering`): 7.
- Controls 4 -> 13. Added one per defect (none had a control): `l1_l2_freed_relaxed_red` (fault_kernel patches
  the two Counters' give to the source's relaxed `red.gpu.add`), `no_tmem_release_fence` (all four fence sites), `copy_unread_sfa_chunks`,
  `no_combine_last_store_wait`; and `no_operand_free_wait` (S1 operand stages), `no_load_a_proxy_fence`,
  `no_dispatched_l1_wait` (S4 counters).
- Repair controls: the four non-scope defects above, one each. The drain's two bulk waits (one per store) keep
  `missing_last_store_wait`.
- Not controlled: the grid barrier's rounds, the NVLink barrier (single rank), `routed_l2_ready` /
  `shared_l2_ready` (`no_dispatched_l1_wait` stands for the ring counters), `combine_loaded`, the task-slot
  publication (`st.async`), the setup barriers.
