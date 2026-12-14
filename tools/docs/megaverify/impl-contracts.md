# Impl contracts: what each boundary implementation promises, and what it needs from the kernel

The inter-Tile check of the permission layer ([checker-design.md](checker-design.md) §3) assumes one conclusion about
every handoff: when a take returns, the physical acquire it executed covers the physical release of every give of
that handoff. The Impl (`tools/src/tirx_harness/megaverify/contracts.py`) is what turns a give into a release instruction and a take into an acquire
instruction, so the conclusion is the Impl's promise. The checker does not re-derive the promise; it is established
once, here, by a proof against the PTX memory model, and should be confirmed once by litmus tests on hardware.
The checker takes each give's release at its release point (checker-design §3.5). The launcher has no Impl: its
takes reuse only bytes the same threads returned (checker-design §3.7).

The promise holds only under assumptions about the kernel that uses the Impl. Those assumptions are the Impl's
preconditions, and they are what the checker has to verify in every kernel. The list of preconditions is not a list
of failures we have met; it is read off the proof: every assumption the derivation uses is a precondition, and
nothing else is. Section 3 compares that list with what the checker verifies today.

The proofs establish safety (happens-before). Whether a take returns at all is liveness, treated separately as the
residency assumption and the simulator's deadlock report.

The closed implementation vocabulary has these fixed responsibilities:

| Implementation | `give` | `take` |
| --- | --- | --- |
| `Mbarrier` | Publish through an arrival or an asynchronous completion on a barrier slot. | Wait for the specified slot and parity; acquire that actual hardware generation. |
| `Counter` | Add arrivals, or publish a value under an explicit `publication` protocol. | Acquire the corresponding count or published value. Additive counters retain their per-word reset obligation. |
| `NamedBarrier` | Arrive at a CTA named barrier, or declare a pending publication with `rendezvous=True`. | Execute `bar.sync`; in rendezvous mode this also performs the pending release. |
| `BulkGroup`, `CpAsyncGroup` | Commit the issuing thread's prior bulk or classic `cp.async` operations as one exact group. | Wait for that exact group at the required source-read or full-completion milestone (§7). |

Boundary arguments describe persistent storage and protocol. Choices belonging
to one release stay on that `give`: `arrival_count=n` selects a counted
Mbarrier arrival (default 1), and `weight=n` selects a Counter increment
(default 1). Neither changes the boundary's identity or the set of threads
whose accesses the release orders. Additive Counter gives return whether
that increment reaches the target; callers can ignore the result. Generation
tracking and Counter reset obligations are part of their protocols, without
separate enable switches.

An ordinary synchronization or Launcher give requires all asynchronous use of
its permissions to be observed complete in the giving Tile. Completion cannot
be repaired by a raw wait after give or before take. Work intentionally crossing
a Tile boundary uses one of the typed Impls above: its dynamic handoff carries
only exact protocol identity, byte coverage and milestone/endpoints. It carries
no race shadow, vector clock, generic completion observer or public permission
restriction. A successful take destroys that handoff obligation and creates a
fresh Tile-local history.

A region whose next reuse depends on a handoff belongs in that handoff's
`owns`, including intermediary roles that do not access it. For example, an
output role takes and gives reduction scratch alongside its scale values when
its return permits the next reduction to overwrite scratch. This uses the
existing ready/free synchronization and adds no device operation.

## 1. Mbarrier

### Producers without a phase counter

Every `Mbarrier` uses observed hardware generations. A producer only
arrives on a physical slot. Its give may use `at=(stage,)`; its consumer still
supplies the original `at=(stage, phase)` and executes that exact wait. The
marker records the slot, and repeated logical slot IDs are separated by the
real arrival and completed-wait generations. This adds no GPU state or work.
The pair form remains accepted for a give, but an arrival has no phase operand.

Generation tracking cannot infer a missing arrival, reuse the launch's initial phase as
a later publication, discard a live reader, or substitute an old completed
generation. The existing generation ledger, actual release instruction, exact
word check, participant counts and ownership checks still apply. Controls in
`tools/tests/analysis_tools/megaverify/barrier/test_generation_mbarrier.py` cover data and empty depth-1/depth-2
rings, wrong or stale waits, missing peer permission and missing peer arrival.

### Acquisitions separated by source computation

Some input items acquire fragments through two original waits with useful work
between them. `earlier = take(a, id_a, owns=first_inputs, remember=True)` performs
the first wait and acquires `first_inputs` normally. A later
`take(b, id_b, owns=combined_inputs, prior=(earlier,))` may combine the remaining
pieces published to both handoffs. The `prior` reference emits no wait and is
not consumed by an unrelated intervening take. `also=` retains its existing
behavior of executing each additional wait immediately before the owning take.

A remembered acquisition belongs to one lexical Tile, one actual Tile
occurrence, its participating lanes and the exact physical barrier generation
that completed. A prior reference is accepted only after that acquire's normal
implementation and ownership checks succeeded. Each retained acquisition may
be referenced once; skipped waits, stale occurrences, extra participant lanes,
and repeated references are errors. Both takes must use Mbarrier boundaries.
The joined bytes still need full published permission coverage and the normal
release/acquire proof; the reference does not authorize an unavailable fragment.

### What the Impl emits

A boundary on one of the kernel's mbarrier rings `bar` (`depth` stages), handoff id → `(stage, phase)`.

`arm(boundary, id, at=(stage, phase), tx=n)` represents a standalone local
`mbarrier.expect_tx.relaxed` at its actual source position. It executes inside
the Tile that promises those transaction bytes, with no ownership payload and
no arrival. It creates no memory-ordering edge. A later original thread
arrival still has its own `give`, and each asynchronous producer publishes
its actual payload with a target-completed give on the same physical phase.
The arm, arrival and payload issue may come from different warps. The actual
byte count and actual completed generation must agree; a raw Residual arm
cannot substitute for this implementation operation. The existing target
give with `tx=n` retains its combined arrive-and-expect lowering.
`tools/tests/analysis_tools/megaverify/barrier/test_mbarrier_arm.py` exercises separate producers, prologue arms,
ring reuse, missing protocol steps and executable-IR equivalence.

- `give(completion="thread")`: `mbarrier.arrive` on `bar[stage]` (`.release.cta` by default, `.release.cluster` with
  `scope="cluster"`, on the peer's copy with `remote=`). With `shared=True`, every give, in every
  CTA, is `fence.release.sync_restrict::shared::cta.cluster` and a relaxed arrive (M-scope). Otherwise, with
  `scope="cluster"` and `remote=r`, a give executed in CTA r uses the local `.release.cta` arrive and a give from
  another CTA `.release.cluster`; the take waits `.acquire` at the boundary's scope. A static
  per-give `arrival_count=n` preserves an original counted arrival. It decrements the
  hardware pending count by `n`; it does not invent `n` participant lanes or
  supply ordering for their accesses. The kernel must perform its original
  warp/CTA join before a leader publishes their data. Counted arrivals use
  thread completion; target and TCGEN completion
  retain their distinct counting rules.
  A thread or TCGEN give may take `pred=p`: its arrive or commit is predicated on `p`, and only the lanes whose
  `p` holds give. A lane whose `p` is false gives and releases nothing; a give no lane makes is absent (no
  arrival is expected of it). A TCGEN give's release is each lane's own commit (G5), so a predicated-off lane
  releases no tcgen05 work. A predicated remote thread give arrives through the mapped address from every CTA,
  the barrier's own included: `.shared::cluster` at CTA scope, `.release.cluster` at cluster scope,
  `.relaxed.cluster` after `shared=True`'s fence.
- `give(completion="target", tx=n)`: `mbarrier.arrive.expect_tx` with `n` bytes; the asynchronous operation (TMA,
  try_cancel) completes the phase. Without `tx` nothing is emitted. Generic R
  carried alongside the asynchronous destination is published by the real
  releasing arrival, not by the copy's completion. It may be attached to the
  arming give or forwarded in a later target give only when that same Tile
  has released it after its last take and all its ordinary accesses. The
  lane access ledger checks this even when a read-only race shadow omits
  ordinary reads. The consumer still waits for the actual completed phase;
  absent releases, takes after the arrival and later accesses cannot obtain
  publication from unrelated TMA work.
  An explicit `mbarrier.complete_tx.relaxed` is only a byte credit, not a
  data-completing release. It may complete an empty control handoff (each target
  give naming no bytes takes its lane's earliest unclaimed one), but cannot
  publish owned memory. Use the actual data operation's completion, or a
  thread release after observing completion.
- `give(completion="tcgen05")`: `tcgen05.commit` on `bar[stage]`, multicast to `cta_mask`.
  Its issuing group comes from the kernel's other TCGen05 instructions,
  independently of that destination mask. [PTX](https://docs.nvidia.com/cuda/pdf/ptx_isa_9.2.pdf)
  requires one group throughout a kernel. Tracing resolves library commits before exposing `Kernel.func`,
  so the checker and CUDA compiler receive the same concrete instructions.
  Conflicting source groups are rejected; a kernel with only empty commits
  uses group 1. A group-1 MMA may multicast its
  completion to several CTAs without becoming a group-2 MMA. Conversely, a
  group-2 commit may notify one leader barrier while completing actual work
  on both CTAs; notification placement does not shrink that work's operands.
  Include the source and destination permissions whose asynchronous accesses
  the commit completes. The consumer's matching Mbarrier take executes the
  real wait and acquires completion; proxy visibility still requires its
  applicable fence.
- `give(completion="cp_async")`: `cp.async.mbarrier.arrive.noinc`.
- `give(completion="init")`: nothing; the launch's give of the pre-completed initial phase.
- `take`: `mbarrier.try_wait.parity` loop on `bar[stage]` with the handoff's parity (`.acquire.cta`, or
  `.acquire.cluster` with `scope="cluster"`).

An explicit `give(launcher, id, owns=R(...), completion="init")` may declare
initial read shares outside every Tile. It emits no instruction, initializes
no values, and creates no happens-before edge. Only explicit R permissions
are accepted, and the declaration must precede every Tile loan of those bytes.
A device boundary's explicit init R remains a read share; its ordinary implicit
or explicit W initialization remains exclusive and cannot overlap these reads.

The first writer must recover the initial device share and every actual reader
share. Readers return their real permissions through their actual completion
handoff; the writer acquires that handoff and the original empty phase. A
remembered acquisition with `prior=` can combine these existing waits. The
pre-completed empty phase alone cannot acknowledge subsequent reads, nor may
an initializer be added after borrowing to replenish missing permission.
`tools/tests/analysis_tools/megaverify/permissions/test_initial_read_shares.py` covers these obligations.

Several initially completed device gates may each hold an explicit initial R
share of the same bytes. Their real waits must recover every share before W
reuse. A loader may return genuinely acquired R permissions to its own
Launcher across consecutive items, then reborrow W after the final required
acquisition. That reborrow still checks every live share and its actual access
history; it cannot absorb a reader that never returned or a gate never acquired.
`tools/tests/analysis_tools/megaverify/permissions/test_initial_read_recycling.py` covers two initial gates, repeated
idle-state readers, omitted waits/returns and work-table rows with zero work.

For full-warp TCGEN LD/ST, each register's physical TMEM footprint retains its
actual execution lane. Access authorization therefore checks that lane's take
of the relevant bytes. This does not synchronize lane clocks or complete the
asynchronous operation. Single-issuer CP/MMA instructions retain their elected
issuer. `tools/tests/analysis_tools/megaverify/tcgen/test_tcgen_collective_lane_permissions.py` rejects omission
of even one accessed lane fragment without requiring a source warp join.

### Hardware facts used

- H1. An mbarrier object holds a current phase, an expected arrival count (from `init`), a pending count and a tx
  count. An arrive-on operation decrements the pending count; `expect_tx` raises the tx count; the completion of an
  asynchronous operation (`complete_tx`) lowers it. The phase completes when both counts reach zero; the pending
  count then reloads from the expected count and the phase parity flips.
- H2. An arrive-on operation is a release pattern and a wait that observes the completion of a phase is an acquire
  pattern, at the scope each names. Every arrive-on that contributed to phase P synchronizes-with every wait that
  observes the completion of P, when the two scopes include both threads.
- H3. The asynchronous completion mechanisms carry the asynchronous writes: an implicit `complete_tx` from
  a TMA operation makes that operation's bytes visible to a waiter of the phase. Explicit
  `mbarrier.complete_tx.relaxed` only credits bytes and provides no memory ordering; `tcgen05.commit` arrives after the issuing thread's prior tcgen05
  operations complete; `cp.async.mbarrier.arrive.noinc` arrives after the issuing thread's prior `cp.async`
  complete.
- H4. `mbarrier.init` is a write to shared memory. Threads of the same CTA see it after an ordinary CTA
  synchronization. Threads of another CTA of the cluster see it only after `fence.mbarrier_init.release.cluster` by
  the initializing thread followed by a cluster-scope synchronization.
- H5. A freshly initialized barrier is in phase 0, and a wait on the parity of the phase before it returns at once:
  the initialization counts as the completion of that phase.
- H6. `try_wait.parity(p)` returns when the current phase's parity differs from `p`. It cannot tell phase P from
  phase P−2.
- H7. PTX orders asynchronous tcgen05 operations (`mma`, `cp`, `shift`, `ld`, `st`) of different threads through
  `tcgen05.fence` (9.7.18.6.3, 9.7.18.11.1). One thread's operation is ordered before another thread's when the
  first thread executes `tcgen05.fence::before_thread_sync` after it and the second executes
  `tcgen05.fence::after_thread_sync` before its operation. Between the two fences there must be synchronization
  whose scope contains both threads. Relaxed semantics suffice, as in PTX's canonical patterns (9.7.18.6.4).
  `tcgen05.commit` performs the before-fence (9.7.18.6.4.2). A `tcgen05.ld` or `tcgen05.st` must also be complete
  by `tcgen05.wait` before that fence (9.7.18.6.4.4). This contract reads a fence as ordering only the executing
  thread's operations: PTX does not say that a fence covers other lanes of a warp-collective `ld` or `st`.

### Claim

For a handoff H on `bar[s]` with gives g₁…gₘ (arrivals, expect_tx, commits) and a take t: when t's wait returns, the
release of every gᵢ, including the asynchronous writes its completion covers, happens-before t's acquire. Every
tcgen05 access the giving holds made to handed-over Tensor Memory is ordered before every tcgen05 access the taking
Tile makes to it after t.

### Derivation

1. *The gives of H are the arrivals of one phase P.* Only gives of this boundary arrive on `bar[s]` (M-excl) and the
   gives of one handoff make exactly the expected count of arrivals and exactly the tx bytes of the asynchronous
   operations they name (M-count). Arrivals of the next handoff on the same stage come from Tiles that hold their
   shares only through a take that is ordered after t (share conservation, checker-design §3.3), so they cannot mix
   into P. The first phase of a stage is either the pre-completed phase of H5, declared as the launch's give
   (M-first), or a phase whose arrivals follow the initialization (M-init).
2. *t's wait observes the completion of P and not of an earlier phase.* t waits on stage s with P's parity, and it
   issues the wait after phase P−1 of `bar[s]` has completed (M-pos); then by H6 the wait cannot alias to P−2 and by
   H1 it returns exactly when P completes.
3. *Each gᵢ synchronizes-with t.* By H2, with the release scope of the arrive and the acquire scope of the wait both
   including the giving and the taking CTA (M-scope). For asynchronous completions H3 extends this to the
   asynchronous writes, provided the operations were issued by the giving thread before its arrive or commit and the
   expect_tx bytes equal theirs (M-async). Tensor Memory is ordered by H7 instead, through the fences of M-tcgen and
   the arrive and wait as the synchronization between them.
4. *The object is the initialized one.* Steps 1–3 talk about the barrier `init` set up: it was initialized with the
   expected count before any arrive or wait on it in this launch, and that initialization is visible, by H4, to every
   CTA that arrives on or waits on it (M-init).

Hence release(gᵢ) happens-before acquire(t) for every i.

`Mbarrier(..., wait_hint=...)` selects the polling policy for all takes on
that boundary. `None` retains the ordinary barrier wait,
`"none"` omits the PTX hint, and a Python integer in `[0, 2**32)` emits that
uint32 hint. The explicit loop retries the same acquire, stage and effective
phase until completion. It does not create a new boundary, change its scope,
omit an acquire, or weaken any precondition below. Each `also` acquire keeps
its own boundary's polling setting.

### Preconditions

- **M-init.** `bar[s]` is initialized with the expected count before its first arrive or wait in the launch, and the
  initialization is visible to every CTA that arrives on or waits on it: for a remote CTA, `fence.mbarrier_init`
  by the initializer and a cluster-scope synchronization before that CTA's first use.
- **M-first.** A take that completes on the pre-completed phase of a fresh barrier is paired with the launch's init
  give of that handoff, and that phase is taken once.
- **M-excl.** Within the launch, every arrive, expect_tx and commit on `bar[s]`
  is a give of this boundary. An owning wait is its take. Residual lifecycle
  waits may observe the real completed phase, but do not acquire permissions,
  consume handoffs or return their inputs to Launcher.
- **M-life.** Residual waits are not takes, so nothing above checks what they order at the end of a lifetime.
  A CTA deallocates Tensor Memory only after observing the completion of every tcgen05 operation on it; with
  `cta_group::2` the deallocation is collective, and each warp first synchronizes with the Tensor Memory accesses
  of both CTAs (PTX 9.7.18.7.1). Each thread that issued a tcgen05 ld/st orders it before that synchronization
  with tcgen05.wait, then tcgen05.fence::before_thread_sync (PTX 9.7.18.6.3). A thread's
  arrive on another CTA's mbarrier happens before some synchronization of that CTA, which therefore has not exited.
- **M-count.** The gives of one handoff make exactly the expected count of arrivals on `bar[s]`, and their expect_tx
  bytes equal the bytes of the asynchronous operations they cover.
- **M-pos.** The take waits on stage s with the parity of the phase its gives complete, and issues the wait after
  the previous phase of `bar[s]` has completed (happens-before, not merely later in time). It also returns before
  the next phase completes: some contribution to that one happens after it (M-gen), so a slow wait finds P complete
  and not the phase after it, whose parity is the other one.
  A source may reuse its logical `(stage, phase)` ID after a previous occurrence
  was taken. The checker retains a separate internal occurrence and all old
  ownership shares, binds each pending give to that occurrence, and pairs the
  take with the actual completed barrier generation. A reused occurrence must
  advance beyond its predecessor's physical generation; the launch's initial
  phase cannot authorize it. This requires no extra device counter or wait.
- **M-scope.** For handed-over memory other than Tensor Memory, the arrive's release scope and the wait's acquire
  scope both include the giving and the taking CTA. A relaxed arrive releases at cluster scope when each arriving
  lane executed a release fence of cluster scope or wider before it. After
  `fence.release.sync_restrict::shared::cta.cluster` the give may hand over only the giving CTA's shared memory,
  and Tensor Memory under M-tcgen (which needs no release).
  A multicast payload completes on each destination's barrier copy, so one handoff can bind several barriers. A
  take there observes only the arrivals on the barrier it waits on, and the payload completions. These scope rules
  apply to those arrivals only. Bytes that the giving threads accessed must be released by one of those arrivals.
- **M-tcgen.** For handed-over Tensor Memory, the arrive's scope and the wait's scope both include the giving and the
  taking CTA. Relaxed semantics are allowed. Each tcgen05 access of the giving hold to that memory is ordered before
  the give:
  - an `mma`, `cp` or `shift` by the give's own `tcgen05.commit`;
  - an `ld` or `st` by `tcgen05.wait` and `tcgen05.fence::before_thread_sync` in the accessing thread, then
    synchronization from that thread to the arriving thread.

  A commit tracks only work of its own `.cta_group`. Every tcgen05 instruction of a kernel that names `.cta_group`
  names the same value (PTX ISA, tcgen05).

  Each taking thread executes `tcgen05.fence::after_thread_sync` after it observes the wait (one fence after several
  waits serves all of them, PTX 9.7.18.6.3; the fences are the program's own code). It does so before its
  first tcgen05 access to the taken memory, also when it returns the memory to the launch and takes it back first:
  returns and retakes are no instructions, so any `after_thread_sync` of the thread discharges it. An access that is
  the same thread's pipelined successor (G3) of every conflicting tcgen05 access handed over needs no fence (PTX
  9.7.18.6.4.1).

  The same fences carry the completion of a commit-tracked `mma`, `cp` or `shift` (PTX 9.7.18.6.4.4). Suppose a
  thread observed that completion, then executed `tcgen05.fence::before_thread_sync`, then arrived. A thread that
  waits on that generation, at scopes that contain both threads, and then executes
  `tcgen05.fence::after_thread_sync` has observed the completion for its Tensor Memory, so it may return that
  memory. Its other memory still needs memory-model order.
- **M-async.** Every asynchronous operation a give covers was issued by the giving thread before its arrive or
  commit, on the proxy the completion mechanism tracks. (How the accesses join the release and the acquire is
  not part of the claim: the release check, checker-design §3.5, and for accesses of different proxies a
  proxy fence on either side of the handoff, checker-design §3.15.)

## 2. Counter

### What the Impl emits

A boundary on a word `w` of a kernel-provided global buffer uses `at=(word, target)`.
The target is the actual count a take waits for; the logical handoff id is independent of it.
For a group of A unit givers per round, the caller uses `(round + 1) * A`.
Each word starts from a launch value b, zero unless declared. By default the kernel resets it to zero with `init`
before its first give or after its last give. An initial give at target b instead declares that the host
sets that specific word to b before every launch; the targets then start at b. A word that keeps counting
across ordered launches, such as one that reaches `epoch * A` in launch `epoch`, declares
`b = (epoch - 1) * A`.

- `give`: `atom.release.gpu.add w, 1`; return whether this increment reaches
  the target (`old + 1 == target`). `weight=n` replaces the unit increment,
  so the result compares `old + n` with the target. Each give has one elected
  issuer. An unused result lowers to a non-returning release reduction.
  The election result alone does not acquire peer writes; the elected caller
  still takes the counter before reading their payload.
- `take`: a loop of `ld.acquire.gpu w` until `value ≥ target`.
- `init(at=word)`: `st.relaxed.gpu` of 0 to `w`, the reset. It moves the count's origin and publishes nothing.

A Tile-free `give(counter, -1, at=(word, b), owns=..., completion="init")`
declares host initialization for that word and roots the initial handoff.
Use `owns=()` when only declaring the counter's launch value. This emits no instruction,
initializes no values, and creates no memory-order edge. A target-zero take of a host-zeroed word
must execute the real acquire wait and observe the actual zero launch value,
before any release advances the word. Subsequent handoffs require their real
release RMWs; they cannot reuse this root.

The checker compares the declared weight with the actual RMW pre/post values,
the physical word, release scope/order, and the successful `>= target` predicate.
Padding contributes count only: permissions still name the actual payload bytes.
The weight belongs to each give and is excluded from the handoff identity.

### Hardware facts used

- K1. All writes to one location are totally ordered (coherence), and a read-modify-write reads the write
  immediately before it in that order. An add writes its read value plus its increment.
- K2. A release RMW is a release pattern; an acquire load is an acquire pattern. An acquire load that reads the value
  written by a release RMW, or by any RMW that follows it in coherence order with no other write in between, is
  synchronized-with by that release (the release sequence). This is the one fact the proof uses that a litmus
  test on the target hardware should confirm, since it is the chain through which separate releases reach one acquire.
- K3. A write that is not an RMW starts a new point in coherence order that belongs to no earlier release sequence.
- K4. A thread that spins on a load returns only if the writers it waits for execute: the writers must be able to run.
- K5. Every write of a kernel launch is visible to, and ordered before, the next launch on the same stream.

### Claim

For a handoff with target T on word w and a take t: when t's load returns a value V ≥ T,
the release of every give through this handoff happens-before t's acquire, under the preconditions below.

### Derivation

1. *Coherence order of w is the sequence of this launch's gives.* Before the first give w holds b (C-launch), and
   after it the only writes to w are the gives' positive release RMWs and the resets (C-excl). A reset is
   coherence-ordered with every give, since each is ordered with it by happens-before (C-reset-order); a segment
   between resets counts from 0.
   By K1 each write increases the value by its declared weight; values never wrap (C-count).
2. *Each target identifies a prefix of gives.* b plus the sum of weights through a handoff is its target (C-count).
   Handoffs execute in target order (C-round), so the first value reaching T includes all gives through that handoff.
3. *The read value identifies the write.* V ≥ T was written by a give in that prefix or later in its segment,
   not by a reset: the successful read is ordered with every reset by happens-before (C-reset-order), and a
   reset writes 0 < T.
4. *The acquire covers the chain.* Every write up to that observed write is an RMW with no other write between
   them (C-excl), so by K2 the load is synchronized-with by every release among them. The gpu scope of the
   Impl's release and acquire includes every CTA of the grid.

Hence release(g) happens-before acquire(t) for every give g through that handoff. Liveness: by K4 the loop
returns only if the required givers can execute while t spins (C-progress).

### Preconditions

- **C-launch.** The count starts from a value b that is coherence-before the first give: either the launch value
  (set by the host, or left by the previous launch's gives or reset and visible by K5), or a reset (`init`) to 0
  earlier in this launch (C-reset-order). The checker compares b with the launch memory.
- **C-excl.** Within the launch the only writes to w are the gives' release RMWs and the resets, and the only
  reads are the takes' acquire loads.
- **C-count.** Every give adds its declared positive weight, and a handoff's target is b plus the sum of
  weights of all gives through that handoff on w. Targets and cumulative values fit a non-wrapping signed 32-bit word.
- **C-round.** Successive handoffs on w use increasing targets. A give to a later handoff is ordered after
  completion of the preceding one; `at=(word, target)` identifies the actual handoff, independently of its logical id.
- **C-reset-order.** Each reset of w and each other event on w are ordered by happens-before through real
  synchronization: a give's release RMW, and a take's polls. A take after a reset is issued after it: a poll before
  the reset could read a value of the segment it ends, which may reach the target. The give the take reads does not
  order the polls before that read. The reset is no synchronization itself: it publishes nothing, and no acquire is ordered
  through it. Data that later users read is ordered by the gives and takes, or by other boundaries.
- **C-reset.** If w counts from an undeclared launch value and is used again after this launch, the launch's last
  event on w is a reset to that value. A launch value declared by an initial give needs no reset: the host, or the
  previous launch's gives that the declaration names, provide it. A word reset at the start of the launch needs no
  reset at the end. The next launch reads the reset by K5.
- **C-progress.** The givers can execute while the taker spins: the group is co-resident, or the schedule otherwise
  lets every giver run.

## 3. What the checker verifies

"Trace" means the property is verified on the execution the simulator ran, by observing what actually happened,
not as a happens-before condition; a schedule that does not exhibit the violation does not report it.

| Precondition | Verified | By |
|---|---|---|
| M-init, initialized with the count before use | yes | engine: an arrive or wait on an uninitialized barrier is an error |
| M-init, initialization visible to a remote CTA | yes | per cluster: the initializer's `fence.mbarrier_init` names the barriers, its next cluster-barrier arrival publishes them at that generation, and a warp of another CTA may arrive on, expect_tx on, commit to or wait on one only after completing a cluster-barrier wait of that generation |
| M-first | yes | init-give pairing; a take that completes a real generation on an init-given handoff, or the initial phase on a handoff nobody init-gave, is an error |
| M-excl | yes | an Impl's barrier word is registered as the boundary's synchronization storage; bare publications and Tile waits are rejected. Residual lifecycle waits observe physical completion without creating an owning take |
| M-count, arrivals | yes | launch-end reconciliation: every barrier a handoff's gives arrived on receives exactly its initialized count |
| M-count, tx bytes | yes | the engine's tx accounting: more bytes than expected is a transaction overflow error, fewer leave the phase incomplete and the simulator reports the deadlock |
| M-pos, parity of the gives' phase | trace | the generation the wait completed must equal the generation the gives arrived on |
| M-pos, wait issued after the previous phase completed | yes | a link's wait that consumed generation g must consume it in every schedule: g is the h of M-gen below. Any other wait acquires the generation h only |
| M-gen | yes | every arrival, expect_tx and asynchronous completion that joins generation g+1 of an mbarrier happens after some wait that consumed generation g; a wait that consumed generation g of an mbarrier acquires the generation it consumes in every schedule: its parity also names generation g-2 while g-1 is pending, so it is the latest h <= g of the same parity whose h-1 completed before the wait (a wait that consumed h-1 happens before it, or each arrival of h-1 does and each asynchronous completion of h-1 is a `tcgen05.commit` whose thread's same or later commit a wait observed before it; assumption: a thread's commits complete in its program order), none when there is no such h; if generation g+1 of an mbarrier completes, each wait that consumed generation g (for g+1 = 0: that observed the initial phase) happens before some contribution to g+1, and each standalone `mbarrier.expect_tx` of g+1 happens before some arrival of g+1 (by a thread or an asynchronous operation; bytes alone are no arrival), without which the arrivals could complete g+1 before the bytes are expected; so no schedule completes g+1 while that wait still runs, which would then miss its parity; every contribution to generation g+1 of a named barrier happens after every contribution to generation g. Checked for all barrier operations, Residual included, on clocks that record synchronization events only and order no memory (`mkcheck/src/generation.rs`). Then no schedule can group the arrivals differently or let a waiter alias an earlier phase |
| M-scope | yes | PTX: a release/acquire pair orders only the threads its scope contains, so a cross-CTA pair narrower than `.cluster` is no acquire for the taking CTA, and a relaxed arrive or wait is no release or acquire at any scope, except a relaxed arrive after each arriving lane's release fence of cluster scope or wider (a release at cluster scope). A give whose arrive relies on `fence.release.sync_restrict::shared::cta` and that hands over memory other than the giving CTA's shared memory and Tensor Memory (M-tcgen) is an error; such an arrive outside a give is an error. A give whose hold used the handed-over memory (an ordinary or asynchronous access) is an error; generic writes are also reported at the taking CTA's access. A relay that never used the memory, a count-only pair (`owns=()`) or a Residual arrive is a warning; a later mutually inclusive synchronization can still order the original accesses An arrival by an asynchronous operation (TMA `complete-tx`, `tcgen05.commit`) is taken as observed by a CTA-scope acquire wait in the barrier's CTA, whichever CTA issued the operation: PTX gives the arrival release at cluster scope but does not state which waits observe it (an assumption) |
| M-life | yes | `tcgen05.dealloc`: the completion of every tcgen05 operation that accessed the CTA's Tensor Memory (for `cta_group::2`, of both CTAs of the pair) must happen before the deallocating warp; a commit or `tcgen05.wait::ld/st` observed by a lane covers every earlier operation of its thread or warp, in any task (G5). A tcgen05 ld/st issued by another warp also needs `tcgen05.fence::before_thread_sync` by each issuing lane after its wait, happening before the deallocation; a relaying thread's fence stands for no issuing lane. A cluster-scope mbarrier pair, relaxed or not, also orders such an ld/st when its issuing lanes' fences happen before the arrive and the deallocating lanes observe it with the wait; the deallocation is synchronous, so it needs no `tcgen05.fence::after_thread_sync`, which orders only asynchronous tcgen05 operations (PTX 9.7.18.6.3). Launch end: each thread arrive on another CTA's mbarrier must happen before some synchronization event of a warp of that CTA, on the clocks of M-gen. `tools/tests/analysis_tools/megaverify/barrier/test_residual_lifetimes.py` |
| M-tcgen | yes | give: every lane that observed a tcgen05 `ld`/`st` completion of the given Tensor Memory must have executed `tcgen05.fence::before_thread_sync` after it, and that fence must happen before the giving lanes, or the lane arrives on the same handoff itself after its fence; a lane neither shown at its own give nor at an earlier one fails the handoff's take. A commit fences its own work. Take: each taking lane executes `tcgen05.fence::after_thread_sync` inside the take or before its first tcgen05 access to the taken Tensor Memory, across its returns to the launch and retakes; a same-thread pipelined successor of every conflicting handed-over access is exempt. A cross-CTA pair handing over only Tensor Memory needs both scopes to contain both CTAs; relaxed suffices. Completion: a lane observes a commit-tracked completion for Tensor Memory when some lane that observed it executed `before_thread_sync`, then arrived on a generation this lane waited on, at scopes containing both CTAs, and this lane then executed `after_thread_sync`; any other memory needs release and acquire. `tools/tests/analysis_tools/megaverify/tcgen/test_tcgen_handoff_fences.py`, `tools/tests/analysis_tools/megaverify/tcgen/test_tcgen_completion_relay.py`, `tools/tests/analysis_tools/megaverify/tcgen/test_tcgen_fence_after_launcher_retake.py` |
| M-async | yes | the completion-bearing Impl records the exact async operation and its matching take executes the real wait; `BulkGroup` and `CpAsyncGroup` use their closed typed obligations (checker-design §3.2); cross-proxy ordering follows the proxy rule |
| C-launch | yes | every Counter take of a word that no `init` reset earlier in this launch reads the word's launch value and reports a value other than the declared b (0 when undeclared); a word reset in this launch counts from that reset (C-reset-order) |
| C-excl | yes | the word is registered as synchronization storage; other accesses are rejected |
| C-count | trace | actual positive RMW increments and wait predicates; share conservation at the take; launch-end reconciliation of the accepted write position against cumulative gives through the target |
| C-round | trace | the accepted position of each take against the gives registered through its target |
| C-reset, presence | yes | at launch end, a word with gives that counted from its launch value must have been reset by the boundary's `init` after its last give, unless an initial give at target b declares the word's launch value; C-launch still verifies the actual value b |
| C-reset-order | yes | on the events: a give at its RMW, a take at its polls (the successful read is the last), each store of a reset. Each store must follow every give and take of the segment it ends: it follows a take of the last write, and each other take precedes it or a give of that take's lanes; or its W is of a later epoch than every share those events held. Each give and take of the next segment must follow every store: before it, its lane observed a give of that segment (its own, or one an earlier take of the lane acquired), or the lane follows the stores, or holds a share of a later epoch than the reset's W. One event follows another when their lanes are one thread, are ordered within their Tile instance, or, within a cluster, the earlier lane released a handoff after it that the later lane took before (`tools/tests/analysis_tools/megaverify/counter/test_counter_reset_order.py`) |
| C-reset, store | yes | one GPU-scope strong store of 0 to each declared word per resetting lane; a weak or CTA-scope store, a nonzero value, another word or a second store is an error |
| C-progress | yes | `num_sm` residency; an unschedulable giver is a reported deadlock |

Three facts the proofs use are outside the checker and belong to the Impl's own validation: H2/H3 (the mbarrier's
phase completion synchronizes arrivers with waiters, including the asynchronous completions), K2 (the release
sequence through RMWs), and H4 (what publishes an initialization to a remote CTA). They are what the litmus tests
on hardware must cover.

## 4. What remains

**The trace rows.** The simulator runs one schedule. A precondition it verifies on the trace (C-round)
is verified for that schedule; a violation that another schedule would exhibit is
not seen, exactly as a data race that the schedule happens not to exhibit is not seen. In particular a branch or an
address computed from a value the schedule decides (an atomic's returned value, a polled flag, a probing `try_wait`)
is checked on the path the simulated schedule took only (kda_decode_multishape `restore_rescan_over_staging`: a CTA
whose first copy rescans). Blocking waits are not of this kind: each acquires only the generation it consumes in
every schedule (M-gen). Closing that would need a
launch-wide happens-before over every event, which the permission layer deliberately does not keep (checker-design
§1); it is the one limitation of the checker that no rule removes.

**The hardware facts.** H2, H3, K2 and H4 are what the litmus tests on hardware must cover; nothing in the checker
stands in for them.

**M-life coverage.** The CTA lifetime rule covers thread arrivals on a remote mbarrier. Multicast asynchronous arrivals and stores to another CTA's shared memory are not checked against the target's exit.

**The two halves of a launch.** A word counts either from its launch value or from a reset at the start of the
launch. In the first protocol C-launch and C-reset are one induction: the launch starts from the declared value
(checked against the launch memory) and ends at it (checked at launch end), so every launch of a sequence starts
from it. In the second the launch value does not matter and nothing is required at the end.
An initial give at `(word, 0)` discharges the second half by declaring host initialization
of that word. The first half is still checked, so a host that does not zero the word
is caught. Other words on the same boundary retain their own reset obligations.

**Controls.** The faults `contract_*` of the gemm and radix_topk_multi_cta examples (`tools/examples/megaverify`) break one
precondition each and expect its error text: M-init (count, and visibility), M-first, M-count, C-count, C-excl, C-reset.
C-launch and C-progress have no control on the examples. M-scope is tested by `tools/tests/analysis_tools/megaverify/rules/test_domains.py`; M-async has no control on the examples; C-round is
a trace row. M-gen is tested by `tools/tests/analysis_tools/megaverify/rules/test_barrier_generation_order.py`.

## 5. Counter single-writer publication mode

`Counter(words, publication="ge"|"eq")` uses the same boundary vocabulary
for an existing single-writer progress or epoch word. It does not use the
counting proof above: `at=(word, value)` is the value of the release store.
Storage is signed 32 or 64 bits; `eq` also supports `uint32`.
Last-arriver election is unavailable. Give emits exactly the source
`st.release.gpu.global.s32/s64 value`; take uses an acquire GPU load until
`observed >= value` or `observed == value`. A reset is not implicit.
For unsigned equality, give emits `st.release.gpu.global.u32` and take uses
an unsigned equality predicate over the actual 32-bit load. The marker records
this distinct contract as `publication_eq_u32`; values in the upper half of
the uint32 range are not sign-extended. All writer, stale-epoch, and accepted
write checks below apply unchanged. Unsigned GE/NE and uint64 are unsupported.

The proof requires the following additional preconditions, checked from the
physical trace rather than inferred from marker names:

- **P-writer:** one physical thread writes a word throughout a launch. Each
  give performs exactly one release store to its declared word and value.
- **P-value:** for `ge`, the writer publishes strictly increasing values;
  each handoff has exactly one publication. `eq` identifies the exact store
  observed by the acquire and cannot borrow an unrelated equal-valued store.
- **P-launch:** a word's launch value cannot satisfy a take in this launch.
  The caller advances the epoch between launches or clears the word before
  replay. This requirement is checked against the actual launch value,
  including when the simulator happens to schedule the writer first.
- **P-acquire:** the concrete wait uses the declared predicate and a scope
  including writer and reader. The accepted write is this handoff's store,
  or, for `ge`, a later publication by the same writer.
- **P-excl:** no other writes, resets or undeclared protocol accesses may
  touch the word during this launch. Reusable zero/one handoffs use an ordinary additive Counter, including
  its reset obligation, instead of this mode.

A load observing the release store synchronizes with that store. In `ge`
mode a later publication also follows all earlier stores by program order
of the unique writer; transitivity therefore covers the requested snapshot.
No release-sequence argument across multiple writers is used. Launch-value
exclusion prevents an old epoch or graph replay from satisfying a new take.
The source remains responsible for asynchronous completion and proxy fences
before publishing its payload, as for ordinary Counter boundaries.

Implementation and regression evidence for this mode is tracked separately
from the already established additive Counter; a tracing-only build is not
proof that the publication contract has passed the checker.

## 6. One-arrival handoffs

An ordinary `Counter(words)` also implements a zero/one handoff: one producer
adds one, a consumer takes `at=(word, 1)`, and the kernel resets the word with
`init(at=word)` after the waits have completed. The additive release/acquire
and reset rules above apply unchanged. A separate binary-flag mode is not
needed, and the consumer need not poll from every thread that reads the payload.

MSA decode uses one polling thread and a
`NamedBarrier(count=128, rendezvous=True)` to relay the acquired read permissions.
The polling thread contributes the payload, the other threads contribute empty
permissions, and every participant takes its slice through the same `bar.sync`.
The counter can then reset before the merge arithmetic: the acquired payload
remains valid, and this word has no further publication in the launch. The
original's producer join did not order its consumer warps before reset; the
port adds this consumer join. KDA continuation uses the ordinary Counter too.

Raw polling is still checked against the actual load, word, memory scope,
comparison and participating lanes. A relaxed load, CTA scope, skipped loop
or extra write cannot manufacture an acquire.
`test_counter_prefetched_acquire_poll.py` checks these properties for the
existing unsigned equality protocol; `test_counter_named_relay.py` checks the
counted cross-warp relay, expected payload and terminal reset.

## 7. Asynchronous completion within one thread or warp

A give orders the issue of the asynchronous operation it hands over; its
matching take executes or binds the completion mechanism. These Impls are used
only when the operation crosses a Tile boundary. Native commit/wait pairs that
remain within one Tile need no boundary.

| Impl | `give` | `take(at=…)` |
| --- | --- | --- |
| `BulkGroup()` | `cp.async.bulk.commit_group` | full `wait_group N` with `at=(N,)`, or source-read `wait_group.read N` with `at=(N, "read")` |
| `CpAsyncGroup()` | `cp.async.commit_group` | `cp.async.wait_group N`, `at=(N,)` |

### Hardware facts and claim

- G1. A commit closes exactly the executing thread's prior uncommitted group.
- G2. A full wait leaves at most N newer groups pending and completes both
  source reads and destination writes of every older group. A bulk `.read`
  wait completes only their source reads.
- G3. The TCGEN instruction pairs of PTX's pipeline table (9.7.18.6.2) order
  one instruction's access to an operand before a later instruction's access
  to an operand, when both are issued by one warp in that order: by one lane
  in program order, or by another lane of the warp whose issue happens after
  the earlier one (9.7.18.6.4.3; warp-collective ld/st are issued by the whole
  warp). Each pair has its conditions: the same CTA group; for C and D the same
  accumulator address and instruction class (shape and accumulator type); for
  a non-`4x256b` copy into an MMA's A, the same address. The order is between
  operand accesses: an instruction's accesses to different operands are not
  ordered with each other, so a chain follows one operand access at a time.
  The rows are `mma (A) -> mma (D), cp, shift`; `mma (C) -> mma (D)`;
  `mma (D) -> mma (C, D)`; `cp -> mma (A)`; `cp.4x256b, shift -> mma (A)`;
  `shift -> cp.4x256b`; `st -> ld, st`; `ld -> st`.
- G4. Assumption: an MMA's scale-factor reads (`scale-A-tmem`,
  `scale-B-tmem`) are the table's "A and metadata reads", and a non-`4x256b`
  copy pairs with such a read when their columns overlap (not only at the
  operand's address: several copies assemble one scale region, of which an MMA
  reads a part). PTX names
  neither; its `mma.sync` section calls scale data "scale matrix metadata", and
  DeepGEMM and CUTLASS copy scale factors and issue the MMA that reads them with
  no wait. The examples `mega_moe` and `moe_fp8` rely on it.
  A copy of CTA group 2 writes the same columns of both CTAs as one access, so
  an MMA paired with it through one CTA's columns follows its writes to both
  (an MMA of the pair reads each CTA's half of a joint scale-B region, at
  different columns).
- G5. A commit tracks every prior `mma`, `cp` and `shift` of its thread, and
  `tcgen05.wait::ld/st` every prior load or store of its warp (9.7.18.6.2.1),
  whatever task issued them.

Therefore a group take returns its permissions immediately usable only when
the wait executed inside that exact dynamic take scope includes every group ID
recorded by the give at the required milestone.

A PTX pipeline pair (G3) orders the two accesses inside the tensor pipeline
only; it never completes the earlier one. A give may still release Tensor
Memory whose TCGEN access has not completed: the access travels with the bytes
as a pipeline obligation, through any link or a return to the launch. The
taker's first TCGEN access to those bytes must be a pipeline successor of it
(G3), or follow its completion; by G5 a later commit of the same thread, in
any task, covers it. An ordinary access still requires the real completion.
An obligation on a take that settles after its first accesses is rejected (not
supported). Shared-memory reads of an MMA or copy are not pipeline-ordered
and need completion before their give.

### Preconditions checked for every occurrence

- **A-issue:** the give's own commit is nonempty and covers every unfinished
  asynchronous use of the transferred bytes. A commit before the give scope is
  not evidence for it.
- **A-id:** boundary, logical ID, cycle, warp, group ID, domain and exact bytes
  match. A stale or different group cannot discharge the obligation.
- **A-pos:** the take's N actually includes the given group; source-read
  completion cannot discharge a destination-write obligation.
- **A-scope:** the wait is observed inside the matching take Impl. A raw wait
  before take, even if it physically completes the operation, is not the
  boundary's acquire proof.
- **A-fresh:** after give the old Tile loses ownership and its generic async
  and race history. After take only a fresh local history remains. A
  non-giving participant of the same dynamic source Tile may retain its own
  source-local shadow until its counted give, but that shadow is never copied
  to the taker.

`TcgenWait` is intentionally absent: no current source call site requires an
explicit `tcgen05.wait::ld/st` boundary, so it is not added to the trusted Impl
vocabulary without a concrete proof obligation and positive/negative tests.

## 8. Counter sense-reversing rounds

A grid barrier in the cooperative-groups style reuses one uint32 word for every round of every launch, with no
reset. Each round has A givers. One of them, the flipper, adds `0x80000000 - (A - 1)`; the other A - 1 add 1. A
complete round adds `0x80000000`: bit 31 of the word flips once and the low 31 bits return to their value. Each
giver then waits until bit 31 differs from the value its own add read. The examples `moe_fp8` and `mega_moe`
use this protocol.

### What the Impl emits

`Counter(words, sense=True)` on uint32 words. A round is one handoff; its logical id is the round.

- `mk.link` declares one register `old` per thread for the link (the contract's `_declare`).
- `give(counter, round, at=(word, A), flip=f, owns=...)`: under `if f`,
  `atom.release.gpu.global.add.u32 old, [w], 0x80000000 - (A - 1)`; otherwise the same instruction adding 1.
  It returns nothing.
- `take(counter, round, at=(word, A), owns=...)`: `wait_until` on w until
  `((v ^ old) & 0x80000000) != 0` (relaxed loads, then one acquire load), where `old` is the register: what the
  thread's last give on the link read. The program passes no value.

There is no `init`. A word declares no launch value; its launch value's low 31 bits must be zero.

### Claim

For round r on word w, when a take's wait returns, the release of every give of round r happens-before the
take's acquire load, under the preconditions below.

### Derivation

1. *Coherence order of w is the sequence of this launch's gives* (S-excl, K1). Before round r the word holds
   `b + r * 0x80000000` modulo 2^32, where b is the launch value; its low 31 bits are zero (S-launch, induction on r).
2. *Rounds occupy consecutive positions.* Each giver takes round r before its give to round r + 1 (S-round), and
   that take returns only after all A gives of round r (step 3). So the gives at coherence positions
   `[r * A, (r + 1) * A)` are exactly round r.
3. *Only the round's last give flips bit 31.* Before the last give, the round has added k units and possibly the
   flipper, with k ≤ A - 1 without it and k ≤ A - 2 with it. The low 31 bits then hold k, or
   `0x80000000 - (A - 1 - k)`, both below `0x80000000`. Bit 31 is unchanged. The last give brings the total to
   `0x80000000` (S-count): bit 31 flips and the low 31 bits return to zero.
4. *The read value is from round r's completing write or later.* A giver's `old` is a partial value of round r,
   with round r's starting bit 31 (step 3); S-take makes it the read of the thread's give to round r. The predicate holds only on a value with the other bit 31. Those are
   the values from round r's completing write until round r + 1's completing write, which flips bit 31 back.
   Round r + 1 cannot complete before this taker gives to it, which follows the take. The final acquire load
   reads a value coherence-after the one that met the predicate (K1), so it is in the same interval.
5. *The acquire covers the round.* Every write up to the one read is an RMW (S-excl). By K2 the acquire load is
   synchronized-with every release among them, which includes all of round r. The gpu scope covers every CTA.

Liveness: by K4 the wait returns only if all A givers of the round can execute (S-progress).

### Preconditions

- **S-launch.** The low 31 bits of the word's launch value are zero. Bit 31 may be either value. The host zeroes
  the word once. A launch that completes every round leaves the low bits zero for the next (S-count).
- **S-excl.** Within the launch, the only writes to w are the gives' release adds, and the only reads are the
  gives' RMWs and the takes' loads.
- **S-count.** Each round has exactly A gives, all declaring the same A, with 1 ≤ A ≤ 2^31. Exactly one is the
  flipper, adding `0x80000000 - (A - 1)`; the others add 1. At launch end, every started round has all A gives.
- **S-round.** A giver's give to round r + 1 follows its take of round r.
- **S-take.** The thread's last sense give before its take of round r is its give to round r on the same word, so
  the register holds that give's read. The wait has acquire semantics at gpu scope and the predicate
  `((v ^ old) & 0x80000000) != 0`.
- **S-progress.** The A givers can execute while each spins: the grid is co-resident.

### What the checker verifies

| Precondition | Verified | By |
|---|---|---|
| S-launch | yes | the first RMW of the word reads its launch value; low 31 bits other than zero are an error |
| S-excl | yes | the word is registered as synchronization storage; other accesses are rejected |
| S-count | trace | each round's gives in coherence order: A of them, one flipper with the declared weight, the others 1; at launch end a partial round is an error |
| S-round | trace | the gives of round r occupy the coherence positions of round r, and each giver's round ids increase |
| S-take | yes | the frontend recognizes the predicate on the take's actual loads; a take whose thread's last sense give is not its give to this word and round is an error |
| S-progress | yes | `num_sm` residency; an unschedulable giver is a reported deadlock |

A launch that ends with every round complete leaves the word in the state the next launch requires. Mixing
launches of the original and the port on one word is therefore safe: both protocols are the same.

## 9. Lamport

A record is `width` aligned bytes of global memory (4, 8 or 16) of `element`-byte elements (1, 2 or 4). It is ready
when no element holds the sentinel. The value carries its own readiness, so the handoff costs one round trip and
needs no flag. No permission travels (`owns=()`): a take orders only the record's own bytes. The examples
`flash_next_ar_sum` and `rubin_dsa_indexer_global` use this protocol.

### What the Impl emits

`mk.link(mk.contracts.Lamport, scope=s, width=16, element=4, sentinel=0x80000000, report=False)` with s in `gpu`,
`sys`. The take's form is fixed by the link: `report=True` selects the copy take; it requires `scope="gpu"`,
16-byte records and the sentinel 0x80000000, 0x8000 or 0x80 (the patterns of `.per_16bytes`). Below, `.v` is the
vector of `width / 4` 32-bit words (`.b32`, `.v2.b32`, `.v4.b32`).

- `give(lam, id, at=(ptr, words), owns=())`: the `width / 4` uint32 words, as they are, with
  `st.relaxed.s.global.v`. With `report=True`, `mov.b128` and `st.relaxed.gpu.global.b128`, then
  `fence.proxy.async.global`.
- `take(lam, id, at=(ptr, w), owns=())`, the load take: a loop of `ld.relaxed.s.global.v` into the registers w
  until no element is the sentinel.
- `take(lam, id, at=(src, dst, nbytes, bar, phase), owns=())`, the copy take: a loop in which lane 0 executes
  `mbarrier.arrive.expect_tx` of nbytes on the layout::v1 mbarrier `bar` and
  `cp.async.bulk.relaxed.gpu.shared::cta.global.mbarrier::complete_tx::bytes.mbarrier::report::validity::per_16bytes::<sentinel>.b128`,
  the warp waits for the primary phase and reads its report with `mbarrier.test_wait.parity.phase_type::primary`,
  and the loop repeats while the report is set. `phase` is the caller's uint32 local; each round flips it.
- `init(lam, at=ptr)`: `st.global.v` of the sentinel in every element, the reset. With `report=True`, then
  `fence.proxy.async.global`. It publishes nothing.

### Hardware facts used

- L1. A `.b128` store is one single-copy atomic 128-bit access (PTX `st`). The relaxed copy reads each element as a
  strong access of its `.type` at gpu scope (PTX `cp.async.bulk`, `.relaxed`).
- L2. The per-16-byte report compares a sampled element of each aligned 16-byte chunk with the sentinel
  (CUDA Programming Guide 4.6.3, Table 15). The primary-phase wait returns the report predicate of the completed
  phase; when it is false, the copy wrote bytes in which no sampled element was the sentinel (4.6.3.1).
- L3. A strong read that observes a strong write, and a write after the read in program order, are ordered after
  that write (PTX memory model: observation, then base causality order).
- L4. Every write of a launch is visible to, and ordered before, the next launch on the same stream (K5).
- L5. The bulk copy runs in the async proxy, the give and the init write through the generic proxy: "Accessing the
  same memory location across multiple proxies needs a cross-proxy fence" (PTX 9.7.10.28.2).

### Claim

When a take of record r ends, its values are those of the give of r with the take's id. Nothing else is ordered
by the take.

### Derivation

1. *The values the take accepts were written by one give.* Between two resets the only writes to r are at most one
   give (L-excl, L-once), so a strong read of an element sees the reset's sentinel or the give's element. The load
   take reads every element and accepts none that is the sentinel. The copy take samples one element of each
   record; the give writes all 16 bytes in one access (L1), so no sampled sentinel means the give's write (L1, L2). The writer's proxy fence after each generic
   write lets the copy's async-proxy reads see it (L5, L-proxy).
2. *The give is the one with the take's id.* The reset before the take is ordered before it (L-order), so the
   take reads it or a later write. The next reset is ordered after the take, so the take does not read it.
   The only other write in between is the segment's give (L-launch). Its id is the take's (L-id).
3. *The take terminates on the give and not on stale data.* The record held the sentinel before the give
   (L-launch: an init, or a launch that left it so, L4). The give writes no sentinel (L-value).
4. *The reset after the take does not race.* The take's read observed the give, and the reset follows the read in
   program order or by happens-before (L-order). By L3 the reset is ordered after the give.

Liveness: the take returns only if the giver can run while it polls (L-progress).

### Preconditions

- **L-excl.** Only the link's gives, takes and inits access a record's bytes.
- **L-order.** Within a launch, every init of a record is ordered by happens-before with every give and take of it,
  and the writes of a record (gives and inits) are totally ordered by happens-before. An init after a give may
  be ordered through the segment's takes, each of which observed the give.
- **L-once.** Between two inits of a record, and between the sequence start and its first init, there is at most one give.
- **L-launch.** Each take's segment, from the last init ordered before it to the next, has one give, and before
  that give the record held the sentinel. A record given in an earlier launch of the sequence and not reset since
  counts as given. A record no launch of the sequence wrote is not known to hold the sentinel: the sequence starts
  with an init launch, the model of the host's fill.
- **L-id.** The give of the record a take accepts names the take's id.
- **L-scope.** Gives and takes access records with strong operations at gpu scope or wider.
- **L-value.** No element a give writes is the sentinel. The kernel makes its values canonical where -0.0 is the
  sentinel (`add.rn.f32 v, v, 0.0`).
- **L-proxy.** A write of this launch that a copy take reads (the init that starts its segment, the segment's give)
  is followed by its writer's `fence.proxy.async` (global or whole).
- **L-progress.** The giver can execute while the taker polls.

### What the checker verifies

| Precondition | Verified | By |
|---|---|---|
| L-excl | yes | a record's bytes are registered at its first link operation; a Tile or Residual access to them is an error, in either order |
| L-order | trace | each event is checked against the record's earlier events when delivered (`word_ordered_after`); an event of another cluster counts as unordered |
| L-once | trace | at launch end, the gives of each segment, with the state the earlier launches left |
| L-launch | trace | at launch end; the state a launch leaves (sentinel, or given with an id) is carried to the next launch of the sequence |
| L-id | trace | at launch end, the take's id against its segment's give |
| L-scope | yes | the accesses inside the link operation: one aligned record per lane, strong at gpu scope or wider |
| L-value | trace | the give's words, read at its marker, element by element |
| L-proxy | trace | at launch end, each write a copy take reads; a write with no proxy fence of its lane after it in the link operation is an error (cross-proxy RAW) |
| L-progress | partly | a load take whose give never comes is a reported deadlock; a copy take runs out of the loop budget (incomplete) |

The check covers one rank. Another rank's gives come from a helper launch of the sequence that uses the same link.

## CUDA compilation of task and link markers

Importing `tirx_harness.megaverify` registers `LowerMK` (`tools/src/tirx_harness/megaverify/lowering.py`) at the start of the
registered `tirx` pipeline. It replaces only `tirx.mk.task` and
`tirx.mk.link_event` regions by their complete bodies, before CSE and allocation
passes run, lowers `tirx.mk.fence_release_shared_cta_cluster` to its CUDA helper,
and turns a Counter give's release `atom` whose result nobody reads into `red`.
Real synchronization, loads, stores, and other regions are retained. This
prevents checker-only lexical scopes from changing CUDA register allocation.
The pass returns a new function; the checker receives the original PrimFunc,
with its markers, with the same Counter choice. A region with arguments, results, or an
attribute other than `mk.payload` is rejected when it is built.

An `if` or serial loop introduced solely to guard known mk markers is also
removed before CSE when its condition and bounds contain only pure scalar
expressions. The pass first validates every marker, including those inside
removed control flow. It retains real instructions, loads or calls in control
expressions, unknown attributes, loop annotations, and unrelated empty source
control flow. NumSim still receives the original guards and permissions.
`tools/tests/analysis_tools/megaverify/api/test_cuda_marker_erasure.py` checks these distinctions and CUDA
equality.

After erasure, the same CUDA-only pass converts the exact single-statement
`if elect_sync() != 0: tcgen05.commit.cta_group::1...` form into that
instruction's native predicate operand. It evaluates the election once and
preserves the barrier address and all completion qualifiers. An else arm,
another instruction, a different condition or CTA group, an existing
predicate, or an address requiring a global read or opaque call prevents
conversion. Only direct shared barrier addresses and fixed local register
indices qualify. This avoids a compiler register-allocation change caused
by spelling the source's predicated commit as a C++ branch; it adds no new
boundary or synchronization. The checker's input, with its markers, is unchanged.

`test_cuda_tcgen_predication.py` checks exact IR equality to the native
predicated spelling and executes both instruction forms: one expected
arrival completes, while two expected arrivals remain at exactly one.
These raw instruction controls intentionally report the absent boundary
declaration separately from their execution result. The marker-erasure
controls also compile valid and invalid declared handoffs before checking
the original IR, so CUDA conversion cannot hide missing completion proof.

## Named CTA barrier publication

`NamedBarrier(count=N)` represents a split `bar.arrive` / `bar.sync`
handshake between Tiles. Both calls use `at=(name,)`, where the physical
CTA barrier name is in 0..15. The static participant count is a multiple
of 32 in 32..1024. A give emits the source's `bar.arrive name, N`; a take
emits `bar.sync name, N`. No phase counter or additional arrival is emitted.
The marker includes `(name, N)` so the checker can verify the actual lowering.

PTX specifies that completion orders earlier ordinary memory accesses of the
participating threads, and that `bar.sync` prevents the consumer's later accesses
from proceeding before completion. Its documented producer/consumer example
uses a second named barrier for the reverse ownership handoff. This establishes
publication for actual participating writers only. See the
[CUDA 13.2 PTX barrier specification](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar).

The implementation accepts only thread-completed gives. An asynchronous payload
still needs its real completion and proxy ordering before publication. The
checker must match the actual name, participant count, CTA and completed hardware
generation; reject missing or repeated arrivals and stale generations; and retain
its per-byte permission and release-time happens-before checks. A count is not a
substitute for a missing writer or synchronization with that writer. Reusing a
barrier must not merge publications from different generations. Named barriers
used entirely within a Tile remain ordinary source instructions.

`tools/tests/analysis_tools/megaverify/barrier/test_named_barrier.py` exercises a two-warp split handshake and its
reverse return, three generations, wrong names, absent publication, a write
following publication and an extra take. It also compares generated CUDA to the
same raw source instructions. `tools/tests/analysis_tools/megaverify/barrier/named_barrier_gpu.py` runs the exact-output
one-, three- and eight-generation hardware controls through the remote harness.
These describe the required controls; passing evidence is recorded separately.

### Reusing a source-mapped mbarrier address

`Mbarrier(bar, remote=view)` may reuse the source's existing
`bar.remote_view(rank)` for a thread or target arrival. The take still waits on
`bar` locally; the optional view changes only how the same arrival address is
computed. The view supplies the target rank; its depth must match. The checker continues to
validate the actual physical arrival address against the original barrier
resource, so an equally sized view of another barrier is not accepted.
`tools/tests/analysis_tools/megaverify/barrier/test_mbarrier_arrive_view.py` checks both the real cross-CTA memory
publication and that wrong-storage control. The default lowering is unchanged.

If the target CTA itself arms a TMA barrier, use a local
`mk.link(mk.contracts.Mbarrier, bar, domain="cluster")` for the cluster handoff. The give then uses
the local address directly, while the TMA instruction retains its own mapped
destination. The checker still verifies the actual transaction, arrival and
acquired generation.

### NamedBarrier joint rendezvous

`NamedBarrier(count=..., rendezvous=True)` represents a source `bar.sync`
where every participant publishes before acquiring. Each lane first gives its
actual payload, possibly empty for a control-only participant. This give
emits no instruction and does not complete its permission release. The same
lanes' subsequent take executes the source's single `bar.sync`; its real
arrival commits the pending give and its real completion permits the take.
A give may end one Tile and the matching take begin the next phase.

The checker matches boundary, logical ID, physical name, count, CTA and lane
mask, and uses the barrier's observed generation to distinguish reuse. Every
rendezvous take needs its own preceding give, and every give needs its real
matching sync before launch completion. Lanes may give from several Tile
occurrences before their one `bar.sync`, when a thread holds memory in more than
one occurrence at the barrier. The gives must name the same handoff with the same
lanes; each keeps its own occurrence and release, and the one real arrival commits
them all (`tools/tests/analysis_tools/megaverify/barrier/test_named_barrier_multi_give.py`). Metadata cannot
create an arrival, acquire, phase or HB edge.
The ordinary split `bar.arrive`/`bar.sync` mode is unchanged.

The joint NamedBarrier implementation was exercised on a remote NVIDIA GB200
(SM100) with one, three and eight physical reuse rounds. Each variant ran ten
raw and ten marked launches with exact output comparisons; marked and raw CUDA
were byte-identical. The retained request is
`36a8ba0f-995f-4ab9-90bf-ff186a4c6929`, source snapshot
`fa3f3c3b34a504d18be88ae78601be087cce4e687c956ca6ee91976c3e7a3a27`;
`tools/tests/analysis_tools/megaverify/barrier/named_barrier_rendezvous_gpu.py` reproduces this protocol litmus. The
matching 33 local split/joint controls cover missing publication/sync, incorrect
name/count, extra arrival, incomplete participants, and write-after-give.

### Divergent raw named-barrier continuations

For a varying branch containing an unaligned raw `barrier.sync`, each active
lane subset retains its own continuation, including persistent-loop state.
Every subset registers its actual arrival and blocks until that physical
barrier generation completes. The runtime may then execute another blocked
branch's sibling, but resumes only the lanes that actually arrived. Forking
and joining these continuations creates no memory-order edge; only the real
barrier does. An ordinary asynchronous suspension does not execute a sibling.

This path currently requires the partial-mask barrier to be outside an active
Tile or Impl. Unsupported simultaneous owner scopes report `INCOMPLETE` rather
than sharing a warp's active permission state. Mutable outer-loop control
captures are likewise unsupported. Default aligned barrier lowering is
unchanged. `tools/tests/analysis_tools/megaverify/barrier/test_unaligned_named_continuations.py` covers persistent
and nested branches, missing synchronization, and missing participant lanes.

### Counter publication snapshots

A Counter release snapshots each participating live payload shadow at the actual
release instruction. The word's real RMW release sequence retains these snapshots
by accepted write version, with weak references to their original shadow. A
successful acquire updates that same shadow only in its own cluster and only for
the acquiring lane. Real joins may relay that observation. An earlier release
cannot publish a later completion, and a scalar acquire cannot order sibling
lanes without their own acquire or a real join.

A consumed hold's memory history is discarded after its take verifies completion.
Late participants and read vouchers retain byte-specific requirements referencing
shared actual wait events. They query `ReleaseOrder`; there is no separate observer
clock. Counter snapshots are weak references; they neither extend the source
history's lifetime nor import its clocks into the new hold.

Across clusters, an asynchronous source also requires a scope-qualified
publication made by a lane that has observed its completion. The checker records
that real release event in the existing scope provenance, and checks every
taking lane against it. A Counter increment before completion is insufficient;
a later real acquire of a post-completion publication can close the obligation.
Foreign async actors and memory histories never enter the receiving Tile.

### Prefetched unsigned equality polling

The checker recognizes the exact source sequence consisting of an unpredicated
global acquire into a local uint32 scalar followed immediately by
`while value != expected` whose only body instruction repeats that identical
load. The address and expected value must be independent of the loaded scalar;
the expected value cannot read external memory or invoke a call.

Recognition starts at the original first load, so immediate success retains
that actual observation rather than performing an extra acquire. The accepted
write version, scope and unsigned equality predicate use the existing Counter
checks. A skipped loop without its first load, a changed retry body, a weaker
predicate, or a relaxed load cannot obtain this proof. Kernel code generation
and the default Counter implementation are unchanged.

### Relaxed equality polling with a final acquire

The checker also recognizes a Counter take written as relaxed polling: an unpredicated relaxed global load of
the word into a local uint32 scalar, `while value != expected` whose only body instruction repeats that load,
then one acquire load of the same word. The address and expected value must be independent of the loaded
scalar. The relaxed loads order nothing. The final acquire load reads a value coherence-after the one that met
the target (K1), so it is at least the target, and by K2 it is synchronized-with every release up to the write
it reads. The proof uses that acquire's actual read value; a loop without the final acquire, a different word,
or a weaker predicate cannot obtain it.

### TCGEN completion before a take

TCGEN work remains attached to its issuing hold until physical completion. A
warp-local wait may occur outside the lexical Tile block, but an ordinary give
must observe that completion before releasing ownership. A real commit
publishes its issuing warp's completion through the matching barrier generation.
A partial-mask acquire orders only its participating lanes; a subsequent warp or
named join may forward that observation. No completion is inferred from a marker.
