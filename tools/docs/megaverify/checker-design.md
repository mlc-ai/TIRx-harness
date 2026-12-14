# MegaVerify checker design

MegaVerify runs one concrete launch of a kernel on the NumSim engine and checks that the kernel's
decomposition into Tile instances is sound: every access lies in a permission its instance holds, an instance has
no internal race, and every permission that moves between instances moves through real synchronization. It reads
the engine's effects only ([effect-contract.md](effect-contract.md)); what each link contract promises is in
[impl-contracts.md](impl-contracts.md); the rules' tests are under `tools/tests/analysis_tools/megaverify/` (§6 counterexamples:
`tools/tests/analysis_tools/megaverify/rules/test_rules.py`). The code is `tools/src/tirx_harness/megaverify/check/native/interp-rs/mkcheck/src/` (§7).
The Lean proof behind the share ledger, and what it does not cover, is in [lean/README.md](lean/README.md).

The checker never changes the schedule and never adds synchronization. Its conclusions hold for the executed path,
and do not depend on the order in which the engine delivers the effects (§5).

## 1. Model

### 1.1 Physical bytes

Every check works on physical bytes. A span is (storage, start, end), where storage is (space, allocation): global
and parameter allocations by allocation, shared memory and Tensor Memory by CTA. Two views of one storage alias
exactly when their bytes overlap; equal shared and TMEM offsets never alias. Tensor Memory is checked in cells
(lane, column) of the backing allocation's geometry. Local and register memory are not observed. A permission
whose bytes cannot be resolved (an unsupported scope, no exact bytes, an unknown TMEM geometry) is incomplete,
never assumed.

### 1.2 Permissions

`mk.permission.W`, `R`, `ADD` and `APPEND` name a region and a kind: W allows any access, R reads, ADD atomics (a
read-modify-write or a reduction destination), APPEND writes and atomics. A marker's permissions become pieces: the
lanes that name the same bytes form one collective piece; a lane that names the same bytes again forms another
share, joining the other lanes' naming of the same rank.

### 1.3 Tile instances

`mk.task(name, item)` opens a Task. A Tile instance is identified by (CTA, Task name, item values); with
`scope="cluster"` by (the cluster's first CTA, name, item). Lanes of one warp with different item values enter
different instances. Entering the same name and item again continues the same instance: its holds, clocks and
records last for the launch. Tasks do not nest.

An instance's participants are its lanes and the asynchronous actors they issue: payloads (TMA and bulk copies),
bulk reads and writes, cp.async, tcgen05 commits, and tcgen05 loads and stores (warp-collective ones as one actor of
the warp). Each participant has a vector clock over the instance's participants; an access is a stamp (participant,
epoch). Two stamps are ordered when they belong to one participant or the later participant's clock covers the
earlier's epoch. Tensor Memory accesses by tcgen05 work are ordered in tcgen05 order, the clock view that
`tcgen05.fence::before/after_thread_sync` and the tcgen05 pipeline (§3.14) maintain.

### 1.4 The Residual

Code outside every Task belongs to the cluster's Residual instance. Its accesses need no permission but are checked
for races among themselves, and its bytes must stay apart from Tile regions unless both only read (§3.9).

### 1.5 Links, handoffs and occurrences

`mk.link(contract, ...)` declares a link on a synchronization resource; `mk.link()` is the launch link. A link has
a contract (Mbarrier, NamedBarrier, WarpSync, Counter, BulkGroup, CpAsyncGroup, Lamport, Launch, Collection), a
domain (warp, CTA, cluster, grid), and its gives a completion (thread, init, target, tcgen05, cp.async, available).

A handoff is one round of a link: `give(link, round, ...)` and `take(link, round, ...)` name the same round id. Its
occurrence is the handoff's physical instance, keyed by (link, domain instance, round) and bound to the barrier
generations (or word writes, async groups, warp syncs) its gives arrive on. A take finds the occurrence bound to the
generation its own wait consumed; a wait that saw a barrier's initial phase finds the init occurrence
(`completion="init"` gives before the launch's first use).

### 1.6 Clusters

Each cluster has its own Residual, synchronization log, generation clocks and Tensor Memory lifetime state; the
checker checks a cluster's steps on the engine's partition for it and joins the result. Shares (§2.2) are the only
state shared across clusters.

### 1.7 Permission collections

A collection names pieces where they are known, for a later `owns=` that cannot name them itself: a CTA's
publication after its last item gives the bytes its threads wrote across many items.

```python
c = mk.permission.collection()
mk.permission.collect(c, W(fragment))   # in the writing Tile; no instruction
...
mk.take(launcher, i, owns=c)            # the publishing Tile, after a real join
mk.give(counter, j, at=(word, target), owns=c)
```

A collection is a metavariable; each CTA has its own instance. `collect` evaluates its pieces as `owns=` does, at
the collecting lane, and appends them; it checks nothing, moves no permission and emits nothing. `owns=c` names the
union of the pieces whose collect happens before the use (by the use's warp, or ordered before it by
synchronization), exactly as if they were written out; a collect unordered with the use is not named, whichever
runs first. The take or give then checks every named piece.

## 2. State

### 2.1 Inside an instance

Per instance (`intra/`), and never visible to another instance:

- the participants' clocks, and per lane its fences, tcgen05 views and TensorMap release and acquire marks;
- holds: one per taken region and kind, with the take's stamps, the ledger epoch it was taken in, and, while it
  is being given, the giving occurrence and the givers' snapshots;
- the race shadow: byte classes, each with its last write, reads and seeds; a record keeps the holds that existed
  when it was made;
- the takes and gives the instance executed, the takes not yet settled, and the gives waiting for them;
- in-flight asynchronous work, the tcgen05 pipeline table, and the debts proxy fences must pay.

A thread's synchronization (rendezvous, arrivals, resumes, fences) is logged per warp in its cluster's log; an
instance applies its participants' entries when it is next used, so its order includes synchronization its threads
executed in other instances, except raw mbarrier waits and link operations that ran in other Tile instances (M-link,
§3.12).

### 2.2 Between instances

Only shares cross instance boundaries (`inter.rs`). The ledger keeps, per byte run of a storage: its epoch, its
mode (the kind of its current shares), and its shares: held by instances, pending in an occurrence, or deposited
with the launcher. A W take or a change of mode starts a new epoch and needs every live share (§3.3). The ledger
also keeps the APPEND writes of the epoch and the Residual's uses of each run.

### 2.3 Occurrences

An occurrence (`cert.rs`) keeps its bindings and whether each released, its gives (pieces, coverage, the giving
CTA, the release kind, the thread arrival), its pending target gives, and its takes. Release kinds: a release
arrive at a scope, a relaxed arrive, a relaxed arrive after `fence.release.sync_restrict::shared::cta.cluster`
(shared-CTA), or an asynchronous completion. An occurrence is ready when every binding has released and no target
give is still incomplete.

### 2.4 The launcher

The launcher owns every byte no instance took. A return to it is a deposit: the share and the exact lanes that
returned it. Each lane also carries what it owes for bytes it returned: proxy-fence requirements, a Tensor Memory
`fence::after_thread_sync`, in-flight tcgen05 work.

## 3. Rules

### 3.1 Access

An access by a Tile lane is checked in this order:

1. The lane must have entered the instance.
2. Some hold covers the bytes and allows the access class, and the access is ordered after the hold's take (for
   Tensor Memory, in tcgen05 order) and not after its give. Otherwise: access before take, access after give, or no
   permission.
3. An access ordered after a released hold's take and not after its give is an error at whichever of the access and
   the release is delivered second: the give does not happen after the access.
4. The race check inside the instance (§3.2).
5. APPEND writes and atomics not covered by W or ADD are recorded; two instances' APPEND writes of the same bytes in
   one epoch are an error (atomics with atomics are allowed).

### 3.2 Races inside an instance

A write conflicts with any earlier access, a read with an earlier write. There is no race when the two accesses
are ordered (happens-before, or tcgen05 order for tcgen05 Tensor Memory accesses), are a pipelined tcgen05 pair
(§3.14), are atomics, or are morally strong (the same exact bytes, both strong, each scope including the other's
CTA); a write ordered after a read that is ordered after the earlier write does not race with it either. A conflict
with an access made under a take that has not settled yet is judged when the take settles. Otherwise the accesses
race (an error), except two accepted cases: tcgen05 work whose completion reached the issuer without the tcgen05
fences (the W-tcgen warning, §3.16), and a write after a TensorMap-proxy read in flight (a warning, §3.18).

### 3.3 Take

A take must run inside a Task, inside its link operation, name one round, and execute its wait (for bulk and
cp.async groups: a wait that completed a group of its handoff; a `.read` wait does not hand over written bytes). The
occurrence is the one bound to the generation the wait consumed; if there is none: no give arrived on that
generation (M-pos, M-first).

A take of a ready occurrence is settled at once; otherwise its holds are created pending and the take settles when
the occurrence releases (§3.5), with the same checks. Settling a take checks the certificate of the handoff
(M-pos, M-scope; §3.12) and takes its shares from the ledger:

- R, ADD or APPEND in the run's current mode: the first take consumes every share pending in the occurrence and
  leaves a voucher for the occurrence's further takes of that kind; a take must find a given share or a voucher.
- W, or a change of mode: the shares given to the occurrence (at least one) plus the shares the taking instance
  already holds must be every live share of the bytes, held, pending or deposited. A share the instance gave to a
  link is no longer one it holds. The taking lanes are ordered after the instance's takes of the shares it holds
  (C4). The take starts a new epoch.

Bytes of the Residual cannot be taken (§3.9), from a link as from the launch.

The new holds inherit what the occurrence carries: the proxy-fence requirements of the givers' accesses (§3.15),
in-flight tcgen05 work, and observed tcgen05 work. A take with acquire semantics also learns the givers' Counter
word facts and proxy fences, within the cluster.

### 3.4 Give

A give must run inside a Task and its link operation and name one round; on an Mbarrier with `pred=` only the lanes
with a true predicate give. A lane gives only what its instance holds and has not given into another handoff
(G1); bytes it does not hold at the give are an error at the handoff's release if it still does not hold them.

The giving holds are marked with the givers' snapshots, which depend on the completion:

- thread: the lane's current clock: the give releases every access of the lane before it;
- target: the clock at the lane's last payload issue: the payload carries the permission, not the lane's later
  accesses;
- tcgen05: the clock at the lane's last tcgen05 issue its commit tracks;
- cp.async: each lane's cp.async operations up to its arrive.

The give binds where it physically releases: the mbarrier arrival, the commit, the payload's completion, the
bulk or cp.async group's commit, the named-barrier arrive, or the next `__syncwarp` (WarpSync). A give that binds
nothing by the end of its link operation is an error, except a target give (it binds when its payload lands) and a
rendezvous give (it binds at the barrier). A target give that names bytes claims the completed payloads that wrote
them; one that names no bytes (an arm) claims only relaxed `complete_tx`. An init give mints the shares of its
bytes as pending in the init occurrence.

### 3.5 Release

A handoff releases at its closing point: when its occurrence is ready, no payload on its bindings is unclaimed,
the recorded arrivals reach the barrier's expected count, and no giving instance has a take it is ordered after
that has not settled. Then each give is finished in its instance:

- every access to the given bytes and every take of them must be ordered before the release by some giver (a lane
  for a thread give; the commit or payload coverage for an asynchronous one; carried tcgen05 work travels with the
  bytes instead): otherwise the give releases an access not ordered before it;
- the bytes must still be held (G1);
- the proxy-fence requirements the takers inherit are computed from the accesses' proxies.

The shares then move from held to pending in the occurrence, and the pending takes settle.

### 3.6 No self-handoff

A give and its take of one handoff occurrence belong to different Tile instances. The check runs at the give,
at the take and at the release, so it holds in every delivery order.

### 3.7 The launcher

A take from the launch link (`mk.take(mk.link(), round, owns=...)`) is supplied in one of two ways only:

- root: bytes no instance took, or further shares of the run's shared mode that the root issued;
- same threads: every taking lane is among the lanes that returned the bytes.

Anything else is an error: a launcher take may only reuse bytes the same threads returned; synchronization between
different threads is declared as a link. A W take or a change of mode needs every live share deposited, each by
the taking threads. An instance holds one share of a region however many of its threads take it, so its own return
must be ordered before its retake (C4). A take that returns to the instance inherits what the returning lanes owed
(proxy fences, Tensor Memory fences, tcgen05 work), unless a fresh root share replaces it; a take that waits for a
return still behind an unsettled take inherits what the lanes owed when it was made. Bytes of the Residual
(written or read outside every Tile) cannot be taken.

A take of a shared kind takes back every return one of its lanes made, and the share it gives the instance answers
for them too. Such a return is before that lane's take only, not before the take's other lanes: whoever gives the
share, to the launch or to a link, made that return itself or is ordered after such a lane's take (C3). The bytes
threads accessed before a return stay marked through a retake: a target completion (§3.5) releases the asynchronous
operation's accesses, so a give of marked bytes by target completions only is an error, except on the bytes the
operation accessed itself.

A give to the launch link needs every piece held by its first participant; the release check uses every giver:
every access and take of the returned bytes must precede every giving lane. Later participants of the same return
join it.

`mk.launch_available(R(...))` (outside every Task) declares global bytes for programmatic dependent launch (§3.17).

### 3.8 Task exit and launch end

Leaving a Task is not a give: the instance keeps its holds, and entering it again continues it. There is no implicit
return and no return check at Task exit or at the end of the launch. At the end of the launch the checker reports
what is still open:

- a take whose handoff never released (its wait completed without the gives);
- an init occurrence that a take reached and no give of the handoff did (C-count);
- a WarpSync give with no later `__syncwarp`;
- a remote mbarrier arrival or a peer shared-memory access not ordered before a synchronization of the target CTA
  (M-life);
- the Counter words' final conditions (C-reset, S-count), a Residual access of a Counter word (C-excl);
- APPEND overlaps;
- a warp that ended inside a link operation, a launcher take that never resumed (incomplete).

### 3.9 The Residual

A Residual write or read of bytes in a Tile region is an error unless both only read. Residual bytes shared across
clusters with a write are incomplete (not modeled), except strong GPU-scope accesses of exactly the same bytes.
`mbarrier.init` is a Residual write of the barrier's bytes; any ordinary access to mbarrier storage is an error
(M-excl).

### 3.10 Counter

A Counter link's word is accessed only by its protocol (C-excl). Gives are GPU-scope release read-modify-writes
adding their weight without wrapping (C-count); resets are GPU-scope strong zero stores under W, and every later
event on the word is ordered after the reset (C-reset, C-reset-order). Takes wait on the same word with a GPU-scope
acquire and a `>=` comparison against a target computed from the declared launch value (C-launch), and a give of
their handoff must reach them (C-count). Publication mode adds one writer storing the declared value (P-excl,
P-writer, P-value, P-acquire, P-launch). Sense mode compares bit 31 against the value the thread's own last give
read (S-excl, S-take, S-count, S-round, S-launch). The rules are in [impl-contracts.md](impl-contracts.md) §2, §5
and §8; the checker checks each against the word's writes in coherence order.

### 3.11 Named barriers, warp syncs, cluster barriers

A named-barrier arrive contributes to its generation and binds the warp's give (CTA-scope release); the generation
completes when the contributed lanes reach the expected count, and the resume is the take's acquire. A rendezvous
give left unbound at the end of its link operation binds at that warp's next arrive on the barrier whose lanes
cover it. A WarpSync give binds at the next `__syncwarp` covering its lanes; a WarpSync take needs the taking lanes'
last `__syncwarp` to be common. A cluster barrier's release arrive publishes the whole clock; a relaxed arrive
publishes what the warp observed plus what it ordered up to its last cluster-scope release fence.

### 3.12 Barrier generations and mbarrier links

- M-gen: every arrival, `expect_tx` and asynchronous completion of mbarrier generation g happens after some wait that
  consumed generation g-1, so the program, not the schedule, fixes which generation it joins. Every contribution to a
  named barrier's generation g is ordered after every contribution to g-1. When mbarrier generation g closes, every
  wait that observed g-1 (the initial phase, for g = 0) happens before some contribution to g, and every standalone
  `expect_tx` of g before some arrival of g, so g cannot close while the wait still runs. Generations more than 8
  behind the newest are no longer checked. A parity wait acquires the latest generation h ≤ g of its parity whose h-1
  completed before it.
- M-link: inside a Task every mbarrier arrive, wait, `expect_tx`, `tcgen05.commit` and `cp.async.mbarrier.arrive`
  is part of a link operation (`mk.give`/`mk.take`); a raw one is an error. A relaxed `complete_tx` orders nothing
  and belongs to its lane's next target give (§3.4). A raw mbarrier wait outside every link operation orders the
  Residual only, and a link operation orders only the Tile instances its lanes are in: a Task's threads that leave
  it, synchronize through a raw mbarrier or through a link in other Tasks, and come back are not ordered in it, so
  bytes it hands between its threads travel with a handoff. The Residual is not restricted.
- M-excl: a link's barrier is operated only by the link: a raw arrive or `expect_tx` on a generation a link binds,
  or any arrive, wait, `expect_tx` or commit on it outside a link operation, is an error, whichever is delivered
  first.
- M-init: another warp of the CTA uses an mbarrier only after its initialization is ordered before it; another CTA
  only after `fence.mbarrier_init` and a cluster barrier.
- M-pos, M-first: a take finds only the occurrence bound to its own wait's generation, which the wait must consume in
  every schedule (the h of M-gen is g itself); the givers' accesses must be released by arrivals on the barrier the
  take waits on.
- M-scope: a relaxed arrival hands over only Tensor Memory; a shared-CTA release hands over only the giving CTA's
  shared memory or Tensor Memory; a wait without acquire takes only Tensor Memory. A cross-CTA give or wait at
  `.cta` scope is accepted with the W-scope warning.

### 3.13 Tensor Memory lifetime

A CTA deallocates Tensor Memory only after a lane observed the completion of every tcgen05 actor's latest work on
it (a commit's barrier wait, or `tcgen05.wait::ld/st` for every lane's part), fenced
(`fence::before_thread_sync`), and synchronized with the deallocating warp (M-life). Observed but unfenced is the
W-tcgen warning. Work issued on deallocated Tensor Memory is an error. `.cta_group` is uniform across the kernel's
tcgen05 allocation, MMA, copy and commit instructions. Peer shared memory follows the same rule: an access to
another CTA's shared memory happens after a synchronization of that CTA and before a later one.

### 3.14 tcgen05 pipeline order

PTX executes some pairs of one warp's asynchronous tcgen05 instructions in issue order (9.7.18.6.2): an MMA's
accumulator into the next MMA with the same accumulator, an MMA's operand read before a later write of it, a copy's
write before the MMA that reads it, a store before a load or store of the same cells, a load before a store. Such a
pair, and its closure through chains, counts as ordered in the race check; another lane uses the last issue it is
ordered after.

### 3.15 Proxies

Accesses go through the generic, async (TMA, bulk copies, tcgen05 shared-memory operands) or TensorMap proxy.
Inside an instance, a conflict across proxies needs a `fence.proxy.async` between them: by the earlier access's lane
after it, or by the later access's lane after observing it. The completion of a payload, bulk copy or cp.async
implies the fence for its writes. A generic write after an async-proxy read needs nothing.

Across a handoff the giver's accesses become requirements carried with the bytes: an async access needs a fence if
the bytes have unfenced generic writes (or generic reads and it writes), a generic write if they have unfenced
async writes. A requirement is met by a fence of a taking lane after the take and before the access, by the giving
threads' fence after their give when they released a handoff the accessing lane took before the access, or by the
issuer's own fence.

### 3.16 tcgen05 fences

Missing `tcgen05.fence::after_thread_sync` after a take, or `fence::before_thread_sync` before an observed
completion is passed on, is accepted with the W-tcgen warning. tcgen05 work whose completion no lane observed (a
missing `tcgen05.wait::ld/st` or commit wait) stays an error.

### 3.17 Programmatic dependent launch

A launch with `programmatic_stream_serialization` may start before the preceding grid of its stream completes (PTX
9.7.14.14): a thread's global accesses after its own `griddepcontrol.wait` are ordered as in a serialized launch, its
earlier ones run concurrently with the prerequisite grid. One launch does not see the other grid, so the bytes no
grid of the stream writes are declared, `mk.launch_available(R(buf[...]), ...)` in the kernel prologue (outside every
Task; it grants no Task permission), and on such a launch:

- P1. A global access by a lane before that lane's `griddepcontrol.wait` (an asynchronous copy: before its issuing
  lane's) must be a read of launch-available bytes.
- P2. Launch-available bytes are never written in the launch, with or without the attribute.

A lane is after its wait only through its own `wait`, not through synchronization with a lane that waited (stricter
than PTX). `griddepcontrol.launch_dependents` adds no obligation. Bytes a prerequisite grid publishes before its
`launch_dependents` are outside a single launch's check; the launch reports a warning saying so.

### 3.18 TensorMap descriptors

A TMA reading a descriptor that was written in the launch needs a thread of its CTA to have acquired it
(`fence.proxy.tensormap::generic.acquire`) after the writer's release (`fence.proxy.tensormap::generic.release`
after the write); a descriptor written by an earlier launch needs a GPU-scope acquire by the issuing thread itself.
Inside a Task the TMA's descriptor read is checked as a TensorMap-proxy read of the descriptor's bytes. A
descriptor given back or modified before the TMA that reads it is observed complete is accepted with a warning (PTX
calls it undefined). Kernel-parameter descriptors are exempt.

### 3.19 Asynchronous work

A payload (TMA or bulk copy with an mbarrier completion) lands when it reaches every target; until a target give
claims it, it holds its generation open. Bulk and cp.async groups bind their give at `commit_group`; a `.read` wait
releases the group's shared-memory sources, the full wait the rest (PTX 9.7.9.26.1.1). A group whose commit commits
nothing is an error.

### 3.20 Lamport

A Lamport record's bytes are accessed only inside the link's gives, takes and inits (L-excl). Inside one, each
lane accesses one aligned record of 4, 8 or 16 bytes, strong at GPU scope or wider except the init (L-scope); a
give writes no sentinel element (L-value); a copy issued in
a take reads its records for the whole warp. Each event is checked when delivered against the record's earlier
ones (L-order). At launch end each record's events split into segments at its inits, and each segment has at most
one give (L-once), which every take of the segment accepts with its id (L-launch, L-id). The writes a copy take reads
through the async proxy are followed by their writer's proxy fence (L-proxy). What a record holds at
launch end is carried to the next launch of the sequence. The rules are in [impl-contracts.md](impl-contracts.md) §9.

## 4. Verdicts

A verdict is `error` if any error was found, else `incomplete` if any construct could not be judged, else `clean`.
The first error stops the launch's check; warnings are accepted findings, reported per kind with a count and the
first site.

A verdict rests on the PTX ISA text, read literally. A construct is an error only when the text requires what the
program omits or calls the result a data race or undefined; behavior the text calls undefined but the checker
accepts is a warning; a construct the checker cannot judge is incomplete; what the text does not forbid is not an
error.

| Construct | Verdict | PTX text |
|---|---|---|
| Conflicting accesses through two proxies with no proxy fence on the path (a generic access before an async-proxy write included) | error | §8.9.5, §8.7.1; §9.7.9.26.2: "Accessing the same memory location across multiple proxies needs a cross-proxy fence" |
| A generic write after an async-proxy read | clean | no requirement |
| A bulk copy's write read by the generic proxy after its observed completion | clean | §9.7.9.26.2: "The completion of a cp.async.bulk operation is followed by an implicit generic-async proxy fence" |
| tcgen05 work and thread accesses with no observed completion (`tcgen05.wait::ld/st`, a commit wait) | error | §9.7.18.6 |
| The same without `tcgen05.fence::before/after_thread_sync` | warning (W-tcgen) | §9.7.18.6.4 |
| An mbarrier arrive and wait in different CTAs of a cluster at `.cta` scope | warning (W-scope) | the scope does not include the other CTA |
| A descriptor written in the launch and read by a TMA without the release and acquire | error | §8.6, §8.9.4 |
| A descriptor given back or modified before the TMA that reads it is observed complete | warning | §9.7.9.26.1: undefined |
| A give of bytes a bulk group writes, at a `cp.async.bulk.wait_group.read` | not released; the thread's next full wait covering the group releases it | §9.7.9.26.6.2, §9.7.9.26.1.1 |
| A bulk store still running when the launch ends | clean | no requirement |
| A `shfl.sync` member mask naming lanes that do not execute it, every lane reading an executing lane | clean | §9.7.9.6 |
| A `shfl.sync` lane reading a lane that does not execute it | error | §9.7.9.6: "results are undefined" |
| Two threads writing the same bytes with no order, even the same value | error | §8.7.1 |

Incomplete, by family: a collection named inside another permission; link contracts or
completions not supported; permissions whose bytes cannot be resolved; MMIO; a `complete_tx`, tcgen05 operation or
commit by several lanes; Residual bytes shared across clusters with a write; launcher takes behind returns that
have not reached the launcher; TMA outside a Task; descriptors released below GPU scope or written by the async
proxy; a Counter take whose launch value is unknown; a warp that ended inside a link operation; a launcher init
give; tcgen05 work in flight in a handoff whose take settled after the taker's first accesses to it, or fences or
work in flight a deferred launcher take inherits onto bytes accessed before it settled.

A wait that cannot make progress is a deadlock (the engine reports it); an exhausted loop budget is incomplete.

## 5. Delivery-order independence

The verdict depends only on the effects, not on the order in which the engine delivers them
([effect-contract.md](effect-contract.md) §8):

- Events are identified by each lane's own program: a lane's n-th event at a site, link and round; the n-th take
  behind one wait.
- A handoff releases only at its closing point (§3.5); every give reaches the ledger before any take of the
  occurrence settles, so a take sees every give in every order. A take delivered before the release is pending and
  settles with the same checks.
- Checks between two events run when the second is delivered, whichever it is: self-handoff, raw generations
  against bound ones (M-excl), Counter words (C-excl), a release against a later-delivered access, Tensor Memory
  issue against deallocation, `mbarrier.init` against accesses.
- An access answers only to the holds that existed when it was made; released holds stay until every lane after
  their take is after their give; a give chooses shares by take identity.
- A give waits for the takes its givers are ordered after; a race against an unsettled take is judged when it
  settles; the givers of a handoff are fixed at its release.
- Share counts do not depend on order: the first take consumes the occurrence's whole batch, launcher takes absorb
  returns by taker identity, repeated namings count per lane. A share given into an occurrence the ledger has not
  placed yet counts as held until it is placed, but the instance's W take does not collect it; if it is a root share,
  a launcher take by lanes that all took part in that give mints a share after it, which the give's further namings
  do not release. A give joins only an occurrence of its own handoff.
- An instance applies its threads' synchronization log in delivery order, which respects happens-before;
  asynchronous completions contribute what they completed, not what was delivered last; tcgen05 work is numbered per
  actor across instances.

`tools/tests/analysis_tools/megaverify/rules/test_delivery_order.py` and `tools/tests/analysis_tools/megaverify/rules/test_random_programs.py` check verdicts in several delivery
orders; `python -m mk.tools.orders` runs the examples' frontiers in several orders.

## 6. Counterexamples

`tools/tests/analysis_tools/megaverify/rules/test_rules.py`:

1. A give covers AB, the take asks for ABC: rejected though the wait returns.
2. Three R shares, two returned to a handoff (or the third to another): a W take is rejected.
3. All R shares returned: W accepted; redistribution as another number of R shares accepted.
4. A repeated give, a repeated consumption, a repeated W: rejected.
5. R taken from an old handoff after W was restored: rejected.
6. The release precedes some access of the given region or misses a lane: rejected. An ordinary handoff does not
   export asynchronous work; an asynchronous handoff is accepted only when its give records the completion and the
   take executes its wait.
7. A bare arrive meeting the count, a wrong generation, a stale counter value: no permission moves.
8. One storage taken with incompatible permissions through two views: rejected.
9. A kernel that a wait in the ledger would fix: still rejected; the schedule is never changed.
10. Lanes of an instance access X and one lane gives X with no synchronization before the give: rejected. With it:
    accepted; an access after a give participant: access after give.
11. Three R shares returned through three handoffs, the take names all three: accepted; two: rejected.
12. Held at Task exit: a later W take is rejected.
13. A give of ABC, a take of AB: AB moves, C stays pending; the share count is unchanged by the split.
14. The launcher: an instance returns X and its own threads take it again: accepted; other threads: rejected.
15. A tcgen05 give whose commit issues while its MMAs still read the region: accepted at the commit's completion
    (the gemm port's frontiers).
16. Two threads of one instance release the same piece independently: to the launch, a race at the first give; to
    a counted barrier that counts both, accepted.

## 7. Modules

`tools/src/tirx_harness/megaverify/check/native/interp-rs/mkcheck/src/`:

| Module | Role |
|---|---|
| `checker.rs`, `step.rs`, `launch.rs` | the effect input: per-cluster streams, each step's effects resolved to bytes and checked in order, the launch's tables and report |
| `state.rs` | the launch's checker state, its end-of-launch checks and warnings |
| `events.rs` | Task entry and exit, the instance registry, the Residual, the clusters' synchronization logs |
| `intra/` | one Tile instance: clocks (`clock`), holds, authorization (`access`), the race shadow (`shadow`), takes, gives and releases, attribution, proxies, asynchronous issue, synchronization and its replay |
| `inter.rs` | the share ledger: occurrence gives and takes, root gives, the launcher's deposits, vouchers, APPEND, Residual uses |
| `link.rs`, `placement.rs`, `cert.rs` | link operations, occurrences and their placement and release, the handoff certificate (M-pos, M-scope) |
| `synchronization.rs`, `generation.rs` | barrier operations, M-init, M-excl, rendezvous; generation clocks and M-gen |
| `payload.rs`, `asynchronous.rs` | TMA and bulk payloads, `complete_tx`, tcgen05 issue and commit, bulk and cp.async groups, `.cta_group` |
| `counter.rs`, `counter_link.rs` | Counter words in coherence order; the Counter protocol |
| `launcher.rs` | the launcher's takes and returns, what returning lanes owe |
| `lifetime.rs`, `pipeline.rs`, `pdl.rs`, `memory.rs` | Tensor Memory lifetime, tcgen05 pipeline order, programmatic dependent launch, the access entry point and peer shared memory |
| `region.rs` | permissions as physical bytes, Tensor Memory geometry |
| `report.rs`, `prof.rs`, `word_history.rs`, `fasthash.rs` | diagnostics, cost terms, declared-word histories, hashing |
| `effect/` | the checker's record types (accesses, barriers, markers, topology) |

## 8. Launch sequences and process context

`mk.check.check_sequence` executes an ordered list of `(PrimFunc, inputs)` pairs against one simulated global
memory. Each launch has its own CTAs, shared memory, Tensor Memory, synchronization state and permissions: what a
launch still holds at its end needs no return, and the next launch takes it from its own launch link. The next
launch starts only after the previous one finished cleanly. Launches are ordered, not concurrent on different
streams.

```python
report = check_sequence(
    [(helper, helper_inputs), (main, main_inputs)],
    allocations={"expert_0": actual_expert_array},
    capture=("k1:output",),
)
```

Inputs of all launches and the pointer-table targets in `allocations` are bound together; views of one allocation
keep its identity, and indirect addresses must resolve to a bound allocation. A helper's writes become the next
launch's inputs, descriptor bytes included; the caller's arrays are unchanged. Captured outputs hold the simulated
values; with several launches their names are `k<phase>:<parameter>`. A failing launch stops the sequence, and the
report keeps every completed phase and the failing one. Launch order does not publish TensorMap descriptors: a
descriptor written in one launch needs the GPU-scope release in it and the acquire in the consuming launch.

`check` and `check_sequence` accept `execution_context={"nvshmem_rank": rank, "nvshmem_npes": npes}` for the device
`nvshmem.my_pe()` and `nvshmem.n_pes()` queries only; it supplies no memory, ordering or remote operation, other
NVSHMEM calls are unsupported, and a query without the context is incomplete.
