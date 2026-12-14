# Effect contract

## 1. Purpose

The engine (`tools/src/tirx_harness/megaverify/check/native/interp-rs/numsim-core`) simulates one execution and produces effects. The checker
reads effects only; it does not know how the engine schedules, partitions or parallelizes.

This document fixes what an effect is, what the engine guarantees, and what the checker must satisfy. The goal is
schedule independence: for one execution, delivering the effects in another legal order must not change the
checker's verdict.

## 2. Layers

```text
engine ──effects──> base layer (races, synchronization, lifetimes, proxies, tcgen05)
                └─> MegaVerify layer (base layer + Tasks and links)
```

- `EffectAdapter` (`numsim-core/src/effect_adapter.rs`) is the engine's effect output: it rewrites the engine's
  internal event interface (`Observer`) as effects, restating only facts the engine knows. `Observer` has no user
  outside numsim-core.
- `EffectChecker` (`mkcheck/src/checker.rs`) is the checker's effect input: each step's effects are resolved and
  checked in order (`mkcheck/src/step.rs`).
- The values the numerical check reads are not effects: the engine returns them with the run
  (`numsim-core/src/numerics.rs`).

Base layer: memory accesses, synchronization objects, asynchronous operations, fences, allocations. It knows
nothing of MegaVerify.

MegaVerify layer: the declarations and events of Tasks and links. The engine only evaluates the expressions lowering
inserted; it does not interpret takes and gives.

The engine states facts: which generation execution reached, which write a read observed, when an operation
completed, which bytes were accessed. The checker derives everything else: happens-before, proxies, the tcgen05
pipeline, scopes, permissions, and every error and warning.

## 3. Identity, unit of delivery, program order

Code: `numsim-core/src/effect.rs` (types), `effect_adapter.rs` (the engine side), `effect_audit.rs` (auditing the
delivery contract).

The unit of delivery is a step: one warp instruction, one landing of an asynchronous operation, one barrier
generation closed by an asynchronous completion, or one host action. A step's effects are delivered together and
share one id.

```rust
enum Agent {
    Warp(WarpId),     // numbered across the launch
    Async(OpId),      // one asynchronous operation: TMA, bulk copy, cp.async, st.async, tcgen05.*
    Host,             // initialization before the launch, read-back after it
    Barrier(ObjId),   // a generation closed by an asynchronous completion (complete_tx bytes, a deferred arrive-on)
}

struct StepId { agent: Agent, seq: u64 }     // Warp: the instruction's epoch; Async, Host: the agent's own count;
                                             // Barrier: the generation

struct Step {
    id: StepId,
    lanes: LaneMask,  // Warp: the lanes that executed the instruction; empty for Async and Host
    site: SiteId,     // source location, for diagnostics only
    effects: Vec<Effect>,
}
```

Program order:

```text
s1 <po s2  if and only if
    s1 and s2 belong to one Warp, s1.seq < s2.seq, and s1.lanes ∩ s2.lanes ≠ ∅
    or s1 and s2 belong to one Async operation and s1.seq < s2.seq
the effects of one step in the order listed
```

Two effects of one warp on disjoint lanes are not in program order: diverged lanes are different threads. Program
order is kept at the granularity (warp, seq, lanes), not per lane.

Ids are determined by the execution alone, not by the delivery order. A delivery sequence number may exist, for
diagnostics only.

## 4. Base layer

The types are those of `effect.rs`. By purpose:

| Purpose | Effect | Content |
|---|---|---|
| memory | `Access` | bytes, read or write, proxy, memory order, scope, window, operand; for declared synchronization words: the value written (`written`) and, for a read-modify-write, the write it overwrote (`reads_from`) |
| | `WordWait` | a successful `wait_until`: per group of lanes, the writes it accepted and the one it observed (`WriteRef`) |
| synchronization objects | `BarrierInit`, `Arrive`, `ExpectTx`, `CompleteTx`, `ArriveOn`, `Wait` | each with its object and absolute generation; `Wait.gen = None` is the phase completed right after init |
| | `GenClosed` | a closing point: the generation completed |
| | `WarpSync`, `Fence` | |
| asynchronous operations | `AsyncIssue` | on the issuing warp: class, proxy, issuing lanes, the bytes known at issue, pipeline predecessors, the generation it completes to |
| | `AsyncDone` | on the operation: one side completed (a closing point) |
| | `GroupCommit`, `GroupWait`, `TcgenWait`, `AsyncObserved` | an async group's commit (its members) and wait; tcgen05.wait; followed by the operations it observed complete |
| lifetimes | `AllocBegin`, `AllocEnd`, `DeclareWord`, `TcgenLifecycle` | `AllocEnd` is a closing point |
| other | `GridDependency`, `AgentEnd`, `EngineFault` | `AgentEnd` is a closing point |

`gen` is an absolute generation counted from 0, not a parity.

The engine does not report which arrive completed a named or cluster barrier's generation; the adapter emits
`GenClosed` when the arrived threads (named) or warps (cluster) reach the expected count.
A `grid.sync` generation is closed in the step of the warp whose arrival completed it, between its `Arrive` and
its `Wait`.

`reads_from` is given only for read-modify-writes of declared synchronization words (the bytes a `DeclareWord`
covers).

## 5. MegaVerify layer

The static part is delivered once, at launch start:

```rust
struct LinkDecl {
    link: LinkId,
    contract: Contract,        // Launch | Collection | Mbarrier | NamedBarrier | Counter | ...
    domain: Domain,            // Cta | Cluster | Grid
    completion: Completion,    // Thread | Tcgen05 | Target | ...
    launch: LaunchMode,
    resources: Vec<Binding>,   // the synchronization objects or words it binds
    acquisition: Option<Acquisition>,   // remember, prior
}

struct TaskDecl { task: TaskId, name: String, per: TaskScope /* Cta | Cluster */, numeric: NumericSpec }
```

The dynamic part:

```rust
enum LinkWhat { Take, Give, Init, Collect }

struct Permission {
    kind: PermKind,                       // Write | Read | Add | Append
    bytes: Vec<(LaneMask, Vec<Loc>)>,     // the bytes each group of lanes evaluated
    view: Vec<(LaneMask, Loc)>,
    buffer: String,
    scope: Scope,
    dtype: Dtype,
    status: PermStatus,                   // Ok | Error(String) | Unresolved(String)
}
```

The body of a link operation:

```text
body(LinkOpBegin b) = { e : b <po e <po LinkOpEnd(b) }
```

The body is fixed by program order: the wait that implements a take, and the arrive or commit that implements a
give, are effects of the body.

A Task instance's body is likewise the program order between `TaskEnter` and its matching `TaskExit`. A Task
instance is identified by its CTA (or cluster), its name and its item, however many times it is entered.

## 6. Happens-before from effects

Happens-before is the transitive closure of:

1. Program order `<po`.
2. One barrier generation: `Arrive{obj, g, release}` → `Wait{obj, g, acquire}`. Across CTAs with a scope of only
   `.cta` the edge still holds, and the checker reports the W-scope warning.
3. Asynchronous completion: `AsyncIssue(op)` → the operation's effects; `AsyncDone(op)` → the `AsyncObserved` that
   observes it; `AsyncDone(op)` → the `Wait` on the generation of its `CompletionTarget`.
4. Reading a release write: a release write (or a write after a release fence) → the acquire read that observes it
   (or the read followed by an acquire fence).
5. `WarpSync{mask}`: the effects of the lanes of the mask before this point → the effects after it.

A relaxed arrive orders execution, not memory: `Arrive{release: false}` → the `Wait` of its generation is an
execution-order edge, given to the checker as a relation separate from happens-before. tcgen05 fences compose with
any execution-ordering instruction (PTX 9.7.17.6.3) and are judged on execution order.

The rules of proxies, the tcgen05 pipeline and TensorMaps are derived by the checker on top of happens-before and
execution order; the engine takes no part.

## 7. Delivery contract

Causal order is the transitive closure of:

```text
<po
AsyncIssue(op) → the operation's effects
AsyncDone(op) → the AsyncObserved that refers to it, the GenClosed of the generation it completes to
the write a WriteRef names → the read that refers to it
the Arrives of one generation → GenClosed{obj, g} → Wait{obj, g}
the host's AllocBegin, DeclareWord → the effects that refer to the allocation
the effects a closing point covers → that closing point
the steps of one warp by seq, whether their lanes intersect or not
the writes of one declared word in coherence order
GenClosed{obj, g−1} → the contributions to generation g (Arrive, ExpectTx, CompleteTx, ArriveOn, the AsyncDone that completes to (obj, g))
Wait{obj, g} → GenClosed{obj, g+1} (mbarriers and cluster barriers)
```

The last four are not happens-before. A warp issues one instruction at a time; the engine applies one write to a
word at a time, and a read-modify-write's `reads_from` is its predecessor in coherence order; a contribution can
only join the current generation, and while generation g is current, generation g−1 is closed. Generations are
counted within one `BarrierInit`. An mbarrier wait observes a generation by parity or state: once generation g+1
has closed, a wait for generation g's parity observes generation g+2, and the engine rejects a state older than the
previous generation. Every thread takes part in a cluster barrier, so a thread's wait for generation g precedes its
own arrive in generation g+1. A named barrier's participants may differ from generation to generation; `gen: None`
and word waits are not in this relation either.

Delivery may be several concurrent streams: one per partition (a cluster), plus one for the launch itself.

The engine guarantees:

1. Each stream is a linearization of causal order restricted to its steps; all streams together are a
   linearization of causal order. Edges across partitions are kept by the engine's rounds: when a partition reads
   bytes another partition wrote in the same round, the reader is delivered first; partitions have no other causal
   edge within a round.
2. A closing point is delivered after every effect it covers:
   - `GenClosed`: every `Arrive` and `ExpectTx` of the generation and every `AsyncDone` that completes to it;
   - `AsyncDone`: every `Access` of that side of the operation;
   - `AgentEnd`: every effect of the agent;
   - `AllocEnd`: every effect on the allocation;
   - the end of the launch: every effect.

The checker may assume:

- a partition's steps refer only to steps of that partition, to steps of earlier rounds, or to earlier steps of
  the launch's stream (a `WriteRef`, the operation of an `AsyncObserved`, an `Arrive` of the same generation);
- a partition's stream is merged at `join` in the engine's order; a step delivered after the merge is later than
  every merged step;
- step ids do not depend on the partition or the delivery order;
- a warp's state advances by seq; when a contribution to generation g arrives, every contribution to generation g−1
  has been delivered;
- when generation g+1 of an mbarrier or cluster barrier closes, every wait for generation g has been delivered. The
  checker uses this to reclaim generation g's state and to judge, when generation g+1 of an mbarrier closes, that
  each wait for generation g happens before some contribution to g+1, and each standalone `ExpectTx` of g+1 before
  some arrival of it (M-gen); it never derives order from it;
- the writes of one declared word, in delivery order, are in coherence order; a wait names the writes it accepts by
  `WriteRef`, not by number.

Two partitions writing one declared word in the same round (concurrent in happens-before) would have their
coherence order be the partition order while the checker receives them on two streams in either order. Correct
protocols have no such writes: resets and publications must be ordered by happens-before with the other writes.

## 8. The checker's obligations

The verdict depends only on the set of effects, not on the delivery order. Every rule has one of two forms:

- **Precondition**: "x must have y before it". When x arrives, only x's happens-before predecessors are consulted;
  causal order delivers them before x.
- **Absence**: "no conflict concurrent with x", "every X before Y". Either:
  - a symmetric check: of two effects, the later to arrive judges, and both orders report;
  - a closing-point check: judged when the closing point that covers it arrives.

No rule bases a verdict on what has been delivered so far.

## 9. Validation

The engine can record the effects as a log, and the checker can replay a log without rerunning the engine.

The invariance test: replaying one log in several linearizations of causal order gives the same verdict and the
same diagnostics (sorted).
