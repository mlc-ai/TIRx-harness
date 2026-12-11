/-!
One execution, as the engine's effects state it (docs/effect-contract.md), restricted to:
generic memory, barrier generations (mbarrier, named barrier), strong operations (Counter words, other
atomics), asynchronous operations (TMA, bulk copy, cp.async, tcgen05), takes and gives, and accesses outside every task instance
(Residual), the generic and async proxies, memory fences, and the scopes of word operations and fences.
An mbarrier's arrive and wait synchronize whatever their scope (owner, 2026-11-21: a too-narrow scope there is a
warning).

An asynchronous operation is a thread of its own (an agent), attributed to the instance that issued it. Its
events, in this order: its reads; the gives released when its reads complete (a BulkGroup `.read` milestone);
`doneRead`; its writes; the async-to-generic proxy fence its completion carries (bulk copy and TMA, PTX 9.7.9.25);
the gives released at its completion (`completion="target"`, BulkGroup, CpAsyncGroup); a
release arrive for each barrier generation its completion lands on; and `done`. A BulkGroup or CpAsyncGroup give
also has the issuing thread's commit marker as a participant. Issuing orders the
issuer's earlier events before the agent's events (`Before`), but not through the agent's completion: the
completion releases only the agent's own accesses (PTX 8.9.1.1), what the issuer acquired from another thread before
the issue (`HB.carry`, #77), and, for an async-proxy agent, the issuer's events before a proxy fence before the issue
(`HB.fenced`, #85).

tcgen05 is read the same way. `mma` and `cp` are agents that read their shared-memory operands and access Tensor
Memory; a warp-collective `ld` or `st` is one agent per lane. A `commit` is an agent that observes the operations
it tracks and the `done` of the previous commit of its thread (#125: a thread's commits arrive in the order issued, of
any kind, a premise), then holds a `completion="tcgen05"` give and arrives. Pairs of PTX's pipeline table (9.7.18.6.2, with its operand conditions; scale-factor reads count as A
reads, an assumption) issued by one thread are read as the later operation observing the earlier at its start: `done`
for a row from a write or the accumulator, `doneRead` for a row from reads only; `st`/`ld` rows are not read (#101);
other pairs add nothing. `wait::ld` and `wait::st` are observations by the issuing thread. A `tcgen05.ld`'s read is
ordered by its issuing thread's program order (#123, owner 2026-12-04, a premise: PTX orders a load before the
instructions that use its destination registers; the events do not show which those are, so every later event is taken
to be one): the thread observes the load's reads (`observe t true`) right after the issue, and `wait::ld` its
completion; a write or give of the bytes the read is before only through that order, not after the `wait::ld`, is a
warning (`LdWarning`). `tcgen05.dealloc` (warp-wide) is one write, by the lowest
active lane, of the bytes it frees in its own CTA's Tensor Memory. tcgen05 fences add no
edge: a missing fence is a warning (owner, 2026-11-21).

HB is per byte: a memory fence restricted to a state space (`fence.release.sync_restrict::shared::cta`) orders only
that space's bytes (PTX 9.7.13.4). A scoped release or acquire fence synchronizes only with the threads its scope
holds. `fence.mbarrier_init` is no event: it orders only `mbarrier.init`, which is none either.

Program order is per thread (a lane), not per warp step: two lanes of one warp executing the same
instruction are not ordered by it (PTX independent thread scheduling). This settles contract §11.1.
-/

namespace MkSpec

/-- One launch-wide lane (CTA, warp, lane), or one asynchronous operation's agent. -/
abbrev Thread := Nat
/-- One byte: (address space, allocation, offset). -/
abbrev Loc := Nat
/-- One task instance: (CTA or cluster, task, item). -/
abbrev Inst := Nat
/-- One synchronization object over one initialized lifetime (an mbarrier between two `mbarrier.init`s, a named
barrier, a warp's `bar.warp.sync` with one mask); its generations count from 0 within that lifetime. -/
abbrev Obj := Nat
/-- One dynamic handoff: a link, a position and a physical round. The launch link has no rounds, so each give
marker to it (one warp's link operation, over the lanes of its mask) is a handoff of its own; a take from the launch
may name any of them. -/
abbrev Handoff := Nat

inductive Scope where
  | cta
  | cluster
  | gpu
  deriving DecidableEq, Repr

/-- The memory a byte is in: global memory, a CTA's shared memory, or Tensor Memory. -/
inductive Region where
  | global
  | shared (cta : Nat)
  | tmem
  deriving DecidableEq, Repr

/-- The state space a `fence.proxy.async` orders (PTX 9.7.13.8): all of them, the executing thread's CTA's shared
memory, its cluster's shared memory, or global memory. -/
inductive FenceSpace where
  | all
  | sharedCta
  | sharedCluster
  | global
  deriving DecidableEq, Repr

inductive Mode where
  | read
  | write
  deriving DecidableEq, Repr

inductive Perm where
  | read
  | write
  /-- `ADD`: atomic updates, by several instances at the same time. -/
  | add
  /-- `APPEND`: several instances at the same time, each writing (or atomically updating) bytes of its own. -/
  | append
  deriving DecidableEq, Repr

inductive Op where
  | access (mode : Mode) (locs : List Loc)
  | arrive (obj : Obj) (gen : Nat) (release : Bool) (scope : Scope := .cluster)
  /-- A wait that returned having observed generation `gen` complete. A failed test is no event; a wait on the phase
  that counts as complete right after `mbarrier.init` is `initWait`. `bar.warp.sync` is read as a release arrive and
  an acquire wait of each participating lane, on one generation of the object of its warp and mask (owner,
  2026-12-02, #80 a: the syncs of two masks, as on the two sides of a branch, are not generations of one object). A warp collective (`elect.sync`,
  `shfl/vote/match/redux.sync`, a `.sync.aligned` instruction) is read as a relaxed arrive and a relaxed wait of each
  member lane on an object of its own (`execOnly`, one generation, waits for the lane's own arrive). The rendezvous
  right after a `tcgen05.alloc` is a release arrive and an acquire wait of each lane, on an object that orders the
  bytes the alloc writes its address to (#86). -/
  | wait (obj : Obj) (gen : Nat) (acquire : Bool) (scope : Scope := .cluster)
  /-- A parity wait that returned having observed the phase already complete after `mbarrier.init` (the engine's
  `gen = None`). It acquires nothing; it is an event only so that another timing of the same program can be compared
  with this one (`Retimed`). -/
  | initWait (obj : Obj) (acquire : Bool) (scope : Scope := .cluster)
  /-- `mbarrier.expect_tx` without an arrival, on generation `gen`; its byte count is `Execution.txBytes`. -/
  | expectTx (obj : Obj) (gen : Nat)
  | take (h : Handoff) (owns : List (Perm × Loc))
  | give (h : Handoff) (owns : List (Perm × Loc))
  /-- A strong store of word `w`, at position `co` of its coherence order (positions start at 1; 0 is the value
  before the launch). It acts on the `width` bytes from `w`, as do the other strong operations. -/
  | wordStore (w : Loc) (co : Nat) (release : Bool) (scope : Scope := .gpu) (width : Nat := 1)
  /-- A read-modify-write of word `w`: reads position `co - 1` and writes position `co`. A reduction (`red`)
  returns nothing (`returns` false): its read only computes the value written, so it acquires nothing (PTX 8.8). -/
  | wordRmw (w : Loc) (co : Nat) (release acquire : Bool) (scope : Scope := .gpu) (width : Nat := 1)
      (returns : Bool := true)
  /-- A strong load of word `w` that observed the write at position `rf`. -/
  | wordLoad (w : Loc) (rf : Nat) (acquire : Bool) (scope : Scope := .gpu) (width : Nat := 1)
  /-- A memory fence: `fence.acq_rel` (and `fence.sc`) release and acquire; `fence.release`, `fence.acquire` one
  each. `space` is `.sharedCta` for `.sync_restrict::shared::cta`, `.sharedCluster` for `::shared::cluster`. -/
  | fence (release acquire : Bool) (scope : Scope := .gpu) (space : FenceSpace := .all)
  /-- `tcgen05.fence::before_thread_sync` (`before`) or `::after_thread_sync`. -/
  | tcgenFence (before : Bool)
  /-- Issues the asynchronous operation whose agent is thread `t`. -/
  | issue (t : Thread)
  /-- The asynchronous operation (this event's thread) completed. -/
  | done
  /-- The asynchronous operation's reads completed. -/
  | doneRead
  /-- Observes that the asynchronous operation of agent `t` completed (a group wait, `tcgen05.wait`), or only its
  reads (`read`: `cp.async.bulk.wait_group.read`). -/
  | observe (t : Thread) (read : Bool := false)
  /-- A proxy fence: orders the async proxy before the generic one, and also the generic before the async one
  when `genericToAsync` (`fence.proxy.async`; the fence a bulk copy's completion carries is async-to-generic
  only). -/
  | proxyFence (genericToAsync : Bool) (space : FenceSpace := .all)
  deriving DecidableEq, Repr

def Op.isAccess : Op → Bool
  | .access .. => true
  | _ => false

/-- The events every rule sees: takes, gives and proxy fences. -/
def Op.isLink : Op → Bool
  | .take .. | .give .. | .proxyFence .. => true
  | _ => false

def Op.wordLocs : Op → List Loc
  | .wordStore w _ _ _ n | .wordRmw w _ _ _ _ n _ | .wordLoad w _ _ _ n => List.range' w n
  | _ => []

/-- The declared word (first byte, width) holding byte `l`, if any. -/
def wordAt (ws : List (Loc × Nat)) (l : Loc) : Option (Loc × Nat) :=
  ws.find? fun p => p.1 ≤ l && l < p.1 + p.2

/-- A write of a word: (word, coherence position, release, read-modify-write, scope). -/
def Op.wordWrite : Op → Option (Loc × Nat × Bool × Bool × Scope)
  | .wordStore w co rel s _ => some (w, co, rel, false, s)
  | .wordRmw w co rel _ s _ _ => some (w, co, rel, true, s)
  | _ => none

/-- A read of a word: (word, coherence position of the write it observed, acquire, scope). -/
def Op.wordRead : Op → Option (Loc × Nat × Bool × Scope)
  | .wordLoad w rf acq s _ => some (w, rf, acq, s)
  | .wordRmw w co _ acq s _ true => some (w, co - 1, acq, s)
  | _ => none

/-- What a boundary binds a handoff to, as its Impl declares it: generations of mbarriers, one per barrier copy it
completes on (a multicast completes on several; `none`: the phase already complete after `mbarrier.init`), or a
Counter word and the target count a take waits for (`at=(word, target)`; a sense word's target: `senseWord`). Launch
handoffs and boundaries the protocol layer does not check (named barriers, bulk and cp.async groups, warp syncs) are
`other`. -/
inductive Via where
  | other
  | barrier (gens : List (Obj × Option Nat))
  | counter (w : Loc) (target : Int)
  deriving DecidableEq, Repr

structure Event where
  thread : Thread
  /-- Position in the thread's program order. -/
  idx : Nat
  inst : Option Inst
  op : Op
  deriving DecidableEq, Repr

structure Execution where
  events : List Event
  /-- The declared synchronization words (Counter words), each as its first byte and its width. -/
  words : List (Loc × Nat) := []
  /-- The agents whose accesses are in the async proxy (TMA, bulk copy, tcgen05); every other access is in the
  generic proxy. -/
  asyncAgents : List Thread := []
  /-- What each handoff is bound to, and the handoff whose boundary call emitted each synchronization event (an
  arrive, wait, read-modify-write or load of a give or a take). -/
  via : Handoff → Via := fun _ => .other
  call : Event → Option Handoff := fun _ => none
  /-- The launch link's handoffs (a give returning bytes to the launch, a take from it); every other handoff is a
  link's between instances. -/
  launchHandoff : Handoff → Bool := fun _ => false
  /-- task 之外的 `completion="init"` give：开局就声明"handoff `h` 交出这些字节"（ring 的第一轮靠它拿权限）。它不发指令，
  也没有 HB，所以不是事件，是程序事实。 -/
  initGives : List (Handoff × List (Perm × Loc)) := []
  /-- The words of a sense-reversing grid barrier (`Counter(sense=True)`). The spec counts such a word without bound
  (`value`, `launchValue`, the targets); the hardware word is that count mod 2^32, and a take's poll tests whether bit
  31 differs from bit 31 of what its thread's last read-modify-write of a sense word read (`Execution.LastSenseRmw`):
  the contract keeps that value itself, so no program chooses it. `SenseFixed` makes that test the count test
  `value ≥ target` of every other Counter take. Round `r` is handoff `r` of the sense link, bound to the target
  `launchValue + (r + 1) · 2^31` (its `at=(word, A)` names the givers; decision #113 b). -/
  senseWord : Loc → Bool := fun _ => false
  /-- The words of a single-writer publication Counter (`Counter(publication=...)`): `some false` for `ge` (a take
  polls until the word reaches its target), `some true` for `eq` (until the word equals it). The writer's release
  store of value `V` is reported as a read-modify-write that returns nothing (`returns = false`, as a reduction),
  adding `V` minus the writer's last published value: with one writer (`PublicationFixed`) that difference is the
  same in every timing, and the word's values and the order they give are those of the stores. -/
  pubWord : Loc → Option Bool := fun _ => none
  /-- The agents whose arrive is a transaction completion (TMA `complete_tx`), which counts no arrival. -/
  txAgents : List Thread := []
  /-- The agents that are bulk async groups. -/
  bulkAgents : List Thread := []
  /-- The agents that are `tcgen05.ld`s (one per lane). -/
  ldAgents : List Thread := []
  /-- The value each strong write leaves in its word; each word's value when the launch starts, and the value an
  initial give declares for it (`completion="init"`). A sense word has no initial give: its declared value is its
  launch value, the sense contract being its declaration (decision #113 a). -/
  value : Event → Int := fun _ => 0
  launchValue : Loc → Int := fun _ => 0
  declared : Loc → Option Int := fun _ => none
  /-- The threads that never finished: a wait or poll that never returned (a deadlock, including a giver that could
  not be scheduled, C-progress). -/
  stuck : List Thread := []
  /-- What a program fixes and timing does not (`Retimed`): the arrivals that close each generation of each object
  (the `mbarrier.init` count, a named barrier's thread count, a warp collective's member lanes); how many arrivals
  each arrive counts (`arrive` with a count, `arrival_count`); the bytes each `expect_tx` (an arrive's, or an
  `expectTx`) expects and each transaction completion (an arrive by a `txAgents` agent) completes; the amount each
  read-modify-write of a Counter word adds; and whether a wait waits for the phase its own thread's latest arrive on
  the object joined (a named or cluster barrier, `bar.warp.sync`, a warp collective) rather than for a parity. -/
  count : Obj → Nat → Nat := fun _ _ => 1
  arrivals : Event → Nat := fun _ => 1
  txBytes : Event → Nat := fun _ => 0
  addend : Event → Int := fun _ => 0
  ownPhase : Event → Bool := fun _ => false
  /-- The events whose execution or operands depend on a value timing decides, other than a poll's exit test (a
  wait's, a Counter take's): a value a strong operation returned, a `clusterlaunchcontrol.try_cancel` response (which
  CTAs run, how many items each runs, their coordinates), a wait's test result used otherwise. Another timing of the
  program may run other instructions (`ValueWarning`). -/
  valueDependent : Event → Bool := fun _ => false
  /-- Each thread's warp, and the step of its warp at which the engine ran each event (lanes that ran one instruction
  together share a step). Used only for the timings in which the lanes of a warp stay together (`Lockstep`). -/
  warpOf : Thread → Nat := fun t => t
  step : Event → Nat := fun _ => 0
  /-- Whether lane `t` took part in step `k` of its warp (the step's active mask). An agent is in no lane's warp. -/
  active : Thread → Nat → Bool := fun _ _ => true
  /-- The objects that order execution only (warp collectives) and the bytes they do not order: their arrives and
  waits order Tensor Memory, and (#86, owner 2026-11-28) the rendezvous right after a `tcgen05.alloc` orders the bytes
  the alloc writes its address to (one write by the lowest lane, before that rendezvous), no other memory. -/
  execOnly : Obj → Loc → Bool := fun _ _ => false
  /-- Each thread's CTA and cluster; an agent's are those of the thread that issued it. -/
  ctaOf : Thread → Nat := fun _ => 0
  clusterOf : Thread → Nat := fun _ => 0
  /-- The memory each byte is in, and the cluster of each CTA. -/
  region : Loc → Region := fun _ => .global
  ctaCluster : Nat → Nat := fun _ => 0
  /-- The launch's threads (not agents): the design's forgetting asks which of them may still take a byte (#103). -/
  threads : List Thread := []
  /-- The CTA whose Tensor Memory a byte is in (`none`: not Tensor Memory, or not known). -/
  tmemCta : Loc → Option Nat := fun _ => none
  /-- Each thread's last event's `idx`, once the engine reports the thread done (`none`: not known). -/
  lastIdx : Thread → Option Nat := fun _ => none
  /-- Per instance and thread, the `idx` of the thread's last event in the instance, and `0` for a thread with no event
  in it (#120), once the engine reports that the thread has left it (`none`: not known). For a task declaring
  `warps=N` (#104) the engine reports a warp's threads when the warp enters another item of the task or exits, except
  the lanes of a diverged warp still in the item at that step (entered and not exited), which it reports at the first
  such step at which they are not in it (#120); once N warps have entered the instance, the threads of the other
  warps of its cluster, which send no event of it (#104, #120); and if the task declares `lanes=1`, at a warp's first
  entry into an instance the lanes it left out, which send no event of it either (#118). The engine reports an error if
  a reported thread enters the instance after all (more warps than declared, a warp or lane entering again an item it
  left, another lane of a `lanes=1` item). -/
  instLast : Inst → Thread → Option Nat := fun _ _ => none
  /-- Per agent, once the engine reports it (at its `doneRead`, #117): that event's `idx` and the bytes the agent may
  still access, give or take after it (its writes and its completion gives' bytes; `none`: not known). -/
  footAfter : Thread → Option (Nat × List Loc) := fun _ => none
  /-- The cluster whose threads an instance's are (`none`: not known). -/
  instCluster : Inst → Option Nat := fun _ => none
  /-- Threads the engine reported done without an event. -/
  silent : Thread → Bool := fun _ => false

/-- A fence of state space `sp`, executed by thread `t`, orders byte `l`. Tensor Memory is always included: its
order across threads is the tcgen05 fences' business (a warning, owner 2026-11-21), as in the Rust. -/
def Execution.fenceCovers (es : Execution) (sp : FenceSpace) (t : Thread) (l : Loc) : Bool :=
  match sp, es.region l with
  | _, .tmem => true
  | .all, _ => true
  | .global, .global => true
  | .sharedCta, .shared c => c == es.ctaOf t
  | .sharedCluster, .shared c => es.ctaCluster c == es.clusterOf t
  | _, _ => false

/-- Scope `s` of thread `t` includes thread `u`. -/
def Execution.covers (es : Execution) (s : Scope) (t u : Thread) : Prop :=
  match s with
  | .cta => es.ctaOf t = es.ctaOf u
  | .cluster => es.clusterOf t = es.clusterOf u
  | .gpu => True

/-- Morally strong (PTX 8.7) by scope: each of the two operations' scopes includes the other's thread. -/
def Execution.strongPair (es : Execution) (sa : Scope) (a : Event) (sb : Scope) (b : Event) : Prop :=
  es.covers sa a.thread b.thread ∧ es.covers sb b.thread a.thread

/-- Two strong operations morally strong (PTX 8.7): by scope, and acting on exactly the same bytes. -/
def Execution.strongWith (es : Execution) (sa : Scope) (a : Event) (sb : Scope) (b : Event) : Prop :=
  es.strongPair sa a sb b ∧ a.op.wordLocs = b.op.wordLocs

structure IsExecution (es : Execution) : Prop where
  unique : ∀ a ∈ es.events, ∀ b ∈ es.events, a.thread = b.thread → a.idx = b.idx → a = b
  /-- Each event is listed once. -/
  nodup : es.events.Nodup
  /-- An asynchronous operation completes once, and its reads complete once. -/
  oneDone : ∀ a ∈ es.events, ∀ b ∈ es.events, a.thread = b.thread →
    (a.op = .done ∧ b.op = .done ∨ a.op = .doneRead ∧ b.op = .doneRead) → a = b
  /-- A strong operation acts on at least its first byte, and a declared word has at least one byte. -/
  widthPos : ∀ a ∈ es.events, (∀ w k rel rmw s, a.op.wordWrite = some (w, k, rel, rmw, s) → w ∈ a.op.wordLocs) ∧
    ∀ w r acq s, a.op.wordRead = some (w, r, acq, s) → w ∈ a.op.wordLocs
  wordsPos : ∀ p ∈ es.words, 0 < p.2
  /-- A wait on the phase complete after `mbarrier.init` is a parity wait. -/
  initParity : ∀ w ∈ es.events, ∀ o acq s, w.op = .initWait o acq s → es.ownPhase w = false
  /-- A lane's later instruction runs at a later step of its warp. -/
  stepMono : ∀ a ∈ es.events, ∀ b ∈ es.events, a.thread = b.thread → a.idx < b.idx → es.step a ≤ es.step b
  /-- Every take and give is some instance's. (A give outside every task, `completion="init"`, is no event: `initGives`.) -/
  linkInInst : ∀ a ∈ es.events, (∃ h owns, a.op = .take h owns ∨ a.op = .give h owns) → a.inst ≠ none
  /-- An agent is attributed to the instance that issued it. -/
  issueInInst : ∀ i ∈ es.events, ∀ b ∈ es.events, i.op = .issue b.thread → i.inst = b.inst
  /-- No two writes of a word take one coherence position (a position is a write's rank in the word's coherence
  order, #96). -/
  coUnique : ∀ a ∈ es.events, ∀ b ∈ es.events, ∀ w c rel rel' rmw rmw' s s',
    a.op.wordWrite = some (w, c, rel, rmw, s) → b.op.wordWrite = some (w, c, rel', rmw', s') → a = b

/-- The write of `w` at position `k` precedes, in observation order, a read of the write at position `r` by `b`
(scope `sb`) (PTX 8.9.2): every write of `w` after `k`, up to `r`, is a read-modify-write morally strong with the
write before it, which it read; and `b` is morally strong with the write at `r`. -/
def RmwChain (es : Execution) (w k r : Nat) (sb : Scope) (b : Event) : Prop :=
  (∀ e ∈ es.events, ∀ c rel rmw s, e.op.wordWrite = some (w, c, rel, rmw, s) → k < c → c ≤ r →
    rmw = true ∧ ∀ e' ∈ es.events, ∀ rel' rmw' s', e'.op.wordWrite = some (w, c - 1, rel', rmw', s') →
      es.strongWith s' e' s e) ∧
  ∀ e ∈ es.events, ∀ rel rmw s, e.op.wordWrite = some (w, r, rel, rmw, s) → es.strongWith s e sb b

/-- `x` is where `a`'s thread releases byte `l` for `a` (scope `sx`): `a` itself if it is a release (scope `sa`),
or a release fence of its thread before it whose state space holds `l` (a release pattern, PTX 8.8). For a Tensor
Memory byte `a` itself always is: across threads its order is the tcgen05 fences' business, a missing one a
warning (owner, 2026-11-21), and a relaxed arrive with those fences is PTX's own pattern (9.7.16.6.4.4). -/
def RelPoint (es : Execution) (l : Loc) (x a : Event) (rel : Bool) (sa sx : Scope) : Prop :=
  (x = a ∧ (rel = true ∨ es.region l = .tmem) ∧ sx = sa) ∨
    (x ∈ es.events ∧ x.thread = a.thread ∧ x.idx < a.idx ∧
      ∃ acq sp, x.op = .fence true acq sx sp ∧ es.fenceCovers sp x.thread l = true)

/-- `y` is where `b`'s thread acquires byte `l` for `b` (scope `sy`): `b` itself if it is an acquire (always, for a
Tensor Memory byte), or an acquire fence of its thread after it whose state space holds `l`. -/
def AcqPoint (es : Execution) (l : Loc) (b y : Event) (acq : Bool) (sb sy : Scope) : Prop :=
  (y = b ∧ (acq = true ∨ es.region l = .tmem) ∧ sy = sb) ∨
    (y ∈ es.events ∧ y.thread = b.thread ∧ b.idx < y.idx ∧
      ∃ rel sp, y.op = .fence rel true sy sp ∧ es.fenceCovers sp y.thread l = true)

/-- `b` is a synchronization event of an agent that `y`'s thread issues after `y`. -/
def Execution.IssuedAfter (es : Execution) (y b : Event) : Prop :=
  b ∈ es.events ∧ b.op.isAccess = false ∧ ∃ i ∈ es.events, i.thread = y.thread ∧ y.idx < i.idx ∧ i.op = .issue b.thread

/-- #85 (owner, 2026-11-27): `f` is a generic-to-async proxy fence whose state space holds `l`, of the thread that,
after it, issues the async-proxy agent of the synchronization event `b`: the thread's events before the fence reach the
agent's synchronization events (PTX: the fence orders them before the thread's later async-proxy operations). -/
def Execution.FencedIssue (es : Execution) (l : Loc) (f b : Event) : Prop :=
  f ∈ es.events ∧
    (∃ sp, f.op = .proxyFence true sp ∧ es.fenceCovers sp f.thread l = true ∧ es.asyncAgents.contains b.thread = true) ∧
    es.IssuedAfter f b

/-- One synchronization edge of `HB` into a thread: from a release point to an acquire point, or from a completion to
its observation. -/
inductive SyncEdge (es : Execution) (l : Loc) : Event → Event → Prop where
  | sw {a b x y : Event} {o g : Nat} {rel acq : Bool} {sa sb sx sy : Scope} :
      a ∈ es.events → b ∈ es.events → a.op = .arrive o g rel sa → b.op = .wait o g acq sb →
      RelPoint es l x a rel sx sx → AcqPoint es l b y acq sy sy →
      (x = a ∨ es.covers sx x.thread y.thread) → (y = b ∨ es.covers sy y.thread x.thread) →
      (es.execOnly o l = false ∨ es.region l = .tmem) → SyncEdge es l x y
  | rs {a b x y : Event} {w k r : Nat} {rel rmw acq : Bool} {sa sb sx sy : Scope} :
      a ∈ es.events → b ∈ es.events → a.op.wordWrite = some (w, k, rel, rmw, sa) →
      b.op.wordRead = some (w, r, acq, sb) → k ≤ r → RmwChain es w k r sb b →
      RelPoint es l x a rel sa sx → AcqPoint es l b y acq sb sy → es.strongPair sx x sy y → SyncEdge es l x y
  | observe {a b : Event} : a ∈ es.events → b ∈ es.events →
      (a.op = .done ∧ b.op = .observe a.thread false ∨ a.op = .doneRead ∧ b.op = .observe a.thread true) →
      SyncEdge es l a b

/-- Contract §6, for byte `l`: program order; from the release point of an arrive to the acquire point of a wait
of the same generation, a fence's scope holding the other end (the arrive's and wait's own scopes are not looked
at, owner 2026-11-21); from the release point of a word's write to the acquire point of a read that observed it or
a later write of its release sequence (`RmwChain`), the two points morally strong; an operation's completion (of its reads) to its
observation; and (#77, owner 2026-11-27) from what a thread acquired from another thread to the synchronization events of
an agent it issues after that: an agent carries what its issuing thread acquired before the issue, not the thread's
own earlier events (#29: its completion releases only its own accesses), except those a proxy fence orders before the
issue (#85, `FencedIssue`). -/
inductive HB (es : Execution) (l : Loc) : Event → Event → Prop where
  | po {a b : Event} :
      a ∈ es.events → b ∈ es.events → a.thread = b.thread → a.idx < b.idx → HB es l a b
  | sw {a b x y : Event} {o g : Nat} {rel acq : Bool} {sa sb sx sy : Scope} :
      a ∈ es.events → b ∈ es.events → a.op = .arrive o g rel sa → b.op = .wait o g acq sb →
      RelPoint es l x a rel sx sx → AcqPoint es l b y acq sy sy →
      (x = a ∨ es.covers sx x.thread y.thread) → (y = b ∨ es.covers sy y.thread x.thread) →
      (es.execOnly o l = false ∨ es.region l = .tmem) → HB es l x y
  | rs {a b x y : Event} {w k r : Nat} {rel rmw acq : Bool} {sa sb sx sy : Scope} :
      a ∈ es.events → b ∈ es.events → a.op.wordWrite = some (w, k, rel, rmw, sa) →
      b.op.wordRead = some (w, r, acq, sb) → k ≤ r → RmwChain es w k r sb b →
      RelPoint es l x a rel sa sx → AcqPoint es l b y acq sb sy → es.strongPair sx x sy y → HB es l x y
  | observe {a b : Event} : a ∈ es.events → b ∈ es.events →
      (a.op = .done ∧ b.op = .observe a.thread false ∨ a.op = .doneRead ∧ b.op = .observe a.thread true) →
      HB es l a b
  | carry {x y b : Event} : SyncEdge es l x y → x.thread ≠ y.thread → es.IssuedAfter y b → HB es l x b
  | fenced {f b : Event} : es.FencedIssue l f b → HB es l f b
  | trans {a b c : Event} : HB es l a b → HB es l b c → HB es l a c

theorem SyncEdge.hb {es : Execution} {l : Loc} {x y : Event} : SyncEdge es l x y → HB es l x y
  | .sw ha hb hoa hob hx hy h1 h2 h3 => .sw ha hb hoa hob hx hy h1 h2 h3
  | .rs ha hb hw hr hkr hc hx hy hs' => .rs ha hb hw hr hkr hc hx hy hs'
  | .observe ha hb h => .observe ha hb h

/-- `x` comes before `b` for byte `l`: `x` happens-before `b`, or `b` is an agent's event and `x` is, or
happens-before, the issue of that agent. Not transitive on purpose: an agent's completion does not carry the
issuing thread's own events before its issue (what that thread acquired from others it does: `HB.carry`). -/
def Before (es : Execution) (l : Loc) (x b : Event) : Prop :=
  HB es l x b ∨ ∃ i ∈ es.events, i.op = .issue b.thread ∧ (x = i ∨ HB es l x i)

end MkSpec
