import MkSpec.Spec.Execution

/-!
What the boundary protocols require of one execution beyond race freedom (impl-contracts §1, §2; checker-rules E2,
E3): the mbarrier and Counter preconditions as the trace shows them, no deadlock, and no asynchronous work other than
a bulk group still running when the kernel exits. Only synchronization events take part, so the protocol is judged on
the execution without its data accesses (`protocolView`).
-/

namespace MkSpec

/-- `o` is a boundary mbarrier: a give or take of the execution is for a handoff bound to one of its generations. -/
def Execution.boundaryObj (es : Execution) (o : Obj) : Prop :=
  ∃ e ∈ es.events, ∃ h owns gs g, (e.op = .give h owns ∨ e.op = .take h owns) ∧ es.via h = .barrier gs ∧ (o, g) ∈ gs

/-- The object and generation an arrive or `expect_tx` contributes to. -/
def Op.contrib : Op → Option (Obj × Nat)
  | .arrive o g .. | .expectTx o g => some (o, g)
  | _ => none

def Execution.contribs (es : Execution) (o : Obj) (g : Nat) : List Event :=
  es.events.filter fun c => c.op.contrib == some (o, g)

/-- An arrive that counts arrivals: by a thread, or by an agent other than a transaction completion. -/
def Execution.counted (es : Execution) (c : Event) : Bool :=
  (match c.op with
    | .arrive .. => true
    | _ => false) && !es.txAgents.contains c.thread

/-- The arrivals a contribution counts. -/
def Execution.weight (es : Execution) (c : Event) : Nat := if es.counted c then es.arrivals c else 0

/-- The mbarrier preconditions on the trace (impl-contracts §1). -/
structure BarrierOK (es : Execution) : Prop where
  /-- M-excl and M-count: every counted arrival on a boundary mbarrier was emitted by a give to a handoff completing
  the generation it landed on. A stray arrival is an error, and so is an extra one, which lands on a later
  generation. -/
  arrivals : ∀ a ∈ es.events, ∀ o g rel s, a.op = .arrive o g rel s → a.thread ∉ es.txAgents → es.boundaryObj o →
    ∃ h gs, es.call a = some h ∧ es.via h = .barrier gs ∧ (o, some g) ∈ gs
  /-- A release left unfinished is an error: a handoff with a give has an arrive, emitted for it, on every generation
  it completes (the arrive of the give itself, or of another give of the handoff: a give completing by its agent's
  `complete_tx` arrives through its thread's `expect_tx`). -/
  released : ∀ gv ∈ es.events, ∀ h owns gs, gv.op = .give h owns → es.via h = .barrier gs → ∀ o g, (o, some g) ∈ gs →
    ∃ a ∈ es.events, es.call a = some h ∧ ∃ rel s, a.op = .arrive o g rel s
  /-- M-pos: a take of a handoff completing generations of mbarriers follows a wait of its thread, emitted for it, on
  one of them (none, for a handoff of the phase already complete after `mbarrier.init`). -/
  waited : ∀ t ∈ es.events, ∀ h owns gs, t.op = .take h owns → es.via h = .barrier gs → (∀ o, (o, none) ∉ gs) →
    ∃ w ∈ es.events, es.call w = some h ∧ w.thread = t.thread ∧ w.idx < t.idx ∧
      ∃ o g acq s, (o, some g) ∈ gs ∧ w.op = .wait o g acq s
  /-- M-count for every barrier object: no generation gets more arrivals than its count (an arrival overflow). -/
  bounded : ∀ o g, ((es.contribs o g).map es.weight).sum ≤ es.count o g

/-- The Counter word and target of the handoff whose call emitted `e`. -/
def Execution.counterCall (es : Execution) (e : Event) : Option (Loc × Int) :=
  match es.call e with
  | some h => match es.via h with
    | .counter w T => some (w, T)
    | _ => none
  | none => none

/-- `w` is a Counter word: some synchronization event was emitted for a Counter handoff on it. -/
def Execution.CounterWord (es : Execution) (w : Loc) : Prop :=
  ∃ e ∈ es.events, ∃ T, es.counterCall e = some (w, T)

/-- `e` is a give's read-modify-write of Counter word `w` for target `T`, at coherence position `c`. -/
def Execution.CounterGive (es : Execution) (e : Event) (w : Loc) (T : Int) (c : Nat) : Prop :=
  e ∈ es.events ∧ es.counterCall e = some (w, T) ∧ ∃ rel s, e.op.wordWrite = some (w, c, rel, true, s)

/-- `e` is a take's successful load of Counter word `w` for target `T`, observing position `r` (a take's failed polls
are no events). -/
def Execution.CounterRead (es : Execution) (e : Event) (w : Loc) (T : Int) (r : Nat) : Prop :=
  e ∈ es.events ∧ es.counterCall e = some (w, T) ∧ ∃ acq s n, e.op = .wordLoad w r acq s n

/-- `e` is a reset of `w` at position `c`: a store. -/
def Execution.Reset (es : Execution) (e : Event) (w : Loc) (c : Nat) : Prop :=
  e ∈ es.events ∧ ∃ rel s, e.op.wordWrite = some (w, c, rel, false, s)

/-- No reset of `w` lies after position `c1` up to `c2`. -/
def Execution.NoResetBetween (es : Execution) (w : Loc) (c1 c2 : Nat) : Prop :=
  ∀ e c, es.Reset e w c → ¬ (c1 < c ∧ c ≤ c2)

/-- The value of word `w` at coherence position `c`: what the write at `c` left, or the launch value at 0. -/
def Execution.valueAt (es : Execution) (w : Loc) (c : Nat) : Int :=
  if c = 0 then es.launchValue w else
    match es.events.find? (fun e => match e.op.wordWrite with
      | some (w', c', _, _, _) => w' == w && c' == c
      | none => false) with
    | some e => es.value e
    | none => 0

/-- The Counter preconditions on the trace (impl-contracts §2). -/
structure CounterOK (es : Execution) : Prop where
  /-- A Counter word is a declared synchronization word. -/
  declaredWord : ∀ w, es.CounterWord w → ∃ n, (w, n) ∈ es.words
  /-- C-excl and C-reset (store): a write of a Counter word is a give's read-modify-write, or a reset, which is a
  gpu-scope store of 0; a load of it is a take's. -/
  writes : ∀ e ∈ es.events, ∀ w c rel rmw s, e.op.wordWrite = some (w, c, rel, rmw, s) → es.CounterWord w →
    (rmw = true ∧ ∃ T, es.counterCall e = some (w, T)) ∨ (rmw = false ∧ s = .gpu ∧ es.value e = 0)
  reads : ∀ e ∈ es.events, ∀ w r acq s n, e.op = .wordLoad w r acq s n → es.CounterWord w →
    ∃ T, es.counterCall e = some (w, T)
  /-- C-count: every give adds a positive amount. -/
  positive : ∀ e w T c, es.CounterGive e w T c → es.valueAt w (c - 1) < es.value e
  /-- C-count and C-round on the trace (E3, the position check): when a take of target `T` read position `r`, the
  gives of targets up to `T` in its segment (since the last reset, at `s`) are exactly the writes after `s` up to some
  `m ≤ r`, and the word holds `T` at `m`. -/
  count : ∀ e w T r, es.CounterRead e w T r → ∃ s m, (s = 0 ∨ ∃ x, es.Reset x w s) ∧ es.NoResetBetween w s r ∧
    s ≤ m ∧ m ≤ r ∧ es.valueAt w m = T ∧
    ∀ e' T' c, es.CounterGive e' w T' c → s < c → es.NoResetBetween w s c → (T' ≤ T ↔ c ≤ m)
  /-- C-round: within a segment, a give to a later handoff happens after every give to an earlier one. -/
  round : ∀ e1 e2 w T1 T2 c1 c2, es.CounterGive e1 w T1 c1 → es.CounterGive e2 w T2 c2 → T1 < T2 →
    es.NoResetBetween w (min c1 c2) (max c1 c2) → HB es w e1 e2
  /-- C-reset-order: a reset and every give or take of the word are ordered by happens-before. -/
  resetOrder : ∀ x w c, es.Reset x w c → es.CounterWord w → ∀ e,
    ((∃ T c', es.CounterGive e w T c') ∨ (∃ T r, es.CounterRead e w T r)) → HB es w x e ∨ HB es w e x
  /-- C-launch: before its first reset a word counts from its declared launch value, 0 when undeclared. -/
  launch : ∀ e w T c, (es.CounterGive e w T c ∨ es.CounterRead e w T c) → es.NoResetBetween w 0 c →
    es.launchValue w = (es.declared w).getD 0
  /-- C-reset (presence): a word that counted from an undeclared launch value ends the launch with a reset. -/
  resetAtEnd : ∀ e w T c, es.CounterGive e w T c → es.NoResetBetween w 0 c → es.declared w = none →
    ∃ x c', es.Reset x w c' ∧ ∀ e' ∈ es.events, ∀ c'' rel rmw s, e'.op.wordWrite = some (w, c'', rel, rmw, s) → c'' ≤ c'

/-- No deadlock: every thread finished. -/
def DeadlockFree (es : Execution) : Prop := es.stuck = []

/-- E2: asynchronous work other than a bulk group has completed when the kernel exits. -/
def ExitClean (es : Execution) : Prop :=
  ∀ i ∈ es.events, ∀ t, i.op = .issue t → t ∉ es.bulkAgents → ∃ d ∈ es.events, d.thread = t ∧ d.op = .done

structure ProtocolOn (es : Execution) : Prop where
  barrier : BarrierOK es
  counter : CounterOK es
  deadlockFree : DeadlockFree es
  exit : ExitClean es

/-- The execution without its data accesses: all the protocol looks at. -/
def protocolView (es : Execution) : Execution :=
  { es with events := es.events.filter fun e => !e.op.isAccess }

def ProtocolOK (es : Execution) : Prop := ProtocolOn (protocolView es)

/-- R5 (C-excl for plain accesses): no data access touches a declared synchronization word. -/
def WordsUntouched (es : Execution) : Prop :=
  ∀ a ∈ es.events, ∀ m locs, a.op = .access m locs → ∀ l ∈ locs, wordAt es.words l = none

end MkSpec
