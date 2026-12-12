import MkSpec.Spec.Protocol

/-! The orders every timing of the program has (`PHB`, `XHB`) and the synchronization orders (`SB`, `SBc`). -/

namespace MkSpec

/-! ### Edges every timing has -/

/-- Positions `k` and `r` of word `w` lie in one segment between resets. -/
def Execution.SameSegment (es : Execution) (w : Loc) (k r : Nat) : Prop :=
  es.NoResetBetween w (min k r) (max k r)

/-- The Counter's own edge (impl-contracts §2): from a give's read-modify-write for target `T'` to a take's
successful load of the same word for a target `T ≥ T'`, in the same segment. -/
def Execution.CounterEdge (es : Execution) (a b : Event) : Prop :=
  ∃ w k r T T', es.CounterGive a w T' k ∧ es.CounterRead b w T r ∧ T' ≤ T ∧ es.SameSegment w k r

/-- One synchronization edge of `PHB` into a thread (`SyncEdge` with the Counter's own edge for reads-from). -/
inductive PSyncEdge (es : Execution) (l : Loc) : Event → Event → Prop where
  | sw {a b x y : Event} {o g : Nat} {rel acq : Bool} {sa sb sx sy : Scope} :
      a ∈ es.events → b ∈ es.events → a.op = .arrive o g rel sa → b.op = .wait o g acq sb →
      RelPoint es l x a rel sx sx → AcqPoint es l b y acq sy sy →
      (x = a ∨ es.covers sx x.thread y.thread) → (y = b ∨ es.covers sy y.thread x.thread) →
      (es.execOnly o l = false ∨ es.region l = .tmem) → PSyncEdge es l x y
  | counter {a b x y : Event} {w k r : Nat} {rel acq : Bool} {sa sb sx sy : Scope} :
      es.CounterEdge a b → a.op.wordWrite = some (w, k, rel, true, sa) → b.op.wordRead = some (w, r, acq, sb) →
      RelPoint es l x a rel sa sx → AcqPoint es l b y acq sb sy → es.strongPair sx x sy y → PSyncEdge es l x y
  | observe {a b : Event} : a ∈ es.events → b ∈ es.events →
      (a.op = .done ∧ b.op = .observe a.thread false ∨ a.op = .doneRead ∧ b.op = .observe a.thread true) →
      PSyncEdge es l a b

/-- Happens-before through the edges every timing of the program has: `HB` with the Counter's own edge in place of
reads-from. A strong load's other reads-from edges (on an undeclared word, or from a give to a later target) are left
out: another timing may not have them. -/
inductive PHB (es : Execution) (l : Loc) : Event → Event → Prop where
  | po {a b : Event} :
      a ∈ es.events → b ∈ es.events → a.thread = b.thread → a.idx < b.idx → PHB es l a b
  | sw {a b x y : Event} {o g : Nat} {rel acq : Bool} {sa sb sx sy : Scope} :
      a ∈ es.events → b ∈ es.events → a.op = .arrive o g rel sa → b.op = .wait o g acq sb →
      RelPoint es l x a rel sx sx → AcqPoint es l b y acq sy sy →
      (x = a ∨ es.covers sx x.thread y.thread) → (y = b ∨ es.covers sy y.thread x.thread) →
      (es.execOnly o l = false ∨ es.region l = .tmem) → PHB es l x y
  | counter {a b x y : Event} {w k r : Nat} {rel acq : Bool} {sa sb sx sy : Scope} :
      es.CounterEdge a b → a.op.wordWrite = some (w, k, rel, true, sa) → b.op.wordRead = some (w, r, acq, sb) →
      RelPoint es l x a rel sa sx → AcqPoint es l b y acq sb sy → es.strongPair sx x sy y → PHB es l x y
  | observe {a b : Event} : a ∈ es.events → b ∈ es.events →
      (a.op = .done ∧ b.op = .observe a.thread false ∨ a.op = .doneRead ∧ b.op = .observe a.thread true) →
      PHB es l a b
  | carry {x y b : Event} : PSyncEdge es l x y → x.thread ≠ y.thread → es.IssuedAfter y b → PHB es l x b
  | fenced {f b : Event} : es.FencedIssue l f b → PHB es l f b
  | trans {a b c : Event} : PHB es l a b → PHB es l b c → PHB es l a c

/-- `Before` through `PHB`. -/
def BeforeP (es : Execution) (l : Loc) (x b : Event) : Prop :=
  PHB es l x b ∨ ∃ i ∈ es.events, i.op = .issue b.thread ∧ (x = i ∨ PHB es l x i)

/-- Handoff `h` passes byte `l`: one of its gives or takes names it. -/
def Execution.Carries (es : Execution) (h : Handoff) (l : Loc) : Prop :=
  ∃ e ∈ es.events, ∃ owns p, (e.op = .give h owns ∨ e.op = .take h owns) ∧ (p, l) ∈ owns

/-- A Counter edge from `a` to `b` is about byte `l`: both are emitted for one handoff that passes `l`, or `l` is a
byte of the word itself. -/
def Execution.Concerns (es : Execution) (l : Loc) (a b : Event) : Prop :=
  (∃ h, es.call a = some h ∧ es.call b = some h ∧ es.Carries h l) ∨ l ∈ a.op.wordLocs

/-- One synchronization edge of `XHB` into a thread. -/
inductive XSyncEdge (es : Execution) (l : Loc) : Event → Event → Prop where
  | sw {a b x y : Event} {o g : Nat} {rel acq : Bool} {sa sb sx sy : Scope} :
      a ∈ es.events → b ∈ es.events → a.op = .arrive o g rel sa → b.op = .wait o g acq sb →
      RelPoint es l x a rel sx sx → AcqPoint es l b y acq sy sy →
      (x = a ∨ es.covers sx x.thread y.thread) → (y = b ∨ es.covers sy y.thread x.thread) →
      (es.execOnly o l = false ∨ es.region l = .tmem) → XSyncEdge es l x y
  | counter {a b x y : Event} {w k r : Nat} {rel acq : Bool} {sa sb sx sy : Scope} :
      es.CounterEdge a b → a.op.wordWrite = some (w, k, rel, true, sa) → b.op.wordRead = some (w, r, acq, sb) →
      RelPoint es l x a rel sa sx → AcqPoint es l b y acq sb sy → es.strongPair sx x sy y →
      (es.clusterOf a.thread = es.clusterOf b.thread ∨ es.Concerns l a b) → XSyncEdge es l x y
  | observe {a b : Event} : a ∈ es.events → b ∈ es.events →
      (a.op = .done ∧ b.op = .observe a.thread false ∨ a.op = .doneRead ∧ b.op = .observe a.thread true) →
      XSyncEdge es l a b

/-- `PHB` through a cluster's own edges and, between clusters, only a Counter handoff's own edges for the bytes it
passes and for its word (owner, 2026-11-26, #19). Between clusters `PHB` has no other edge: barriers, completions and
program order stay inside one cluster. -/
inductive XHB (es : Execution) (l : Loc) : Event → Event → Prop where
  | po {a b : Event} :
      a ∈ es.events → b ∈ es.events → a.thread = b.thread → a.idx < b.idx → XHB es l a b
  | sw {a b x y : Event} {o g : Nat} {rel acq : Bool} {sa sb sx sy : Scope} :
      a ∈ es.events → b ∈ es.events → a.op = .arrive o g rel sa → b.op = .wait o g acq sb →
      RelPoint es l x a rel sx sx → AcqPoint es l b y acq sy sy →
      (x = a ∨ es.covers sx x.thread y.thread) → (y = b ∨ es.covers sy y.thread x.thread) →
      (es.execOnly o l = false ∨ es.region l = .tmem) → XHB es l x y
  | counter {a b x y : Event} {w k r : Nat} {rel acq : Bool} {sa sb sx sy : Scope} :
      es.CounterEdge a b → a.op.wordWrite = some (w, k, rel, true, sa) → b.op.wordRead = some (w, r, acq, sb) →
      RelPoint es l x a rel sa sx → AcqPoint es l b y acq sb sy → es.strongPair sx x sy y →
      (es.clusterOf a.thread = es.clusterOf b.thread ∨ es.Concerns l a b) → XHB es l x y
  | observe {a b : Event} : a ∈ es.events → b ∈ es.events →
      (a.op = .done ∧ b.op = .observe a.thread false ∨ a.op = .doneRead ∧ b.op = .observe a.thread true) →
      XHB es l a b
  | carry {x y b : Event} : XSyncEdge es l x y → x.thread ≠ y.thread → es.IssuedAfter y b → XHB es l x b
  | fenced {f b : Event} : es.FencedIssue l f b → XHB es l f b
  | trans {a b c : Event} : XHB es l a b → XHB es l b c → XHB es l a c

theorem XSyncEdge.toP {es : Execution} {l : Loc} {x y : Event} : XSyncEdge es l x y → PSyncEdge es l x y
  | .sw ha hb hoa hob hx hy hcx hcy he => .sw ha hb hoa hob hx hy hcx hcy he
  | .counter hce hw hr hx hy hs _ => .counter hce hw hr hx hy hs
  | .observe ha hb h => .observe ha hb h

theorem XHB.toPHB {es : Execution} {l : Loc} {a b : Event} (h : XHB es l a b) : PHB es l a b := by
  induction h with
  | po ha hb ht hi => exact .po ha hb ht hi
  | sw ha hb hoa hob hx hy hcx hcy he => exact .sw ha hb hoa hob hx hy hcx hcy he
  | counter hce hw hr hx hy hs _ => exact .counter hce hw hr hx hy hs
  | observe ha hb h => exact .observe ha hb h
  | carry e ht hb => exact .carry e.toP ht hb
  | fenced h => exact .fenced h
  | trans _ _ ih1 ih2 => exact .trans ih1 ih2

/-- `Before` through `XHB`. -/
def BeforeX (es : Execution) (l : Loc) (x b : Event) : Prop :=
  XHB es l x b ∨ ∃ i ∈ es.events, i.op = .issue b.thread ∧ (x = i ∨ XHB es l x i)

theorem BeforeX.toP {es : Execution} {l : Loc} {x b : Event} (h : BeforeX es l x b) : BeforeP es l x b := by
  rcases h with h | ⟨i, hi, hop, rfl | hxi⟩
  · exact .inl h.toPHB
  · exact .inr ⟨x, hi, hop, .inl rfl⟩
  · exact .inr ⟨i, hi, hop, .inr hxi.toPHB⟩

/-! ### Synchronization order -/

/-- `e` returns only once something happened: a wait, a completion observation, a Counter take's successful load. -/
def Execution.Blocking (es : Execution) (e : Event) : Prop :=
  (∃ o g acq s, e.op = .wait o g acq s) ∨ (∃ o acq s, e.op = .initWait o acq s) ∨ (∃ t r, e.op = .observe t r) ∨
    ∃ w T r, es.CounterRead e w T r

/-- The barrier object (`true`) or word (`false`) an operation acts on. -/
def Op.target : Op → Option (Bool × Nat)
  | .arrive o .. | .wait o .. | .initWait o .. | .expectTx o _ => some (true, o)
  | .wordStore w .. | .wordRmw w .. | .wordLoad w .. => some (false, w)
  | _ => none

def Execution.IsAgent (es : Execution) (t : Thread) : Prop := ∃ i ∈ es.events, i.op = .issue t

/-- A release: an arrive that releases (a CTA barrier's does), or a releasing write of a word. -/
def Op.releases : Op → Bool
  | .arrive _ _ rel _ | .wordStore _ _ rel _ _ | .wordRmw _ _ rel _ _ _ _ => rel
  | _ => false

theorem Op.isAccess_of_releases {o : Op} (h : o.releases = true) : o.isAccess = false := by
  cases o <;> simp_all [Op.releases, Op.isAccess]

/-- Orders between synchronization events that hold in any timing: a thread's later operation after an earlier one
that returns only once something happened; a thread's operations on one object or word, in program order; a thread's
operation on an object or word before its later release (owner, 2026-12-02, #79 b: the release orders it for
everything the release synchronizes with); an asynchronous operation's events after its issue and in their order
(its arrives on different objects excepted: a multicast completion lands on the barrier copies in any order); a
completion before its observation. -/
inductive PhysEdge (es : Execution) : Event → Event → Prop where
  | block {a b : Event} : a ∈ es.events → b ∈ es.events → a.thread = b.thread → a.idx < b.idx → es.Blocking a →
      b.op.isAccess = false → PhysEdge es a b
  | target {a b : Event} : a ∈ es.events → b ∈ es.events → a.thread = b.thread → a.idx < b.idx →
      a.op.target.isSome → a.op.target = b.op.target → PhysEdge es a b
  | release {a b : Event} : a ∈ es.events → b ∈ es.events → a.thread = b.thread → a.idx < b.idx →
      ¬ es.IsAgent a.thread → a.op.target.isSome → b.op.releases = true → PhysEdge es a b
  | agent {a b : Event} : a ∈ es.events → b ∈ es.events → a.thread = b.thread → a.idx < b.idx →
      es.IsAgent a.thread → a.op.isAccess = false → b.op.isAccess = false →
      (∀ x y, a.op.contrib = some x → b.op.contrib = some y → x.1 = y.1) → PhysEdge es a b
  | issue {i b : Event} : i ∈ es.events → b ∈ es.events → i.op = .issue b.thread → b.op.isAccess = false →
      PhysEdge es i b
  | observe {a b : Event} : a ∈ es.events → b ∈ es.events →
      (a.op = .done ∧ b.op = .observe a.thread false ∨ a.op = .doneRead ∧ b.op = .observe a.thread true) →
      PhysEdge es a b

/-- Synchronization order, with `extra` edges: the physical orders, a generation's contributions before its waits, and
the Counter's own edge (impl-contracts M-gen's clocks, which record synchronization events only and order no
memory); a Counter edge between clusters only when `cross`. -/
inductive SBw (es : Execution) (cross : Prop) (extra : Event → Event → Prop) : Event → Event → Prop where
  | phys {a b : Event} : PhysEdge es a b → SBw es cross extra a b
  | gen {c w : Event} {o g : Nat} {acq : Bool} {s : Scope} : c ∈ es.events → w ∈ es.events →
      c.op.contrib = some (o, g) → w.op = .wait o g acq s → SBw es cross extra c w
  | counter {a b : Event} : es.CounterEdge a b → (cross ∨ es.clusterOf a.thread = es.clusterOf b.thread) →
      SBw es cross extra a b
  | extra {a b : Event} : extra a b → SBw es cross extra a b
  | trans {a b c : Event} : SBw es cross extra a b → SBw es cross extra b c → SBw es cross extra a c

theorem SBw.cross {es : Execution} {c : Prop} {ex : Event → Event → Prop} {a b : Event} (h : SBw es c ex a b) :
    SBw es True ex a b := by
  induction h with
  | phys h => exact .phys h
  | gen hc hw hco hwo => exact .gen hc hw hco hwo
  | counter h _ => exact .counter h (.inl trivial)
  | extra h => exact .extra h
  | trans _ _ ih1 ih2 => exact .trans ih1 ih2

/-- Synchronization order: generations are a cluster's business, so a Counter edge between clusters is left out
(owner, 2026-11-26, #19). -/
abbrev SB (es : Execution) : Event → Event → Prop := SBw es False fun _ _ => False

/-- Lanes of one warp that stay together: a lane's later step comes after the return of a blocking operation another
lane ran at an earlier step the first lane took part in (sibling paths of a branch are not ordered). PTX does not promise it (independent thread scheduling); the engine runs warps this way. -/
def Execution.ConvEdge (es : Execution) (a b : Event) : Prop :=
  a ∈ es.events ∧ b ∈ es.events ∧ es.warpOf a.thread = es.warpOf b.thread ∧ es.Blocking a ∧ es.step a < es.step b ∧
    b.op.isAccess = false ∧ es.active b.thread (es.step a) = true ∧ ¬ es.IsAgent a.thread ∧ ¬ es.IsAgent b.thread

/-- Synchronization order when the lanes of each warp stay together. -/
abbrev SBc (es : Execution) : Event → Event → Prop := SBw es False es.ConvEdge

end MkSpec
