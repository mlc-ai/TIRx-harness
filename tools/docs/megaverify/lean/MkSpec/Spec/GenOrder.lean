import MkSpec.Spec.Order

/-! When a generation closes, and the generations the program fixes (`GenOrder`). -/

namespace MkSpec

/-! ### Timing -/

/-- The bytes a contribution expects (an `expect_tx`, alone or with an arrival) and completes (a transaction
completion). -/
def Execution.expected (es : Execution) (c : Event) : Nat :=
  match c.op with
  | .expectTx .. => es.txBytes c
  | .arrive .. => if es.txAgents.contains c.thread then 0 else es.txBytes c
  | _ => 0

def Execution.completed (es : Execution) (c : Event) : Nat :=
  match c.op with
  | .arrive .. => if es.txAgents.contains c.thread then es.txBytes c else 0
  | _ => 0

/-- Contributions `cs` close generation `g` of `o`: its count of arrivals, and as many bytes completed as expected. -/
def Execution.Closes (es : Execution) (o : Obj) (g : Nat) (cs : List Event) : Prop :=
  (cs.map es.weight).sum = es.count o g ∧ (cs.map es.expected).sum = (cs.map es.completed).sum

def Execution.Closed (es : Execution) (o : Obj) (g : Nat) : Prop := es.Closes o g (es.contribs o g)

/-- Generation `g` of `o` closed before time `t`. -/
def Execution.ClosedBefore (es : Execution) (τ : Event → Nat) (o : Obj) (g t : Nat) : Prop :=
  es.Closed o g ∧ ∀ c ∈ es.contribs o g, τ c < t

/-- The writes of word `w`. -/
def Execution.writesOf (es : Execution) (w : Loc) : List Event :=
  es.events.filter fun e => match e.op.wordWrite with
    | some (w', _, _, _, _) => w' == w
    | none => false

/-! ### Generations fixed by the program -/

/-- The phase an `initWait` or a wait observes, plus one: the generation that must not close before it returns. -/
def Op.nextGen : Op → Option (Obj × Nat)
  | .wait o g .. => some (o, g + 1)
  | .initWait o .. => some (o, 0)
  | _ => none

/-- Barrier generations fixed by the program (impl-contracts M-gen, M-pos), so that no timing groups contributions
or waits differently; `sb` is the synchronization order the conditions use. -/
structure GenOrderWith (es : Execution) (sb : Event → Event → Prop) : Prop where
  /-- M-gen: a contribution to generation g+1 follows a wait that observed generation g. -/
  join : ∀ c ∈ es.events, ∀ o g, c.op.contrib = some (o, g + 1) →
    ∃ w ∈ es.events, (∃ acq s, w.op = .wait o g acq s) ∧ sb w c
  /-- M-pos: a parity wait for generation g+1 is issued after a wait that observed generation g. -/
  issued : ∀ w ∈ es.events, ∀ o g acq s, w.op = .wait o (g + 1) acq s → es.ownPhase w = false →
    ∃ v ∈ es.events, (∃ acq' s', v.op = .wait o g acq' s') ∧
      ∃ p ∈ es.events, p.thread = w.thread ∧ p.idx < w.idx ∧ (v = p ∨ sb v p)
  /-- A parity wait returns before the generation after the one it observes can close: if that generation closes,
  one of its contributions follows the wait. -/
  notOvertaken : ∀ w ∈ es.events, es.ownPhase w = false → ∀ o n, w.op.nextGen = some (o, n) → es.Closed o n →
    ∃ c ∈ es.events, c.op.contrib = some (o, n) ∧ sb w c
  /-- An `expect_tx` is, or comes before, an arrival of its generation, so the generation cannot close without it;
  required only of a generation whose arrivals reach its count (one that never gets them never closes). -/
  expectFirst : ∀ c ∈ es.events, ∀ o g, c.op.contrib = some (o, g) → 0 < es.expected c →
    ((es.contribs o g).map es.weight).sum = es.count o g →
    ∃ a ∈ es.events, a.op.contrib = some (o, g) ∧ es.counted a = true ∧ (a = c ∨ sb c a)
  /-- No transaction overflow. Every contribution counts: an arrive at least one arrival (or, a transaction
  completion, at least one byte), an `expect_tx` at least one byte. -/
  noOverflow : ∀ o g, ((es.contribs o g).map es.completed).sum ≤ ((es.contribs o g).map es.expected).sum
  positive : ∀ c ∈ es.events, ∀ o g, c.op.contrib = some (o, g) →
    (es.counted c = true → 0 < es.weight c) ∧ (es.counted c = false → 0 < es.expected c + es.completed c)

/-- The generation order, through the synchronization order. -/
abbrev GenOrder (es : Execution) : Prop := GenOrderWith es (SB es)

/-- The generation order when the lanes of each warp stay together. -/
abbrev GenOrderC (es : Execution) : Prop := GenOrderWith es (SBc es)

theorem GenOrderWith.mono {es : Execution} {s1 s2 : Event → Event → Prop} (h : ∀ a b, s1 a b → s2 a b)
    (g : GenOrderWith es s1) : GenOrderWith es s2 where
  join c hc o g' hco := let ⟨w, hw, hwo, hs⟩ := g.join c hc o g' hco; ⟨w, hw, hwo, h _ _ hs⟩
  issued w hw o g' acq s hop hown :=
    let ⟨v, hv, hvo, p, hp, hpt, hpi, hvp⟩ := g.issued w hw o g' acq s hop hown
    ⟨v, hv, hvo, p, hp, hpt, hpi, hvp.imp id (h _ _)⟩
  notOvertaken w hw hown o n hng hcl := let ⟨c, hc, hco, hs⟩ := g.notOvertaken w hw hown o n hng hcl; ⟨c, hc, hco, h _ _ hs⟩
  expectFirst c hc o g' hco hp hcount :=
    let ⟨a, ha, hao, hac, hca⟩ := g.expectFirst c hc o g' hco hp hcount; ⟨a, ha, hao, hac, hca.imp id (h _ _)⟩
  noOverflow := g.noOverflow
  positive := g.positive

end MkSpec
