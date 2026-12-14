import MkSpec.Spec.OneHop

/-!
The earlier discipline D: it compares any two instances (`separated`, `reaches`, `proxyFenced`). The current D is the
one-hop rules (`Spec/OneHop.lean`); the earlier one has a single use left: `Complete` requires the rules to accept only
executions that satisfy both (`Spec/Discipline.lean`), because the rule set already shown to be implementable was
written against the earlier D.
-/

namespace MkSpec

/-- Instance `i` gave `l` to `h`, not wholly before its take `ti`, and every participant of that give
happens-before `t`. -/
def ReleasedWith (es : Execution) (R : Order) (i : Inst) (l : Loc) (h : Handoff) (ti t : Event) : Prop :=
  (∃ g, GiveOf es i h l g ∧ ¬ R l g ti) ∧ ∀ g, GiveOf es i h l g → R l g t

abbrev Released (es : Execution) := ReleasedWith es (XHB es)

/-- Instance `i` gave `l` to `h` after its take `ti` through a give that happens before `t` (one give suffices;
`reaches` then asks each access before the gives to precede `t` through one of them). -/
def ReleasedSome (es : Execution) (R : Order) (i : Inst) (l : Loc) (h : Handoff) (ti t : Event) : Prop :=
  ∃ g, GiveOf es i h l g ∧ ¬ R l g ti ∧ R l g t
abbrev OrderedIn (es : Execution) := OrderedInR es (XHB es)

structure DisciplinedWith (es : Execution) (R : Order) : Prop where
  /-- The access follows a take of the instance that every earlier give of the byte precedes. -/
  covered : ∀ i m l a, AccessOf es i m l a → ∃ p t, p.allows m ∧ TakeOf es i p l t ∧ BeforeR es R l t a ∧
    ∀ h g, GiveOf es i h l g → BeforeR es R l g a → R l g t
  quiescent : ∀ i m l a h g, AccessOf es i m l a → GiveOf es i h l g → ¬ BeforeR es R l g a →
    ∃ g', GiveOf es i h l g' ∧ R l a g'
  separated : ∀ i j p q l ti tj, i ≠ j → TakeOf es i p l ti → TakeOf es j q l tj →
    (p = .write ∨ q = .write) → (∃ h, ReleasedSome es R i l h ti tj) ∨ (∃ h, ReleasedSome es R j l h tj ti)
  /-- Within one instance, and among the accesses outside every instance (`inst = none`), with any proxy fence
executed in the same group. -/
  instRaceFree : ∀ a ∈ es.events, ∀ b ∈ es.events, a.inst = b.inst → a.thread ≠ b.thread →
    ∀ l, ConflictAt es a b l → OrderedInR es R l a b ∨ OrderedInR es R l b a
  /-- Across instances, a proxy fence a pair of accesses needs, executed by anyone, comes between the first
  access and a give of the byte, or between that give and the second access (S5). -/
  proxyFenced : ∀ i j l a b g h q tb k, i ≠ j → a ∈ es.events → a.inst = some i → b ∈ es.events →
    b.inst = some j → es.kind a l = some k → es.needsFence k b l → GiveOf es i h l g → R l a g →
    R l g tb → TakeOf es j q l tb → BeforeR es R l tb b →
    ∃ f ∈ es.events, FenceFor es f k l ∧ (R l a f ∧ R l f g ∨ R l g f ∧ BeforeR es R l f b)
  /-- No access touches a declared synchronization word. -/
  wordsApart : ∀ a ∈ es.events, ∀ m locs, a.op = .access m locs → ∀ l ∈ locs, wordAt es.words l = none
  /-- Inside an instance, strong operations act only on declared words. -/
  strongOnWords : ∀ a ∈ es.events, a.inst ≠ none → ∀ l ∈ a.op.wordLocs, (wordAt es.words l).isSome
  /-- A strong operation on a declared word has gpu scope (as the Rust requires of Counter gives) and acts on
  exactly that word's bytes, so any two on it are morally strong. -/
  wordsGpu : ∀ a ∈ es.events, ∀ l ∈ a.op.wordLocs, ∀ p, wordAt es.words l = some p →
    a.op.wordScope = some .gpu ∧ a.op.wordLocs = List.range' p.1 p.2
  /-- An event outside every instance shares a byte with a take only if it only reads it and the take is R, or the
byte is in Tensor Memory and the event is an access after the taking instance gave it back (`tcgen05.dealloc`). -/
  residualApart : ∀ a ∈ es.events, a.inst = none → ∀ l, (l ∈ a.op.reads ∨ l ∈ a.op.writes) →
    ∀ i p t, TakeOf es i p l t → (l ∉ a.op.writes ∧ p = .read) ∨
      (es.region l = .tmem ∧ a.op.isAccess = true ∧ ∃ h, ReleasedWith es R i l h t a)
  /-- An access that a give of the byte does not precede reaches every conflicting take of the byte by another
  instance that the give happens before, through a give of the same handoff. -/
  reaches : ∀ i m l a h g j q t, AccessOf es i m l a → GiveOf es i h l g → ¬ BeforeR es R l g a → TakeOf es j q l t →
    j ≠ i → (m = .write ∨ q = .write) → R l g t → ∃ g', GiveOf es i h l g' ∧ R l a g' ∧ R l g' t

/-- The discipline, over `XHB`: inside a cluster every edge every timing has, between clusters only a Counter
handoff's own edges for the bytes it passes. -/
abbrev Disciplined (es : Execution) : Prop := DisciplinedWith es (XHB es)

end MkSpec
