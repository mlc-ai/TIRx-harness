import MkSpec.Spec.Execution

namespace MkSpec

def Op.reads : Op → List Loc
  | .access .read ls => ls
  | .wordRmw w _ _ _ _ n _ | .wordLoad w _ _ _ n => List.range' w n
  | _ => []

def Op.writes : Op → List Loc
  | .access .write ls => ls
  | .wordStore w _ _ _ n | .wordRmw w _ _ _ _ n _ => List.range' w n
  | _ => []

/-- Strong operations do not race with each other. -/
def Op.strong : Op → Bool
  | .wordStore .. | .wordRmw .. | .wordLoad .. => true
  | _ => false

/-- The scope of a strong operation. -/
def Op.wordScope : Op → Option Scope
  | .wordStore _ _ _ s _ | .wordRmw _ _ _ _ s _ _ | .wordLoad _ _ _ s _ => some s
  | _ => none

/-- Two strong operations, each one's scope holding the other's thread, on exactly the same bytes (PTX 8.7). -/
def Execution.morallyStrong (es : Execution) (a b : Event) : Prop :=
  ∃ sa sb, a.op.wordScope = some sa ∧ b.op.wordScope = some sb ∧ es.strongWith sa a sb b

/-- On byte `l`, one of the two writes and the other reads or writes, and they are not two morally strong strong
operations (PTX 8.7.1: those do not race). -/
def ConflictAt (es : Execution) (a b : Event) (l : Loc) : Prop :=
  ¬ es.morallyStrong a b ∧
    (l ∈ a.op.writes ∧ (l ∈ b.op.reads ∨ l ∈ b.op.writes) ∨ l ∈ b.op.writes ∧ l ∈ a.op.reads)

def Conflict (es : Execution) (a b : Event) : Prop := ∃ l, ConflictAt es a b l

/-- The access kinds a proxy fence may have to cover. An async read needs none: before a generic write it is
exempt (owner, 2026-11-23), and with any other access it is in one proxy or does not conflict. -/
inductive Kind where
  | genericRead
  | genericWrite
  | asyncWrite
  deriving DecidableEq, Repr

def Execution.async (es : Execution) (e : Event) : Bool := es.asyncAgents.contains e.thread

/-- The kind of access `a` makes to byte `l`, if a fence may have to cover it. -/
def Execution.kind (es : Execution) (a : Event) (l : Loc) : Option Kind :=
  if es.async a then (if l ∈ a.op.writes then some .asyncWrite else none)
  else if l ∈ a.op.writes then some .genericWrite
  else if l ∈ a.op.reads then some .genericRead
  else none

/-- An access of kind `k` before `b`'s access to `l` needs a proxy fence between them. Tensor Memory is in no proxy
(PTX assigns it none; its order across threads is the tcgen05 fences'), so it never needs one. -/
def Execution.needsFence (es : Execution) (k : Kind) (b : Event) (l : Loc) : Prop :=
  es.region l ≠ .tmem ∧ match k with
  | .genericRead => es.async b = true ∧ l ∈ b.op.writes
  | .genericWrite => es.async b = true ∧ (l ∈ b.op.reads ∨ l ∈ b.op.writes)
  | .asyncWrite => es.async b = false ∧ (l ∈ b.op.reads ∨ l ∈ b.op.writes)

/-- `f` is a proxy fence in the direction an access of kind `k` needs, ordering byte `l`. -/
def FenceFor (es : Execution) (f : Event) (k : Kind) (l : Loc) : Prop :=
  ∃ g2a sp, f.op = .proxyFence g2a sp ∧ (k = .asyncWrite ∨ g2a = true) ∧ es.fenceCovers sp f.thread l = true

/-- On byte `l`, `a` comes before `b`, and if they meet across proxies, a proxy fence of the needed direction lies
between them. -/
def OrderedAt (es : Execution) (l : Loc) (a b : Event) : Prop :=
  Before es l a b ∧ ∀ k, es.kind a l = some k → es.needsFence k b l →
    ∃ f ∈ es.events, FenceFor es f k l ∧ Before es l a f ∧ Before es l f b

def RaceFree (es : Execution) : Prop :=
  ∀ a ∈ es.events, ∀ b ∈ es.events, a.thread ≠ b.thread →
    ∀ l, ConflictAt es a b l → OrderedAt es l a b ∨ OrderedAt es l b a

end MkSpec
