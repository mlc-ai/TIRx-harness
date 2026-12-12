import MkSpec.Spec.View

/-!
The discipline D: the one-hop handoff rules.

Each rule looks at one instance only, or at one give and the take it feeds. The means is a ledger (`Ledger`): each
byte's permission is split into numbered shares, and each share is held by one instance at any time, so its route is a
line: start -> instance A -> handoff -> instance B -> ... Two conflicting accesses always have a share in common (a
write collects every share; for reads and atomics see `Ledger.adders`), so they lie on the same line of some share, one
before the other. Each hop's order is carried by completions: my access reaches my completion, the previous hold's
completion reaches mine, and mine happens before the next hold's take; chained, the earlier access is before the later
one (proof in `Proof/OneHop.lean`).
-/

namespace MkSpec

/-- In the earlier D, permission `p` allows the plain access `m`. It has only R and W: an instance holding ADD or
APPEND makes no plain access. -/
def Perm.allows : Perm → Mode → Prop
  | .write, _ => True
  | .read, m => m = .read
  | .add, _ | .append, _ => False

/-- What an instance does to a byte (not a declared synchronization word). -/
inductive Use where
  | read
  | write
  /-- Read-modify-write (`atom`, `red`, or the add a TMA or bulk-copy reduce applies to an element). -/
  | atomic
  deriving DecidableEq, Repr

def Mode.use : Mode → Use
  | .read => .read
  | .write => .write

/-- Permission `p` allows `m`. -/
def Perm.permits : Perm → Use → Prop
  | .write, _ => True
  | .read, m => m = .read
  | .add, m => m = .atomic
  | .append, m => m = .write ∨ m = .atomic

/-- What an event does to which bytes. A strong load is a read, a strong store a write, a read-modify-write an
atomic. -/
def Op.use : Op → Option (Use × List Loc)
  | .access m ls => some (m.use, ls)
  | .wordLoad w _ _ _ n => some (.read, List.range' w n)
  | .wordStore w _ _ _ n => some (.write, List.range' w n)
  | .wordRmw w _ _ _ _ n _ => some (.atomic, List.range' w n)
  | _ => none

/-- Instance `i` does `m` to `l`, and `l` is not a declared synchronization word (rules 16 and 18 cover those). -/
def UseOf (es : Execution) (i : Inst) (m : Use) (l : Loc) (a : Event) : Prop :=
  a ∈ es.events ∧ a.inst = some i ∧ ∃ locs, a.op.use = some (m, locs) ∧ l ∈ locs ∧ wordAt es.words l = none

def AccessOf (es : Execution) (i : Inst) (m : Mode) (l : Loc) (a : Event) : Prop :=
  a ∈ es.events ∧ a.inst = some i ∧ ∃ locs, a.op = .access m locs ∧ l ∈ locs

def TakeOf (es : Execution) (i : Inst) (p : Perm) (l : Loc) (t : Event) : Prop :=
  t ∈ es.events ∧ t.inst = some i ∧ ∃ h owns, t.op = .take h owns ∧ (p, l) ∈ owns

def GiveOf (es : Execution) (i : Inst) (h : Handoff) (l : Loc) (g : Event) : Prop :=
  g ∈ es.events ∧ g.inst = some i ∧ ∃ owns p, g.op = .give h owns ∧ (p, l) ∈ owns

/-- `h` has an init give of byte `l`. -/
def Execution.InitGive (es : Execution) (h : Handoff) (l : Loc) : Prop :=
  ∃ owns p, (h, owns) ∈ es.initGives ∧ (p, l) ∈ owns

/-- An order on each byte that the discipline is stated over: `XHB` (`OneHop`), or any transitive order inside `PHB`
(what it orders, every timing orders). -/
abbrev Order := Loc → Event → Event → Prop

/-- `Before` through `R`. -/
def BeforeR (es : Execution) (R : Order) (l : Loc) (x b : Event) : Prop :=
  R l x b ∨ ∃ i ∈ es.events, i.op = .issue b.thread ∧ (x = i ∨ R l x i)

/-- `OrderedAt` through `R`, with the proxy fence executed in `a`'s group (its instance, or outside every
instance). -/
def OrderedInR (es : Execution) (R : Order) (l : Loc) (a b : Event) : Prop :=
  BeforeR es R l a b ∧ ∀ k, es.kind a l = some k → es.needsFence k b l →
    ∃ f ∈ es.events, f.inst = a.inst ∧ FenceFor es f k l ∧ BeforeR es R l a f ∧ BeforeR es R l f b

/-! ### The ledger -/

/-- Where a share comes from (what a take takes from) or goes to (what a give gives to). -/
inductive Source where
  /-- Held from the start: bytes at the launch's start, or bytes a `completion="init"` give outside the tasks declares. -/
  | fresh
  /-- Handoff `h` of a link. -/
  | link (h : Handoff)
  /-- Returned to the launch by instance `i` after its `k`-th hold. The launch's handoff number does not say who
  returned it, so the returner is recorded here. -/
  | back (i : Inst) (k : Nat)
  deriving DecidableEq, Repr

/-- A hold: (instance, which time it holds this byte). Counted from 0; taking the byte back after giving it adds one. -/
abbrev Hold := Inst × Nat

/-- Where what hold `w` gives to handoff `h` goes. -/
def Execution.dest (es : Execution) (w : Hold) (h : Handoff) : Source :=
  if es.launchHandoff h then .back w.1 w.2 else .link h

/-- The ledger: filled in by the checker (or a Z3 query), not written by the program. -/
structure Ledger where
  /-- Byte `l`'s permission as a table of `shares l` columns and `adders l` rows, one share per cell; share `s` is in
  column `s / adders l`, row `s % adders l`. R takes a whole column, ADD a whole row, W the whole table: several
  instances can each take a column and read at once, or each a row and add at once; a column and a row always share a
  cell, so R and ADD cannot be held at once. A byte without ADD has one row, and a column is one share. -/
  shares : Loc → Nat
  adders : Loc → Nat := fun _ => 1
  /-- When several instances may apply atomics to byte `l` at once (`adders l ≠ 1`): whether those atomics are in the
  async proxy, and which bytes they act on. -/
  atom : Loc → Bool × List Loc := fun l => (false, [l])
  /-- Which of its instance's holds of byte `l` an event (take, give, access) belongs to. -/
  turn : Event → Loc → Nat
  /-- Share `s` of byte `l`: this take takes it, this give gives it, or this access is charged to it (which other
  shares are charged with it: `Ledger.On`). -/
  carries : Event → Loc → Nat → Prop
  /-- Where this take's share comes from. -/
  src : Event → Loc → Nat → Source
  /-- The completion of hold `w` on share `s` of byte `l`: events such that every access of `w` and of its predecessors
  charged to this share is one of them or happens before one of them. Usually the give of this share. -/
  close : Hold → Loc → Nat → Event → Prop
  /-- Byte `l` given to this destination still owes a proxy fence: a predecessor made an access of kind `κ` to it and
  did not fence before giving. -/
  dirty : Source → Loc → Kind → Prop

namespace Ledger

variable (L : Ledger) (es : Execution)

/-- The number of shares of byte `l`. -/
def count (l : Loc) : Nat := L.shares l * L.adders l

/-- An access to `l` during hold `w`. -/
def Access (w : Hold) (m : Use) (l : Loc) (a : Event) : Prop := UseOf es w.1 m l a ∧ L.turn a l = w.2

/-- A take of `l` by hold `w`. -/
def Take (w : Hold) (p : Perm) (l : Loc) (t : Event) : Prop := TakeOf es w.1 p l t ∧ L.turn t l = w.2

/-- A give of `l` to handoff `h` by hold `w`. -/
def Give (w : Hold) (h : Handoff) (l : Loc) (g : Event) : Prop := GiveOf es w.1 h l g ∧ L.turn g l = w.2

/-- The shares held together to do `m`: a column for a read, a row for an atomic, all for a write. -/
def Mate (l : Loc) (s s' : Nat) : Use → Prop
  | .read => s / L.adders l = s' / L.adders l
  | .atomic => s % L.adders l = s' % L.adders l
  | .write => True

/-- Access `a` doing `m` to `l` is charged to share `s`: a write to every share; a read or an atomic to every share in
the column or row of the share the ledger records. -/
def On (m : Use) (l : Loc) (a : Event) (s : Nat) : Prop := m = .write ∨ ∃ s0, L.carries a l s0 ∧ L.Mate l s0 s m

/-- A take of hold `w` took share `s` of byte `l`. -/
def Holds (w : Hold) (l : Loc) (s : Nat) : Prop := ∃ p t, L.Take es w p l t ∧ L.carries t l s

/-- Hold `w` gave share `s` of `l` to destination `d`. -/
def Passes (w : Hold) (l : Loc) (s : Nat) (d : Source) : Prop :=
  ∃ h g, L.Give es w h l g ∧ L.carries g l s ∧ d = es.dest w h

/-- `x` happens before some give of share `s` of `l` by hold `w`. -/
def BeforeGive (R : Order) (w : Hold) (l : Loc) (s : Nat) (x : Event) : Prop :=
  ∃ h g, L.Give es w h l g ∧ L.carries g l s ∧ R l x g

/-- `x` reaches the completion of hold `w` on share `s`: `x` is one of its events or happens before one. -/
def Closed (R : Order) (w : Hold) (l : Loc) (s : Nat) (x : Event) : Prop := ∃ c, L.close w l s c ∧ (x = c ∨ R l x c)

end Ledger

/-! ### The rules -/

/-- The rules' names; their content is `Rule.Holds`. -/
inductive Rule where
  -- one instance
  | covered | released | held | once | someShare | whole
  -- one give and the take it feeds
  | fedLink | fedLaunch | noFork | close | relay
  -- proxy fence
  | fenceOut | fenceOn | fenceIn
  -- beyond handoffs
  | instRaceFree | wordsApart | atomics | wordsGpu | residual
  deriving DecidableEq, Repr

/-- What each rule says, against ledger `L`. `R` is HB (`XHB`, or any transitive order inside `PHB`); `BeforeR` is
"before" (HB plus one more edge: an asynchronous operation's events come after the instruction that issued it). `w`,
`w'` and `v` are holds. -/
def Rule.Holds (es : Execution) (R : Order) (L : Ledger) : Rule → Prop
  -- One instance
  -- 1. Take before use: before each access, the hold has a take of enough permission, and the access is charged to a
  -- share it took. For APPEND, the shares held together (all for a write, a row for an atomic) are also taken before
  -- the access; other permissions are complete at the take (rule 6).
  | .covered => ∀ w m l a, L.Access es w m l a →
      ∃ p t s, p.permits m ∧ L.Take es w p l t ∧ L.carries t l s ∧ L.carries a l s ∧ BeforeR es R l t a ∧
        (p ≠ .append ∨ ∀ s' < L.count l, L.Mate l s s' m → ∃ q u, L.Take es w q l u ∧ L.carries u l s' ∧ BeforeR es R l u a)
  -- 2. Use before give: an access charged to a share that is given on is ordered before some give of it and reaches
  -- that share's completion.
  | .released => ∀ w m l a s d, L.Access es w m l a → L.On m l a s → L.Passes es w l s d →
      L.BeforeGive es R w l s a ∧ L.Closed R w l s a
  -- 3. Give only what is held (rule a): a give gives at least one share (APPEND may give none: it says "this holds what
  -- I wrote", not which); every share given was taken by the hold before the give.
  | .held => ∀ w h l g, L.Give es w h l g → ((∃ s, L.carries g l s) ∨ ∃ owns, g.op = .give h owns ∧ (.append, l) ∈ owns) ∧
      ∀ s, L.carries g l s → ∃ p t, L.Take es w p l t ∧ L.carries t l s ∧ BeforeR es R l t g
  -- 4. A share goes to one destination: a handoff of a link, or the launch. (A hold with several shares may give each
  -- to its own.)
  | .once => ∀ w l s d d', L.Passes es w l s d → L.Passes es w l s d' → d = d'
  -- 5. Every take takes at least one share (APPEND may take none), every share number in range.
  | .someShare => ∀ w p l t, L.Take es w p l t → ((∃ s, L.carries t l s) ∨ p = .append) ∧
      ∀ s, L.carries t l s → s < L.count l
  -- 6. Complete at the take (the second half of rule b): W takes every share, R a whole column, ADD a whole row; each
  -- share is taken by this take or by an earlier take of the hold. Not APPEND: it is complete only at the access
  -- (rule 1).
  | .whole => ∀ w p m l t s s', L.Take es w p l t → p ≠ .append → p.permits m → L.carries t l s → s' < L.count l →
      L.Mate l s s' m → ∃ q t', L.Take es w q l t' ∧ L.carries t' l s' ∧ (t' = t ∨ R l t' t)
  -- One give and the take it feeds
  -- 7. From a link (the first half of rule b): declared by an init give, or given on the same handoff by a give that
  -- happens before the take.
  | .fedLink => ∀ w p l t h owns s, L.Take es w p l t → t.op = .take h owns → es.launchHandoff h = false →
      L.carries t l s →
      (L.src t l s = .fresh ∧ es.InitGive h l) ∨
      (L.src t l s = .link h ∧ ∃ w' g, L.Give es w' h l g ∧ L.carries g l s ∧ R l g t)
  -- 8. From the launch (rule c): never taken, or returned by some hold `w'`, with the taking thread one of the threads
  -- that returned it.
  | .fedLaunch => ∀ w p l t h owns s, L.Take es w p l t → t.op = .take h owns → es.launchHandoff h = true →
      L.carries t l s →
      L.src t l s = .fresh ∨
      ∃ w' h' g, L.src t l s = .back w'.1 w'.2 ∧ L.Give es w' h' l g ∧ L.carries g l s ∧
        es.launchHandoff h' = true ∧ g.thread = t.thread ∧ R l g t
  -- 9. No fork (conservation): a share from one source is taken by one hold only; a hold's share has one source.
  | .noFork => ∀ w w' p p' l t t' s, L.Take es w p l t → L.Take es w' p' l t' → L.carries t l s → L.carries t' l s →
      (L.src t l s = L.src t' l s ↔ w = w')
  -- 10. Complete before the next take: for a share `w` gives, every completion happens before every take of it.
  | .close => ∀ w w' p l t s c, L.Take es w' p l t → L.carries t l s → L.Passes es w l s (L.src t l s) →
      L.close w l s c → R l c t
  -- 11. The previous completion before mine: if `w` takes a share from `v` and gives it on, every completion of `v`
  -- reaches the completion of `w`.
  | .relay => ∀ v w p l u s d c, L.Take es w p l u → L.carries u l s → L.Passes es v l s (L.src u l s) →
      L.Passes es w l s d → L.close v l s c → L.Closed R w l s c
  -- Proxy fences: only those the two accessing instances make themselves count
  -- 12. The giving side: for an access charged to a share that is given on, the hold fences after the access and
  -- before that share's give (reaching the completion too); otherwise the destination owes the fence.
  | .fenceOut => ∀ w m l a s d κ, L.Access es w m l a → L.On m l a s → L.Passes es w l s d → es.kind a l = some κ →
      (∃ f ∈ es.events, f.inst = some w.1 ∧ FenceFor es f κ l ∧ R l a f ∧ L.BeforeGive es R w l s f ∧ L.Closed R w l s f) ∨
        L.dirty d l κ
  -- 13. An owed fence travels with the share: owed at the take, still owed at the give (a fence by an instance in
  -- between does not count).
  | .fenceOn => ∀ w p l t s κ d, L.Take es w p l t → L.carries t l s → L.dirty (L.src t l s) l κ →
      L.Passes es w l s d → L.dirty d l κ
  -- 14. The receiving side: if the share owes a fence at the take and its own access needs it, the hold fences after
  -- the take and before the access.
  | .fenceIn => ∀ w m l b κ p t s, L.Access es w m l b → es.needsFence κ b l → L.Take es w p l t →
      L.carries t l s → L.dirty (L.src t l s) l κ → ∃ q u, L.Take es w q l u ∧ L.carries u l s ∧
      ∃ f ∈ es.events, f.inst = some w.1 ∧ FenceFor es f κ l ∧ R l u f ∧ BeforeR es R l f b
  -- Beyond handoffs
  -- 15. No race inside an instance: conflicting events of different threads of one instance (and outside the tasks)
  -- are ordered, with the proxy fences they need in the same group.
  | .instRaceFree => ∀ a ∈ es.events, ∀ b ∈ es.events, a.inst = b.inst → a.thread ≠ b.thread →
      ∀ l, ConflictAt es a b l → OrderedInR es R l a b ∨ OrderedInR es R l b a
  -- 16. Plain accesses do not touch declared synchronization words.
  | .wordsApart => ∀ a ∈ es.events, ∀ m locs, a.op = .access m locs → ∀ l ∈ locs, wordAt es.words l = none
  -- 17. On a byte several instances may apply atomics to at once (more than one row), the instances' atomics are all
  -- gpu scope, in the same proxy, on the same bytes (so any two are morally strong).
  | .atomics => ∀ w l a, L.Access es w .atomic l a → L.adders l = 1 ∨
      (a.op.wordScope = some .gpu ∧ L.atom l = (es.async a, a.op.wordLocs))
  -- 18. Atomics on declared synchronization words are gpu scope and act on exactly the whole word (so any two are
  -- morally strong).
  | .wordsGpu => ∀ a ∈ es.events, ∀ l ∈ a.op.wordLocs, ∀ p, wordAt es.words l = some p →
      a.op.wordScope = some .gpu ∧ a.op.wordLocs = List.range' p.1 p.2
  -- 19. An access outside the tasks to a byte some take names: both only read, or it is a TMEM deallocation, which acts
  -- as a last take: the share is last given by hold `w'`, nobody takes it again, and every completion of `w'` happens
  -- before it.
  | .residual => ∀ a ∈ es.events, a.inst = none → ∀ l, (l ∈ a.op.reads ∨ l ∈ a.op.writes) →
      ∀ w p t, L.Take es w p l t → (l ∉ a.op.writes ∧ p = .read) ∨
        (es.region l = .tmem ∧ a.op.isAccess = true ∧ ∀ s, L.carries t l s →
          ∃ w' d, L.Passes es w' l s d ∧ (∀ v q u, L.Take es v q l u → L.carries u l s → L.src u l s ≠ d) ∧
            ∀ c, L.close w' l s c → R l c a)

/-- Ledger `L` satisfies every rule. -/
def OneHopWith (es : Execution) (R : Order) (L : Ledger) : Prop := ∀ r : Rule, r.Holds es R L

/-- The discipline D: some ledger satisfies every rule. D, with the protocols (`ProtocolOK`), `GenOrderC` and
`CounterFixed`, gives no error in any timing (`correct_of_oneHop`). -/
def OneHop (es : Execution) : Prop := ∃ L, OneHopWith es (XHB es) L

end MkSpec
