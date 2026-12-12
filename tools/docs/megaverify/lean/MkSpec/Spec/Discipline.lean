import MkSpec.Spec.OldDiscipline

/-!
What a rule set must accept (`Complete`): executions that keep the discipline (`OneHop`, and the one before it,
`Disciplined`), keep the protocol, and whose generations and Counter positions the program fixes. It may accept more.
Stated only over what the views show, or no local rule set could be both sound and complete; and only over orders every
timing has (`XHB`, `SB`).
-/

namespace MkSpec

/-- The Counter's order fixed by the program: C-round and C-reset-order through edges every timing has (a take is
issued after a reset that precedes it, not merely ordered after it through the give it reads), and positive weights
(C-count). -/
structure CounterFixedWith (es : Execution) (R : Order) : Prop where
  round : ∀ e1 e2 w T1 T2 c1 c2, es.CounterGive e1 w T1 c1 → es.CounterGive e2 w T2 c2 → T1 < T2 →
    es.SameSegment w c1 c2 → R w e1 e2
  resetGive : ∀ x w c, es.Reset x w c → ∀ e T c', es.CounterGive e w T c' → R w x e ∨ R w e x
  resetTake : ∀ x w c, es.Reset x w c → ∀ e T r, es.CounterRead e w T r → R w e x ∨
    ∃ p ∈ es.events, p.thread = e.thread ∧ p.idx < e.idx ∧ p.op.isAccess = false ∧ (p = x ∨ R w x p)
  positive : ∀ e w T c, es.CounterGive e w T c → 0 < es.addend e

/-- The Counter's order over `XHB`: between clusters, through the word's own edges. -/
abbrev CounterFixed (es : Execution) : Prop := CounterFixedWith es (XHB es)

theorem CounterFixedWith.mono {es : Execution} {R R' : Order} (hsub : ∀ l a b, R l a b → R' l a b)
    (h : CounterFixedWith es R) : CounterFixedWith es R' where
  round e1 e2 w T1 T2 c1 c2 h1 h2 hT hs := hsub _ _ _ (h.round e1 e2 w T1 T2 c1 c2 h1 h2 hT hs)
  resetGive x w c hx e T c' he := (h.resetGive x w c hx e T c' he).imp (hsub _ _ _) (hsub _ _ _)
  resetTake x w c hx e T r he := (h.resetTake x w c hx e T r he).imp (hsub _ _ _) fun ⟨p, hp, ht, hi, ha, hxp⟩ =>
    ⟨p, hp, ht, hi, ha, hxp.imp id (hsub _ _ _)⟩
  positive := h.positive

theorem CounterFixedWith.toPHB {es : Execution} (h : CounterFixed es) : CounterFixedWith es (PHB es) :=
  h.mono fun _ _ _ h => h.toPHB

/-- A sense-reversing round adds 2^31 in all: its gives add 1 each but one, which adds the rest (`flip=`). -/
def senseRound : Int := 2147483648

/-- Bit 31 of a count's 32-bit word (a count is never negative). -/
def senseBit (v : Int) : Bool := v / senseRound % 2 == 1

/-- A sense take's poll returns once bit 31 of the word differs from bit 31 of what its give returned. -/
def SenseTest (v old : Int) : Prop := senseBit v ≠ senseBit old

/-- `g` is thread `e.thread`'s last read-modify-write of a sense word before `e`. A sense take compares with what it
read: the contract keeps that value in one register of the thread, which every sense give writes; the program does not
pass it. -/
def Execution.LastSenseRmw (es : Execution) (e g : Event) : Prop :=
  g ∈ es.events ∧ g.thread = e.thread ∧ g.idx < e.idx ∧
    (∃ w c rel acq s n ret, g.op = .wordRmw w c rel acq s n ret ∧ es.senseWord w = true) ∧
    ∀ g' ∈ es.events, g'.thread = e.thread → g.idx < g'.idx → g'.idx < e.idx →
      ∀ w c rel acq s n ret, g'.op = .wordRmw w c rel acq s n ret → es.senseWord w = false

/-- The sense-reversing Counter fixed by the program, so that a take's bit-31 test is its count test (the target is
the round's end, one more 2^31 past the launch value per round), in every timing: S-launch, S-count's round ends, S-take
and the next round after the take (S-round is C-round). Over an order `R` as `CounterFixedWith`. -/
structure SenseFixedWith (es : Execution) (R : Order) : Prop where
  /-- S-launch: the launch value's low 31 bits are zero, and it is the declared value (the word needs no reset). -/
  launch : ∀ e w T c, es.CounterGive e w T c → es.senseWord w = true →
    0 ≤ es.launchValue w ∧ es.launchValue w % senseRound = 0 ∧ es.declared w = some (es.launchValue w)
  /-- Each round's target is a multiple of 2^31 past the launch value (on the events of a Counter call: its gives'
  read-modify-writes and its takes' loads). -/
  targets : ∀ e w T c, (es.CounterGive e w T c ∨ es.CounterRead e w T c) → es.senseWord w = true →
    T % senseRound = 0 ∧ es.launchValue w < T
  /-- S-round: rounds follow one another: a round after the first has gives of the round before. -/
  consecutive : ∀ g w T c, es.CounterGive g w T c → es.senseWord w = true →
    T = es.launchValue w + senseRound ∨ ∃ g' c', es.CounterGive g' w (T - senseRound) c'
  /-- Every round is taken: a round with a give has a take. With the Counter position check (each take's target is
  the word's value right after its round's last give), a round adds the 2^31 between its target and the last. -/
  taken : ∀ g w T c, es.CounterGive g w T c → es.senseWord w = true → ∃ e r, es.CounterRead e w T r
  /-- A sense word is never reset. -/
  noReset : ∀ x w c, es.Reset x w c → es.senseWord w = false
  /-- S-take: what a take compares with is its thread's give to the same round (its last read-modify-write of a sense
  word is that give). -/
  take : ∀ e w T r, es.CounterRead e w T r → es.senseWord w = true →
    ∃ g c, es.LastSenseRmw e g ∧ es.CounterGive g w T c
  /-- The next round cannot complete before a take polls: there is none, or one of its gives follows the take. -/
  next : ∀ e w T r, es.CounterRead e w T r → es.senseWord w = true →
    (∀ g T' c, es.CounterGive g w T' c → T' ≤ T) ∨ ∃ g c, es.CounterGive g w (T + senseRound) c ∧ R w e g
  /-- S-count: the launch ends between rounds, so the next launch's value has its low 31 bits zero. -/
  ends : ∀ e w T c, es.CounterGive e w T c → es.senseWord w = true →
    es.valueAt w (es.writesOf w).length % senseRound = 0

abbrev SenseFixed (es : Execution) : Prop := SenseFixedWith es (XHB es)

/-- The single-writer publication Counter fixed by the program (P-writer, no reset, and for `eq` the later
publications after each take), so that it is the count protocol of its reported adds and an `eq` take's test is its
count test, in every timing. A publication's values rise (`CounterOK.positive`, P-value) and a stale launch value
satisfies no take (`CounterOK.count`, P-launch). Over an order `R` as `CounterFixedWith`. -/
structure PublicationFixedWith (es : Execution) (R : Order) : Prop where
  /-- P-writer: one thread publishes a word. -/
  writer : ∀ g g' w T T' c c', es.CounterGive g w T c → es.CounterGive g' w T' c' → es.pubWord w ≠ none →
    g.thread = g'.thread
  /-- A publication word is never reset. -/
  noReset : ∀ x w c, es.Reset x w c → es.pubWord w = none
  /-- An `eq` take finds its value before the next publication: every publication of a larger value follows the
  take. -/
  eqNext : ∀ e w T r, es.CounterRead e w T r → es.pubWord w = some true →
    ∀ g T' c, es.CounterGive g w T' c → T < T' → R w e g

abbrev PublicationFixed (es : Execution) : Prop := PublicationFixedWith es (XHB es)

/-- `a` comes before `b` in every timing whose warps keep their lanes together: `b` follows `a` in their thread, or
an event of `a`'s thread from `a` on comes before `b` in `SBc`. -/
def Execution.Earlier (es : Execution) (a b : Event) : Prop :=
  a.thread = b.thread ∧ a.idx < b.idx ∨ ∃ p ∈ es.events, p.thread = a.thread ∧ a.idx ≤ p.idx ∧ SBc es p b

/-- No self handoff (decomposition.md §1.3): no instance both gives to and
takes from one handoff, with or without bytes. On the launch, whose handoffs are related only by the bytes they name,
read in order and by bytes: an instance takes from the launch none of the bytes it gave back to the launch earlier
(taking from the launch and then giving back is its ordinary use; giving back some bytes and later taking others is
allowed). -/
def NoSelfHandoff (es : Execution) : Prop :=
  ∀ g ∈ es.events, ∀ t ∈ es.events, ∀ i h h' og ot, g.inst = some i → t.inst = some i → g.op = .give h og →
    t.op = .take h' ot →
    (es.launchHandoff h = false → h ≠ h') ∧
    (es.launchHandoff h = true → es.launchHandoff h' = true → (∃ l, (∃ p, (p, l) ∈ og) ∧ ∃ q, (q, l) ∈ ot) →
      ¬ es.Earlier g t)

/-- The executions the rules must accept: those that satisfy D (`OneHop`) and also the earlier D (`Disciplined`), with
the other premises as before. One that satisfies D alone the rules may accept or reject: D's ledger may use another
instance's accesses as a completion, and the rules do not see other instances' accesses. -/
def Complete (R : Rules) : Prop :=
  ∀ es, IsExecution es → OneHop es → Disciplined es → ProtocolOK es → GenOrderC es → CounterFixed es → NoSelfHandoff es →
    SenseFixed es → PublicationFixed es → Clean R es

def Good (R : Rules) : Prop := Sound R ∧ Complete R

end MkSpec
