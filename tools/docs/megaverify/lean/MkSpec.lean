import MkSpec.Design.ShareLedger
import MkSpec.Proof.Correct
import MkSpec.Proof.OneHop

/-!
The headline theorems:

- `correct_of_oneHop`: a ledger that satisfies every one-hop rule (`Spec/OneHop.lean`), over a transitive order inside
  `PHB`, leaves no error in any timing whose lanes stay together, given the protocol and the Counter positions and
  barrier generations the program fixes; and none in any timing at all when the generation order lies inside `SB`.
- `correct_of_shares`: the same from the checker's run-time share ledger (`Design/ShareLedger.lean`, `Shares.Accepts.oneHop`)
  and the conditions that ledger does not check (`Shares.Unchecked`).
- `correct_of_orderly`: the step both go through.

The three theorems and everything under `MkSpec/` come from a larger development; only their comments were
edited (translated, and internal references removed).
-/

namespace MkSpec


/-- A consistent execution whose conflicts are ordered, whose protocol holds, whose Counter positions are fixed over an
order inside `PHB` and whose generations are fixed over a synchronization order inside `SBc`, has no error in any timing
whose lanes stay together; with the order inside `SB`, in any timing at all. -/
theorem correct_of_orderly {es : Execution} (wf : IsExecution es) (hcons : Consistent es) (d : Orderly es)
    (hp : ProtocolOK es) {R' : Order} (hsub' : ∀ l a b, R' l a b → PHB es l a b) (hc : CounterFixedWith es R')
    {sb : Event → Event → Prop} (hsb : ∀ a b, sb a b → SBc es a b) (hg : GenOrderWith es sb) :
    CorrectLockstep es ∧ ((∀ a b, sb a b → SB es a b) → CorrectAll es) := by
  obtain ⟨τ, hT, hL⟩ := hcons
  refine ⟨correctUnder_ofR wf d hp hsub' hc (exOk_conv wf) (hg.mono fun _ _ h => (hsb _ _ h).cross) hT
      (fun a b hab => ?_) (fun _ _ h => h),
    fun hsb' => correctUnder_ofR wf d hp hsub' hc (exOk_none es) (hg.mono fun _ _ h => (hsb' _ _ h).cross) hT
      (fun _ _ h => h.elim) (fun _ _ _ _ _ h => h.elim)⟩
  obtain ⟨ha, hb, -⟩ := exOk_conv wf a b hab
  obtain ⟨a', ha', hsi, hlt⟩ := hL a b hab b hb (sameInstr_refl es b)
  have : a' = a := wf.unique a' ha' a ha hsi.1 hsi.2.1
  exact this ▸ hlt

/-- Main theorem; a checker establishes its premises: a ledger satisfies every one-hop rule (`R` can be any transitive
order inside `PHB`; missing some HB only reports more), the protocols are correct, and the program fixes the Counter
positions and barrier generations. Then there is no error in any timing whose lanes stay together, and, when the
generation order does not rely on lanes staying together, none in any timing at all. -/
theorem correct_of_oneHop {es : Execution} (wf : IsExecution es) (hcons : Consistent es) {R : Order}
    (htr : ∀ l a b c, R l a b → R l b c → R l a c) (hsub : ∀ l a b, R l a b → PHB es l a b) {L : Ledger}
    (D : OneHopWith es R L) (hp : ProtocolOK es) {R' : Order} (hsub' : ∀ l a b, R' l a b → PHB es l a b)
    (hc : CounterFixedWith es R') {sb : Event → Event → Prop} (hsb : ∀ a b, sb a b → SBc es a b)
    (hg : GenOrderWith es sb) : CorrectLockstep es ∧ ((∀ a b, sb a b → SB es a b) → CorrectAll es) :=
  correct_of_orderly wf hcons (let ⟨_, hT, _⟩ := hcons; D.orderly wf hT hp htr hsub) hp hsub' hc hsb hg

/-- The checker's ledger (`Design/ShareLedger.lean`): if it accepts, the conditions it does not check (`Unchecked`)
hold and the protocols are correct, there is no error. -/
theorem correct_of_shares {es : Execution} (wf : IsExecution es) (hcons : Consistent es) {R : Order}
    (htr : ∀ l a b c, R l a b → R l b c → R l a c) (hsub : ∀ l a b, R l a b → PHB es l a b) {r : Shares.Run}
    (A : Shares.Accepts es R r) (U : Shares.Unchecked es R r) (hp : ProtocolOK es) {R' : Order}
    (hsub' : ∀ l a b, R' l a b → PHB es l a b) (hc : CounterFixedWith es R') {sb : Event → Event → Prop}
    (hsb : ∀ a b, sb a b → SBc es a b) (hg : GenOrderWith es sb) :
    CorrectLockstep es ∧ ((∀ a b, sb a b → SB es a b) → CorrectAll es) :=
  correct_of_oneHop wf hcons htr hsub (A.oneHop U htr) hp hsub' hc hsb hg

end MkSpec
