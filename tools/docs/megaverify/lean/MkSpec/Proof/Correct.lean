import MkSpec.Spec.Verdict
import MkSpec.Proof.Schedule

namespace MkSpec

theorem soundVerdict_of_sound {R : Rules} (h : Sound R) : SoundVerdict R :=
  fun es wf hc hr => let ⟨h1, h2⟩ := h es wf hc (Classical.byContradiction hr)
    ⟨h1, fun hw => h2 (Classical.byContradiction hw)⟩

theorem Op.retime_refl (own : Bool) (a : Op) : Op.Retime own a a := by
  cases a <;> simp [Op.Retime]

theorem sameInstr_refl (es : Execution) (e : Event) : es.SameInstr es e e :=
  ⟨rfl, rfl, rfl, Op.retime_refl _ _, rfl, rfl, rfl, rfl, rfl, rfl, fun _ _ _ _ _ => rfl⟩

theorem retimed_refl {es : Execution} (hdl : es.stuck = []) : Retimed es es where
  launch := ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  same := fun e he => ⟨e, he, sameInstr_refl es e⟩
  pre := fun e he _ _ _ _ _ => ⟨e, he, sameInstr_refl es e⟩
  issued := fun i hi _ _ _ _ => ⟨i, hi, sameInstr_refl es i⟩
  stuck := fun t ht => by rw [hdl] at ht; simp at ht
  finished := fun e he _ _ => ⟨e, he, sameInstr_refl es e⟩

/-- An execution the discipline keeps orderly, whose protocol holds, with the program fixing generations (up to the extra order `ex` every admitted timing keeps) and Counter positions
(over some order inside `PHB`), is correct in every timing `A` admits. -/
theorem correctUnder_ofR {es : Execution} (wf : IsExecution es) (d : Orderly es)
    (hp : ProtocolOK es) {R' : Order} (hsub' : ∀ l a b, R' l a b → PHB es l a b) (hc : CounterFixedWith es R')
    {ex : Event → Event → Prop} (hex : ExOk es ex) (hg : GenOrderWith es (SBw es True ex))
    {τ : Event → Nat} (hT : Timed es τ) (exTime : ∀ a b, ex a b → τ a < τ b)
    {A : Execution → (Event → Nat) → Prop}
    (hA : ∀ es' τ', A es' τ' → ∀ a b, ex a b → ∀ b' ∈ es'.events, es.SameInstr es' b b' →
      ∃ a' ∈ es'.events, es.SameInstr es' a a' ∧ τ' a' < τ' b') : CorrectUnder A es := by
  refine ⟨?_, fun es' τ' wf' hT' hA' hR => ?_⟩
  · have S : Setting es es τ τ ex := ⟨wf, wf, hT, hT, retimed_refl hp.deadlockFree, d, hp, hg,
      hc.mono hsub', hex, exTime, fun a b hab b' hb' hsi => by
        have hbb : b' = b := wf.unique b' hb' b (hex a b hab).2.1 hsi.1 hsi.2.1
        subst hbb
        exact ⟨a, (hex a b' hab).1, sameInstr_refl es a, exTime a b' hab⟩⟩
    exact S.correct
  · have S : Setting es es' τ τ' ex :=
      ⟨wf, wf', hT, hT', hR, d, hp, hg, hc.mono hsub', hex, exTime, hA es' τ' hA'⟩
    exact S.correct

theorem correctUnder_of {es : Execution} (wf : IsExecution es) (d : Disciplined es) (hp : ProtocolOK es)
    (hc : CounterFixed es) {ex : Event → Event → Prop} (hex : ExOk es ex) (hg : GenOrderWith es (SBw es True ex))
    {τ : Event → Nat} (hT : Timed es τ) (exTime : ∀ a b, ex a b → τ a < τ b)
    {A : Execution → (Event → Nat) → Prop}
    (hA : ∀ es' τ', A es' τ' → ∀ a b, ex a b → ∀ b' ∈ es'.events, es.SameInstr es' b b' →
      ∃ a' ∈ es'.events, es.SameInstr es' a a' ∧ τ' a' < τ' b') : CorrectUnder A es :=
  correctUnder_ofR wf d.orderly hp (fun _ _ _ h => h.toPHB) hc
    hex hg hT exTime hA

end MkSpec
