import MkSpec.Proof.Schedule

/-!
HB has no cycle: in an execution the hardware can produce (`Timed`), every event has a time `clock`, and `BeforeP`
always goes forward. Data accesses have no time in `Timed`, so an event's time is that of the last wait its thread
returned from up to it (or of the issue of its agent), and events within one such stretch go in program order.
-/

namespace MkSpec

open Classical in
/-- One plus the time of the last wait `e`'s thread returned from up to `e` (inclusive); for an agent, also the time it
was issued; 0 if neither. -/
noncomputable def Execution.entered (es : Execution) (τ : Event → Nat) (e : Event) : Nat :=
  (es.events.map fun b => if (es.Blocking b ∧ b.thread = e.thread ∧ b.idx ≤ e.idx) ∨ b.op = .issue e.thread then τ b + 1
    else 0).foldr max 0

theorem le_foldr_max {l : List Nat} {x : Nat} (h : x ∈ l) : x ≤ l.foldr max 0 := by
  induction l with
  | nil => simp at h
  | cons a t ih =>
    rcases List.mem_cons.mp h with rfl | h
    · exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih h) (Nat.le_max_right _ _)

section

variable {es : Execution} {τ : Event → Nat}

theorem entered_ge {b e : Event} (hb : b ∈ es.events)
    (h : (es.Blocking b ∧ b.thread = e.thread ∧ b.idx ≤ e.idx) ∨ b.op = .issue e.thread) : τ b < es.entered τ e := by
  refine Nat.lt_of_lt_of_le (Nat.lt_succ_self _) (le_foldr_max ?_)
  refine List.mem_map.mpr ⟨b, hb, ?_⟩
  simp only [h, ↓reduceIte, Nat.succ_eq_add_one]

theorem entered_le {e : Event} {n : Nat} (h : ∀ b ∈ es.events,
    (es.Blocking b ∧ b.thread = e.thread ∧ b.idx ≤ e.idx) ∨ b.op = .issue e.thread → τ b < n) : es.entered τ e ≤ n := by
  refine foldr_max_le fun x hx => ?_
  obtain ⟨b, hb, rfl⟩ := List.mem_map.mp hx
  split
  · exact h b hb ‹_›
  · exact Nat.zero_le _

theorem entered_mono {a b : Event} (ht : a.thread = b.thread) (hi : a.idx ≤ b.idx) :
    es.entered τ a ≤ es.entered τ b := by
  refine entered_le fun c hc h => entered_ge hc ?_
  rcases h with ⟨hb, hct, hci⟩ | h
  · exact .inl ⟨hb, hct.trans ht, Nat.le_trans hci hi⟩
  · exact .inr (h.trans (by rw [ht]))

/-- For a non-blocking synchronization event `a`, what its thread waited for or issued before it is earlier. -/
theorem entered_le_time (hT : Timed es τ) (wf : IsExecution es) {x a : Event} (ha : a ∈ es.events)
    (hn : ¬ es.Blocking a) (hna : a.op.isAccess = false) (ht : x.thread = a.thread) (hi : x.idx ≤ a.idx) :
    es.entered τ x ≤ τ a := by
  refine entered_le fun c hc h => hT.phys c a ?_
  rcases h with ⟨hb, hct, hci⟩ | h
  · rcases Nat.lt_or_ge c.idx a.idx with hlt | hge
    · exact .block hc ha (hct.trans ht) hlt hb hna
    · exact absurd ((wf.unique c hc a ha (hct.trans ht) (by omega)) ▸ hb) hn
  · exact .issue hc ha (by rw [h, ht]) hna

theorem not_blocking {e : Event} (h : ∀ o g acq s, e.op ≠ .wait o g acq s) (h1 : ∀ o acq s, e.op ≠ .initWait o acq s)
    (h2 : ∀ t r, e.op ≠ .observe t r) (h3 : ∀ w r acq s n, e.op ≠ .wordLoad w r acq s n) : ¬ es.Blocking e := by
  rintro (⟨o, g, acq, s, h'⟩ | ⟨o, acq, s, h'⟩ | ⟨t, r, h'⟩ | ⟨w, T, r, -, -, acq, s, n, h'⟩)
  · exact h _ _ _ _ h'
  · exact h1 _ _ _ h'
  · exact h2 _ _ h'
  · exact h3 _ _ _ _ _ h'

theorem CounterOK.edge_le (hC : CounterOK (protocolView es)) {a b : Event} {w : Loc} {k r : Nat} {T T' : Int}
    (ha : es.CounterGive a w T' k) (hb : es.CounterRead b w T r) (hTT : T' ≤ T) (hs : es.SameSegment w k r) : k ≤ r := by
  obtain ⟨s, m, -, hnr, hsm, hmr, -, hall⟩ := hC.count b w T r (counterRead_pv.mpr hb)
  refine Nat.le_of_not_lt fun hlt => ?_
  have hnr' := noReset_pv.mp hnr
  have hsk : es.NoResetBetween w s k := by
    intro e c he hc
    rcases Nat.lt_or_ge r c with h | h
    · exact hs e c he ⟨by omega, by omega⟩
    · exact hnr' e c he ⟨hc.1, h⟩
  have := (hall a T' k (counterGive_pv.mpr ha) (by omega) (noReset_pv.mpr hsk)).mp hTT
  omega

theorem CounterEdge.time (hT : Timed es τ) (hC : CounterOK (protocolView es)) {a b : Event} (h : es.CounterEdge a b) :
    τ a < τ b := by
  obtain ⟨w, k, r, T, T', ha, hb, hTT, hs⟩ := h
  have hkr := hC.edge_le ha hb hTT hs
  obtain ⟨hwr, hld⟩ := hT.coherent w ⟨a, ha.1, T', ha.2.1⟩
  obtain ⟨ham, -, rel, sc, hwa⟩ := ha
  obtain ⟨hbm, -, acq, sc', n, hop⟩ := hb
  have hk := hwr a (mem_writesOf.mpr ⟨ham, _, _, _, _, hwa⟩) k rel true sc hwa
  have hr := hld b hbm r acq sc' n hop
  refine Nat.lt_of_not_le fun hle => ?_
  have := length_filter_mono (l := es.writesOf w) (p := fun e' => decide (τ e' < τ b))
    (q := fun e' => decide (τ e' < τ a)) fun x _ hx => by simp at hx ⊢; omega
  omega

/-- A synchronization edge into a thread: its source's time is strictly earlier than its target's, with a release of
the source's thread in between. -/
theorem PSyncEdge.time (hT : Timed es τ) (wf : IsExecution es) (hC : CounterOK (protocolView es)) {l : Loc} {x y : Event}
    (h : PSyncEdge es l x y) : ∃ b ∈ es.events, es.Blocking b ∧ b.thread = y.thread ∧ b.idx ≤ y.idx ∧
      es.entered τ x < τ b := by
  have rel : ∀ {x a : Event} {rl sa sx}, RelPoint es l x a rl sa sx → x.thread = a.thread ∧ x.idx ≤ a.idx := by
    rintro x a rl sa sx (⟨rfl, -⟩ | ⟨-, ht, hi, -⟩)
    · exact ⟨rfl, Nat.le_refl _⟩
    · exact ⟨ht, Nat.le_of_lt hi⟩
  have acq : ∀ {b y : Event} {rl sa sx}, AcqPoint es l b y rl sa sx → b.thread = y.thread ∧ b.idx ≤ y.idx := by
    rintro x a rl sa sx (⟨rfl, -⟩ | ⟨-, ht, hi, -⟩)
    · exact ⟨rfl, Nat.le_refl _⟩
    · exact ⟨ht.symm, Nat.le_of_lt hi⟩
  cases h with
  | @sw a b _ _ o g rl ac sa sb sx sy ha hb hoa hob hx hy =>
    have hlt : τ a < τ b := by
      have hc : es.ClosedBefore τ o g (τ b) := by
        cases hown : es.ownPhase b with
        | false => exact ((hT.parity b hb hown).1 o g ac sb hob).1
        | true => exact (hT.own b hb hown o g ac sb hob).1
      exact hc.2 a (by simp [Execution.contribs, ha, hoa, Op.contrib])
    refine ⟨b, hb, .inl ⟨_, _, _, _, hob⟩, (acq hy).1, (acq hy).2, Nat.lt_of_le_of_lt ?_ hlt⟩
    exact entered_le_time hT wf ha (not_blocking (by simp [hoa]) (by simp [hoa]) (by simp [hoa]) (by simp [hoa]))
      (by simp [hoa, Op.isAccess]) (rel hx).1 (rel hx).2
  | @counter a b _ _ w k r rl ac sa sb sx sy hce hw hr hx hy _ =>
    have hlt := CounterEdge.time hT hC hce
    obtain ⟨ha, hb⟩ := CounterEdge.mem hce
    obtain ⟨w', k', r', T, T', hcg, hcr, -, -⟩ := hce
    refine ⟨b, hb, .inr (.inr (.inr ⟨_, _, _, hcr⟩)), (acq hy).1, (acq hy).2, Nat.lt_of_le_of_lt ?_ hlt⟩
    obtain ⟨ac', n, ret, hop⟩ : ∃ ac n ret, a.op = .wordRmw w k rl ac sa n ret := by
      cases hop : a.op <;> rw [hop] at hw <;> simp [Op.wordWrite] at hw
      obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
      exact ⟨_, _, _, rfl⟩
    exact entered_le_time hT wf ha (not_blocking (by simp [hop]) (by simp [hop]) (by simp [hop]) (by simp [hop]))
      (by simp [hop, Op.isAccess]) (rel hx).1 (rel hx).2
  | observe ha hb h =>
    have hlt := hT.phys _ _ (.observe ha hb h)
    refine ⟨y, hb, .inr (.inr (.inl ?_)), rfl, Nat.le_refl _, Nat.lt_of_le_of_lt ?_ hlt⟩
    · rcases h with ⟨-, h⟩ | ⟨-, h⟩ <;> exact ⟨_, _, h⟩
    · refine entered_le_time hT wf ha ?_ ?_ rfl (Nat.le_refl _)
      · rcases h with ⟨h, -⟩ | ⟨h, -⟩ <;> exact not_blocking (by simp [h]) (by simp [h]) (by simp [h]) (by simp [h])
      · rcases h with ⟨h, -⟩ | ⟨h, -⟩ <;> simp [h, Op.isAccess]

theorem issue_time (hT : Timed es τ) (wf : IsExecution es) {x i : Event} {t : Thread} (hi : i ∈ es.events) (hop : i.op = .issue t)
    (ht : x.thread = i.thread) (hx : x.idx ≤ i.idx) : es.entered τ x ≤ τ i :=
  entered_le_time hT wf hi (not_blocking (by simp [hop]) (by simp [hop]) (by simp [hop]) (by simp [hop]))
    (by simp [hop, Op.isAccess]) ht hx

/-- Every `PHB` goes forward: to a later time, or to the same time later in program order. -/
theorem PHB.later (hT : Timed es τ) (wf : IsExecution es) (hC : CounterOK (protocolView es)) {l : Loc} {x y : Event}
    (h : PHB es l x y) : es.entered τ x < es.entered τ y ∨ es.entered τ x ≤ es.entered τ y ∧ x.idx < y.idx := by
  have sync : ∀ {x y}, PSyncEdge es l x y → es.entered τ x < es.entered τ y := fun h => by
    obtain ⟨b, hb, hbl, ht, hi, hlt⟩ := h.time hT wf hC
    exact Nat.lt_trans hlt (entered_ge hb (.inl ⟨hbl, ht, hi⟩))
  induction h with
  | po ha hb ht hi => exact .inr ⟨entered_mono ht (Nat.le_of_lt hi), hi⟩
  | sw ha hb hoa hob hx hy h1 h2 h3 => exact .inl (sync (.sw ha hb hoa hob hx hy h1 h2 h3))
  | counter hce hw hr hx hy hs => exact .inl (sync (.counter hce hw hr hx hy hs))
  | observe ha hb h => exact .inl (sync (.observe ha hb h))
  | carry e ht hb =>
    obtain ⟨b, hb', hbl, hbt, hbi, hlt⟩ := e.time hT wf hC
    obtain ⟨-, -, i, hi, hit, hii, hop⟩ := hb
    have h1 := hT.phys b i (.block hb' hi (hbt.trans hit.symm) (by omega) hbl (by simp [hop, Op.isAccess]))
    exact .inl (Nat.lt_trans hlt (Nat.lt_trans h1 (entered_ge hi (.inr hop))))
  | fenced h =>
    obtain ⟨hf, -, -, -, i, hi, hit, hii, hop⟩ := h
    exact .inl (Nat.lt_of_le_of_lt (issue_time hT wf hi hop hit.symm (Nat.le_of_lt hii)) (entered_ge hi (.inr hop)))
  | trans _ _ ih1 ih2 => omega

theorem BeforeP.later (hT : Timed es τ) (wf : IsExecution es) (hC : CounterOK (protocolView es)) {l : Loc} {x y : Event}
    (h : BeforeP es l x y) : es.entered τ x < es.entered τ y ∨ es.entered τ x ≤ es.entered τ y ∧ x.idx < y.idx := by
  rcases h with h | ⟨i, hi, hop, hx⟩
  · exact h.later hT wf hC
  · have h1 := issue_time (x := i) hT wf hi hop rfl (Nat.le_refl _)
    have h2 := entered_ge (τ := τ) hi (.inr hop)
    rcases hx with rfl | hx
    · exact .inl (by omega)
    · rcases hx.later hT wf hC with h | h <;> exact .inl (by omega)

/-- An execution the hardware can produce, with its protocol correct, has a time function along which `BeforeP` always
goes forward. -/
theorem exists_clock (hT : Timed es τ) (wf : IsExecution es) (hp : ProtocolOK es) :
    ∃ clk : Event → Nat, ∀ l, ∀ x ∈ es.events, ∀ y, BeforeP es l x y → clk x < clk y := by
  have hC : CounterOK (protocolView es) := hp.counter
  let M := (es.events.map Event.idx).foldr max 0
  refine ⟨fun e => es.entered τ e * (M + 1) + e.idx, fun l x hx y h => ?_⟩
  have hM : x.idx ≤ M := le_foldr_max (List.mem_map_of_mem hx)
  show es.entered τ x * (M + 1) + x.idx < es.entered τ y * (M + 1) + y.idx
  rcases h.later hT wf hC with h | ⟨h, hi⟩
  · have := Nat.mul_le_mul_right (M + 1) (Nat.succ_le_of_lt h)
    have h2 : (es.entered τ x).succ * (M + 1) = es.entered τ x * (M + 1) + (M + 1) := Nat.succ_mul _ _
    omega
  · have := Nat.mul_le_mul_right (M + 1) h
    omega

end

/-- For rule 11 (`relay`): if `y` of another thread is ordered before `u`, and `u`'s thread (not an asynchronous
operation) then issues an asynchronous operation, `y` is also ordered before that operation's synchronization event
`b` (its give, for example). So when the previous hold's completion and my take are on different threads, it is also
ordered before my asynchronous operation's give, and the rule holds. -/
theorem XHB.to_issued {es : Execution} {clk : Event → Nat}
    (hclk : ∀ l, ∀ x ∈ es.events, ∀ y, BeforeP es l x y → clk x < clk y) {l : Loc} {y u b : Event} (h : XHB es l y u)
    (hu : ∀ i ∈ es.events, i.op ≠ .issue u.thread) (hne : y.thread ≠ u.thread) (hb : es.IssuedAfter u b) :
    XHB es l y b := by
  induction h with
  | po _ _ ht _ => exact absurd ht hne
  | sw ha hb' hoa hob hx hy h1 h2 h3 => exact .carry (.sw ha hb' hoa hob hx hy h1 h2 h3) hne hb
  | counter hce hw hr hx hy hs hc => exact .carry (.counter hce hw hr hx hy hs hc) hne hb
  | observe ha hb' h => exact .carry (.observe ha hb' h) hne hb
  | carry _ _ h =>
    obtain ⟨-, -, i, hi, -, -, hop⟩ := h
    exact absurd hop (hu i hi)
  | fenced h =>
    obtain ⟨-, -, -, -, i, hi, -, -, hop⟩ := h
    exact absurd hop (hu i hi)
  | @trans a v u h1 h2 ih1 ih2 =>
    by_cases ht : v.thread = u.thread
    · refine ih1 (fun i hi hop => hu i hi (ht ▸ hop)) (ht ▸ hne) ?_
      obtain ⟨hbm, hba, i, hi, hit, hii, hop⟩ := hb
      refine ⟨hbm, hba, i, hi, hit.trans ht.symm, Nat.lt_of_le_of_lt (Nat.le_of_not_lt fun hlt => ?_) hii, hop⟩
      have c1 := hclk l v h1.mem_right' u (.inl h2.toPHB)
      have c2 := hclk l u h2.mem_right' v (.inl (.po h2.mem_right' h1.mem_right' ht.symm hlt))
      exact Nat.lt_asymm c1 c2
    · exact .trans h1 (ih2 hu ht hb)

end MkSpec
