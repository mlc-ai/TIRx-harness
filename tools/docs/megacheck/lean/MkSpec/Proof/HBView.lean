import MkSpec.Proof.ProtocolView

/-! `HB` between synchronization events survives removing the data accesses (as `PHB.drop` does for `PHB`). -/

namespace MkSpec

inductive HEdge (es : Execution) (l : Loc) : Event → Event → Prop where
  | po {a b : Event} :
      a ∈ es.events → b ∈ es.events → a.thread = b.thread → a.idx < b.idx → HEdge es l a b
  | sw {a b x y : Event} {o g : Nat} {rel acq : Bool} {sa sb sx sy : Scope} :
      a ∈ es.events → b ∈ es.events → a.op = .arrive o g rel sa → b.op = .wait o g acq sb →
      RelPoint es l x a rel sx sx → AcqPoint es l b y acq sy sy →
      (x = a ∨ es.covers sx x.thread y.thread) → (y = b ∨ es.covers sy y.thread x.thread) →
      (es.execOnly o l = false ∨ es.region l = .tmem) → HEdge es l x y
  | rs {a b x y : Event} {w k r : Nat} {rel rmw acq : Bool} {sa sb sx sy : Scope} :
      a ∈ es.events → b ∈ es.events → a.op.wordWrite = some (w, k, rel, rmw, sa) →
      b.op.wordRead = some (w, r, acq, sb) → k ≤ r → RmwChain es w k r sb b →
      RelPoint es l x a rel sa sx → AcqPoint es l b y acq sb sy → es.strongPair sx x sy y → HEdge es l x y
  | observe {a b : Event} : a ∈ es.events → b ∈ es.events →
      (a.op = .done ∧ b.op = .observe a.thread false ∨ a.op = .doneRead ∧ b.op = .observe a.thread true) →
      HEdge es l a b
  | carry {x y b : Event} : SyncEdge es l x y → x.thread ≠ y.thread → es.IssuedAfter y b → HEdge es l x b
  | fenced {f b : Event} : es.FencedIssue l f b → HEdge es l f b

theorem SyncEdge.not_access_left {es : Execution} {l : Loc} {x y : Event} (e : SyncEdge es l x y) :
    x.op.isAccess = false := by
  cases e with
  | sw _ _ hoa _ hx _ _ _ _ => exact hx.not_access (by simp [hoa, Op.isAccess])
  | rs _ _ hw _ _ _ hx _ _ => exact hx.not_access (isAccess_of_wordWrite hw)
  | observe _ _ h => rcases h with ⟨h1, _⟩ | ⟨h1, _⟩ <;> simp [h1, Op.isAccess]

theorem SyncEdge.not_access_right {es : Execution} {l : Loc} {x y : Event} (e : SyncEdge es l x y) :
    y.op.isAccess = false := by
  cases e with
  | sw _ _ _ hob _ hy _ _ _ => exact hy.not_access (by simp [hob, Op.isAccess])
  | rs _ _ _ hr _ _ _ hy _ => exact hy.not_access (isAccess_of_wordRead hr)
  | observe _ _ h => rcases h with ⟨_, h2⟩ | ⟨_, h2⟩ <;> simp [h2, Op.isAccess]

theorem SyncEdge.mem_left {es : Execution} {l : Loc} {x y : Event} : SyncEdge es l x y → x ∈ es.events
  | .sw ha _ _ _ hx _ _ _ _ => hx.mem ha
  | .rs ha _ _ _ _ _ hx _ _ => hx.mem ha
  | .observe hx _ _ => hx

theorem SyncEdge.mem_right {es : Execution} {l : Loc} {x y : Event} : SyncEdge es l x y → y ∈ es.events
  | .sw _ hb _ _ _ hy _ _ _ => hy.mem hb
  | .rs _ hb _ _ _ _ _ hy _ => hy.mem hb
  | .observe _ hy _ => hy

theorem HEdge.hb {es : Execution} {l : Loc} {a b : Event} : HEdge es l a b → HB es l a b
  | .po ha hb ht hi => .po ha hb ht hi
  | .sw ha hb hoa hob hx hy h1 h2 h3 => .sw ha hb hoa hob hx hy h1 h2 h3
  | .rs ha hb hw hr hkr hc hx hy hs' => .rs ha hb hw hr hkr hc hx hy hs'
  | .observe ha hb h => .observe ha hb h
  | .carry e ht hb => .carry e ht hb
  | .fenced h => .fenced h

theorem hb_iff_hedge {es : Execution} {l : Loc} {a b : Event} :
    HB es l a b ↔ Relation.TransGen (HEdge es l) a b := by
  constructor
  · intro h
    induction h with
    | po ha hb ht hi => exact .single (.po ha hb ht hi)
    | sw ha hb hoa hob hx hy h1 h2 h3 => exact .single (.sw ha hb hoa hob hx hy h1 h2 h3)
    | rs ha hb hw hr hkr hc hx hy hs' => exact .single (.rs ha hb hw hr hkr hc hx hy hs')
    | observe ha hb h => exact .single (.observe ha hb h)
    | carry e ht hb => exact .single (.carry e ht hb)
    | fenced h => exact .single (.fenced h)
    | trans _ _ ih1 ih2 => exact ih1.trans ih2
  · intro h
    induction h with
    | single e => exact e.hb
    | tail _ e ih => exact .trans ih e.hb

theorem HEdge.out_of_access {es : Execution} {l : Loc} {a b : Event} (e : HEdge es l a b)
    (h : a.op.isAccess = true) : a.thread = b.thread ∧ a.idx < b.idx := by
  cases e with
  | po _ _ ht hi => exact ⟨ht, hi⟩
  | sw _ _ hoa _ hx _ _ _ _ => simp [hx.not_access (by simp [hoa, Op.isAccess])] at h
  | rs _ _ hw _ _ _ hx _ _ => simp [hx.not_access (isAccess_of_wordWrite hw)] at h
  | observe _ _ h' => rcases h' with ⟨h1, _⟩ | ⟨h1, _⟩ <;> simp [h1, Op.isAccess] at h
  | carry e _ _ => simp [e.not_access_left] at h
  | fenced h' => obtain ⟨-, ⟨sp, hop, -⟩, -⟩ := h'; simp [hop, Op.isAccess] at h

theorem HEdge.into_access {es : Execution} {l : Loc} {a b : Event} (e : HEdge es l a b)
    (h : b.op.isAccess = true) : Step a b := by
  cases e with
  | po _ _ ht hi => exact ⟨ht, hi⟩
  | sw _ _ _ hob _ hy _ _ _ => simp [hy.not_access (by simp [hob, Op.isAccess])] at h
  | rs _ _ _ hr _ _ _ hy _ => simp [hy.not_access (isAccess_of_wordRead hr)] at h
  | observe _ _ h' => rcases h' with ⟨_, h2⟩ | ⟨_, h2⟩ <;> simp [h2, Op.isAccess] at h
  | carry _ _ hb => simp [hb.2.1] at h
  | fenced h' => simp [h'.2.2.2.1] at h

theorem RmwChain.drop {es : Execution} {keep : Event → Bool} {w k r : Nat} {sb : Scope} {b : Event}
    (h : RmwChain es w k r sb b) : RmwChain (dropAccesses es keep) w k r sb b :=
  ⟨fun e he c rel rmw s hew hkc hcr =>
    let ⟨hr, hs⟩ := h.1 e (mem_drop.mp he).1 c rel rmw s hew hkc hcr
    ⟨hr, fun e' he' => hs e' (mem_drop.mp he').1⟩,
   fun e he => h.2 e (mem_drop.mp he).1⟩

theorem SyncEdge.drop {es : Execution} {l : Loc} {keep : Event → Bool} {x y : Event} (e : SyncEdge es l x y) :
    SyncEdge (dropAccesses es keep) l x y := by
  have hx := mem_drop_of_not_access (keep := keep) e.mem_left e.not_access_left
  have hy := mem_drop_of_not_access (keep := keep) e.mem_right e.not_access_right
  cases e with
  | sw ha hb hoa hob hrx hay h1 h2 h3 =>
    exact .sw (mem_drop_of_not_access ha (by simp [hoa, Op.isAccess]))
      (mem_drop_of_not_access hb (by simp [hob, Op.isAccess])) hoa hob (hrx.drop hx) (hay.drop hy) h1 h2 h3
  | rs ha hb hw hr hkr hc hrx hay hs' =>
    exact .rs (mem_drop_of_not_access ha (isAccess_of_wordWrite hw))
      (mem_drop_of_not_access hb (isAccess_of_wordRead hr)) hw hr hkr hc.drop (hrx.drop hx) (hay.drop hy) hs'
  | observe _ _ h => exact .observe hx hy h

theorem HEdge.mem_left {es : Execution} {l : Loc} {x y : Event} : HEdge es l x y → x ∈ es.events
  | .po hx _ _ _ => hx
  | .sw ha _ _ _ hx _ _ _ _ => hx.mem ha
  | .rs ha _ _ _ _ _ hx _ _ => hx.mem ha
  | .observe hx _ _ => hx
  | .carry e _ _ => e.mem_left
  | .fenced h => h.1

theorem HEdge.mem_right {es : Execution} {l : Loc} {x y : Event} : HEdge es l x y → y ∈ es.events
  | .po _ hy _ _ => hy
  | .sw _ hb _ _ _ hy _ _ _ => hy.mem hb
  | .rs _ hb _ _ _ _ _ hy _ => hy.mem hb
  | .observe _ hy _ => hy
  | .carry _ _ hb => hb.1
  | .fenced h => h.2.2.1

theorem HEdge.drop {es : Execution} {l : Loc} {keep : Event → Bool} {x y : Event} (e : HEdge es l x y)
    (hx : x ∈ (dropAccesses es keep).events) (hy : y ∈ (dropAccesses es keep).events) :
    HEdge (dropAccesses es keep) l x y := by
  cases e with
  | po _ _ ht hi => exact .po hx hy ht hi
  | sw ha hb hoa hob hrx hay h1 h2 h3 =>
    exact .sw (mem_drop_of_not_access ha (by simp [hoa, Op.isAccess]))
      (mem_drop_of_not_access hb (by simp [hob, Op.isAccess])) hoa hob (hrx.drop hx) (hay.drop hy) h1 h2 h3
  | rs ha hb hw hr hkr hc hrx hay hs' =>
    exact .rs (mem_drop_of_not_access ha (isAccess_of_wordWrite hw))
      (mem_drop_of_not_access hb (isAccess_of_wordRead hr)) hw hr hkr hc.drop (hrx.drop hx) (hay.drop hy) hs'
  | observe _ _ h => exact .observe hx hy h
  | carry e ht hb => exact .carry e.drop ht (IssuedAfter.drop hb)
  | fenced h => exact .fenced ⟨hx, h.2.1, IssuedAfter.drop h.2.2⟩

theorem HB.drop {es : Execution} {l : Loc} {keep : Event → Bool} {a b : Event} (h : HB es l a b)
    (ha : a ∈ (dropAccesses es keep).events) (hb : b ∈ (dropAccesses es keep).events) :
    HB (dropAccesses es keep) l a b := by
  have dropped : ∀ {x}, x ∈ es.events → x ∉ (dropAccesses es keep).events → x.op.isAccess = true := by
    intro x hx hx'
    cases hacc : x.op.isAccess
    · exact absurd (mem_drop.mpr ⟨hx, by simp [hacc]⟩) hx'
    · rfl
  have stepHB : ∀ {c b}, Step c b → c ∈ (dropAccesses es keep).events → b ∈ (dropAccesses es keep).events →
      HB (dropAccesses es keep) l c b := fun h hc hb => .po hc hb h.1 h.2
  have key : ∀ b, Relation.TransGen (HEdge es l) a b →
      (b ∈ (dropAccesses es keep).events → HB (dropAccesses es keep) l a b) ∧
      (b ∉ (dropAccesses es keep).events → ∃ c ∈ (dropAccesses es keep).events,
        (c = a ∨ HB (dropAccesses es keep) l a c) ∧ Step c b) := by
    intro b hab
    induction hab with
    | single e =>
      rename_i b
      refine ⟨fun hb' => (e.drop ha hb').hb, fun hb' => ?_⟩
      have hbm : b ∈ es.events := e.mem_right
      exact ⟨a, ha, .inl rfl, e.into_access (dropped hbm hb')⟩
    | tail _ e ih =>
      rename_i m b _
      have hbm : b ∈ es.events := e.mem_right
      have hmm : m ∈ es.events := e.mem_left
      by_cases hm : m ∈ (dropAccesses es keep).events
      · have ham := ih.1 hm
        refine ⟨fun hb' => .trans ham (e.drop hm hb').hb, fun hb' => ?_⟩
        exact ⟨m, hm, .inr ham, e.into_access (dropped hbm hb')⟩
      · obtain ⟨c, hc, hca, hcm⟩ := ih.2 hm
        have hcb := hcm.trans_out (e.out_of_access (dropped hmm hm))
        refine ⟨fun hb' => ?_, fun _ => ⟨c, hc, hca, hcb⟩⟩
        rcases hca with rfl | hac
        · exact stepHB hcb hc hb'
        · exact .trans hac (stepHB hcb hc hb')
  exact (key b (hb_iff_hedge.mp h)).1 hb

theorem hb_pv {es : Execution} {l : Loc} {a b : Event} (h : HB es l a b) (ha : a ∈ es.events)
    (hb : b ∈ es.events) (haa : a.op.isAccess = false) (hba : b.op.isAccess = false) : HB (protocolView es) l a b := by
  rw [protocolView_eq]
  exact h.drop (mem_drop_of_not_access ha haa) (mem_drop_of_not_access hb hba)

end MkSpec
