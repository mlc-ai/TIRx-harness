import MkSpec.Spec.View
import MkSpec.Proof.Basic

namespace MkSpec

/-- One edge of `PHB`. -/
inductive Edge (es : Execution) (l : Loc) : Event → Event → Prop where
  | po {a b : Event} :
      a ∈ es.events → b ∈ es.events → a.thread = b.thread → a.idx < b.idx → Edge es l a b
  | sw {a b x y : Event} {o g : Nat} {rel acq : Bool} {sa sb sx sy : Scope} :
      a ∈ es.events → b ∈ es.events → a.op = .arrive o g rel sa → b.op = .wait o g acq sb →
      RelPoint es l x a rel sx sx → AcqPoint es l b y acq sy sy →
      (x = a ∨ es.covers sx x.thread y.thread) → (y = b ∨ es.covers sy y.thread x.thread) →
      (es.execOnly o l = false ∨ es.region l = .tmem) → Edge es l x y
  | counter {a b x y : Event} {w k r : Nat} {rel acq : Bool} {sa sb sx sy : Scope} :
      es.CounterEdge a b → a.op.wordWrite = some (w, k, rel, true, sa) → b.op.wordRead = some (w, r, acq, sb) →
      RelPoint es l x a rel sa sx → AcqPoint es l b y acq sb sy → es.strongPair sx x sy y → Edge es l x y
  | observe {a b : Event} : a ∈ es.events → b ∈ es.events →
      (a.op = .done ∧ b.op = .observe a.thread false ∨ a.op = .doneRead ∧ b.op = .observe a.thread true) →
      Edge es l a b
  | carry {x y b : Event} : PSyncEdge es l x y → x.thread ≠ y.thread → es.IssuedAfter y b → Edge es l x b
  | fenced {f b : Event} : es.FencedIssue l f b → Edge es l f b

theorem Edge.hb {es : Execution} {l : Loc} {a b : Event} : Edge es l a b → PHB es l a b
  | .po ha hb ht hi => .po ha hb ht hi
  | .sw ha hb hoa hob hx hy h1 h2 h3 => .sw ha hb hoa hob hx hy h1 h2 h3
  | .counter hce hw hr hx hy hs' => .counter hce hw hr hx hy hs'
  | .observe ha hb h => .observe ha hb h
  | .carry e ht hb => .carry e ht hb
  | .fenced h => .fenced h

theorem hb_iff {es : Execution} {l : Loc} {a b : Event} : PHB es l a b ↔ Relation.TransGen (Edge es l) a b := by
  constructor
  · intro h
    induction h with
    | po ha hb ht hi => exact .single (.po ha hb ht hi)
    | sw ha hb hoa hob hx hy h1 h2 h3 => exact .single (.sw ha hb hoa hob hx hy h1 h2 h3)
    | counter hce hw hr hx hy hs' => exact .single (.counter hce hw hr hx hy hs')
    | observe ha hb h => exact .single (.observe ha hb h)
    | carry e ht hb => exact .single (.carry e ht hb)
    | fenced h => exact .single (.fenced h)
    | trans _ _ ih1 ih2 => exact ih1.trans ih2
  · intro h
    induction h with
    | single e => exact e.hb
    | tail _ e ih => exact .trans ih e.hb

theorem isAccess_of_wordWrite {o : Op} {x : Loc × Nat × Bool × Bool × Scope} (h : o.wordWrite = some x) :
    o.isAccess = false := by
  cases o <;> simp_all [Op.wordWrite, Op.isAccess]

theorem isAccess_of_wordRead {o : Op} {x : Loc × Nat × Bool × Scope} (h : o.wordRead = some x) :
    o.isAccess = false := by
  cases o <;> simp_all [Op.wordRead, Op.isAccess]

/-- A release point is the released operation itself or a fence, so it is an access only if that operation is. -/
theorem RelPoint.not_access {es : Execution} {l : Loc} {x a : Event} {rel : Bool} {sa sx : Scope}
    (h : RelPoint es l x a rel sa sx) (ha : a.op.isAccess = false) : x.op.isAccess = false := by
  rcases h with ⟨rfl, -⟩ | ⟨-, -, -, acq, sp, hop, -⟩
  · exact ha
  · simp [hop, Op.isAccess]

theorem AcqPoint.not_access {es : Execution} {l : Loc} {b y : Event} {acq : Bool} {sb sy : Scope}
    (h : AcqPoint es l b y acq sb sy) (hb : b.op.isAccess = false) : y.op.isAccess = false := by
  rcases h with ⟨rfl, -⟩ | ⟨-, -, -, rel, sp, hop, -⟩
  · exact hb
  · simp [hop, Op.isAccess]

theorem CounterEdge.mem {es : Execution} {a b : Event} (h : es.CounterEdge a b) : a ∈ es.events ∧ b ∈ es.events :=
  let ⟨_, _, _, _, _, ⟨ha, _⟩, ⟨hb, _⟩, _⟩ := h
  ⟨ha, hb⟩

theorem PSyncEdge.mem_left {es : Execution} {l : Loc} {x y : Event} : PSyncEdge es l x y → x ∈ es.events
  | .sw ha _ _ _ hx _ _ _ _ => hx.mem ha
  | .counter hce _ _ hx _ _ => hx.mem (CounterEdge.mem hce).1
  | .observe hx _ _ => hx

theorem PSyncEdge.mem_right {es : Execution} {l : Loc} {x y : Event} : PSyncEdge es l x y → y ∈ es.events
  | .sw _ hb _ _ _ hy _ _ _ => hy.mem hb
  | .counter hce _ _ _ hy _ => hy.mem (CounterEdge.mem hce).2
  | .observe _ hy _ => hy

theorem PSyncEdge.not_access_left {es : Execution} {l : Loc} {x y : Event} (e : PSyncEdge es l x y) :
    x.op.isAccess = false := by
  cases e with
  | sw _ _ hoa _ hx _ _ _ _ => exact hx.not_access (by simp [hoa, Op.isAccess])
  | counter _ hw _ hx _ _ => exact hx.not_access (isAccess_of_wordWrite hw)
  | observe _ _ h => rcases h with ⟨h1, _⟩ | ⟨h1, _⟩ <;> simp [h1, Op.isAccess]

theorem PSyncEdge.not_access_right {es : Execution} {l : Loc} {x y : Event} (e : PSyncEdge es l x y) :
    y.op.isAccess = false := by
  cases e with
  | sw _ _ _ hob _ hy _ _ _ => exact hy.not_access (by simp [hob, Op.isAccess])
  | counter _ _ hr _ hy _ => exact hy.not_access (isAccess_of_wordRead hr)
  | observe _ _ h => rcases h with ⟨_, h2⟩ | ⟨_, h2⟩ <;> simp [h2, Op.isAccess]

theorem XSyncEdge.mem_left {es : Execution} {l : Loc} {x y : Event} (e : XSyncEdge es l x y) : x ∈ es.events :=
  e.toP.mem_left

theorem XSyncEdge.mem_right {es : Execution} {l : Loc} {x y : Event} (e : XSyncEdge es l x y) : y ∈ es.events :=
  e.toP.mem_right

/-- An edge out of an access is program order. -/
theorem Edge.out_of_access {es : Execution} {l : Loc} {a b : Event} (e : Edge es l a b) (h : a.op.isAccess = true) :
    a.thread = b.thread ∧ a.idx < b.idx := by
  cases e with
  | po _ _ ht hi => exact ⟨ht, hi⟩
  | sw _ _ hoa _ hx _ _ _ _ => simp [hx.not_access (by simp [hoa, Op.isAccess])] at h
  | counter _ hw _ hx _ _ => simp [hx.not_access (isAccess_of_wordWrite hw)] at h
  | observe _ _ h' => rcases h' with ⟨h1, _⟩ | ⟨h1, _⟩ <;> simp [h1, Op.isAccess] at h
  | carry e _ _ => simp [e.not_access_left] at h
  | fenced h' => obtain ⟨-, ⟨sp, hop, -⟩, -⟩ := h'; simp [hop, Op.isAccess] at h

/-- One step that reaches `b` from `c` whatever events lie between: program order. -/
def Step (c b : Event) : Prop := c.thread = b.thread ∧ c.idx < b.idx

/-- An edge into an access is program order. -/
theorem Edge.into_access {es : Execution} {l : Loc} {a b : Event} (e : Edge es l a b) (h : b.op.isAccess = true) :
    Step a b := by
  cases e with
  | po _ _ ht hi => exact ⟨ht, hi⟩
  | sw _ _ _ hob _ hy _ _ _ => simp [hy.not_access (by simp [hob, Op.isAccess])] at h
  | counter _ _ hr _ hy _ => simp [hy.not_access (isAccess_of_wordRead hr)] at h
  | observe _ _ h' => rcases h' with ⟨_, h2⟩ | ⟨_, h2⟩ <;> simp [h2, Op.isAccess] at h
  | carry _ _ hb => simp [hb.2.1] at h
  | fenced h' => simp [h'.2.2.2.1] at h

theorem Step.trans_out {c m b : Event} (h1 : Step c m) (h2 : m.thread = b.thread ∧ m.idx < b.idx) :
    Step c b :=
  ⟨h1.1.trans h2.1, Nat.lt_trans h1.2 h2.2⟩

theorem Step.hb {es : Execution} {l : Loc} {c b : Event} (h : Step c b) (hc : c ∈ es.events) (hb : b ∈ es.events) :
    PHB es l c b :=
  .po hc hb h.1 h.2

theorem mem_drop {es : Execution} {keep : Event → Bool} {e : Event} :
    e ∈ (dropAccesses es keep).events ↔ e ∈ es.events ∧ (!e.op.isAccess || keep e) = true := by
  simp [dropAccesses]

theorem mem_drop_of_not_access {es : Execution} {keep : Event → Bool} {e : Event} (he : e ∈ es.events)
    (hn : e.op.isAccess = false) : e ∈ (dropAccesses es keep).events :=
  mem_drop.mpr ⟨he, by simp [hn]⟩

theorem NoResetBetween.drop {es : Execution} {keep : Event → Bool} {w c1 c2 : Nat}
    (h : es.NoResetBetween w c1 c2) : (dropAccesses es keep).NoResetBetween w c1 c2 :=
  fun e c ⟨he, hr⟩ => h e c ⟨(mem_drop.mp he).1, hr⟩

theorem NoResetBetween.undrop {es : Execution} {keep : Event → Bool} {w c1 c2 : Nat}
    (h : (dropAccesses es keep).NoResetBetween w c1 c2) : es.NoResetBetween w c1 c2 :=
  fun e c ⟨he, rel, s, hw⟩ => h e c ⟨mem_drop_of_not_access he (isAccess_of_wordWrite hw), rel, s, hw⟩

theorem CounterEdge.drop {es : Execution} {keep : Event → Bool} {a b : Event} (h : es.CounterEdge a b) :
    (dropAccesses es keep).CounterEdge a b := by
  obtain ⟨w, k, r, T, T', ⟨ha, hca, rel, s, hw⟩, ⟨hb, hcb, acq, s', n, hl⟩, hT, hn⟩ := h
  exact ⟨w, k, r, T, T', ⟨mem_drop_of_not_access ha (isAccess_of_wordWrite hw), hca, rel, s, hw⟩,
    ⟨mem_drop_of_not_access hb (by simp [hl, Op.isAccess]), hcb, acq, s', n, hl⟩, hT, NoResetBetween.drop hn⟩

theorem CounterEdge.undrop {es : Execution} {keep : Event → Bool} {a b : Event}
    (h : (dropAccesses es keep).CounterEdge a b) : es.CounterEdge a b := by
  obtain ⟨w, k, r, T, T', ⟨ha, hca, rel, s, hw⟩, ⟨hb, hcb, acq, s', n, hl⟩, hT, hn⟩ := h
  exact ⟨w, k, r, T, T', ⟨(mem_drop.mp ha).1, hca, rel, s, hw⟩, ⟨(mem_drop.mp hb).1, hcb, acq, s', n, hl⟩, hT,
    NoResetBetween.undrop hn⟩

theorem RelPoint.drop {es : Execution} {l : Loc} {keep : Event → Bool} {x a : Event} {rel : Bool} {sa sx : Scope}
    (h : RelPoint es l x a rel sa sx) (hx : x ∈ (dropAccesses es keep).events) :
    RelPoint (dropAccesses es keep) l x a rel sa sx := by
  rcases h with h | ⟨-, h⟩
  · exact .inl h
  · exact .inr ⟨hx, h⟩

theorem RelPoint.undrop {es : Execution} {l : Loc} {keep : Event → Bool} {x a : Event} {rel : Bool} {sa sx : Scope}
    (h : RelPoint (dropAccesses es keep) l x a rel sa sx) : RelPoint es l x a rel sa sx := by
  rcases h with h | ⟨hx, h⟩
  · exact .inl h
  · exact .inr ⟨(mem_drop.mp hx).1, h⟩

theorem AcqPoint.drop {es : Execution} {l : Loc} {keep : Event → Bool} {b y : Event} {acq : Bool} {sb sy : Scope}
    (h : AcqPoint es l b y acq sb sy) (hy : y ∈ (dropAccesses es keep).events) :
    AcqPoint (dropAccesses es keep) l b y acq sb sy := by
  rcases h with h | ⟨-, h⟩
  · exact .inl h
  · exact .inr ⟨hy, h⟩

theorem AcqPoint.undrop {es : Execution} {l : Loc} {keep : Event → Bool} {b y : Event} {acq : Bool} {sb sy : Scope}
    (h : AcqPoint (dropAccesses es keep) l b y acq sb sy) : AcqPoint es l b y acq sb sy := by
  rcases h with h | ⟨hy, h⟩
  · exact .inl h
  · exact .inr ⟨(mem_drop.mp hy).1, h⟩

theorem IssuedAfter.drop {es : Execution} {keep : Event → Bool} {y b : Event} (h : es.IssuedAfter y b) :
    (dropAccesses es keep).IssuedAfter y b :=
  let ⟨hb, hba, i, hi, ht, hidx, hop⟩ := h
  ⟨mem_drop_of_not_access hb hba, hba, i, mem_drop_of_not_access hi (by simp [hop, Op.isAccess]), ht, hidx, hop⟩

theorem IssuedAfter.undrop {es : Execution} {keep : Event → Bool} {y b : Event}
    (h : (dropAccesses es keep).IssuedAfter y b) : es.IssuedAfter y b :=
  let ⟨hb, hba, i, hi, ht, hidx, hop⟩ := h
  ⟨(mem_drop.mp hb).1, hba, i, (mem_drop.mp hi).1, ht, hidx, hop⟩

theorem PSyncEdge.drop {es : Execution} {l : Loc} {keep : Event → Bool} {x y : Event} (e : PSyncEdge es l x y) :
    PSyncEdge (dropAccesses es keep) l x y := by
  have hx := mem_drop_of_not_access (keep := keep) e.mem_left e.not_access_left
  have hy := mem_drop_of_not_access (keep := keep) e.mem_right e.not_access_right
  cases e with
  | sw ha hb hoa hob hrx hay h1 h2 h3 =>
    exact .sw (mem_drop_of_not_access ha (by simp [hoa, Op.isAccess]))
      (mem_drop_of_not_access hb (by simp [hob, Op.isAccess])) hoa hob (hrx.drop hx) (hay.drop hy) h1 h2 h3
  | counter hce hw hr hrx hay hs' => exact .counter (CounterEdge.drop hce) hw hr (hrx.drop hx) (hay.drop hy) hs'
  | observe _ _ h => exact .observe hx hy h

theorem PSyncEdge.undrop {es : Execution} {l : Loc} {keep : Event → Bool} {x y : Event}
    (e : PSyncEdge (dropAccesses es keep) l x y) : PSyncEdge es l x y := by
  cases e with
  | sw ha hb hoa hob hx hy h1 h2 h3 =>
    exact .sw (mem_drop.mp ha).1 (mem_drop.mp hb).1 hoa hob hx.undrop hy.undrop h1 h2 h3
  | counter hce hw hr hx hy hs' => exact .counter (CounterEdge.undrop hce) hw hr hx.undrop hy.undrop hs'
  | observe ha hb h => exact .observe (mem_drop.mp ha).1 (mem_drop.mp hb).1 h

theorem PHB.mem_right' {es : Execution} {l : Loc} {a b : Event} (h : PHB es l a b) : b ∈ es.events := by
  induction h with
  | po _ hb _ _ => exact hb
  | sw _ hb _ _ _ hy _ _ _ => exact hy.mem hb
  | counter hce _ _ _ hy _ => exact hy.mem (CounterEdge.mem hce).2
  | observe _ hb _ => exact hb
  | carry _ _ hb => exact hb.1
  | fenced h => exact h.2.2.1
  | trans _ _ _ ih => exact ih

theorem Edge.mem_left {es : Execution} {l : Loc} {x y : Event} : Edge es l x y → x ∈ es.events
  | .po hx _ _ _ => hx
  | .sw ha _ _ _ hx _ _ _ _ => hx.mem ha
  | .counter hce _ _ hx _ _ => hx.mem (CounterEdge.mem hce).1
  | .observe hx _ _ => hx
  | .carry e _ _ => e.mem_left
  | .fenced h => h.1

theorem Edge.mem_right {es : Execution} {l : Loc} {x y : Event} : Edge es l x y → y ∈ es.events
  | .po _ hy _ _ => hy
  | .sw _ hb _ _ _ hy _ _ _ => hy.mem hb
  | .counter hce _ _ _ hy _ => hy.mem (CounterEdge.mem hce).2
  | .observe _ hy _ => hy
  | .carry _ _ hb => hb.1
  | .fenced h => h.2.2.1

theorem Edge.drop {es : Execution} {l : Loc} {keep : Event → Bool} {x y : Event} (e : Edge es l x y)
    (hx : x ∈ (dropAccesses es keep).events) (hy : y ∈ (dropAccesses es keep).events) :
    Edge (dropAccesses es keep) l x y := by
  cases e with
  | po _ _ ht hi => exact .po hx hy ht hi
  | sw ha hb hoa hob hrx hay h1 h2 h3 =>
    exact .sw (mem_drop_of_not_access ha (by simp [hoa, Op.isAccess]))
      (mem_drop_of_not_access hb (by simp [hob, Op.isAccess])) hoa hob (hrx.drop hx) (hay.drop hy) h1 h2 h3
  | counter hce hw hr hrx hay hs' => exact .counter (CounterEdge.drop hce) hw hr (hrx.drop hx) (hay.drop hy) hs'
  | observe _ _ h => exact .observe hx hy h
  | carry e ht hb => exact .carry e.drop ht (IssuedAfter.drop hb)
  | fenced h => exact .fenced ⟨hx, h.2.1, IssuedAfter.drop h.2.2⟩

theorem PHB.undrop {es : Execution} {l : Loc} {keep : Event → Bool} {a b : Event}
    (h : PHB (dropAccesses es keep) l a b) : PHB es l a b := by
  induction h with
  | po ha hb ht hi => exact .po (mem_drop.mp ha).1 (mem_drop.mp hb).1 ht hi
  | sw ha hb hoa hob hx hy h1 h2 h3 =>
    exact .sw (mem_drop.mp ha).1 (mem_drop.mp hb).1 hoa hob hx.undrop hy.undrop h1 h2 h3
  | counter hce hw hr hx hy hs' => exact .counter (CounterEdge.undrop hce) hw hr hx.undrop hy.undrop hs'
  | observe ha hb h => exact .observe (mem_drop.mp ha).1 (mem_drop.mp hb).1 h
  | carry e ht hb => exact .carry e.undrop ht (IssuedAfter.undrop hb)
  | fenced h => exact .fenced ⟨(mem_drop.mp h.1).1, h.2.1, IssuedAfter.undrop h.2.2⟩
  | trans _ _ ih1 ih2 => exact .trans ih1 ih2

/-- Removing accesses keeps HB among the events that remain: a path enters and leaves a removed access in program
order, so it can skip it. -/
theorem PHB.drop {es : Execution} {l : Loc} {keep : Event → Bool} {a b : Event} (h : PHB es l a b)
    (ha : a ∈ (dropAccesses es keep).events) (hb : b ∈ (dropAccesses es keep).events) :
    PHB (dropAccesses es keep) l a b := by
  have dropped : ∀ {x}, x ∈ es.events → x ∉ (dropAccesses es keep).events → x.op.isAccess = true := by
    intro x hx hx'
    cases hacc : x.op.isAccess
    · exact absurd (mem_drop.mpr ⟨hx, by simp [hacc]⟩) hx'
    · rfl
  have key : ∀ b, Relation.TransGen (Edge es l) a b →
      (b ∈ (dropAccesses es keep).events → PHB (dropAccesses es keep) l a b) ∧
      (b ∉ (dropAccesses es keep).events → ∃ c ∈ (dropAccesses es keep).events,
        (c = a ∨ PHB (dropAccesses es keep) l a c) ∧ Step c b) := by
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
        · exact hcb.hb hc hb'
        · exact .trans hac (hcb.hb hc hb')
  exact (key b (hb_iff.mp h)).1 hb

theorem isAccess_of_isLink {o : Op} (h : o.isLink = true) : o.isAccess = false := by
  cases o <;> simp_all [Op.isLink, Op.isAccess]

/-! The same for `XHB`. -/

/-- One edge of `XHB`. -/
inductive XEdge (es : Execution) (l : Loc) : Event → Event → Prop where
  | po {a b : Event} :
      a ∈ es.events → b ∈ es.events → a.thread = b.thread → a.idx < b.idx → XEdge es l a b
  | sw {a b x y : Event} {o g : Nat} {rel acq : Bool} {sa sb sx sy : Scope} :
      a ∈ es.events → b ∈ es.events → a.op = .arrive o g rel sa → b.op = .wait o g acq sb →
      RelPoint es l x a rel sx sx → AcqPoint es l b y acq sy sy →
      (x = a ∨ es.covers sx x.thread y.thread) → (y = b ∨ es.covers sy y.thread x.thread) →
      (es.execOnly o l = false ∨ es.region l = .tmem) → XEdge es l x y
  | counter {a b x y : Event} {w k r : Nat} {rel acq : Bool} {sa sb sx sy : Scope} :
      es.CounterEdge a b → a.op.wordWrite = some (w, k, rel, true, sa) → b.op.wordRead = some (w, r, acq, sb) →
      RelPoint es l x a rel sa sx → AcqPoint es l b y acq sb sy → es.strongPair sx x sy y →
      (es.clusterOf a.thread = es.clusterOf b.thread ∨ es.Concerns l a b) → XEdge es l x y
  | observe {a b : Event} : a ∈ es.events → b ∈ es.events →
      (a.op = .done ∧ b.op = .observe a.thread false ∨ a.op = .doneRead ∧ b.op = .observe a.thread true) →
      XEdge es l a b
  | carry {x y b : Event} : XSyncEdge es l x y → x.thread ≠ y.thread → es.IssuedAfter y b → XEdge es l x b
  | fenced {f b : Event} : es.FencedIssue l f b → XEdge es l f b

theorem XEdge.hb {es : Execution} {l : Loc} {a b : Event} : XEdge es l a b → XHB es l a b
  | .po ha hb ht hi => .po ha hb ht hi
  | .sw ha hb hoa hob hx hy h1 h2 h3 => .sw ha hb hoa hob hx hy h1 h2 h3
  | .counter hce hw hr hx hy hs' hcc => .counter hce hw hr hx hy hs' hcc
  | .observe ha hb h => .observe ha hb h
  | .carry e ht hb => .carry e ht hb
  | .fenced h => .fenced h

theorem xhb_iff {es : Execution} {l : Loc} {a b : Event} : XHB es l a b ↔ Relation.TransGen (XEdge es l) a b := by
  constructor
  · intro h
    induction h with
    | po ha hb ht hi => exact .single (.po ha hb ht hi)
    | sw ha hb hoa hob hx hy h1 h2 h3 => exact .single (.sw ha hb hoa hob hx hy h1 h2 h3)
    | counter hce hw hr hx hy hs' hcc => exact .single (.counter hce hw hr hx hy hs' hcc)
    | observe ha hb h => exact .single (.observe ha hb h)
    | carry e ht hb => exact .single (.carry e ht hb)
    | fenced h => exact .single (.fenced h)
    | trans _ _ ih1 ih2 => exact ih1.trans ih2
  · intro h
    induction h with
    | single e => exact e.hb
    | tail _ e ih => exact .trans ih e.hb

/-- An edge out of an access is program order. -/
theorem XEdge.out_of_access {es : Execution} {l : Loc} {a b : Event} (e : XEdge es l a b) (h : a.op.isAccess = true) :
    a.thread = b.thread ∧ a.idx < b.idx := by
  cases e with
  | po _ _ ht hi => exact ⟨ht, hi⟩
  | sw _ _ hoa _ hx _ _ _ _ => simp [hx.not_access (by simp [hoa, Op.isAccess])] at h
  | counter _ hw _ hx _ _ _ => simp [hx.not_access (isAccess_of_wordWrite hw)] at h
  | observe _ _ h' => rcases h' with ⟨h1, _⟩ | ⟨h1, _⟩ <;> simp [h1, Op.isAccess] at h
  | carry e _ _ => simp [e.toP.not_access_left] at h
  | fenced h' => obtain ⟨-, ⟨sp, hop, -⟩, -⟩ := h'; simp [hop, Op.isAccess] at h

/-- An edge into an access is program order. -/
theorem XEdge.into_access {es : Execution} {l : Loc} {a b : Event} (e : XEdge es l a b) (h : b.op.isAccess = true) :
    Step a b := by
  cases e with
  | po _ _ ht hi => exact ⟨ht, hi⟩
  | sw _ _ _ hob _ hy _ _ _ => simp [hy.not_access (by simp [hob, Op.isAccess])] at h
  | counter _ _ hr _ hy _ _ => simp [hy.not_access (isAccess_of_wordRead hr)] at h
  | observe _ _ h' => rcases h' with ⟨_, h2⟩ | ⟨_, h2⟩ <;> simp [h2, Op.isAccess] at h
  | carry _ _ hb => simp [hb.2.1] at h
  | fenced h' => simp [h'.2.2.2.1] at h

theorem Step.xhb {es : Execution} {l : Loc} {c b : Event} (h : Step c b) (hc : c ∈ es.events) (hb : b ∈ es.events) :
    XHB es l c b :=
  .po hc hb h.1 h.2

theorem Carries.drop {es : Execution} {keep : Event → Bool} {h : Handoff} {l : Loc} (hc : es.Carries h l) :
    (dropAccesses es keep).Carries h l := by
  obtain ⟨e, he, owns, p, ho, hp⟩ := hc
  refine ⟨e, mem_drop_of_not_access he ?_, owns, p, ho, hp⟩
  rcases ho with ho | ho <;> simp [ho, Op.isAccess]

theorem Carries.undrop {es : Execution} {keep : Event → Bool} {h : Handoff} {l : Loc}
    (hc : (dropAccesses es keep).Carries h l) : es.Carries h l :=
  let ⟨e, he, owns, p, ho, hp⟩ := hc
  ⟨e, (mem_drop.mp he).1, owns, p, ho, hp⟩

theorem Concerns.drop' {es : Execution} {keep : Event → Bool} {l : Loc} {a b : Event}
    (h : es.clusterOf a.thread = es.clusterOf b.thread ∨ es.Concerns l a b) :
    (dropAccesses es keep).clusterOf a.thread = (dropAccesses es keep).clusterOf b.thread ∨
      (dropAccesses es keep).Concerns l a b :=
  h.imp id fun hc => hc.imp (fun ⟨h, ha, hb, hcar⟩ => ⟨h, ha, hb, Carries.drop hcar⟩) id

theorem Concerns.undrop' {es : Execution} {keep : Event → Bool} {l : Loc} {a b : Event}
    (h : (dropAccesses es keep).clusterOf a.thread = (dropAccesses es keep).clusterOf b.thread ∨
      (dropAccesses es keep).Concerns l a b) :
    es.clusterOf a.thread = es.clusterOf b.thread ∨ es.Concerns l a b :=
  h.imp id fun hc => hc.imp (fun ⟨h, ha, hb, hcar⟩ => ⟨h, ha, hb, Carries.undrop hcar⟩) id

theorem XSyncEdge.drop {es : Execution} {l : Loc} {keep : Event → Bool} {x y : Event} (e : XSyncEdge es l x y) :
    XSyncEdge (dropAccesses es keep) l x y := by
  have hx := mem_drop_of_not_access (keep := keep) e.mem_left e.toP.not_access_left
  have hy := mem_drop_of_not_access (keep := keep) e.mem_right e.toP.not_access_right
  cases e with
  | sw ha hb hoa hob hrx hay h1 h2 h3 =>
    exact .sw (mem_drop_of_not_access ha (by simp [hoa, Op.isAccess]))
      (mem_drop_of_not_access hb (by simp [hob, Op.isAccess])) hoa hob (hrx.drop hx) (hay.drop hy) h1 h2 h3
  | counter hce hw hr hrx hay hs' hcc =>
    exact .counter (CounterEdge.drop hce) hw hr (hrx.drop hx) (hay.drop hy) hs' (Concerns.drop' hcc)
  | observe _ _ h => exact .observe hx hy h

theorem XSyncEdge.undrop {es : Execution} {l : Loc} {keep : Event → Bool} {x y : Event}
    (e : XSyncEdge (dropAccesses es keep) l x y) : XSyncEdge es l x y := by
  cases e with
  | sw ha hb hoa hob hx hy h1 h2 h3 =>
    exact .sw (mem_drop.mp ha).1 (mem_drop.mp hb).1 hoa hob hx.undrop hy.undrop h1 h2 h3
  | counter hce hw hr hx hy hs' hcc =>
    exact .counter (CounterEdge.undrop hce) hw hr hx.undrop hy.undrop hs' (Concerns.undrop' hcc)
  | observe ha hb h => exact .observe (mem_drop.mp ha).1 (mem_drop.mp hb).1 h

theorem XHB.mem_right' {es : Execution} {l : Loc} {a b : Event} (h : XHB es l a b) : b ∈ es.events := by
  induction h with
  | po _ hb _ _ => exact hb
  | sw _ hb _ _ _ hy _ _ _ => exact hy.mem hb
  | counter hce _ _ _ hy _ _ => exact hy.mem (CounterEdge.mem hce).2
  | observe _ hb _ => exact hb
  | carry _ _ hb => exact hb.1
  | fenced h => exact h.2.2.1
  | trans _ _ _ ih => exact ih

theorem XEdge.mem_left {es : Execution} {l : Loc} {x y : Event} : XEdge es l x y → x ∈ es.events
  | .po hx _ _ _ => hx
  | .sw ha _ _ _ hx _ _ _ _ => hx.mem ha
  | .counter hce _ _ hx _ _ _ => hx.mem (CounterEdge.mem hce).1
  | .observe hx _ _ => hx
  | .carry e _ _ => e.mem_left
  | .fenced h => h.1

theorem XEdge.mem_right {es : Execution} {l : Loc} {x y : Event} : XEdge es l x y → y ∈ es.events
  | .po _ hy _ _ => hy
  | .sw _ hb _ _ _ hy _ _ _ => hy.mem hb
  | .counter hce _ _ _ hy _ _ => hy.mem (CounterEdge.mem hce).2
  | .observe _ hy _ => hy
  | .carry _ _ hb => hb.1
  | .fenced h => h.2.2.1

theorem XEdge.drop {es : Execution} {l : Loc} {keep : Event → Bool} {x y : Event} (e : XEdge es l x y)
    (hx : x ∈ (dropAccesses es keep).events) (hy : y ∈ (dropAccesses es keep).events) :
    XEdge (dropAccesses es keep) l x y := by
  cases e with
  | po _ _ ht hi => exact .po hx hy ht hi
  | sw ha hb hoa hob hrx hay h1 h2 h3 =>
    exact .sw (mem_drop_of_not_access ha (by simp [hoa, Op.isAccess]))
      (mem_drop_of_not_access hb (by simp [hob, Op.isAccess])) hoa hob (hrx.drop hx) (hay.drop hy) h1 h2 h3
  | counter hce hw hr hrx hay hs' hcc => exact .counter (CounterEdge.drop hce) hw hr (hrx.drop hx) (hay.drop hy) hs' (Concerns.drop' hcc)
  | observe _ _ h => exact .observe hx hy h
  | carry e ht hb => exact .carry e.drop ht (IssuedAfter.drop hb)
  | fenced h => exact .fenced ⟨hx, h.2.1, IssuedAfter.drop h.2.2⟩

theorem XHB.undrop {es : Execution} {l : Loc} {keep : Event → Bool} {a b : Event}
    (h : XHB (dropAccesses es keep) l a b) : XHB es l a b := by
  induction h with
  | po ha hb ht hi => exact .po (mem_drop.mp ha).1 (mem_drop.mp hb).1 ht hi
  | sw ha hb hoa hob hx hy h1 h2 h3 =>
    exact .sw (mem_drop.mp ha).1 (mem_drop.mp hb).1 hoa hob hx.undrop hy.undrop h1 h2 h3
  | counter hce hw hr hx hy hs' hcc => exact .counter (CounterEdge.undrop hce) hw hr hx.undrop hy.undrop hs' (Concerns.undrop' hcc)
  | observe ha hb h => exact .observe (mem_drop.mp ha).1 (mem_drop.mp hb).1 h
  | carry e ht hb => exact .carry e.undrop ht (IssuedAfter.undrop hb)
  | fenced h => exact .fenced ⟨(mem_drop.mp h.1).1, h.2.1, IssuedAfter.undrop h.2.2⟩
  | trans _ _ ih1 ih2 => exact .trans ih1 ih2

/-- Removing accesses keeps HB among the events that remain: a path enters and leaves a removed access in program
order, so it can skip it. -/
theorem XHB.drop {es : Execution} {l : Loc} {keep : Event → Bool} {a b : Event} (h : XHB es l a b)
    (ha : a ∈ (dropAccesses es keep).events) (hb : b ∈ (dropAccesses es keep).events) :
    XHB (dropAccesses es keep) l a b := by
  have dropped : ∀ {x}, x ∈ es.events → x ∉ (dropAccesses es keep).events → x.op.isAccess = true := by
    intro x hx hx'
    cases hacc : x.op.isAccess
    · exact absurd (mem_drop.mpr ⟨hx, by simp [hacc]⟩) hx'
    · rfl
  have key : ∀ b, Relation.TransGen (XEdge es l) a b →
      (b ∈ (dropAccesses es keep).events → XHB (dropAccesses es keep) l a b) ∧
      (b ∉ (dropAccesses es keep).events → ∃ c ∈ (dropAccesses es keep).events,
        (c = a ∨ XHB (dropAccesses es keep) l a c) ∧ Step c b) := by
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
        · exact hcb.xhb hc hb'
        · exact .trans hac (hcb.xhb hc hb')
  exact (key b (xhb_iff.mp h)).1 hb

/-- `XHB` is unchanged between events that removing accesses keeps. -/
theorem xhb_drop_iff {es : Execution} {l : Loc} {keep : Event → Bool} {a b : Event}
    (ha : a ∈ (dropAccesses es keep).events) (hb : b ∈ (dropAccesses es keep).events) :
    XHB (dropAccesses es keep) l a b ↔ XHB es l a b :=
  ⟨XHB.undrop, fun h => h.drop ha hb⟩


theorem LinkView.ext' {x y : LinkView} (h0 : x.words = y.words)
    (h4 : x.asyncAgents = y.asyncAgents) (h6 : x.ctaOf = y.ctaOf) (h7 : x.clusterOf = y.clusterOf)
    (h8 : x.region = y.region) (h9 : x.ctaCluster = y.ctaCluster) (h2 : x.links = y.links) (h5 : x.tag = y.tag)
    (h3 : ∀ l a b, x.hb l a b ↔ y.hb l a b) : x = y := by
  cases x; cases y
  simp only at h0 h4 h6 h7 h8 h9 h2 h5 h3
  subst h0 h4 h6 h7 h8 h9 h2 h5
  congr
  funext l a b
  exact propext (h3 l a b)

theorem InstView.ext' {x y : InstView} (h1 : x.inst = y.inst) (h2 : x.own = y.own)
    (h3 : ∀ l a b, x.hb l a b ↔ y.hb l a b) : x = y := by
  cases x; cases y
  simp only at h1 h2 h3
  subst h1 h2
  congr
  funext l a b
  exact propext (h3 l a b)

theorem ResidualView.ext' {x y : ResidualView} (h1 : x.events = y.events)
    (h3 : ∀ l a b, x.hb l a b ↔ y.hb l a b) : x = y := by
  cases x; cases y
  simp only at h1 h3
  subst h1
  congr
  funext l a b
  exact propext (h3 l a b)

/-- `PHB` is unchanged between events that removing accesses keeps. -/
theorem hb_drop_iff {es : Execution} {l : Loc} {keep : Event → Bool} {a b : Event}
    (ha : a ∈ (dropAccesses es keep).events) (hb : b ∈ (dropAccesses es keep).events) :
    PHB (dropAccesses es keep) l a b ↔ PHB es l a b :=
  ⟨PHB.undrop, fun h => h.drop ha hb⟩

theorem filter_drop {es : Execution} {keep : Event → Bool} {p : Event → Bool}
    (hp : ∀ e ∈ es.events, p e = true → (!e.op.isAccess || keep e) = true) :
    (dropAccesses es keep).events.filter p = es.events.filter p := by
  simp only [dropAccesses, List.filter_filter]
  apply List.filter_congr
  intro e he
  cases h : p e
  · simp
  · simp [hp e he h]

theorem viewsLocal : ViewsLocal := by
  intro es
  have links_eq : ∀ keep, (dropAccesses es keep).events.filter (·.op.isLink) = es.events.filter (·.op.isLink) :=
    fun keep => filter_drop fun e _ h => by simp [isAccess_of_isLink h]
  have kept : ∀ {keep : Event → Bool} {p : Event → Bool} {e : Event},
      (∀ e ∈ es.events, p e = true → (!e.op.isAccess || keep e) = true) →
      e ∈ es.events.filter p → e ∈ (dropAccesses es keep).events := by
    intro keep p e hp he
    obtain ⟨hm, hpe⟩ := List.mem_filter.mp he
    exact mem_drop.mpr ⟨hm, hp e hm hpe⟩
  have linkKept : ∀ keep : Event → Bool, ∀ e ∈ es.events, (fun e : Event => e.op.isLink) e = true →
      (!e.op.isAccess || keep e) = true := fun _ e _ h => by simp [isAccess_of_isLink h]
  refine ⟨?_, fun i => ?_, ?_, ?_⟩
  · apply LinkView.ext'
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · exact links_eq _
    · rfl
    intro l a b
    simp only [LinkView.untagged, linkView, links_eq]
    constructor
    · rintro ⟨ha, hb, h⟩
      exact ⟨ha, hb, ((xhb_drop_iff (kept (linkKept _) ha) (kept (linkKept _) hb)).mp h)⟩
    · rintro ⟨ha, hb, h⟩
      exact ⟨ha, hb, ((xhb_drop_iff (kept (linkKept _) ha) (kept (linkKept _) hb)).mpr h)⟩
  · have ownKept : ∀ e ∈ es.events, (fun e : Event => e.inst == some i) e = true →
        (!e.op.isAccess || (fun e : Event => e.inst == some i) e) = true := fun _ _ h => by simp [h]
    have own_eq := filter_drop ownKept
    have seenKept : ∀ {e}, e ∈ es.events.filter (·.inst == some i) ++ es.events.filter (·.op.isLink) →
        e ∈ (dropAccesses es (·.inst == some i)).events := by
      intro e he
      rcases List.mem_append.mp he with he | he
      · exact kept ownKept he
      · exact kept (linkKept _) he
    apply InstView.ext'
    · rfl
    · exact own_eq
    intro l a b
    simp only [instView, linkView, own_eq, links_eq]
    constructor
    · rintro ⟨ha, hb, h⟩
      exact ⟨ha, hb, (xhb_drop_iff (seenKept ha) (seenKept hb)).mp h⟩
    · rintro ⟨ha, hb, h⟩
      exact ⟨ha, hb, (xhb_drop_iff (seenKept ha) (seenKept hb)).mpr h⟩
  · have accKept : ∀ e ∈ es.events, (fun e : Event => e.inst == none) e = true →
        (!e.op.isAccess || (fun e : Event => e.inst == none) e) = true := by
      intro e _ h
      simp [h]
    have acc_eq := filter_drop accKept
    have seenKept : ∀ {e}, e ∈ es.events.filter (·.inst == none) ++ es.events.filter (·.op.isLink) →
        e ∈ (dropAccesses es (·.inst == none)).events := by
      intro e he
      rcases List.mem_append.mp he with he | he
      · exact kept accKept he
      · exact kept (linkKept _) he
    apply ResidualView.ext'
    · exact acc_eq
    intro l a b
    simp only [residualView, linkView, acc_eq, links_eq]
    constructor
    · rintro ⟨ha, hb, h⟩
      exact ⟨ha, hb, (xhb_drop_iff (seenKept ha) (seenKept hb)).mp h⟩
    · rintro ⟨ha, hb, h⟩
      exact ⟨ha, hb, (xhb_drop_iff (seenKept ha) (seenKept hb)).mpr h⟩
  · simp only [protocolView, dropAccesses, List.filter_filter]
    congr 1
    apply List.filter_congr
    intro e _
    cases e.op.isAccess <;> rfl

theorem tagsLocal : TagsLocal := by
  intro es g l k i hgi
  have kept : ∀ {e : Event}, e ∈ es.events → e.inst = some i → e ∈ (dropAccesses es (·.inst == some i)).events :=
    fun he hei => mem_drop.mpr ⟨he, by simp [hei]⟩
  have hk : (dropAccesses es (·.inst == some i)).kind = es.kind := rfl
  have notAcc : g.op.givesLoc l = true → g.op.isAccess = false := by
    intro h; cases hop : g.op <;> simp_all [Op.givesLoc, Op.isAccess]
  have fenceNotAcc : ∀ {f : Event}, FenceFor es f k l → f.op.isAccess = false := by
    rintro f ⟨_, _, hop, -⟩; simp [hop, Op.isAccess]
  constructor
  · rintro ⟨hgl, hgn, a, ha, hai, hka, hag, hno⟩
    refine ⟨hgl, hgn, a, (mem_drop.mp ha).1, hai, hk ▸ hka, hag.undrop, ?_⟩
    rintro ⟨f, hf, hff, haf, hfg⟩
    have hg' := mem_drop_of_not_access (keep := (·.inst == some i)) hag.undrop.mem_right' (notAcc hgl)
    have hf' := mem_drop_of_not_access (keep := (·.inst == some i)) hf (fenceNotAcc hff)
    exact hno ⟨f, hf', hff, haf.drop ha hf', hfg.drop hf' hg'⟩
  · rintro ⟨hgl, hgn, a, ha, hai, hka, hag, hno⟩
    have ha' := kept ha (hai.trans hgi)
    have hg' := mem_drop_of_not_access (keep := (·.inst == some i)) hag.mem_right' (notAcc hgl)
    refine ⟨hgl, hgn, a, ha', hai, hk ▸ hka, hag.drop ha' hg', ?_⟩
    rintro ⟨f, hf, hff, haf, hfg⟩
    exact hno ⟨f, (mem_drop.mp hf).1, hff, haf.undrop, hfg.undrop⟩

end MkSpec
