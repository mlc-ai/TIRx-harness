import MkSpec.Proof.HBView
import MkSpec.Proof.DisciplineSound

/-! Every timing of a disciplined program is correct: the generations, the Counter segments and `PHB` are the same
in each, so the discipline's orderings hold in each. -/

namespace MkSpec

/-! ### Lists without duplicates -/

theorem perm_split {α : Type} [DecidableEq α] {l1 l2 : List α} (h1 : l1.Nodup) (h2 : l2.Nodup) (hs : l1 ⊆ l2) :
    l2.Perm (l1 ++ l2.filter fun x => x ∉ l1) := by
  have hd : (l1 ++ l2.filter fun x => x ∉ l1).Nodup := by
    refine List.nodup_append.mpr ⟨h1, h2.filter _, fun a ha b hb => ?_⟩
    rintro rfl
    simp only [List.mem_filter, decide_eq_true_eq] at hb
    exact hb.2 ha
  refine (List.perm_ext_iff_of_nodup h2 hd).mpr fun a => ?_
  constructor
  · intro ha
    by_cases h : a ∈ l1
    · exact List.mem_append_left _ h
    · exact List.mem_append_right _ (List.mem_filter.mpr ⟨ha, by simp [h]⟩)
  · intro ha
    rcases List.mem_append.mp ha with h | h
    · exact hs h
    · exact (List.mem_filter.mp h).1

theorem sum_split {α : Type} [DecidableEq α] {l1 l2 : List α} (f : α → Nat) (h1 : l1.Nodup) (h2 : l2.Nodup)
    (hs : l1 ⊆ l2) : (l1.map f).sum + ((l2.filter fun x => x ∉ l1).map f).sum = (l2.map f).sum := by
  rw [List.Perm.sum_nat ((perm_split h1 h2 hs).map f), List.map_append, List.sum_append]

theorem sum_le_of_subset {α : Type} [DecidableEq α] {l1 l2 : List α} (f : α → Nat) (h1 : l1.Nodup) (h2 : l2.Nodup)
    (hs : l1 ⊆ l2) : (l1.map f).sum ≤ (l2.map f).sum := by
  have := sum_split f h1 h2 hs
  omega

theorem le_sum_of_mem' {l : List Nat} {x : Nat} (h : x ∈ l) : x ≤ l.sum := by
  induction l with
  | nil => simp at h
  | cons a t ih =>
    rcases List.mem_cons.mp h with rfl | h
    · simp
    · have := ih h; simp; omega

theorem sum_zero_of_all {l : List Nat} (h : ∀ y ∈ l, y = 0) : l.sum = 0 := by
  induction l with
  | nil => rfl
  | cons a t ih =>
    simp only [List.sum_cons, h a List.mem_cons_self, ih fun y hy => h y (List.mem_cons_of_mem _ hy)]

theorem sum_lt_of_missing {α : Type} [DecidableEq α] {l1 l2 : List α} (f : α → Nat) (h1 : l1.Nodup)
    (h2 : l2.Nodup) (hs : l1 ⊆ l2) {c : α} (hc : c ∈ l2) (hc1 : c ∉ l1) : (l1.map f).sum + f c ≤ (l2.map f).sum := by
  have := sum_split f h1 h2 hs
  have hmem : c ∈ l2.filter fun x => x ∉ l1 := List.mem_filter.mpr ⟨hc, by simp [hc1]⟩
  have : f c ≤ ((l2.filter fun x => x ∉ l1).map f).sum :=
    le_sum_of_mem' (List.mem_map_of_mem hmem)
  omega

/-- If a sub-collection sums to as much, it holds every member that counts. -/
theorem mem_of_sum_eq {α : Type} [DecidableEq α] {l1 l2 : List α} (f : α → Nat) (h1 : l1.Nodup) (h2 : l2.Nodup)
    (hs : l1 ⊆ l2) (he : (l2.map f).sum ≤ (l1.map f).sum) {c : α} (hc : c ∈ l2) (hpos : 0 < f c) : c ∈ l1 := by
  refine Classical.byContradiction fun hc1 => ?_
  have := sum_lt_of_missing f h1 h2 hs hc hc1
  omega

theorem length_filter_eq_sum {α : Type} (p : α → Bool) (l : List α) :
    (l.filter p).length = (l.map fun x => if p x then 1 else 0).sum := by
  induction l with
  | nil => rfl
  | cons a t ih => by_cases h : p a <;> simp [List.filter_cons, h, ih] <;> omega

/-! ### One instruction in two timings -/

/-- An operation with the fields timing decides set to 0, and `initWait` read as a wait of parity 1. -/
def Op.shape : Op → Op
  | .arrive o _ rel s => .arrive o 0 rel s
  | .expectTx o _ => .expectTx o 0
  | .wait o _ acq s => .wait o 0 acq s
  | .initWait o acq s => .wait o 0 acq s
  | .wordStore w _ rel s n => .wordStore w 0 rel s n
  | .wordRmw w _ rel acq s n ret => .wordRmw w 0 rel acq s n ret
  | .wordLoad w _ acq s n => .wordLoad w 0 acq s n
  | o => o

theorem Op.Retime.shape {own : Bool} {a b : Op} (h : Op.Retime own a b) : a.shape = b.shape := by
  cases a <;> cases b <;> simp_all [Op.Retime, Op.shape]

/-- An operation timing decides nothing about. -/
def Op.fixed : Op → Bool
  | .arrive .. | .expectTx .. | .wait .. | .initWait .. | .wordStore .. | .wordRmw .. | .wordLoad .. => false
  | _ => true

theorem Op.shape_of_fixed {a : Op} (h : a.fixed = true) : a.shape = a := by
  cases a <;> simp_all [Op.fixed, Op.shape]

theorem Op.fixed_shape (a : Op) : a.shape.fixed = a.fixed := by cases a <;> rfl

theorem Op.Retime.eq_of_fixed {own : Bool} {a b : Op} (h : Op.Retime own a b) (ha : a.fixed = true) : b = a := by
  have hs := h.shape
  have hb : b.fixed = true := by rw [← Op.fixed_shape, ← hs, Op.fixed_shape, ha]
  rw [← Op.shape_of_fixed hb, ← hs, Op.shape_of_fixed ha]

theorem Op.isAccess_shape (a : Op) : a.shape.isAccess = a.isAccess := by cases a <;> rfl
theorem Op.isLink_shape (a : Op) : a.shape.isLink = a.isLink := by cases a <;> rfl
theorem Op.reads_shape (a : Op) : a.shape.reads = a.reads := by cases a <;> rfl
theorem Op.writes_shape (a : Op) : a.shape.writes = a.writes := by cases a <;> rfl
theorem Op.wordLocs_shape (a : Op) : a.shape.wordLocs = a.wordLocs := by cases a <;> rfl
theorem Op.wordScope_shape (a : Op) : a.shape.wordScope = a.wordScope := by cases a <;> rfl
theorem Op.target_shape (a : Op) : a.shape.target = a.target := by cases a <;> rfl
theorem Op.releases_shape (a : Op) : a.shape.releases = a.releases := by cases a <;> rfl
theorem Op.contrib_shape (a : Op) : a.shape.contrib = a.contrib.map fun x => (x.1, 0) := by cases a <;> rfl

theorem Op.Retime.contrib_obj {own : Bool} {a b : Op} (h : Op.Retime own a b) {y : Obj × Nat}
    (hy : b.contrib = some y) : ∃ x, a.contrib = some x ∧ x.1 = y.1 := by
  have := h.shape
  have h2 : a.shape.contrib = b.shape.contrib := by rw [this]
  rw [Op.contrib_shape, Op.contrib_shape, hy] at h2
  cases ha : a.contrib with
  | none => simp [ha] at h2
  | some x => simp only [ha, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h2; exact ⟨x, rfl, h2.1⟩

theorem Op.Retime.isAccess {own : Bool} {a b : Op} (h : Op.Retime own a b) : b.isAccess = a.isAccess := by
  rw [← Op.isAccess_shape, ← h.shape, Op.isAccess_shape]
theorem Op.Retime.isLink {own : Bool} {a b : Op} (h : Op.Retime own a b) : b.isLink = a.isLink := by
  rw [← Op.isLink_shape, ← h.shape, Op.isLink_shape]
theorem Op.Retime.reads {own : Bool} {a b : Op} (h : Op.Retime own a b) : b.reads = a.reads := by
  rw [← Op.reads_shape, ← h.shape, Op.reads_shape]
theorem Op.Retime.writes {own : Bool} {a b : Op} (h : Op.Retime own a b) : b.writes = a.writes := by
  rw [← Op.writes_shape, ← h.shape, Op.writes_shape]
theorem Op.Retime.wordLocs {own : Bool} {a b : Op} (h : Op.Retime own a b) : b.wordLocs = a.wordLocs := by
  rw [← Op.wordLocs_shape, ← h.shape, Op.wordLocs_shape]
theorem Op.Retime.wordScope {own : Bool} {a b : Op} (h : Op.Retime own a b) : b.wordScope = a.wordScope := by
  rw [← Op.wordScope_shape, ← h.shape, Op.wordScope_shape]
theorem Op.Retime.target {own : Bool} {a b : Op} (h : Op.Retime own a b) : b.target = a.target := by
  rw [← Op.target_shape, ← h.shape, Op.target_shape]
theorem Op.Retime.releases {own : Bool} {a b : Op} (h : Op.Retime own a b) : b.releases = a.releases := by
  rw [← Op.releases_shape, ← h.shape, Op.releases_shape]

/-- `e` of `es` and `e'` of `es'` are one instruction. -/
def Corr (es es' : Execution) (e e' : Event) : Prop := e ∈ es.events ∧ e' ∈ es'.events ∧ es.SameInstr es' e e'

theorem Corr.right_unique {es es' : Execution} (wf' : IsExecution es') {e e1 e2 : Event} (h1 : Corr es es' e e1)
    (h2 : Corr es es' e e2) : e1 = e2 :=
  wf'.unique e1 h1.2.1 e2 h2.2.1 (h1.2.2.1.trans h2.2.2.1.symm) (h1.2.2.2.1.trans h2.2.2.2.1.symm)

theorem Corr.left_unique {es es' : Execution} (wf : IsExecution es) {e1 e2 e' : Event} (h1 : Corr es es' e1 e')
    (h2 : Corr es es' e2 e') : e1 = e2 :=
  wf.unique e1 h1.1 e2 h2.1 (h1.2.2.1.symm.trans h2.2.2.1) (h1.2.2.2.1.symm.trans h2.2.2.2.1)

theorem Corr.eq_of_fixed {es es' : Execution} {e e' : Event} (h : Corr es es' e e') (hf : e.op.fixed = true) : e' = e := by
  obtain ⟨-, -, ht, hi, hn, hr, -⟩ := h
  have hop := hr.eq_of_fixed hf
  cases e; cases e'
  simp_all

end MkSpec

namespace MkSpec

/-! ### Synchronization order through blocking operations -/

/-- Extra synchronization edges the proof can use: from a blocking operation to a synchronization event, and on to
that event's thread's later ones (the lanes of a warp kept together). -/
def ExOk (es : Execution) (ex : Event → Event → Prop) : Prop :=
  ∀ a b, ex a b → a ∈ es.events ∧ b ∈ es.events ∧ es.Blocking a ∧ b.op.isAccess = false ∧
    ∀ c ∈ es.events, c.thread = b.thread → b.idx < c.idx → c.op.isAccess = false → ex a c

theorem exOk_none (es : Execution) : ExOk es fun _ _ => False := fun _ _ h => h.elim

theorem exOk_conv {es : Execution} (wf : IsExecution es) : ExOk es es.ConvEdge := by
  rintro a b ⟨ha, hb, hw, hbl, hs, hn, hact, hna, hnb⟩
  refine ⟨ha, hb, hbl, hn, fun c hc hct hci hca => ⟨ha, hc, by rw [hw, hct], hbl, ?_, hca, by rw [hct]; exact hact, hna,
    by rw [hct]; exact hnb⟩⟩
  exact Nat.lt_of_lt_of_le hs (wf.stepMono b hb c hc hct.symm hci)

/-- One edge of `SBw`. -/
def SBEdge (es : Execution) (ex : Event → Event → Prop) (a b : Event) : Prop :=
  PhysEdge es a b ∨ (∃ o g acq s, a ∈ es.events ∧ b ∈ es.events ∧ a.op.contrib = some (o, g) ∧ b.op = .wait o g acq s) ∨
    es.CounterEdge a b ∨ ex a b

theorem sb_iff {es : Execution} {ex : Event → Event → Prop} {a b : Event} :
    SBw es True ex a b ↔ Relation.TransGen (SBEdge es ex) a b := by
  constructor
  · intro h
    induction h with
    | phys h => exact .single (.inl h)
    | gen hc hw hco hwo => exact .single (.inr (.inl ⟨_, _, _, _, hc, hw, hco, hwo⟩))
    | counter h _ => exact .single (.inr (.inr (.inl h)))
    | extra h => exact .single (.inr (.inr (.inr h)))
    | trans _ _ ih1 ih2 => exact ih1.trans ih2
  · intro h
    have base : ∀ {x y}, SBEdge es ex x y → SBw es True ex x y := by
      rintro x y (h | ⟨o, g, acq, s, hx, hy, hco, hwo⟩ | h | h)
      · exact .phys h
      · exact .gen hx hy hco hwo
      · exact .counter h (.inl trivial)
      · exact .extra h
    induction h with
    | single e => exact base e
    | tail _ e ih => exact .trans ih (base e)

theorem SBEdge.mem {es : Execution} {ex : Event → Event → Prop} (hex : ExOk es ex) {a b : Event}
    (h : SBEdge es ex a b) : a ∈ es.events ∧ b ∈ es.events := by
  rcases h with h | ⟨_, _, _, _, ha, hb, _⟩ | h | h
  · cases h <;> simp_all
  · exact ⟨ha, hb⟩
  · exact CounterEdge.mem h
  · exact ⟨(hex _ _ h).1, (hex _ _ h).2.1⟩

/-- What reaches `m` in synchronization order from a blocking operation reaches it through a blocking operation of
`m`'s thread or one with an extra edge to `m`, unless `m` is an asynchronous operation's. -/
theorem last_blocking {es : Execution} {ex : Event → Event → Prop} (hex : ExOk es ex) {y m : Event}
    (hy : es.Blocking y) (h : SBw es True ex y m) :
    (∃ i ∈ es.events, i.op = .issue m.thread ∧ (i = y ∨ SBw es True ex y i)) ∨ ∃ z ∈ es.events, es.Blocking z ∧ (z.thread = m.thread ∧ z.idx ≤ m.idx ∨ ex z m) ∧
      (z = y ∨ SBw es True ex y z) := by
  have step : ∀ {k m}, SBEdge es ex k m → (k = y ∨ SBw es True ex y k) →
      ((∃ i ∈ es.events, i.op = .issue k.thread ∧ (i = y ∨ SBw es True ex y i)) ∨ ∃ z ∈ es.events, es.Blocking z ∧ (z.thread = k.thread ∧ z.idx ≤ k.idx ∨ ex z k) ∧
        (z = y ∨ SBw es True ex y z)) →
      SBw es True ex y m →
      (∃ i ∈ es.events, i.op = .issue m.thread ∧ (i = y ∨ SBw es True ex y i)) ∨ ∃ z ∈ es.events, es.Blocking z ∧ (z.thread = m.thread ∧ z.idx ≤ m.idx ∨ ex z m) ∧
        (z = y ∨ SBw es True ex y z) := by
    intro k m e hyk hk hym
    have hm := (SBEdge.mem hex e).2
    rcases e with e | ⟨o, g, acq, s, -, -, -, hwo⟩ | e | e
    · cases e with
      | block hk' _ ht hi hbl _ => exact .inr ⟨k, hk', hbl, .inl ⟨ht, Nat.le_of_lt hi⟩, hyk⟩
      | target _ _ ht hi _ heq =>
        rcases hk with hag | ⟨z, hz, hzb, hzr, hzy⟩
        · exact .inl (ht ▸ hag)
        · refine .inr ⟨z, hz, hzb, ?_, hzy⟩
          rcases hzr with ⟨hzt, hzi⟩ | hzk
          · exact .inl ⟨hzt.trans ht, Nat.le_trans hzi (Nat.le_of_lt hi)⟩
          · refine .inr ((hex _ _ hzk).2.2.2.2 m hm ht.symm hi (isAccess_of_target ?_))
            rw [← heq]; assumption
      | release _ _ ht hi _ _ hr =>
        rcases hk with hag | ⟨z, hz, hzb, hzr, hzy⟩
        · exact .inl (ht ▸ hag)
        · refine .inr ⟨z, hz, hzb, ?_, hzy⟩
          rcases hzr with ⟨hzt, hzi⟩ | hzk
          · exact .inl ⟨hzt.trans ht, Nat.le_trans hzi (Nat.le_of_lt hi)⟩
          · exact .inr ((hex _ _ hzk).2.2.2.2 m hm ht.symm hi (Op.isAccess_of_releases hr))
      | agent _ _ ht hi _ _ hmn _ =>
        rcases hk with hag | ⟨z, hz, hzb, hzr, hzy⟩
        · exact .inl (ht ▸ hag)
        · refine .inr ⟨z, hz, hzb, ?_, hzy⟩
          rcases hzr with ⟨hzt, hzi⟩ | hzk
          · exact .inl ⟨hzt.trans ht, Nat.le_trans hzi (Nat.le_of_lt hi)⟩
          · exact .inr ((hex _ _ hzk).2.2.2.2 m hm ht.symm hi hmn)
      | issue hi _ hop _ => exact .inl ⟨k, hi, hop, hyk⟩
      | observe _ _ h =>
        have hb : es.Blocking m := by
          rcases h with ⟨_, h⟩ | ⟨_, h⟩
          · exact .inr (.inr (.inl ⟨_, _, h⟩))
          · exact .inr (.inr (.inl ⟨_, _, h⟩))
        exact .inr ⟨m, hm, hb, .inl ⟨rfl, Nat.le_refl _⟩, .inr hym⟩
    · exact .inr ⟨m, hm, .inl ⟨o, g, acq, s, hwo⟩, .inl ⟨rfl, Nat.le_refl _⟩, .inr hym⟩
    · obtain ⟨w, _, r, T, _, _, hr, _⟩ := e
      exact .inr ⟨m, hm, .inr (.inr (.inr ⟨w, T, r, hr⟩)), .inl ⟨rfl, Nat.le_refl _⟩, .inr hym⟩
    · obtain ⟨hk', -, hbl, -, -⟩ := hex _ _ e
      exact .inr ⟨k, hk', hbl, .inr e, hyk⟩
  have h' := sb_iff.mp h
  induction h' with
  | single e =>
    exact step e (.inl rfl) (.inr ⟨y, (SBEdge.mem hex e).1, hy, .inl ⟨rfl, Nat.le_refl _⟩, .inl rfl⟩)
      (sb_iff.mpr (.single e))
  | tail hyk e ih => exact step e (.inr (sb_iff.mpr hyk)) (ih (sb_iff.mpr hyk)) (sb_iff.mpr (.tail hyk e))

end MkSpec

namespace MkSpec

theorem sb_po {es : Execution} {ex : Event → Event → Prop} (hex : ExOk es ex) {y m v : Event} (hy : es.Blocking y) (hym : y = m ∨ SBw es True ex y m)
    (hm : m ∈ es.events) (hv : v ∈ es.events) (hma : m.op.isAccess = false) (hva : v.op.isAccess = false)
    (ht : m.thread = v.thread) (hi : m.idx < v.idx) : SBw es True ex y v := by
  rcases hym with rfl | hym
  · exact .phys (.block hm hv ht hi hy hva)
  · rcases last_blocking hex hy hym with hag | ⟨z, hz, hzb, hzr, hzy⟩
    · obtain ⟨i, hi', hop, hiy⟩ := hag
      have hiv : SBw es True ex i v := .phys (.issue hi' hv (by rw [hop, ht]) hva)
      rcases hiy with rfl | hiy
      · exact hiv
      · exact .trans hiy hiv
    · have hzv : SBw es True ex z v := by
        rcases hzr with ⟨hzt, hzi⟩ | hzm
        · exact .phys (.block hz hv (hzt.trans ht) (Nat.lt_of_le_of_lt hzi hi) hzb hva)
        · exact .extra ((hex _ _ hzm).2.2.2.2 v hv ht.symm hi hva)
      rcases hzy with rfl | hzy
      · exact hzv
      · exact .trans hzy hzv

theorem RelPoint.sb {es : Execution} {ex : Event → Event → Prop} (hex : ExOk es ex) {l : Loc} {y x a : Event} {rel : Bool} {sa sx : Scope} (hy : es.Blocking y)
    (hyx : y = x ∨ SBw es True ex y x) (hx : RelPoint es l x a rel sa sx) (ha : a ∈ es.events) (haa : a.op.isAccess = false) :
    y = a ∨ SBw es True ex y a := by
  rcases hx with ⟨rfl, -⟩ | ⟨hxm, ht, hi, acq, sp, hop, -⟩
  · exact hyx
  · exact .inr (sb_po hex hy hyx hxm ha (by simp [hop, Op.isAccess]) haa ht hi)

theorem AcqPoint.sb {es : Execution} {ex : Event → Event → Prop} {l : Loc} {b y : Event} {acq : Bool} {sb sy : Scope} (hb : es.Blocking b)
    (h : AcqPoint es l b y acq sb sy) (hbm : b ∈ es.events) : b = y ∨ SBw es True ex b y := by
  rcases h with ⟨rfl, -⟩ | ⟨hym, ht, hi, rel, sp, hop, -⟩
  · exact .inl rfl
  · exact .inr (.phys (.block hbm hym ht.symm hi hb (by simp [hop, Op.isAccess])))

/-- A blocking operation before a synchronization edge of `PHB` is before its end. -/
theorem sb_of_sync {es : Execution} {ex : Event → Event → Prop} (hex : ExOk es ex) {l : Loc} {y m v : Event} (hy : es.Blocking y) (hym : y = m ∨ SBw es True ex y m)
    (e : PSyncEdge es l m v) : SBw es True ex y v := by
  cases e with
  | @sw a0 b0 _ _ o g rel acq sa sb sx sy ha hb hoa hob hx hy' _ _ =>
    have hya := hx.sb hex hy hym ha (by simp [hoa, Op.isAccess])
    have hbb : es.Blocking b0 := .inl ⟨_, _, _, _, hob⟩
    have hab : SBw es True ex a0 b0 := .gen ha hb (by simp [hoa, Op.contrib]) hob
    have hyb : SBw es True ex y b0 := by
      rcases hya with rfl | hya
      · exact hab
      · exact .trans hya hab
    rcases hy'.sb hbb hb with rfl | hbv
    · exact hyb
    · exact .trans hyb hbv
  | @counter a0 b0 _ _ w k r rel acq sa sb sx sy hce hw hr hx hy' _ =>
    obtain ⟨ha, hb⟩ := CounterEdge.mem hce
    have hya := hx.sb hex hy hym ha (isAccess_of_wordWrite hw)
    have hbb : es.Blocking b0 := by
      obtain ⟨w, _, r, T, _, _, hrd, _⟩ := id hce
      exact .inr (.inr (.inr ⟨w, T, r, hrd⟩))
    have hab : SBw es True ex a0 b0 := .counter hce (.inl trivial)
    have hyb : SBw es True ex y b0 := by
      rcases hya with rfl | hya
      · exact hab
      · exact .trans hya hab
    rcases hy'.sb hbb hb with rfl | hbv
    · exact hyb
    · exact .trans hyb hbv
  | observe ha hb h =>
    have hav : SBw es True ex m v := .phys (.observe ha hb h)
    rcases hym with rfl | hym
    · exact hav
    · exact .trans hym hav


/-- A blocking operation before an edge of `PHB`, between synchronization events, is before its end. -/
theorem sb_of_edge {es : Execution} {ex : Event → Event → Prop} (hex : ExOk es ex) {l : Loc} {y m v : Event} (hy : es.Blocking y) (hym : y = m ∨ SBw es True ex y m)
    (e : Edge es l m v) (hma : m.op.isAccess = false) (hva : v.op.isAccess = false) : SBw es True ex y v := by
  have hm := e.mem_left
  have hv := e.mem_right
  cases e with
  | po _ _ ht hi => exact sb_po hex hy hym hm hv hma hva ht hi
  | sw ha hb hoa hob hx hy' h1 h2 h3 => exact sb_of_sync hex hy hym (.sw ha hb hoa hob hx hy' h1 h2 h3)
  | counter hce hw hr hx hy' hs' => exact sb_of_sync hex hy hym (.counter hce hw hr hx hy' hs')
  | observe ha hb h => exact sb_of_sync hex hy hym (.observe (l := l) ha hb h)
  | carry e _ hb' =>
    obtain ⟨hbm, hba, i, hi, hit, hidx, hop⟩ := hb'
    have h1 := sb_of_sync hex hy hym e
    have h2 := sb_po hex hy (.inr h1) e.mem_right hi e.not_access_right (by simp [hop, Op.isAccess]) hit.symm hidx
    exact .trans h2 (.phys (.issue hi hbm hop hba))
  | fenced h =>
    obtain ⟨hf, ⟨sp, hfop, -⟩, hbm, hba, i, hi, hit, hidx, hop⟩ := h
    have h2 := sb_po hex hy hym hf hi (by simp [hfop, Op.isAccess]) (by simp [hop, Op.isAccess]) hit.symm hidx
    exact .trans h2 (.phys (.issue hi hbm hop hba))

end MkSpec

namespace MkSpec

/-! ### Generations close in order -/

theorem ClosedBefore.mono {es : Execution} {τ : Event → Nat} {o : Obj} {g t t' : Nat}
    (h : es.ClosedBefore τ o g t) (ht : t ≤ t') : es.ClosedBefore τ o g t' :=
  ⟨h.1, fun c hc => Nat.lt_of_lt_of_le (h.2 c hc) ht⟩

theorem exists_counted {es : Execution} {o : Obj} {g : Nat} (hpos : 0 < es.count o g) (h : es.Closed o g) :
    ∃ c ∈ es.contribs o g, 0 < es.weight c := by
  refine Classical.byContradiction fun hn => ?_
  have : ((es.contribs o g).map es.weight).sum = 0 := by
    refine sum_zero_of_all fun y hy => ?_
    obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hy
    exact Nat.eq_zero_of_not_pos fun hp => hn ⟨c, hc, hp⟩
  have := h.1
  omega

theorem Timed.closedBefore_lt {es : Execution} {τ : Event → Nat} (hT : Timed es τ) (hpos : ∀ o g, 0 < es.count o g)
    {o : Obj} {g g' t : Nat} (h : es.ClosedBefore τ o g t) (hlt : g' < g) : es.ClosedBefore τ o g' t := by
  obtain ⟨c, hc, -⟩ := exists_counted (hpos o g) h.1
  exact ClosedBefore.mono ((hT.current o g c hc).1 g' hlt) (Nat.le_of_lt (h.2 c hc))

theorem Timed.closedBefore_le {es : Execution} {τ : Event → Nat} (hT : Timed es τ) (hpos : ∀ o g, 0 < es.count o g)
    {o : Obj} {g g' t : Nat} (h : es.ClosedBefore τ o g t) (hle : g' ≤ g) : es.ClosedBefore τ o g' t := by
  rcases Nat.lt_or_eq_of_le hle with hlt | rfl
  · exact hT.closedBefore_lt hpos h hlt
  · exact h

theorem Timed.closed_lt {es : Execution} {τ : Event → Nat} (hT : Timed es τ) (hpos : ∀ o g, 0 < es.count o g)
    {o : Obj} {g g' : Nat} (h : es.Closed o g) (hlt : g' < g) : es.Closed o g' := by
  obtain ⟨c, hc, -⟩ := exists_counted (hpos o g) h
  exact ((hT.current o g c hc).1 g' hlt).1

theorem CurrentAtEnd.unique {es : Execution} {o : Obj} {c c' : Nat} (h : es.CurrentAtEnd o c)
    (h' : es.CurrentAtEnd o c') : c = c' := by
  rcases Nat.lt_trichotomy c c' with hlt | heq | hgt
  · exact absurd (h'.1 c hlt) h.2
  · exact heq
  · exact absurd (h.1 c' hgt) h'.2

/-! ### Counting contributions -/

/-- A sub-collection without some arrivals does not have them all. -/
theorem not_closes_missing_weight {es : Execution} {o : Obj} {g : Nat} {S A : List Event} (hS : S.Nodup)
    (hA : A.Nodup) (hsub : S ⊆ A) (hb : (A.map es.weight).sum ≤ es.count o g) {c : Event} (hc : c ∈ A)
    (hw : 0 < es.weight c) (hcS : c ∉ S) : ¬ es.Closes o g S := by
  intro h
  have h1 := h.1
  have := sum_lt_of_missing es.weight hS hA hsub hc hcS
  omega

theorem weight_mem_of_closes {es : Execution} {o : Obj} {g : Nat} {S A : List Event} (hS : S.Nodup)
    (hA : A.Nodup) (hsub : S ⊆ A) (hb : (A.map es.weight).sum ≤ es.count o g) (h : es.Closes o g S)
    {c : Event} (hc : c ∈ A) (hw : 0 < es.weight c) : c ∈ S :=
  Classical.byContradiction fun hcS => not_closes_missing_weight hS hA hsub hb hc hw hcS h

/-- A sub-collection holding every expected byte but missing a completion does not close. -/
theorem not_closes_missing_completion {es : Execution} {o : Obj} {g : Nat} {S A : List Event} (hS : S.Nodup)
    (hA : A.Nodup) (hsub : S ⊆ A) (hexp : ∀ x ∈ A, 0 < es.expected x → x ∈ S)
    (hov : (A.map es.completed).sum ≤ (A.map es.expected).sum) {c : Event} (hc : c ∈ A) (hcp : 0 < es.completed c)
    (hcS : c ∉ S) : ¬ es.Closes o g S := by
  intro h
  have h2 := h.2
  have hc1 := sum_lt_of_missing es.completed hS hA hsub hc hcS
  have he1 : (A.map es.expected).sum ≤ (S.map es.expected).sum := by
    have := sum_split es.expected hS hA hsub
    have hz : ((A.filter fun x => x ∉ S).map es.expected).sum = 0 := by
      have : ∀ y ∈ (A.filter fun x => x ∉ S).map es.expected, y = 0 := by
        intro y hy
        obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy
        obtain ⟨hxA, hxS⟩ := List.mem_filter.mp hx
        have hxS' : x ∉ S := by simpa using hxS
        refine Classical.byContradiction fun hne => hxS' (hexp x hxA (Nat.pos_of_ne_zero hne))
      exact sum_zero_of_all this
    omega
  omega

end MkSpec

namespace MkSpec

/-! ### What one instruction keeps across timings -/

section Corr

variable {es es' : Execution} (hR : Retimed es es')
include hR

theorem Retimed.txAgents : es'.txAgents = es.txAgents := hR.launch.2.2.2.1
theorem Retimed.via : es'.via = es.via := hR.launch.2.2.1
theorem Retimed.count : es'.count = es.count := hR.launch.2.2.2.2.2.2.2.1
theorem Retimed.words : es'.words = es.words := hR.launch.1
theorem Retimed.asyncAgents : es'.asyncAgents = es.asyncAgents := hR.launch.2.1
theorem Retimed.region : es'.region = es.region := hR.launch.2.2.2.2.2.2.2.2.2.2.1
theorem Retimed.ctaOf : es'.ctaOf = es.ctaOf := hR.launch.2.2.2.2.2.2.2.2.1
theorem Retimed.clusterOf : es'.clusterOf = es.clusterOf := hR.launch.2.2.2.2.2.2.2.2.2.1
theorem Retimed.ctaCluster : es'.ctaCluster = es.ctaCluster := hR.launch.2.2.2.2.2.2.2.2.2.2.2.1
theorem Retimed.execOnly : es'.execOnly = es.execOnly := hR.launch.2.2.2.2.2.2.2.2.2.2.2.2.1
theorem Retimed.senseWord : es'.senseWord = es.senseWord := hR.launch.2.2.2.2.2.2.2.2.2.2.2.2.2.1
theorem Retimed.pubWord : es'.pubWord = es.pubWord := hR.launch.2.2.2.2.2.2.2.2.2.2.2.2.2.2
theorem Retimed.launchValue : es'.launchValue = es.launchValue := hR.launch.2.2.2.2.2.1
theorem Retimed.declared : es'.declared = es.declared := hR.launch.2.2.2.2.2.2.1
theorem Retimed.bulkAgents : es'.bulkAgents = es.bulkAgents := hR.launch.2.2.2.2.1

theorem Retimed.counterCall {e e' : Event} (h : es.SameInstr es' e e') : es'.counterCall e' = es.counterCall e := by
  simp only [Execution.counterCall, h.2.2.2.2.1, hR.via]

theorem Retimed.counted {e e' : Event} (h : es.SameInstr es' e e') : es'.counted e' = es.counted e := by
  have hs := h.2.2.2.1.shape
  simp only [Execution.counted, h.1, hR.txAgents]
  cases ha : e.op <;> cases hb : e'.op <;> simp_all [Op.shape]

theorem Retimed.weight {e e' : Event} (h : es.SameInstr es' e e') : es'.weight e' = es.weight e := by
  simp only [Execution.weight, hR.counted h, h.2.2.2.2.2.1]

theorem Retimed.expected {e e' : Event} (h : es.SameInstr es' e e') : es'.expected e' = es.expected e := by
  have hs := h.2.2.2.1.shape
  simp only [Execution.expected, h.1, hR.txAgents, h.2.2.2.2.2.2.1]
  cases ha : e.op <;> cases hb : e'.op <;> simp_all [Op.shape]

theorem Retimed.completed {e e' : Event} (h : es.SameInstr es' e e') : es'.completed e' = es.completed e := by
  have hs := h.2.2.2.1.shape
  simp only [Execution.completed, h.1, hR.txAgents, h.2.2.2.2.2.2.1]
  cases ha : e.op <;> cases hb : e'.op <;> simp_all [Op.shape]

end Corr

open Classical in
/-- The instruction of `es` that `e'` runs. -/
noncomputable def origOf (es es' : Execution) (e' : Event) : Event :=
  if h : ∃ e ∈ es.events, es.SameInstr es' e e' then h.choose else e'

theorem corr_origOf {es es' : Execution} (hR : Retimed es es') {e' : Event} (he' : e' ∈ es'.events) :
    Corr es es' (origOf es es' e') e' := by
  have h := hR.same e' he'
  unfold origOf
  rw [dite_cond_eq_true (eq_true h)]
  exact ⟨h.choose_spec.1, he', h.choose_spec.2⟩

theorem origOf_eq {es es' : Execution} (wf : IsExecution es) (hR : Retimed es es') {e e' : Event}
    (h : Corr es es' e e') : origOf es es' e' = e :=
  Corr.left_unique wf (corr_origOf hR h.2.1) h

theorem origOf_inj {es es' : Execution} (wf' : IsExecution es') (hR : Retimed es es') {e1 e2 : Event}
    (h1 : e1 ∈ es'.events) (h2 : e2 ∈ es'.events) (h : origOf es es' e1 = origOf es es' e2) : e1 = e2 := by
  have c1 := corr_origOf hR h1
  have c2 := corr_origOf hR h2
  rw [h] at c1
  exact Corr.right_unique wf' c1 c2

end MkSpec

namespace MkSpec

/-! ### The setting -/

/-- An execution the discipline keeps orderly, and another timing of its program; `ex` are the extra
synchronization edges the generation order may use (none, or the lanes of a warp kept together), which both timings
respect. -/
structure Setting (es es' : Execution) (τ τ' : Event → Nat) (ex : Event → Event → Prop) : Prop where
  wf : IsExecution es
  wf' : IsExecution es'
  hT : Timed es τ
  hT' : Timed es' τ'
  hR : Retimed es es'
  d : Orderly es
  hp : ProtocolOK es
  hg : GenOrderWith es (SBw es True ex)
  hc : CounterFixedWith es (PHB es)
  hex : ExOk es ex
  exTime : ∀ a b, ex a b → τ a < τ b
  exTime' : ∀ a b, ex a b → ∀ b' ∈ es'.events, es.SameInstr es' b b' →
    ∃ a' ∈ es'.events, es.SameInstr es' a a' ∧ τ' a' < τ' b'

section Main

variable {es es' : Execution} {τ τ' : Event → Nat} {ex : Event → Event → Prop} (S : Setting es es' τ τ' ex)
include S


theorem Setting.ran {e : Event} (he : e ∈ es.events) (h : es.Ran es' e) : ∃ e' ∈ es'.events, Corr es es' e e' := by
  obtain ⟨e', he', hs⟩ := h
  exact ⟨e', he', he, he', hs⟩

theorem Setting.corr_thread {e e' : Event} (h : Corr es es' e e') : e'.thread = e.thread := h.2.2.1
theorem Setting.corr_idx {e e' : Event} (h : Corr es es' e e') : e'.idx = e.idx := h.2.2.2.1
theorem Setting.corr_access {e e' : Event} (h : Corr es es' e e') : e'.op.isAccess = e.op.isAccess :=
  h.2.2.2.2.2.1.isAccess

theorem Setting.blocking {e e' : Event} (h : Corr es es' e e') (hb : es.Blocking e) : es'.Blocking e' := by
  have hs := h.2.2.2.2.2.1.shape
  rcases hb with ⟨o, g, acq, s, hop⟩ | ⟨o, acq, s, hop⟩ | ⟨t, r, hop⟩ | ⟨w, T, r, -, hc, acq, s, n, hop⟩
  · rw [hop] at hs
    cases hb : e'.op <;> simp_all [Op.shape]
    · exact .inl ⟨_, _, _, _, hb⟩
    · exact .inr (.inl ⟨_, _, _, hb⟩)
  · rw [hop] at hs
    cases hb : e'.op <;> simp_all [Op.shape]
    · exact .inl ⟨_, _, _, _, hb⟩
    · exact .inr (.inl ⟨_, _, _, hb⟩)
  · rw [h.eq_of_fixed (by simp [hop, Op.fixed])]
    exact .inr (.inr (.inl ⟨t, r, hop⟩))
  · rw [hop] at hs
    cases hb : e'.op <;> simp_all [Op.shape]
    rename_i w' r' acq' s' n'
    obtain ⟨rfl, -, -, -⟩ := hs
    exact .inr (.inr (.inr ⟨w, T, r', h.2.1, (S.hR.counterCall h.2.2).trans hc, acq', s', n', hb⟩))

theorem Setting.isAgent {x x' : Event} (h : Corr es es' x x') (hag : es.IsAgent x.thread) : es'.IsAgent x'.thread := by
  obtain ⟨i, hi, hop⟩ := hag
  obtain ⟨i', hi', hc⟩ := S.ran hi (S.hR.issued i hi x h.1 hop ⟨x', h.2.1, h.2.2⟩)
  rw [hc.eq_of_fixed (by simp [hop, Op.fixed])] at hi'
  exact ⟨i, hi', by rw [hop, S.corr_thread h]⟩

theorem Setting.isAgent_of {x x' : Event} (h : Corr es es' x x') (hag : es'.IsAgent x'.thread) : es.IsAgent x.thread := by
  obtain ⟨i, hi, hop⟩ := hag
  have hc := corr_origOf S.hR hi
  have hf := hc.eq_of_fixed (by rw [← Op.fixed_shape, hc.2.2.2.2.2.1.shape, Op.fixed_shape]; simp [hop, Op.fixed])
  have h1 := hc.1
  rw [← hf] at h1
  exact ⟨i, h1, by rw [hop, S.corr_thread h]⟩

theorem Setting.physEdge {x x' e e' : Event} (hx : Corr es es' x x') (he : Corr es es' e e') (h : PhysEdge es x e) :
    PhysEdge es' x' e' := by
  have ht : x'.thread = e'.thread ↔ x.thread = e.thread := by rw [S.corr_thread hx, S.corr_thread he]
  have hi : x'.idx < e'.idx ↔ x.idx < e.idx := by rw [S.corr_idx hx, S.corr_idx he]
  cases h with
  | block _ _ h1 h2 hbl hn =>
    exact .block hx.2.1 he.2.1 (ht.mpr h1) (hi.mpr h2) (S.blocking hx hbl) (by rw [S.corr_access he]; exact hn)
  | target _ _ h1 h2 hs heq =>
    have tx := hx.2.2.2.2.2.1.target
    have te := he.2.2.2.2.2.1.target
    exact .target hx.2.1 he.2.1 (ht.mpr h1) (hi.mpr h2) (by rw [tx]; exact hs) (by rw [tx, te]; exact heq)
  | release _ _ h1 h2 hag hs hr =>
    exact .release hx.2.1 he.2.1 (ht.mpr h1) (hi.mpr h2) (fun h => hag (S.isAgent_of hx h))
      (by rw [hx.2.2.2.2.2.1.target]; exact hs) (by rw [he.2.2.2.2.2.1.releases]; exact hr)
  | agent _ _ h1 h2 hag hna hnb hob =>
    refine .agent hx.2.1 he.2.1 (ht.mpr h1) (hi.mpr h2) (S.isAgent hx hag) (by rw [S.corr_access hx]; exact hna)
      (by rw [S.corr_access he]; exact hnb) fun x' y' hx' hy' => ?_
    obtain ⟨x0, hx0, hxe⟩ := hx.2.2.2.2.2.1.contrib_obj hx'
    obtain ⟨y0, hy0, hye⟩ := he.2.2.2.2.2.1.contrib_obj hy'
    rw [← hxe, ← hye]
    exact hob x0 y0 hx0 hy0
  | issue _ _ hop hn =>
    have hx' := hx.eq_of_fixed (by simp [hop, Op.fixed])
    subst hx'
    exact .issue hx.2.1 he.2.1 (by rw [hop, S.corr_thread he]) (by rw [S.corr_access he]; exact hn)
  | observe _ _ h =>
    have hfx : x.op.fixed = true := by rcases h with ⟨h1, -⟩ | ⟨h1, -⟩ <;> simp [h1, Op.fixed]
    have hfe : e.op.fixed = true := by rcases h with ⟨-, h2⟩ | ⟨-, h2⟩ <;> simp [h2, Op.fixed]
    rw [hx.eq_of_fixed hfx, he.eq_of_fixed hfe]
    exact .observe (hx.eq_of_fixed hfx ▸ hx.2.1) (he.eq_of_fixed hfe ▸ he.2.1) h

end Main

/-! ### Edges of `PHB` in another timing -/

theorem Edge.undrop {es : Execution} {l : Loc} {keep : Event → Bool} {a b : Event}
    (e : Edge (dropAccesses es keep) l a b) : Edge es l a b := by
  cases e with
  | po ha hb ht hi => exact .po (mem_drop.mp ha).1 (mem_drop.mp hb).1 ht hi
  | sw ha hb hoa hob hx hy h1 h2 h3 => exact .sw (mem_drop.mp ha).1 (mem_drop.mp hb).1 hoa hob hx.undrop hy.undrop h1 h2 h3
  | counter hce hw hr hx hy hs' => exact .counter (CounterEdge.undrop hce) hw hr hx.undrop hy.undrop hs'
  | observe ha hb h => exact .observe (mem_drop.mp ha).1 (mem_drop.mp hb).1 h
  | carry e ht hb => exact .carry e.undrop ht (IssuedAfter.undrop hb)
  | fenced h => exact .fenced ⟨(mem_drop.mp h.1).1, h.2.1, IssuedAfter.undrop h.2.2⟩

def BarrierOp : Op → Bool
  | .arrive .. | .expectTx .. | .wait .. | .initWait .. => true
  | _ => false

/-- In `es'`, the load `e'` of instruction `e` (a take's successful load of `w` for target `T`, reading position `r`
in `es`) reads position `r'` after every give of `es`'s segment up to the target, with no reset in between. -/
def LoadGood (es es' : Execution) (e : Event) (w : Loc) (T : Int) (r r' : Nat) : Prop :=
  ∀ g ∈ es.events, ∀ T' k, es.CounterGive g w T' k → T' ≤ T → es.SameSegment w k r →
    ∃ g' ∈ es'.events, Corr es es' g g' ∧ ∃ k', (∃ rel s, g'.op.wordWrite = some (w, k', rel, true, s)) ∧ k' ≤ r' ∧
      es'.NoResetBetween w k' r'

/-- What the proof shows of each synchronization event `e'` of `es'`, in the order they take effect: a barrier
operation joins or observes the generation it did in `es`; a Counter take's load reads after its gives; and whatever
preceded it in `es`'s synchronization order ran before it. -/
def Claim (es es' : Execution) (τ' : Event → Nat) (ex : Event → Event → Prop) (e' : Event) : Prop :=
  (BarrierOp (origOf es es' e').op = true → e' = origOf es es' e') ∧
  (∀ w T r, es.CounterRead (origOf es es' e') w T r → ∀ r' acq s n, e'.op = .wordLoad w r' acq s n →
    LoadGood es es' (origOf es es' e') w T r r') ∧
  ∀ x ∈ es.events, SBw es True ex x (origOf es es' e') → ∃ x' ∈ es'.events, Corr es es' x x' ∧ τ' x' < τ' e'

section Realize

variable {es es' : Execution} {τ τ' : Event → Nat} {ex : Event → Event → Prop} (S : Setting es es' τ τ' ex)
include S

theorem Setting.fenceCovers : es'.fenceCovers = es.fenceCovers := by
  funext sp t l
  simp only [Execution.fenceCovers, S.hR.region, S.hR.ctaOf, S.hR.ctaCluster, S.hR.clusterOf]

theorem Setting.covers : es'.covers = es.covers := by
  funext sc t u
  cases sc <;> simp only [Execution.covers, S.hR.ctaOf, S.hR.clusterOf]

theorem Setting.strongPair : es'.strongPair = es.strongPair := by
  funext sa a sb b
  simp only [Execution.strongPair, S.covers]

/-- A release point of `es` is one of `es'`. -/
theorem Setting.relPoint {l : Loc} {x a a' : Event} {rel : Bool} {sa sx : Scope} (ha : Corr es es' a a')
    (hx : RelPoint es l x a rel sa sx) :
    ∃ x', Corr es es' x x' ∧ RelPoint es' l x' a' rel sa sx ∧ (x = a → x' = a') := by
  rcases hx with ⟨rfl, hr, rfl⟩ | ⟨hxm, ht, hi, acq, sp, hop, hcov⟩
  · exact ⟨a', ha, .inl ⟨rfl, by rw [S.hR.region]; exact hr, rfl⟩, fun _ => rfl⟩
  · have hne : x ≠ a := by rintro rfl; exact Nat.lt_irrefl _ hi
    obtain ⟨x', hx', hc⟩ := S.ran hxm (S.hR.pre x hxm a ha.1 ht hi ⟨a', ha.2.1, ha.2.2⟩)
    have hxx : x' = x := hc.eq_of_fixed (by simp [hop, Op.fixed])
    subst hxx
    exact ⟨x', hc, .inr ⟨hx', by rw [ht, S.corr_thread ha], by rw [S.corr_idx ha]; exact hi, acq, sp, hop,
      by rw [S.fenceCovers]; exact hcov⟩, fun h => absurd h hne⟩

/-- An acquire point of `es` that ran is one of `es'`. -/
theorem Setting.acqPoint {l : Loc} {b y y' : Event} {acq : Bool} {sb sy : Scope} (hy : Corr es es' y y')
    (hb : b ∈ es.events) (h : AcqPoint es l b y acq sb sy) :
    ∃ b', Corr es es' b b' ∧ AcqPoint es' l b' y' acq sb sy ∧ (y = b → y' = b') := by
  rcases h with ⟨rfl, hq, rfl⟩ | ⟨hym, ht, hi, rel, sp, hop, hcov⟩
  · exact ⟨y', hy, .inl ⟨rfl, by rw [S.hR.region]; exact hq, rfl⟩, fun _ => rfl⟩
  · have hne : y ≠ b := by rintro rfl; exact Nat.lt_irrefl _ hi
    obtain ⟨b', hb', hc⟩ := S.ran hb (S.hR.pre b hb y hym ht.symm hi ⟨y', hy.2.1, hy.2.2⟩)
    have hyy : y' = y := hy.eq_of_fixed (by simp [hop, Op.fixed])
    subst hyy
    exact ⟨b', hc, .inr ⟨hy.2.1, by rw [ht, S.corr_thread hc], by rw [S.corr_idx hc]; exact hi, rel, sp, hop,
      by rw [S.fenceCovers]; exact hcov⟩, fun h => absurd h hne⟩

end Realize

theorem Op.target_of_wordWrite {o : Op} {w c : Nat} {rel rmw : Bool} {s : Scope}
    (h : o.wordWrite = some (w, c, rel, rmw, s)) : o.target = some (false, w) := by
  cases o <;> simp_all [Op.wordWrite, Op.target]

theorem Op.target_of_wordRead {o : Op} {w r : Nat} {acq : Bool} {s : Scope}
    (h : o.wordRead = some (w, r, acq, s)) : o.target = some (false, w) := by
  cases o <;> simp_all [Op.wordRead, Op.target]
  all_goals (split at h <;> simp_all)

theorem Op.wordScope_of_target {o : Op} {w : Nat} (h : o.target = some (false, w)) : ∃ s, o.wordScope = some s := by
  cases o <;> simp_all [Op.target, Op.wordScope]

theorem Op.wordScope_of_wordWrite {o : Op} {w c : Nat} {rel rmw : Bool} {s : Scope}
    (h : o.wordWrite = some (w, c, rel, rmw, s)) : o.wordScope = some s := by
  cases o <;> simp_all [Op.wordWrite, Op.wordScope]

theorem Op.Retime.wordWrite {own : Bool} {a b : Op} (h : Op.Retime own a b) {w k : Nat} {rel rmw : Bool}
    {s : Scope} (hw : a.wordWrite = some (w, k, rel, rmw, s)) : ∃ k', b.wordWrite = some (w, k', rel, rmw, s) := by
  cases a <;> cases b <;> simp_all [Op.Retime, Op.wordWrite]

theorem Op.Retime.wordRead {own : Bool} {a b : Op} (h : Op.Retime own a b) {w r : Nat} {acq : Bool}
    {s : Scope} (hw : a.wordRead = some (w, r, acq, s)) : ∃ r', b.wordRead = some (w, r', acq, s) := by
  cases a <;> cases b <;> simp_all [Op.Retime, Op.wordRead]
  all_goals (split at hw <;> simp_all)
  all_goals (rename_i h1 h2; subst_vars; simp_all)

theorem Op.Retime.wordLoad {own : Bool} {a b : Op} (h : Op.Retime own a b) {w r : Nat} {acq : Bool} {s : Scope}
    {n : Nat} (hw : a = .wordLoad w r acq s n) : ∃ r', b = .wordLoad w r' acq s n := by
  subst hw
  cases b <;> simp_all [Op.Retime]

theorem mem_wordLocs_of_target {es : Execution} (wf : IsExecution es) {a : Event} (ha : a ∈ es.events) {w : Loc}
    (ht : a.op.target = some (false, w)) : w ∈ a.op.wordLocs := by
  obtain ⟨hw1, hw2⟩ := wf.widthPos a ha
  cases hop : a.op with
  | wordStore w' c rel s n =>
    rw [hop] at ht; simp only [Op.target, Option.some.injEq, Prod.mk.injEq, true_and] at ht; subst ht
    exact hop ▸ hw1 w' c rel false s (by rw [hop]; rfl)
  | wordRmw w' c rel acq s n ret =>
    rw [hop] at ht; simp only [Op.target, Option.some.injEq, Prod.mk.injEq, true_and] at ht; subst ht
    exact hop ▸ hw1 w' c rel true s (by rw [hop]; rfl)
  | wordLoad w' r acq s n =>
    rw [hop] at ht; simp only [Op.target, Option.some.injEq, Prod.mk.injEq, true_and] at ht; subst ht
    exact hop ▸ hw2 w' r acq s (by rw [hop]; rfl)
  | _ => rw [hop] at ht; simp [Op.target] at ht

section Realize2

variable {es es' : Execution} {τ τ' : Event → Nat} {ex : Event → Event → Prop} (S : Setting es es' τ τ' ex)
include S

theorem Setting.counterWord_pv {b : Event} {w : Loc} {T : Int} {r : Nat} (h : es.CounterRead b w T r) :
    (protocolView es).CounterWord w :=
  ⟨b, mem_pv.mpr ⟨h.1, CounterRead.not_access h⟩, T, h.2.1⟩

theorem Setting.declared {b : Event} {w : Loc} {T : Int} {r : Nat} (h : es.CounterRead b w T r) :
    ∃ p, wordAt es.words w = some p := by
  obtain ⟨n, hn⟩ := S.hp.counter.declaredWord w (S.counterWord_pv h)
  cases hw : wordAt es.words w with
  | some p => exact ⟨p, rfl⟩
  | none =>
    have := List.find?_eq_none.mp hw (w, n) hn
    have hpos := S.wf.wordsPos (w, n) hn
    simp at this
    omega

/-- Operations on a Counter word, in either timing, are morally strong with each other. -/
theorem Setting.counterStrong {b : Event} {w : Loc} {T : Int} {r : Nat} (hb : es.CounterRead b w T r)
    {a1 a2 : Event} (h1 : a1 ∈ es'.events) (h2 : a2 ∈ es'.events) (ht1 : a1.op.target = some (false, w))
    (ht2 : a2.op.target = some (false, w)) {s1 s2 : Scope} (hs1 : a1.op.wordScope = some s1)
    (hs2 : a2.op.wordScope = some s2) : es'.strongWith s1 a1 s2 a2 := by
  obtain ⟨p, hp⟩ := S.declared hb
  have key : ∀ {a}, a ∈ es'.events → a.op.target = some (false, w) → ∀ {s}, a.op.wordScope = some s →
      s = .gpu ∧ a.op.wordLocs = List.range' p.1 p.2 := by
    intro a ha ht s hs
    have c := corr_origOf S.hR ha
    have hr := c.2.2.2.2.2.1
    have ht0 : (origOf es es' a).op.target = some (false, w) := by rw [← hr.target]; exact ht
    have hl := mem_wordLocs_of_target S.wf c.1 ht0
    obtain ⟨hsc, hlocs⟩ := S.d.wordsGpu _ c.1 w hl p hp
    refine ⟨?_, by rw [hr.wordLocs]; exact hlocs⟩
    rw [hr.wordScope] at hs
    rw [hs] at hsc
    exact Option.some.inj hsc
  obtain ⟨rfl, hl1⟩ := key h1 ht1 hs1
  obtain ⟨rfl, hl2⟩ := key h2 ht2 hs2
  exact ⟨⟨trivial, trivial⟩, hl1.trans hl2.symm⟩

/-- In `es'`, between a write at `k'` and a load of a Counter word at `r'` with no reset in between, every write is
a read-modify-write: a release sequence. -/
theorem Setting.rmwChain {b : Event} {w : Loc} {T : Int} {r : Nat} (hb : es.CounterRead b w T r) {b' : Event}
    (hb' : b' ∈ es'.events) (htb : b'.op.target = some (false, w)) {sb : Scope} (hsb : b'.op.wordScope = some sb)
    {k' r' : Nat} (hnr : es'.NoResetBetween w k' r') : RmwChain es' w k' r' sb b' := by
  refine ⟨fun e he c rel rmw s hw hkc hcr => ⟨?_, fun e2 he2 rel' rmw' s' hw2 => ?_⟩, fun e he rel rmw s hw => ?_⟩
  · cases rmw
    · exact absurd ⟨hkc, hcr⟩ (hnr e c ⟨he, rel, s, hw⟩)
    · rfl
  · exact S.counterStrong hb he2 he (Op.target_of_wordWrite hw2) (Op.target_of_wordWrite hw)
      (Op.wordScope_of_wordWrite hw2) (Op.wordScope_of_wordWrite hw)
  · exact S.counterStrong hb he hb' (Op.target_of_wordWrite hw) htb (Op.wordScope_of_wordWrite hw) hsb

/-- A synchronization edge of `PHB` into an event that ran is one of `HB` in `es'`, once the wait or load inside it has
been shown to behave as in `es` (`Proc` marks the events shown so far). -/
theorem Setting.realize_sync {Proc : Event → Prop}
    (hproc : ∀ z' ∈ es'.events, z'.op.isAccess = false → Proc z' → Claim es es' τ' ex z')
    (hdown : ∀ x' y', Proc y' → τ' x' < τ' y' → Proc x')
    {l : Loc} {m v v' : Event} (e : PSyncEdge es l m v) (hv : Corr es es' v v')
    (hyp : ∀ y ∈ es.events, es.Blocking y → (y = v ∨ SBw es True ex y v) → ∃ y' ∈ es'.events, Corr es es' y y' ∧ Proc y') :
    ∃ m', Corr es es' m m' ∧ SyncEdge es' l m' v' := by
  have hvr : es.Ran es' v := ⟨v', hv.2.1, hv.2.2⟩
  /- the blocking operation `b` inside the edge ran, unchanged if it is a barrier operation, with its claim -/
  have inner : ∀ {b}, b ∈ es.events → es.Blocking b → (b = v ∨ SBw es True ex b v) → ∀ {b'}, Corr es es' b b' →
      Claim es es' τ' ex b' ∧ Proc b' := by
    intro b hb hbl hbv b' hc
    obtain ⟨y', hy', hcy, hp⟩ := hyp b hb hbl hbv
    have := Corr.right_unique S.wf' hcy hc
    subst this
    exact ⟨hproc y' hy' (by rw [S.corr_access hcy]; exact hbl.not_access) hp, hp⟩
  cases e with
  | @sw a b x y o g rel acq sa sb sx sy ha hb hoa hob hx hy h1 h2 h3 =>
    obtain ⟨b', hcb, hy', hvb⟩ := S.acqPoint hv hb hy
    have hbl : es.Blocking b := .inl ⟨o, g, acq, sb, hob⟩
    obtain ⟨hcl, hpb⟩ := inner hb hbl (hy.sb hbl hb) hcb
    have hbb : b' = b := by
      have := hcl.1
      rw [origOf_eq S.wf S.hR hcb] at this
      exact this (by simp [hob, BarrierOp])
    obtain ⟨a', ha', hca, hlt⟩ := hcl.2.2 a ha (by rw [origOf_eq S.wf S.hR hcb]; exact .gen ha hb (by simp [hoa, Op.contrib]) hob)
    have hcla := hproc a' ha' (by rw [S.corr_access hca]; simp [hoa, Op.isAccess]) (hdown a' b' hpb hlt)
    have haa : a' = a := by
      have := hcla.1
      rw [origOf_eq S.wf S.hR hca] at this
      exact this (by simp [hoa, BarrierOp])
    obtain ⟨x', hcx, hx', hxa⟩ := S.relPoint hca hx
    subst hbb; subst haa
    refine ⟨x', hcx, .sw ha' hcb.2.1 hoa hob hx' hy' ?_ ?_ (by rw [S.hR.execOnly, S.hR.region]; exact h3)⟩
    · rcases h1 with h1 | h1
      · exact .inl (hxa h1)
      · exact .inr (by rw [S.covers, S.corr_thread hcx, S.corr_thread hv]; exact h1)
    · rcases h2 with h2 | h2
      · exact .inl (by rw [← hvb h2])
      · exact .inr (by rw [S.covers, S.corr_thread hcx, S.corr_thread hv]; exact h2)
  | @counter a b x y w k r rel acq sa sb sx sy hce hw hr hx hy hs' =>
    obtain ⟨ha, hb⟩ := CounterEdge.mem hce
    obtain ⟨w0, k0, r0, T, T', hgv, hrd, hT, hseg⟩ := id hce
    have hw0 : w0 = w := by
      obtain ⟨-, -, rel0, s0, hw0⟩ := hgv
      rw [hw] at hw0
      exact (Prod.mk.inj (Option.some.inj hw0)).1.symm
    subst hw0
    have hk0 : k0 = k := by
      obtain ⟨-, -, rel0, s0, hw0⟩ := hgv
      rw [hw] at hw0
      simp only [Option.some.injEq, Prod.mk.injEq] at hw0
      exact hw0.2.1.symm
    subst hk0
    obtain ⟨b', hcb, hy', -⟩ := S.acqPoint hv hb hy
    have hbl : es.Blocking b := .inr (.inr (.inr ⟨w0, T, r0, hrd⟩))
    obtain ⟨hcl, hpb⟩ := inner hb hbl (hy.sb hbl hb) hcb
    obtain ⟨-, -, acq0, s0, n0, hl0⟩ := id hrd
    obtain ⟨r', hl'⟩ := hcb.2.2.2.2.2.1.wordLoad hl0
    have hlg := hcl.2.1 w0 T r0 (by rw [origOf_eq S.wf S.hR hcb]; exact hrd) r' acq0 s0 n0 hl'
    rw [origOf_eq S.wf S.hR hcb] at hlg
    obtain ⟨a', ha', hca, k', ⟨rel', s', hw'⟩, hkr, hnr⟩ := hlg a ha T' k0 hgv hT hseg
    obtain ⟨k'', hw''⟩ := hca.2.2.2.2.2.1.wordWrite hw
    rw [hw''] at hw'
    simp only [Option.some.injEq, Prod.mk.injEq] at hw'
    obtain ⟨-, rfl, -, -, -⟩ := hw'
    obtain ⟨r'', hr'⟩ := hcb.2.2.2.2.2.1.wordRead hr
    have hrr : r'' = r' := by
      rw [hl'] at hr'
      simp only [Op.wordRead, Option.some.injEq, Prod.mk.injEq] at hr'
      exact hr'.2.1.symm
    subst hrr
    obtain ⟨x', hcx, hx', -⟩ := S.relPoint hca hx
    have htb : b'.op.target = some (false, w0) := by rw [hl']; rfl
    have hsb : b'.op.wordScope = some sb := by
      rw [hl']
      rw [hl0] at hr
      simp only [Op.wordRead, Option.some.injEq, Prod.mk.injEq] at hr
      simp [Op.wordScope, hr.2.2.2]
    refine ⟨x', hcx, .rs ha' hcb.2.1 hw'' hr' hkr (S.rmwChain hrd hcb.2.1 htb hsb hnr) hx' hy' ?_⟩
    rw [S.strongPair]
    simp only [Execution.strongPair] at hs' ⊢
    rw [S.corr_thread hcx, S.corr_thread hv]
    exact hs'
  | observe hm hvm h =>
    have hfv : v.op.fixed = true := by rcases h with ⟨-, h2⟩ | ⟨-, h2⟩ <;> simp [h2, Op.fixed]
    have hvv := hv.eq_of_fixed hfv
    subst hvv
    obtain ⟨d, hd, hdt, hdo⟩ : ∃ d ∈ es'.events, d.thread = m.thread ∧ (m.op = .done ∧ d.op = .done ∨
        m.op = .doneRead ∧ d.op = .doneRead) := by
      rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · obtain ⟨d, hd, hdt, hdo⟩ := S.hT'.observed _ hv.2.1 m.thread false h2
        exact ⟨d, hd, hdt, .inl ⟨h1, by simpa using hdo⟩⟩
      · obtain ⟨d, hd, hdt, hdo⟩ := S.hT'.observed _ hv.2.1 m.thread true h2
        exact ⟨d, hd, hdt, .inr ⟨h1, by simpa using hdo⟩⟩
    have hcd := corr_origOf S.hR hd
    have hdf : (origOf es es' d).op.fixed = true := by
      rw [← Op.fixed_shape, hcd.2.2.2.2.2.1.shape, Op.fixed_shape]
      rcases hdo with ⟨-, h⟩ | ⟨-, h⟩ <;> simp [h, Op.fixed]
    have hdd := hcd.eq_of_fixed hdf
    have hdm : origOf es es' d = m := by
      refine S.wf.oneDone _ hcd.1 m hm ?_ ?_
      · rw [← S.corr_thread hcd, hdt]
      · rw [← hdd]
        rcases hdo with ⟨h1, h2⟩ | ⟨h1, h2⟩
        · exact .inl ⟨h2, h1⟩
        · exact .inr ⟨h2, h1⟩
    refine ⟨d, hdm ▸ hcd, .observe hd hv.2.1 ?_⟩
    rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · exact .inl ⟨by rcases hdo with ⟨-, h⟩ | ⟨h, -⟩; exact h; simp [h] at h1, by rw [hdt]; exact h2⟩
    · exact .inr ⟨by rcases hdo with ⟨h, -⟩ | ⟨-, h⟩; simp [h] at h1; exact h, by rw [hdt]; exact h2⟩


/-- An edge of `PHB` into an event that ran is an edge of `HB` in `es'`, once the wait or load inside it has been
shown to behave as in `es` (`Proc` marks the events shown so far). -/
theorem Setting.realize_edge {Proc : Event → Prop}
    (hproc : ∀ z' ∈ es'.events, z'.op.isAccess = false → Proc z' → Claim es es' τ' ex z')
    (hdown : ∀ x' y', Proc y' → τ' x' < τ' y' → Proc x')
    {l : Loc} {m v v' : Event} (e : Edge es l m v) (hv : Corr es es' v v')
    (hyp : ∀ y ∈ es.events, es.Blocking y → (y = v ∨ SBw es True ex y v) → ∃ y' ∈ es'.events, Corr es es' y y' ∧ Proc y') :
    ∃ m', Corr es es' m m' ∧ HB es' l m' v' := by
  have hvr : es.Ran es' v := ⟨v', hv.2.1, hv.2.2⟩
  cases e with
  | po hm hvm ht hi =>
    obtain ⟨m', hm', hc⟩ := S.ran hm (S.hR.pre _ hm v hvm ht hi hvr)
    exact ⟨m', hc, .po hm' hv.2.1 (by rw [S.corr_thread hc, S.corr_thread hv, ht]) (by rw [S.corr_idx hc, S.corr_idx hv]; exact hi)⟩
  | sw ha hb hoa hob hx hy h1 h2 h3 =>
    obtain ⟨m', hc, h⟩ := S.realize_sync hproc hdown (.sw ha hb hoa hob hx hy h1 h2 h3) hv hyp
    exact ⟨m', hc, h.hb⟩
  | counter hce hw hr hx hy hs' =>
    obtain ⟨m', hc, h⟩ := S.realize_sync hproc hdown (.counter hce hw hr hx hy hs') hv hyp
    exact ⟨m', hc, h.hb⟩
  | observe ha hb h =>
    obtain ⟨m', hc, h⟩ := S.realize_sync hproc hdown (.observe (l := l) ha hb h) hv hyp
    exact ⟨m', hc, h.hb⟩
  | @carry _ y _ e ht hb =>
    -- The agent of `v` ran, so its issue did, and so did the acquiring event before the issue.
    obtain ⟨hbm, hba, i, hi, hit, hidx, hop⟩ := hb
    obtain ⟨i', hi', hci⟩ := S.ran hi (S.hR.issued i hi v hbm hop hvr)
    obtain ⟨y', hy', hcy⟩ := S.ran e.mem_right (S.hR.pre _ e.mem_right i hi hit.symm hidx ⟨i', hci.2.1, hci.2.2⟩)
    have hypy : ∀ z ∈ es.events, es.Blocking z → (z = y ∨ SBw es True ex z y) → ∃ z' ∈ es'.events, Corr es es' z z' ∧ Proc z' := by
      intro z hz hzb hzy
      refine hyp z hz hzb (.inr ?_)
      have hzi := sb_po S.hex hzb hzy e.mem_right hi e.not_access_right (by simp [hop, Op.isAccess]) hit.symm hidx
      exact .trans hzi (.phys (.issue hi hbm hop hba))
    obtain ⟨x', hcx, hxy⟩ := S.realize_sync hproc hdown e hcy hypy
    have hii := hci.eq_of_fixed (by simp [hop, Op.fixed])
    subst hii
    refine ⟨x', hcx, .carry hxy ?_ ⟨hv.2.1, by rw [S.corr_access hv]; exact hba, i', hi', ?_, ?_, ?_⟩⟩
    · rw [S.corr_thread hcx, S.corr_thread hcy]; exact ht
    · rw [S.corr_thread hcy]; exact hit
    · rw [S.corr_idx hcy]; exact hidx
    · rw [hop, S.corr_thread hv]
  | fenced h =>
    obtain ⟨hf, ⟨sp, hfop, hcov, hasync⟩, hbm, hba, i, hi, hit, hidx, hop⟩ := h
    obtain ⟨i', hi', hci⟩ := S.ran hi (S.hR.issued i hi v hbm hop hvr)
    obtain ⟨f', hf', hcf⟩ := S.ran hf (S.hR.pre _ hf i hi hit.symm hidx ⟨i', hci.2.1, hci.2.2⟩)
    have hii : i' = i := hci.eq_of_fixed (by simp [hop, Op.fixed])
    have hff : f' = m := hcf.eq_of_fixed (by simp [hfop, Op.fixed])
    rw [hii] at hi'
    rw [hff] at hf' hcf
    refine ⟨m, hcf, .fenced ⟨hf', ⟨sp, hfop, by rw [S.fenceCovers]; exact hcov,
      by rw [S.hR.asyncAgents, S.corr_thread hv]; exact hasync⟩, hv.2.1,
      by rw [S.corr_access hv]; exact hba, i, hi', hit, hidx, ?_⟩⟩
    rw [hop, S.corr_thread hv]

end Realize2

theorem contribs_mem {es : Execution} {o : Obj} {g : Nat} {c : Event} :
    c ∈ es.contribs o g ↔ c ∈ es.events ∧ c.op.contrib = some (o, g) := by
  simp [Execution.contribs]

theorem length_filter_mono {l : List Event} {p q : Event → Bool} (h : ∀ x ∈ l, p x = true → q x = true) :
    (l.filter p).length ≤ (l.filter q).length := by
  induction l with
  | nil => simp
  | cons a t ih =>
    have ih' := ih fun x hx => h x (List.mem_cons_of_mem _ hx)
    by_cases hp : p a = true
    · have hq := h a List.mem_cons_self hp
      simp [List.filter_cons, hp, hq]; omega
    · by_cases hq : q a = true
      · simp [List.filter_cons, hp, hq]; omega
      · simp [List.filter_cons, hp, hq]; omega

/-- The barrier and Counter parts of the claim for `e'`. -/
def ClaimG (es es' : Execution) (e' : Event) : Prop :=
  (BarrierOp (origOf es es' e').op = true → e' = origOf es es' e') ∧
  (∀ w T r, es.CounterRead (origOf es es' e') w T r → ∀ r' acq s n, e'.op = .wordLoad w r' acq s n →
    LoadGood es es' (origOf es es' e') w T r r')

theorem Op.Retime.contrib_of {own : Bool} {a b : Op} (h : Op.Retime own a b) {o : Obj} {g : Nat}
    (ha : a.contrib = some (o, g)) : ∃ g', b.contrib = some (o, g') := by
  cases a <;> cases b <;> simp_all [Op.Retime, Op.contrib]

theorem Op.Retime.eq_of_contrib {own : Bool} {a b : Op} (h : Op.Retime own a b) {x : Obj × Nat}
    (ha : a.contrib = some x) (hb : b.contrib = some x) : b = a := by
  cases a <;> cases b <;> simp [Op.Retime, Op.contrib] at h ha hb ⊢
  all_goals (first | (obtain ⟨rfl, rfl, rfl⟩ := h) | skip)
  all_goals (have := ha.trans hb.symm; simp only [Prod.mk.injEq] at this; simp [this.2])

theorem Op.Retime.eq_of_wait {own : Bool} {a b : Op} (h : Op.Retime own a b) {o g : Nat} {acq : Bool} {sc : Scope}
    (ha : a = .wait o g acq sc) {g' : Nat} {acq' : Bool} {sc' : Scope} (hb : b = .wait o g' acq' sc') (hg : g' = g) :
    b = a := by
  subst ha hb hg
  simp_all [Op.Retime]

theorem Event.ext' {e e' : Event} (h1 : e'.thread = e.thread) (h2 : e'.idx = e.idx) (h3 : e'.inst = e.inst)
    (h4 : e'.op = e.op) : e' = e := by
  cases e; cases e'; simp_all

theorem Op.barrierOp_shape (a : Op) : BarrierOp a.shape = BarrierOp a := by cases a <;> rfl

theorem Op.Retime.barrierOp {own : Bool} {a b : Op} (h : Op.Retime own a b) : BarrierOp b = BarrierOp a := by
  rw [← Op.barrierOp_shape, ← h.shape, Op.barrierOp_shape]

theorem Op.Retime.of_wait {a b : Op} {o g : Nat} {acq : Bool} {sc : Scope} (h : Op.Retime false a b)
    (ha : a = .wait o g acq sc) :
    (∃ g', b = .wait o g' acq sc ∧ g % 2 = g' % 2) ∨ (b = .initWait o acq sc ∧ g % 2 = 1) := by
  subst ha
  cases b <;> simp_all [Op.Retime]

theorem Op.Retime.of_wait_own {a b : Op} {o g : Nat} {acq : Bool} {sc : Scope} (h : Op.Retime true a b)
    (ha : a = .wait o g acq sc) : ∃ g', b = .wait o g' acq sc := by
  subst ha
  cases b <;> simp_all [Op.Retime]

theorem Op.Retime.of_init {own : Bool} {a b : Op} {o : Nat} {acq : Bool} {sc : Scope} (h : Op.Retime own a b)
    (ha : a = .initWait o acq sc) :
    b = .initWait o acq sc ∨ ∃ g', b = .wait o g' acq sc ∧ g' % 2 = 1 ∧ own = false := by
  subst ha
  cases b <;> simp_all [Op.Retime]

theorem Op.Retime.arrive_of {own : Bool} {a b : Op} (h : Op.Retime own a b) {o g : Nat} {rel : Bool} {sc : Scope}
    (hb : b = .arrive o g rel sc) : ∃ g0, a = .arrive o g0 rel sc := by
  subst hb
  cases a <;> simp_all [Op.Retime]

theorem noReset_pv {es : Execution} {w : Loc} {c1 c2 : Nat} :
    (protocolView es).NoResetBetween w c1 c2 ↔ es.NoResetBetween w c1 c2 := by
  rw [protocolView_eq]; exact ⟨NoResetBetween.undrop, NoResetBetween.drop⟩

theorem length_filter_lt {l : List Event} {p q : Event → Bool} (h : ∀ x ∈ l, p x = true → q x = true) {a : Event}
    (ha : a ∈ l) (hq : q a = true) (hp : p a = false) : (l.filter p).length < (l.filter q).length := by
  induction l with
  | nil => simp at ha
  | cons b t ih =>
    have hmono : ∀ x ∈ t, p x = true → q x = true := fun x hx => h x (List.mem_cons_of_mem _ hx)
    have hle := length_filter_mono hmono
    rcases List.mem_cons.mp ha with rfl | ha'
    · simp [List.filter_cons, hp, hq]; omega
    · have := ih hmono ha'
      by_cases hpb : p b = true
      · simp [List.filter_cons, hpb, h b List.mem_cons_self hpb]; omega
      · by_cases hqb : q b = true <;> simp [List.filter_cons, hpb, hqb] <;> omega

/-! ### Values of a Counter word -/

theorem perm_sum_int {l₁ l₂ : List Int} (h : l₁.Perm l₂) : l₁.sum = l₂.sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp [ih]
  | swap => simp only [List.sum_cons]; omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

theorem sum_split_int {l1 l2 : List Event} (f : Event → Int) (h1 : l1.Nodup) (h2 : l2.Nodup) (hs : l1 ⊆ l2) :
    (l1.map f).sum + ((l2.filter fun x => x ∉ l1).map f).sum = (l2.map f).sum := by
  rw [perm_sum_int ((perm_split h1 h2 hs).map f), List.map_append, List.sum_append]

theorem sum_nonneg_int {l : List Event} {f : Event → Int} (h : ∀ x ∈ l, 0 ≤ f x) : 0 ≤ (l.map f).sum := by
  induction l with
  | nil => simp
  | cons a t ih =>
    have := h a List.mem_cons_self
    have := ih fun x hx => h x (List.mem_cons_of_mem _ hx)
    simp only [List.map_cons, List.sum_cons]; omega

theorem le_sum_nonneg {l : List Event} {f : Event → Int} {c : Event} (hc : c ∈ l) (h : ∀ x ∈ l, 0 ≤ f x) :
    f c ≤ (l.map f).sum := by
  induction l with
  | nil => simp at hc
  | cons a t ih =>
    have ht := sum_nonneg_int (l := t) (f := f) fun x hx => h x (List.mem_cons_of_mem _ hx)
    have ha := h a List.mem_cons_self
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp hc with rfl | hc
    · omega
    · have := ih hc fun x hx => h x (List.mem_cons_of_mem _ hx); omega

/-- Over a list without duplicates, a sub-collection missing a member that adds something sums to less. -/
theorem sum_lt_of_missing_int {l1 l2 : List Event} (f : Event → Int) (h1 : l1.Nodup) (h2 : l2.Nodup) (hs : l1 ⊆ l2)
    (hpos : ∀ x ∈ l2, 0 ≤ f x) {c : Event} (hc : c ∈ l2) (hc1 : c ∉ l1) (hcp : 0 < f c) :
    (l1.map f).sum < (l2.map f).sum := by
  have := sum_split_int f h1 h2 hs
  have hrest : f c ≤ ((l2.filter fun x => x ∉ l1).map f).sum :=
    le_sum_nonneg (List.mem_filter.mpr ⟨hc, by simp [hc1]⟩)
      fun x hx => hpos x (List.mem_filter.mp hx).1
  omega

/-- The coherence position of a write. -/
def wpos (z : Event) : Nat :=
  match z.op.wordWrite with
  | some (_, c, _, _, _) => c
  | none => 0

theorem wpos_eq {z : Event} {w c : Nat} {rel rmw : Bool} {sc : Scope} (h : z.op.wordWrite = some (w, c, rel, rmw, sc)) :
    wpos z = c := by simp [wpos, h]

theorem mem_writesOf {E : Execution} {w : Loc} {z : Event} :
    z ∈ E.writesOf w ↔ z ∈ E.events ∧ ∃ c rel rmw sc, z.op.wordWrite = some (w, c, rel, rmw, sc) := by
  simp only [Execution.writesOf, List.mem_filter]
  constructor
  · rintro ⟨hz, h⟩
    refine ⟨hz, ?_⟩
    split at h
    · rename_i w' c rel rmw sc hw
      simp only [beq_iff_eq] at h
      exact ⟨c, rel, rmw, sc, h ▸ hw⟩
    · simp at h
  · rintro ⟨hz, c, rel, rmw, sc, hw⟩
    exact ⟨hz, by simp [hw]⟩

theorem nodup_map_of_inj {β : Type} {l : List Event} {f : Event → β} (hl : l.Nodup)
    (h : ∀ a ∈ l, ∀ b ∈ l, f a = f b → a = b) : (l.map f).Nodup := by
  induction l with
  | nil => simp
  | cons a t ih =>
    obtain ⟨ha, ht⟩ := List.nodup_cons.mp hl
    refine List.nodup_cons.mpr ⟨fun hm => ?_, ih ht fun x hx y hy => h x (List.mem_cons_of_mem _ hx) y
      (List.mem_cons_of_mem _ hy)⟩
    obtain ⟨b, hb, hfb⟩ := List.mem_map.mp hm
    exact ha ((h a List.mem_cons_self b (List.mem_cons_of_mem _ hb) hfb.symm) ▸ hb)

theorem sum_filter_add {l : List Event} {P P' : Event → Bool} {f : Event → Int} {x : Event} (hl : l.Nodup)
    (hiff : ∀ z ∈ l, P' z = true ↔ P z = true ∨ z = x) (hx : x ∈ l) (hpx : P x = false) :
    ((l.filter P').map f).sum = ((l.filter P).map f).sum + f x := by
  induction l with
  | nil => simp at hx
  | cons a t ih =>
    obtain ⟨hat, ht⟩ := List.nodup_cons.mp hl
    have hiff' : ∀ z ∈ t, P' z = true ↔ P z = true ∨ z = x := fun z hz => hiff z (List.mem_cons_of_mem _ hz)
    rcases List.mem_cons.mp hx with rfl | hxt
    · have hP' : P' x = true := (hiff x List.mem_cons_self).mpr (.inr rfl)
      have hsame : t.filter P' = t.filter P := by
        refine List.filter_congr fun z hz => ?_
        have := hiff' z hz
        have hzx : z ≠ x := fun h => hat (h ▸ hz)
        cases hp : P z <;> cases hp' : P' z <;> simp_all
      simp [List.filter_cons, hP', hpx, hsame]; omega
    · have := ih ht hiff' hxt
      have hax : a ≠ x := fun h => hat (h ▸ hxt)
      cases hpa : P a
      · have : P' a = false := by
          cases h : P' a
          · rfl
          · exact absurd ((hiff a List.mem_cons_self).mp h) (by simp [hpa, hax])
        simp [List.filter_cons, hpa, this]; omega
      · have : P' a = true := (hiff a List.mem_cons_self).mpr (.inl hpa)
        simp [List.filter_cons, hpa, this]; omega

def isReset (z : Event) : Bool :=
  match z.op.wordWrite with
  | some (_, _, _, false, _) => true
  | _ => false

/-- The position of the last reset of `w` at or before position `r` (0 if none). -/
def lastResetPos (E : Execution) (w : Loc) (r : Nat) : Nat :=
  (((E.writesOf w).filter fun z => isReset z && decide (wpos z ≤ r)).map wpos).foldr max 0

theorem foldr_max_ge {l : List Nat} {x : Nat} (h : x ∈ l) : x ≤ l.foldr max 0 := by
  induction l with
  | nil => simp at h
  | cons a t ih =>
    simp only [List.foldr_cons]
    rcases List.mem_cons.mp h with rfl | h
    · exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih h) (Nat.le_max_right _ _)

theorem foldr_max_mem {l : List Nat} : l.foldr max 0 = 0 ∨ l.foldr max 0 ∈ l := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.foldr_cons]
    rcases Nat.le_total a (t.foldr max 0) with h | h
    · rw [Nat.max_eq_right h]
      rcases ih with h' | h'
      · exact .inl h'
      · exact .inr (List.mem_cons_of_mem _ h')
    · rw [Nat.max_eq_left h]; exact .inr List.mem_cons_self

theorem foldr_max_le {l : List Nat} {r : Nat} (h : ∀ x ∈ l, x ≤ r) : l.foldr max 0 ≤ r := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.foldr_cons]
    exact Nat.max_le.mpr ⟨h a List.mem_cons_self, ih fun x hx => h x (List.mem_cons_of_mem _ hx)⟩

theorem isReset_of {z : Event} {w c : Nat} {rel : Bool} {sc : Scope} (h : z.op.wordWrite = some (w, c, rel, false, sc)) :
    isReset z = true := by simp [isReset, h]

theorem le_lastResetPos {E : Execution} {w : Loc} {r : Nat} {z : Event} (hz : z ∈ E.writesOf w)
    (hr : isReset z = true) (hp : wpos z ≤ r) : wpos z ≤ lastResetPos E w r :=
  foldr_max_ge (List.mem_map.mpr ⟨z, List.mem_filter.mpr ⟨hz, by simp [hr, hp]⟩, rfl⟩)

theorem lastResetPos_le {E : Execution} {w : Loc} {r : Nat} : lastResetPos E w r ≤ r :=
  foldr_max_le fun x hx => by
    obtain ⟨z, hz, rfl⟩ := List.mem_map.mp hx
    have := (List.mem_filter.mp hz).2
    simp at this
    exact this.2

theorem lastResetPos_cases {E : Execution} {w : Loc} {r : Nat} :
    lastResetPos E w r = 0 ∨ ∃ z ∈ E.writesOf w, isReset z = true ∧ wpos z = lastResetPos E w r := by
  rcases foldr_max_mem (l := ((E.writesOf w).filter fun z => isReset z && decide (wpos z ≤ r)).map wpos) with h | h
  · exact .inl h
  · obtain ⟨z, hz, hzp⟩ := List.mem_map.mp h
    have := List.mem_filter.mp hz
    simp at this
    exact .inr ⟨z, this.1, this.2.1, hzp⟩

theorem noReset_last {E : Execution} {w : Loc} {r : Nat} : E.NoResetBetween w (lastResetPos E w r) r := by
  rintro x c ⟨hx, rel, sc, hw⟩ ⟨h1, h2⟩
  have hxw : x ∈ E.writesOf w := mem_writesOf.mpr ⟨hx, c, rel, false, sc, hw⟩
  have := le_lastResetPos hxw (isReset_of hw) (by rw [wpos_eq hw]; exact h2)
  rw [wpos_eq hw] at this
  omega

section Values

variable {E : Execution} {τ : Event → Nat} (wfE : IsExecution E) (hT : Timed E τ) {w : Loc} (hw : E.CounterWord w)
include wfE hT hw

theorem Timed.pos_eq {z : Event} (hz : z ∈ E.writesOf w) :
    wpos z = ((E.writesOf w).filter fun e' => decide (τ e' < τ z)).length + 1 := by
  obtain ⟨-, c, rel, rmw, sc, hwz⟩ := mem_writesOf.mp hz
  rw [wpos_eq hwz]
  exact (hT.coherent w hw).1 z hz c rel rmw sc hwz

theorem Timed.pos_inj {a b : Event} (ha : a ∈ E.writesOf w) (hb : b ∈ E.writesOf w) (h : wpos a = wpos b) :
    a = b := by
  refine Classical.byContradiction fun hne => ?_
  have pa := hT.pos_eq wfE hw ha
  have pb := hT.pos_eq wfE hw hb
  obtain ⟨ham, c, rel, rmw, sc, hwa⟩ := mem_writesOf.mp ha
  obtain ⟨hbm, c', rel', rmw', sc', hwb⟩ := mem_writesOf.mp hb
  rcases Nat.lt_trichotomy (τ a) (τ b) with hl | hl | hl
  · have := length_filter_lt (l := E.writesOf w) (p := fun y => decide (τ y < τ a)) (q := fun y => decide (τ y < τ b))
      (fun y _ hy => by simp at hy ⊢; omega) ha (by simp [hl]) (by simp)
    omega
  · exact hne (hT.inj a ham b hbm (isAccess_of_wordWrite hwa) (isAccess_of_wordWrite hwb) hl)
  · have := length_filter_lt (l := E.writesOf w) (p := fun y => decide (τ y < τ b)) (q := fun y => decide (τ y < τ a))
      (fun y _ hy => by simp at hy ⊢; omega) hb (by simp [hl]) (by simp)
    omega

theorem Timed.pos_le {z : Event} (hz : z ∈ E.writesOf w) : 1 ≤ wpos z ∧ wpos z ≤ (E.writesOf w).length := by
  have hp := hT.pos_eq wfE hw hz
  refine ⟨by omega, ?_⟩
  have := length_filter_lt (l := E.writesOf w) (p := fun y => decide (τ y < τ z)) (q := fun _ => true)
    (fun _ _ _ => rfl) hz rfl (by simp)
  rw [List.filter_eq_self.mpr (fun _ _ => rfl)] at this
  omega

/-- Every position from 1 to the number of writes holds a write. -/
theorem Timed.cover {j : Nat} (h1 : 1 ≤ j) (h2 : j ≤ (E.writesOf w).length) : ∃ z ∈ E.writesOf w, wpos z = j := by
  refine Classical.byContradiction fun hn => ?_
  have hnd : ((E.writesOf w).map wpos).Nodup := by
    exact nodup_map_of_inj (wfE.nodup.filter _) fun a ha b hb h => hT.pos_inj wfE hw ha hb h
  have hsub : (E.writesOf w).map wpos ⊆ (List.range' 1 (E.writesOf w).length).erase j := by
    intro p hp
    obtain ⟨z, hz, rfl⟩ := List.mem_map.mp hp
    have hne : wpos z ≠ j := fun h => hn ⟨z, hz, h⟩
    obtain ⟨hl, hu⟩ := hT.pos_le wfE hw hz
    exact (List.mem_erase_of_ne hne).mpr (List.mem_range'.mpr ⟨wpos z - 1, by omega, by omega⟩)
  have := List.Nodup.length_le_of_subset hnd hsub
  rw [List.length_map, List.length_erase_of_mem (List.mem_range'.mpr ⟨j - 1, by omega, by omega⟩),
    List.length_range'] at this
  omega

theorem Timed.valueAt_of {z : Event} (hz : z ∈ E.writesOf w) : E.valueAt w (wpos z) = E.value z := by
  have h1 := (hT.pos_le wfE hw hz).1
  unfold Execution.valueAt
  rw [if_neg (by omega)]
  obtain ⟨hzm, c, rel, rmw, sc, hwz⟩ := mem_writesOf.mp hz
  split
  · rename_i z0 hz0
    have hm := List.mem_of_find?_eq_some hz0
    have hp := List.find?_some hz0
    split at hp
    · rename_i w' c' rel' rmw' sc' hw0
      simp only [Bool.and_eq_true, beq_iff_eq] at hp
      obtain ⟨rfl, hc⟩ := hp
      have hz0w : z0 ∈ E.writesOf w' := mem_writesOf.mpr ⟨hm, c', rel', rmw', sc', hw0⟩
      rw [hT.pos_inj wfE hw hz0w hz (by rw [wpos_eq hw0, hc])]
    · simp at hp
  · rename_i hn
    have := List.find?_eq_none.mp hn z hzm
    simp [hwz, wpos_eq hwz] at this

/-- Along a stretch of positions with no reset, the word's value grows by what the writes there add. -/
theorem Timed.value_stretch
    (hadd : ∀ z ∈ E.writesOf w, ∀ c rel sc, z.op.wordWrite = some (w, c, rel, true, sc) →
      E.value z = E.valueAt w (c - 1) + E.addend z)
    {a : Nat} : ∀ k, a + k ≤ (E.writesOf w).length → E.NoResetBetween w a (a + k) →
      E.valueAt w (a + k) = E.valueAt w a +
        (((E.writesOf w).filter fun z => decide (a < wpos z ∧ wpos z ≤ a + k)).map E.addend).sum := by
  intro k
  induction k with
  | zero =>
    intro _ _
    have : ((E.writesOf w).filter fun z => decide (a < wpos z ∧ wpos z ≤ a + 0)) = [] :=
      List.filter_eq_nil_iff.mpr fun z _ => by simp only [decide_eq_true_eq]; omega
    rw [this]
    simp
  | succ k ih =>
    intro hcN hnr
    have ih' := ih (by omega) fun x d hx hd => hnr x d hx ⟨hd.1, by omega⟩
    obtain ⟨x, hx, hpx⟩ := hT.cover wfE hw (j := a + k + 1) (by omega) (by omega)
    obtain ⟨hxm, d, rel, rmw, sc, hwx⟩ := mem_writesOf.mp hx
    have hd : d = a + k + 1 := by rw [← wpos_eq hwx]; exact hpx
    subst hd
    cases rmw
    · exact absurd ⟨by omega, by omega⟩ (hnr x (a + k + 1) ⟨hxm, rel, sc, hwx⟩)
    · have hval := hadd x hx (a + k + 1) rel sc hwx
      have hv1 : E.valueAt w (a + (k + 1)) = E.value x := by
        rw [show a + (k + 1) = wpos x by omega]; exact hT.valueAt_of wfE hw hx
      rw [hv1, hval, show a + k + 1 - 1 = a + k by omega, ih',
        sum_filter_add (l := E.writesOf w) (P := fun z => decide (a < wpos z ∧ wpos z ≤ a + k))
          (P' := fun z => decide (a < wpos z ∧ wpos z ≤ a + (k + 1)))
          (show (E.writesOf w).Nodup from wfE.nodup.filter _) ?_ hx (by simp [hpx])]
      · omega
      · intro z hz
        simp only [decide_eq_true_eq]
        constructor
        · intro ⟨h1, h2⟩
          rcases Nat.lt_or_eq_of_le h2 with h2 | h2
          · exact .inl ⟨h1, by omega⟩
          · exact .inr (hT.pos_inj wfE hw hz hx (by omega))
        · rintro (⟨h1, h2⟩ | rfl)
          · exact ⟨h1, by omega⟩
          · exact ⟨by omega, by omega⟩

theorem Timed.pos_lt {a b : Event} (ha : a ∈ E.writesOf w) (hb : b ∈ E.writesOf w) (h : τ a < τ b) :
    wpos a < wpos b := by
  rw [hT.pos_eq wfE hw ha, hT.pos_eq wfE hw hb]
  have := length_filter_lt (l := E.writesOf w) (p := fun y => decide (τ y < τ a)) (q := fun y => decide (τ y < τ b))
    (fun y _ hy => by simp at hy ⊢; omega) ha (by simp [h]) (by simp)
  omega

/-- A write of the word takes effect before a load exactly when its position is at most what the load read. -/
theorem Timed.pos_le_read {z b : Event} (hz : z ∈ E.writesOf w) (hb : b ∈ E.events) {r : Nat} {acq : Bool}
    {sc : Scope} {n : Nat} (hl : b.op = .wordLoad w r acq sc n) : wpos z ≤ r ↔ τ z < τ b := by
  have hr := (hT.coherent w hw).2 b hb r acq sc n hl
  have hp := hT.pos_eq wfE hw hz
  have hza : z.op.isAccess = false := by
    obtain ⟨-, c, rel, rmw, sc', hwz⟩ := mem_writesOf.mp hz; exact isAccess_of_wordWrite hwz
  have hne : τ z ≠ τ b := fun h => by
    have := hT.inj z (mem_writesOf.mp hz).1 b hb hza (by rw [hl]; rfl) h
    subst this
    obtain ⟨-, c, rel, rmw, sc', hwz⟩ := mem_writesOf.mp hz
    rw [hl] at hwz; simp [Op.wordWrite] at hwz
  constructor
  · intro h
    refine Classical.byContradiction fun hn => ?_
    have hlt : τ b < τ z := by omega
    have := length_filter_mono (l := E.writesOf w) (p := fun y => decide (τ y < τ b)) (q := fun y => decide (τ y < τ z))
      (fun y _ hy => by simp at hy ⊢; omega)
    omega
  · intro h
    have := length_filter_lt (l := E.writesOf w) (p := fun y => decide (τ y < τ z)) (q := fun y => decide (τ y < τ b))
      (fun y _ hy => by simp at hy ⊢; omega) hz (by simp [h]) (by simp)
    omega

end Values

theorem Op.Retime.wordWrite_rev {own : Bool} {a b : Op} (h : Op.Retime own a b) {w k : Nat} {rel rmw : Bool}
    {s : Scope} (hw : b.wordWrite = some (w, k, rel, rmw, s)) : ∃ k0, a.wordWrite = some (w, k0, rel, rmw, s) := by
  cases a <;> cases b <;> simp_all [Op.Retime, Op.wordWrite]

theorem valueAt_cases {E : Execution} {w : Loc} {c : Nat} (hc : c ≠ 0) :
    E.valueAt w c = 0 ∨ ∃ z ∈ E.writesOf w, wpos z = c ∧ E.valueAt w c = E.value z := by
  unfold Execution.valueAt
  rw [if_neg hc]
  split
  · rename_i z hz
    right
    have hm := List.mem_of_find?_eq_some hz
    have hp := List.find?_some hz
    split at hp
    · rename_i w' c' rel rmw sc hw
      simp only [Bool.and_eq_true, beq_iff_eq] at hp
      obtain ⟨rfl, rfl⟩ := hp
      exact ⟨z, mem_writesOf.mpr ⟨hm, c', rel, rmw, sc, hw⟩, wpos_eq hw, rfl⟩
    · simp at hp
  · exact .inl rfl

theorem Op.Retime.wordLoad_rev {own : Bool} {a b : Op} (h : Op.Retime own a b) {w r : Nat} {acq : Bool}
    {s : Scope} {n : Nat} (hb : b = .wordLoad w r acq s n) : ∃ r0, a = .wordLoad w r0 acq s n := by
  subst hb
  cases a <;> simp_all [Op.Retime]

theorem reset_of_isReset {E : Execution} {w : Loc} {z : Event} (hz : z ∈ E.writesOf w) (h : isReset z = true) :
    ∃ rel sc, z.op.wordWrite = some (w, wpos z, rel, false, sc) := by
  obtain ⟨-, c, rel, rmw, sc, hw⟩ := mem_writesOf.mp hz
  cases rmw
  · exact ⟨rel, sc, by rw [wpos_eq hw]; exact hw⟩
  · simp [isReset, hw] at h

/-- A reset and a give are never at one position. -/
theorem write_kind_ne {E : Execution} {τ : Event → Nat} (wfE : IsExecution E) (hT : Timed E τ) {w : Loc}
    (hw : E.CounterWord w) {a b : Event} (ha : a ∈ E.writesOf w) (hb : b ∈ E.writesOf w) {ca cb : Nat}
    {rel rel' : Bool} {sc sc' : Scope} (hwa : a.op.wordWrite = some (w, ca, rel, false, sc))
    (hwb : b.op.wordWrite = some (w, cb, rel', true, sc')) : ca ≠ cb := by
  intro h
  have := hT.pos_inj wfE hw ha hb (by rw [wpos_eq hwa, wpos_eq hwb, h])
  subst this
  rw [hwa] at hwb; simp at hwb

theorem sameSegment_of {E : Execution} {w : Loc} {s a b : Nat} (ha : s < a) (hb : s < b)
    (hna : E.NoResetBetween w s a) (hnb : E.NoResetBetween w s b) : E.SameSegment w a b := by
  intro y cy hy ⟨h1, h2⟩
  rcases Nat.le_total a b with h | h
  · rw [Nat.max_eq_right h] at h2; rw [Nat.min_eq_left h] at h1; exact hnb y cy hy ⟨by omega, h2⟩
  · rw [Nat.max_eq_left h] at h2; rw [Nat.min_eq_right h] at h1; exact hna y cy hy ⟨by omega, h2⟩

def loBool (E : Execution) (w : Loc) (T : Int) (z : Event) : Bool :=
  match E.counterCall z with
  | some (w', T2) => w' == w && decide (T2 ≤ T)
  | none => false

theorem loBool_iff {E : Execution} {w : Loc} {T : Int} {z : Event} :
    loBool E w T z = true ↔ ∃ T2, E.counterCall z = some (w, T2) ∧ T2 ≤ T := by
  unfold loBool
  split
  · rename_i w' T2 h
    rw [h]
    constructor
    · intro hb
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hb
      exact ⟨T2, by rw [hb.1], hb.2⟩
    · rintro ⟨T3, h3, h4⟩
      simp only [Option.some.injEq, Prod.mk.injEq] at h3
      obtain ⟨rfl, rfl⟩ := h3
      simp [h4]
  · rename_i h
    rw [h]; simp

section Induction

variable {es es' : Execution} {τ τ' : Event → Nat} {ex : Event → Event → Prop} (S : Setting es es' τ τ' ex)
include S

/-- The source of a physical edge into an instruction that ran also ran. -/
theorem Setting.ran_phys {x e e' : Event} (h : PhysEdge es x e) (he : Corr es es' e e') :
    ∃ x' ∈ es'.events, Corr es es' x x' := by
  have her : es.Ran es' e := ⟨e', he.2.1, he.2.2⟩
  cases h with
  | block hx _ ht hi _ _ => exact S.ran hx (S.hR.pre x hx e he.1 ht hi her)
  | target hx _ ht hi _ _ => exact S.ran hx (S.hR.pre x hx e he.1 ht hi her)
  | release hx _ ht hi _ _ _ => exact S.ran hx (S.hR.pre x hx e he.1 ht hi her)
  | agent hx _ ht hi _ _ _ _ => exact S.ran hx (S.hR.pre x hx e he.1 ht hi her)
  | issue hx _ hop _ => exact S.ran hx (S.hR.issued x hx e he.1 hop her)
  | observe hx _ h =>
    have hfe : e.op.fixed = true := by rcases h with ⟨-, h2⟩ | ⟨-, h2⟩ <;> simp [h2, Op.fixed]
    have hee := he.eq_of_fixed hfe
    subst hee
    obtain ⟨d, hd, hdt, hdo⟩ : ∃ d ∈ es'.events, d.thread = x.thread ∧ (x.op = .done ∧ d.op = .done ∨
        x.op = .doneRead ∧ d.op = .doneRead) := by
      rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · obtain ⟨d, hd, hdt, hdo⟩ := S.hT'.observed _ he.2.1 x.thread false h2
        exact ⟨d, hd, hdt, .inl ⟨h1, by simpa using hdo⟩⟩
      · obtain ⟨d, hd, hdt, hdo⟩ := S.hT'.observed _ he.2.1 x.thread true h2
        exact ⟨d, hd, hdt, .inr ⟨h1, by simpa using hdo⟩⟩
    have hcd := corr_origOf S.hR hd
    have hdf : (origOf es es' d).op.fixed = true := by
      rw [← Op.fixed_shape, hcd.2.2.2.2.2.1.shape, Op.fixed_shape]
      rcases hdo with ⟨-, h⟩ | ⟨-, h⟩ <;> simp [h, Op.fixed]
    have hdd := hcd.eq_of_fixed hdf
    have hdm : origOf es es' d = x := by
      refine S.wf.oneDone _ hcd.1 x hx ?_ ?_
      · rw [← S.corr_thread hcd, hdt]
      · rw [← hdd]
        rcases hdo with ⟨h1, h2⟩ | ⟨h1, h2⟩
        · exact .inl ⟨h2, h1⟩
        · exact .inr ⟨h2, h1⟩
    exact ⟨d, hd, hdm ▸ hcd⟩

theorem Setting.bounded (o : Obj) (g : Nat) : ((es.contribs o g).map es.weight).sum ≤ es.count o g := by
  have := S.hp.barrier.bounded o g
  rw [contribs_pv] at this
  exact this

theorem Setting.barrierOp_of_contrib {e : Event} {x : Obj × Nat} (h : e.op.contrib = some x) :
    BarrierOp e.op = true := by
  cases hop : e.op <;> simp_all [Op.contrib, BarrierOp]

/-- A processed event `c'` that runs a barrier operation is that operation of `es`, unchanged. -/
theorem Setting.same_of_claim {c' : Event} (hc' : c' ∈ es'.events) (hcl : Claim es es' τ' ex c')
    (hb : BarrierOp c'.op = true) : c' ∈ es.events ∧ origOf es es' c' = c' := by
  have hc := corr_origOf S.hR hc'
  have hb0 : BarrierOp (origOf es es' c').op = true := by
    have hs := hc.2.2.2.2.2.1.shape
    cases h1 : (origOf es es' c').op <;> cases h2 : c'.op <;> simp_all [Op.shape, BarrierOp]
  have := (hcl.1 hb0).symm
  exact ⟨this ▸ hc.1, this⟩

/-- When the contributions of a generation all took effect among the processed events and close it in `es'`, they
are exactly that generation's contributions in `es`. -/
theorem Setting.contribs_complete {bound : Nat}
    (IH : ∀ z' ∈ es'.events, z'.op.isAccess = false → τ' z' < bound → Claim es es' τ' ex z') {o : Obj} {g : Nat}
    (hC : ∀ c' ∈ es'.contribs o g, τ' c' < bound) (hcl : es'.Closes o g (es'.contribs o g)) :
    es'.contribs o g ⊆ es.contribs o g ∧ es.contribs o g ⊆ es'.contribs o g ∧ es.Closed o g := by
  have proc : ∀ c' ∈ es'.contribs o g, c' ∈ es.events ∧ origOf es es' c' = c' ∧ Claim es es' τ' ex c' := by
    intro c' hc'
    obtain ⟨hm, hco⟩ := contribs_mem.mp hc'
    have hcl' := IH c' hm (isAccess_of_contrib hco) (hC c' hc')
    exact ⟨(S.same_of_claim hm hcl' (S.barrierOp_of_contrib hco)).1,
      (S.same_of_claim hm hcl' (S.barrierOp_of_contrib hco)).2, hcl'⟩
  have hsub : es'.contribs o g ⊆ es.contribs o g := fun c' hc' =>
    contribs_mem.mpr ⟨(proc c' hc').1, (contribs_mem.mp hc').2⟩
  have hsame : ∀ c' ∈ es'.contribs o g, es.SameInstr es' c' c' := by
    intro c' hc'
    have := (corr_origOf S.hR (contribs_mem.mp hc').1).2.2
    rwa [(proc c' hc').2.1] at this
  have hmap : ∀ f f' : Event → Nat, (∀ c' ∈ es'.contribs o g, f' c' = f c') →
      (es'.contribs o g).map f' = (es'.contribs o g).map f := fun f f' h => List.map_congr_left h
  have hcl0 : es.Closes o g (es'.contribs o g) := by
    obtain ⟨h1, h2⟩ := hcl
    refine ⟨?_, ?_⟩
    · rw [← hmap es.weight es'.weight (fun c' hc' => S.hR.weight (hsame c' hc')), h1, S.hR.count]
    · rw [← hmap es.expected es'.expected (fun c' hc' => S.hR.expected (hsame c' hc')),
        ← hmap es.completed es'.completed (fun c' hc' => S.hR.completed (hsame c' hc')), h2]
  have hnd' : (es'.contribs o g).Nodup := S.wf'.nodup.filter _
  have hnd : (es.contribs o g).Nodup := S.wf.nodup.filter _
  have hw : ∀ x ∈ es.contribs o g, 0 < es.weight x → x ∈ es'.contribs o g :=
    fun x hx hp => weight_mem_of_closes hnd' hnd hsub (S.bounded o g) hcl0 hx hp
  have hsum : ((es.contribs o g).map es.weight).sum = es.count o g :=
    Nat.le_antisymm (S.bounded o g) (hcl0.1 ▸ sum_le_of_subset es.weight hnd' hnd hsub)
  have he : ∀ x ∈ es.contribs o g, 0 < es.expected x → x ∈ es'.contribs o g := by
    intro x hx hp
    obtain ⟨hxm, hxo⟩ := contribs_mem.mp hx
    cases hxc : es.counted x
    · obtain ⟨a, ham, hao, hac, hxa⟩ := S.hg.expectFirst x hxm o g hxo hp hsum
      have haw : 0 < es.weight a := (S.hg.positive a ham o g hao).1 hac
      have hac' := hw a (contribs_mem.mpr ⟨ham, hao⟩) haw
      obtain ⟨-, hao', hcla⟩ := proc a hac'
      rcases hxa with rfl | hxa
      · rw [hac] at hxc; exact Bool.noConfusion hxc
      · obtain ⟨x', hx', hcx, hlt⟩ := hcla.2.2 x hxm (by rw [hao']; exact hxa)
        have hclx := IH x' hx' (by rw [S.corr_access hcx]; exact isAccess_of_contrib hxo)
          (Nat.lt_trans hlt (hC a hac'))
        have hxx : x' = x := by
          have := hclx.1
          rw [origOf_eq S.wf S.hR hcx] at this
          exact this (S.barrierOp_of_contrib hxo)
        subst hxx
        exact contribs_mem.mpr ⟨hx', hxo⟩
    · exact hw x hx ((S.hg.positive x hxm o g hxo).1 hxc)
  have hc : ∀ x ∈ es.contribs o g, 0 < es.completed x → x ∈ es'.contribs o g := fun x hx hp =>
    Classical.byContradiction fun hn =>
      not_closes_missing_completion hnd' hnd hsub he (S.hp.barrier.bounded o g |> fun _ =>
        by have := S.hg.noOverflow o g; exact this) hx hp hn hcl0
  have hsup : es.contribs o g ⊆ es'.contribs o g := by
    intro x hx
    obtain ⟨hxm, hxo⟩ := contribs_mem.mp hx
    cases hxc : es.counted x
    · have := (S.hg.positive x hxm o g hxo).2 hxc
      by_cases hpe : 0 < es.expected x
      · exact he x hx hpe
      · exact hc x hx (by omega)
    · exact hw x hx ((S.hg.positive x hxm o g hxo).1 hxc)
  have hperm : (es.contribs o g).Perm (es'.contribs o g) :=
    (List.perm_ext_iff_of_nodup hnd hnd').mpr fun x => ⟨fun h => hsup h, fun h => hsub h⟩
  refine ⟨hsub, hsup, ?_, ?_⟩
  · rw [List.Perm.sum_nat (hperm.map _)]; exact hcl0.1
  · rw [List.Perm.sum_nat (hperm.map _), List.Perm.sum_nat (hperm.map _)]; exact hcl0.2

/-- A wait that ran unchanged observed its generation closed, in `es'`, before it returned. -/
theorem Setting.wait_closed {e : Event} (he : e ∈ es'.events) {o g : Nat} {acq : Bool} {sc : Scope}
    (hop : e.op = .wait o g acq sc) : es'.ClosedBefore τ' o g (τ' e) := by
  cases hown : es'.ownPhase e
  · exact ((S.hT'.parity e he hown).1 o g acq sc hop).1
  · exact (S.hT'.own e he hown o g acq sc hop).1

/-- Each edge of `SBw` into the instruction of `e'` comes from an instruction that ran before it, once the events
before `e'` are processed and `e'` behaves as in `es`. -/
theorem Setting.base_pred {e' : Event} (he' : e' ∈ es'.events)
    (IH : ∀ z' ∈ es'.events, z'.op.isAccess = false → τ' z' < τ' e' → Claim es es' τ' ex z')
    (G1 : ∀ o g acq sc, (origOf es es' e').op = .wait o g acq sc → e' = origOf es es' e')
    (G2 : ∀ w T r, es.CounterRead (origOf es es' e') w T r → ∀ r' acq s n, e'.op = .wordLoad w r' acq s n →
      LoadGood es es' (origOf es es' e') w T r r')
    {x : Event} (hx : SBEdge es ex x (origOf es es' e')) :
    ∃ x' ∈ es'.events, Corr es es' x x' ∧ τ' x' < τ' e' := by
  have hc := corr_origOf S.hR he'
  rcases hx with h | ⟨o, g, acq, sc, hxm, -, hxo, hwo⟩ | h | h
  · obtain ⟨x', hx', hcx⟩ := S.ran_phys h hc
    exact ⟨x', hx', hcx, S.hT'.phys x' e' (S.physEdge hcx hc h)⟩
  · have hee : e' = origOf es es' e' := G1 o g acq sc hwo
    have hwo' : e'.op = .wait o g acq sc := by rw [hee]; exact hwo
    have hcb := S.wait_closed he' hwo'
    obtain ⟨-, hall, -⟩ := S.contribs_complete IH (fun c' hc' => hcb.2 c' hc') hcb.1
    have hxc := hall (contribs_mem.mpr ⟨hxm, hxo⟩)
    obtain ⟨hx'm, -⟩ := contribs_mem.mp hxc
    have hlt := hcb.2 x hxc
    have hclx := IH x hx'm (isAccess_of_contrib hxo) hlt
    obtain ⟨-, hox⟩ := S.same_of_claim hx'm hclx (S.barrierOp_of_contrib hxo)
    have := corr_origOf S.hR hx'm
    rw [hox] at this
    exact ⟨x, hx'm, this, hlt⟩
  · obtain ⟨w, k, r, T, T', hgv, hrd, hT, hseg⟩ := id h
    obtain ⟨-, -, acq, sc, n, hl⟩ := id hrd
    obtain ⟨r', hl'⟩ := hc.2.2.2.2.2.1.wordLoad hl
    obtain ⟨x', hx', hcx, k', ⟨rel', s', hw'⟩, hkr, -⟩ := G2 w T r hrd r' acq sc n hl' x hgv.1 T' k hgv hT hseg
    refine ⟨x', hx', hcx, ?_⟩
    have hcw : es'.CounterWord w := ⟨e', he', T, by rw [S.hR.counterCall hc.2.2]; exact hrd.2.1⟩
    have hpos := (S.hT'.coherent w hcw).1 x' (List.mem_filter.mpr ⟨hx', by simp [hw']⟩) k' rel' true s' hw'
    have hrd' := (S.hT'.coherent w hcw).2 e' he' r' acq sc n hl'
    rcases Nat.lt_or_ge (τ' x') (τ' e') with hlt | hge
    · exact hlt
    · exfalso
      rcases Nat.lt_or_eq_of_le hge with hgt | heq
      · have := length_filter_mono (l := es'.writesOf w) (p := fun y => decide (τ' y < τ' e'))
          (q := fun y => decide (τ' y < τ' x')) (fun y _ hy => by simp at hy ⊢; omega)
        omega
      · have := S.hT'.inj x' hx' e' he' (isAccess_of_wordWrite hw') (by rw [hl']; rfl) heq.symm
        subst this
        rw [hl'] at hw'
        simp [Op.wordWrite] at hw'
  · obtain ⟨x', hx', hs, hlt⟩ := S.exTime' x _ h e' he' hc.2.2
    obtain ⟨hxm, -⟩ := S.hex _ _ h
    exact ⟨x', hx', ⟨hxm, hx', hs⟩, hlt⟩

/-- Whatever precedes the instruction of `e'` in `es`'s synchronization order ran before `e'`. -/
theorem Setting.preds {e' : Event} (he' : e' ∈ es'.events)
    (IH : ∀ z' ∈ es'.events, z'.op.isAccess = false → τ' z' < τ' e' → Claim es es' τ' ex z')
    (G1 : ∀ o g acq sc, (origOf es es' e').op = .wait o g acq sc → e' = origOf es es' e')
    (G2 : ∀ w T r, es.CounterRead (origOf es es' e') w T r → ∀ r' acq s n, e'.op = .wordLoad w r' acq s n →
      LoadGood es es' (origOf es es' e') w T r r') :
    ∀ x ∈ es.events, SBw es True ex x (origOf es es' e') → ∃ x' ∈ es'.events, Corr es es' x x' ∧ τ' x' < τ' e' := by
  intro x _ h
  have hcm0 := corr_origOf S.hR he'
  generalize hv : origOf es es' e' = v at h hcm0
  have h' := sb_iff.mp h
  cases h' with
  | single e => exact S.base_pred he' IH G1 G2 (hv ▸ e)
  | tail hxm e =>
    rename_i m
    obtain ⟨m', hm', hcm, hlt⟩ := S.base_pred he' IH G1 G2 (hv ▸ e)
    have hma : m'.op.isAccess = false := by
      rw [S.corr_access hcm]
      exact (SBw.not_access (fun a b h => ⟨(S.hex a b h).2.2.1.not_access, (S.hex a b h).2.2.2.1⟩)
        (sb_iff.mpr (.single e))).1
    have hclm := IH m' hm' hma hlt
    obtain ⟨x', hx', hcx, hlt'⟩ := hclm.2.2 x (by assumption)
      (by rw [origOf_eq S.wf S.hR hcm]; exact sb_iff.mpr hxm)
    exact ⟨x', hx', hcx, Nat.lt_trans hlt' hlt⟩

/-- A path of `PHB` between synchronization events, into an event that ran, is a path of `HB` in `es'`, once the
blocking operations before its end have been shown to behave as in `es`. -/
theorem Setting.realize {Proc : Event → Prop}
    (hproc : ∀ z' ∈ es'.events, z'.op.isAccess = false → Proc z' → Claim es es' τ' ex z')
    (hdown : ∀ x' y', Proc y' → τ' x' < τ' y' → Proc x')
    {l : Loc} {u v v' : Event} (hu : u ∈ es.events) (hua : u.op.isAccess = false) (hva : v.op.isAccess = false)
    (huv : PHB es l u v) (hv : Corr es es' v v')
    (hyp : ∀ y ∈ es.events, es.Blocking y → (y = v ∨ SBw es True ex y v) → ∃ y' ∈ es'.events, Corr es es' y y' ∧ Proc y') :
    ∃ u', Corr es es' u u' ∧ HB es' l u' v' := by
  have h1 : PHB (protocolView es) l u v := (phb_pv hua hva hu hv.1).mpr huv
  have h2 := hb_iff.mp h1
  rw [protocolView_eq] at h2
  clear huv h1
  revert hv hyp hva v'
  induction h2 with
  | single e =>
    intro v' hva hv hyp
    exact S.realize_edge hproc hdown (Edge.undrop e) hv hyp
  | @tail m v _ e ih =>
    intro v' hva hv hyp
    have hmm := (mem_drop.mp e.mem_left)
    have hma : m.op.isAccess = false := by simpa using hmm.2
    obtain ⟨m', hcm, hmv⟩ := S.realize_edge hproc hdown (Edge.undrop e) hv hyp
    obtain ⟨u', hcu, hum⟩ := ih hma hcm fun y hy hyb hym =>
      hyp y hy hyb (.inr (sb_of_edge S.hex hyb hym (Edge.undrop e) hma hva))
    exact ⟨u', hcu, .trans hum hmv⟩

theorem Setting.countPos' : ∀ o g, 0 < es'.count o g := S.hT'.countPos

/-- A contribution joins the generation it joined in `es`. -/
theorem Setting.g_contrib {e' : Event} (he' : e' ∈ es'.events)
    (IH : ∀ z' ∈ es'.events, z'.op.isAccess = false → τ' z' < τ' e' → Claim es es' τ' ex z') {o : Obj} {g : Nat}
    (hco : (origOf es es' e').op.contrib = some (o, g)) : e' = origOf es es' e' := by
  have hc := corr_origOf S.hR he'
  have hpre := S.preds he' IH (fun o g acq sc h => by rw [h] at hco; simp [Op.contrib] at hco)
    (fun w T r ⟨_, _, _, _, _, h⟩ => by rw [h] at hco; simp [Op.contrib] at hco)
  obtain ⟨g', hco'⟩ := hc.2.2.2.2.2.1.contrib_of hco
  have hmem : e' ∈ es'.contribs o g' := contribs_mem.mpr ⟨he', hco'⟩
  have hcur := S.hT'.current o g' e' hmem
  have hge : g ≤ g' := by
    cases g with
    | zero => exact Nat.zero_le _
    | succ h =>
      obtain ⟨w, hw, ⟨acq, sc, hwo⟩, hsb⟩ := S.hg.join _ hc.1 o h hco
      obtain ⟨w', hw', hcw, hlt⟩ := hpre w hw hsb
      have hclw := IH w' hw' (by rw [S.corr_access hcw, hwo]; rfl) hlt
      obtain ⟨-, how⟩ := S.same_of_claim hw' hclw (by rw [hcw.2.2.2.2.2.1.barrierOp, hwo]; rfl)
      have hww : w' = w := how.symm.trans (origOf_eq S.wf S.hR hcw)
      subst hww
      have hcb := ClosedBefore.mono (S.wait_closed hw' hwo) (Nat.le_of_lt hlt)
      refine Classical.byContradiction fun hn => ?_
      have hcg := S.hT'.closedBefore_le S.countPos' hcb (show g' ≤ h by omega)
      exact Nat.lt_irrefl _ (hcg.2 e' hmem)
  have hle : g' ≤ g := by
    refine Classical.byContradiction fun hn => ?_
    have hcb := (hcur.1 g (by omega))
    obtain ⟨-, hall, -⟩ := S.contribs_complete IH (fun c' hc' => hcb.2 c' hc') hcb.1
    have hec := hall (contribs_mem.mpr ⟨hc.1, hco⟩)
    obtain ⟨hem, -⟩ := contribs_mem.mp hec
    have hlt := hcb.2 _ hec
    have hcle := IH _ hem (isAccess_of_contrib hco) hlt
    obtain ⟨-, hoe⟩ := S.same_of_claim hem hcle (S.barrierOp_of_contrib hco)
    have hce := corr_origOf S.hR hem
    rw [hoe] at hce
    have := Corr.right_unique S.wf' hce hc
    rw [this] at hlt
    exact Nat.lt_irrefl _ hlt
  have hgg : g' = g := Nat.le_antisymm hle hge
  subst hgg
  exact Event.ext' hc.2.2.1 hc.2.2.2.1 hc.2.2.2.2.1 (hc.2.2.2.2.2.1.eq_of_contrib hco hco')

/-- The generation after the one a parity wait observed in `es` does not close in `es'` before it returns. -/
theorem Setting.not_overtaken {e' : Event} (he' : e' ∈ es'.events)
    (IH : ∀ z' ∈ es'.events, z'.op.isAccess = false → τ' z' < τ' e' → Claim es es' τ' ex z')
    (hown : es.ownPhase (origOf es es' e') = false) {o n : Nat}
    (hng : (origOf es es' e').op.nextGen = some (o, n)) (hcb : es'.ClosedBefore τ' o n (τ' e')) : False := by
  have hc := corr_origOf S.hR he'
  obtain ⟨-, hall, hclo⟩ := S.contribs_complete IH (fun c' hc' => hcb.2 c' hc') hcb.1
  obtain ⟨c, hcm, hco, hsb⟩ := S.hg.notOvertaken _ hc.1 hown o n hng hclo
  have hcc := hall (contribs_mem.mpr ⟨hcm, hco⟩)
  have hlt := hcb.2 c hcc
  obtain ⟨hcm', -⟩ := contribs_mem.mp hcc
  have hclc := IH c hcm' (isAccess_of_contrib hco) hlt
  obtain ⟨-, hoc⟩ := S.same_of_claim hcm' hclc (S.barrierOp_of_contrib hco)
  obtain ⟨e'', -, hce, hlt'⟩ := hclc.2.2 _ hc.1 (by rw [hoc]; exact hsb)
  have := Corr.right_unique S.wf' hce hc
  subst this
  exact Nat.lt_irrefl _ (Nat.lt_trans hlt' hlt)

/-- A wait that, in `es`, follows a wait observing generation `h` in its thread's issue order (M-pos) returns in `es'`
after generation `h` closed. -/
theorem Setting.wait_after {e' : Event} (he' : e' ∈ es'.events)
    (IH : ∀ z' ∈ es'.events, z'.op.isAccess = false → τ' z' < τ' e' → Claim es es' τ' ex z')
    (hea : e'.op.isAccess = false) {v p : Event} {o h : Nat} {acq : Bool} {sc : Scope} (hv : v ∈ es.events)
    (hvo : v.op = .wait o h acq sc) (hp : p ∈ es.events) (hpt : p.thread = (origOf es es' e').thread)
    (hpi : p.idx < (origOf es es' e').idx) (hvp : v = p ∨ SBw es True ex v p) : es'.ClosedBefore τ' o h (τ' e') := by
  have hc := corr_origOf S.hR he'
  have hna : (origOf es es' e').op.isAccess = false := by rw [← S.corr_access hc]; exact hea
  have hvb : es.Blocking v := .inl ⟨_, _, _, _, hvo⟩
  obtain ⟨k, hk, hke, hvk⟩ : ∃ k ∈ es.events, (PhysEdge es k (origOf es es' e') ∨ ex k (origOf es es' e')) ∧ (k = v ∨ SBw es True ex v k) := by
    rcases hvp with rfl | hvp
    · exact ⟨v, hv, .inl (.block hv hc.1 hpt hpi hvb hna), .inl rfl⟩
    · rcases last_blocking S.hex hvb hvp with ⟨i, hi, hio, hiv⟩ | ⟨z, hz, hzb, hzr, hzv⟩
      · refine ⟨i, hi, .inl (.issue hi hc.1 (by rw [hio, hpt]) hna), ?_⟩
        rcases hiv with rfl | hiv
        · rw [hvo] at hio; exact absurd hio (by simp)
        · exact .inr hiv
      · refine ⟨z, hz, ?_, ?_⟩
        rotate_left
        · rcases hzv with rfl | hzv
          · exact .inl rfl
          · exact .inr hzv
        rcases hzr with ⟨hzt, hzi⟩ | hzp
        · exact .inl (.block hz hc.1 (hzt.trans hpt) (Nat.lt_of_le_of_lt hzi hpi) hzb hna)
        · exact .inr ((S.hex _ _ hzp).2.2.2.2 _ hc.1 hpt.symm hpi hna)
  obtain ⟨k', hk', hck, hlt⟩ : ∃ k' ∈ es'.events, Corr es es' k k' ∧ τ' k' < τ' e' := by
    rcases hke with hph | hex
    · obtain ⟨k', hk', hck⟩ := S.ran_phys hph hc
      exact ⟨k', hk', hck, S.hT'.phys k' e' (S.physEdge hck hc hph)⟩
    · obtain ⟨k', hk', hs, hlt⟩ := S.exTime' k _ hex e' he' hc.2.2
      exact ⟨k', hk', ⟨hk, hk', hs⟩, hlt⟩
  have hka : k'.op.isAccess = false := by
    rw [S.corr_access hck]
    rcases hke with hph | hex
    · exact hph.not_access.1
    · exact (S.hex _ _ hex).2.2.1.not_access
  obtain ⟨v', hv', hcv, hltv⟩ : ∃ v' ∈ es'.events, Corr es es' v v' ∧ τ' v' < τ' e' := by
    rcases hvk with rfl | hvk
    · exact ⟨k', hk', hck, hlt⟩
    · obtain ⟨v', hv', hcv, hlt'⟩ := (IH k' hk' hka hlt).2.2 v hv (by rw [origOf_eq S.wf S.hR hck]; exact hvk)
      exact ⟨v', hv', hcv, Nat.lt_trans hlt' hlt⟩
  have hclv := IH v' hv' (by rw [S.corr_access hcv, hvo]; rfl) hltv
  obtain ⟨-, hov⟩ := S.same_of_claim hv' hclv (by rw [hcv.2.2.2.2.2.1.barrierOp, hvo]; rfl)
  have hvv : v' = v := hov.symm.trans (origOf_eq S.wf S.hR hcv)
  subst hvv
  exact ClosedBefore.mono (S.wait_closed hv' hvo) (Nat.le_of_lt hltv)

/-- A parity wait observes the generation it observed in `es`. -/
theorem Setting.g_parity {e' : Event} (he' : e' ∈ es'.events)
    (IH : ∀ z' ∈ es'.events, z'.op.isAccess = false → τ' z' < τ' e' → Claim es es' τ' ex z')
    (hea : e'.op.isAccess = false) {o g : Nat} {acq : Bool} {sc : Scope}
    (hop : (origOf es es' e').op = .wait o g acq sc) (hown : es.ownPhase (origOf es es' e') = false) :
    e' = origOf es es' e' := by
  have hc := corr_origOf S.hR he'
  have hown' : es'.ownPhase e' = false := by rw [hc.2.2.2.2.2.2.2.2.2.2.1, hown]
  have hr := hc.2.2.2.2.2.1
  rw [hown] at hr
  have hlow : ∀ h, g = h + 1 → es'.ClosedBefore τ' o h (τ' e') := by
    intro h hgh
    subst hgh
    obtain ⟨v, hv, ⟨acq', s', hvo⟩, p, hp, hpt, hpi, hvp⟩ := S.hg.issued _ hc.1 o h acq sc hop hown
    exact S.wait_after he' IH hea hv hvo hp hpt hpi hvp
  rcases hr.of_wait hop with ⟨g', hop', hpar⟩ | ⟨hop', hodd⟩
  · obtain ⟨hcb, hncb⟩ := (S.hT'.parity e' he' hown').1 o g' acq sc hop'
    have hgg : g' = g := by
      rcases Nat.lt_trichotomy g' g with hlt | heq | hgt
      · exfalso
        obtain ⟨h, rfl⟩ : ∃ h, g = h + 1 := ⟨g - 1, by omega⟩
        exact hncb (S.hT'.closedBefore_le S.countPos' (hlow h rfl) (by omega))
      · exact heq
      · exfalso
        exact S.not_overtaken he' IH hown (by rw [hop]; rfl)
          (S.hT'.closedBefore_le S.countPos' hcb (by omega))
    subst hgg
    exact Event.ext' hc.2.2.1 hc.2.2.2.1 hc.2.2.2.2.1 (by rw [hop', hop])
  · exfalso
    obtain ⟨h, rfl⟩ : ∃ h, g = h + 1 := ⟨g - 1, by omega⟩
    exact (S.hT'.parity e' he' hown').2 o acq sc hop'
      (S.hT'.closedBefore_le S.countPos' (hlow h rfl) (Nat.zero_le _))

/-- A wait on the phase complete after `mbarrier.init` observes it in every timing. -/
theorem Setting.g_init {e' : Event} (he' : e' ∈ es'.events)
    (IH : ∀ z' ∈ es'.events, z'.op.isAccess = false → τ' z' < τ' e' → Claim es es' τ' ex z')
    {o : Nat} {acq : Bool} {sc : Scope} (hop : (origOf es es' e').op = .initWait o acq sc) :
    e' = origOf es es' e' := by
  have hc := corr_origOf S.hR he'
  rcases hc.2.2.2.2.2.1.of_init hop with hop' | ⟨g', hop', -, hown⟩
  · exact Event.ext' hc.2.2.1 hc.2.2.2.1 hc.2.2.2.2.1 (by rw [hop', hop])
  · exfalso
    have hown' : es'.ownPhase e' = false := by rw [hc.2.2.2.2.2.2.2.2.2.2.1, hown]
    have hcb := ((S.hT'.parity e' he' hown').1 o g' acq sc hop').1
    exact S.not_overtaken he' IH hown (by rw [hop]; rfl) (S.hT'.closedBefore_le S.countPos' hcb (Nat.zero_le _))

/-- A wait for its own arrive's phase observes the generation it observed in `es`. -/
theorem Setting.g_own {e' : Event} (he' : e' ∈ es'.events)
    (IH : ∀ z' ∈ es'.events, z'.op.isAccess = false → τ' z' < τ' e' → Claim es es' τ' ex z')
    {o g : Nat} {acq : Bool} {sc : Scope}
    (hop : (origOf es es' e').op = .wait o g acq sc) (hown : es.ownPhase (origOf es es' e') = true) :
    e' = origOf es es' e' := by
  have hc := corr_origOf S.hR he'
  have hown' : es'.ownPhase e' = true := by rw [hc.2.2.2.2.2.2.2.2.2.2.1, hown]
  have hr := hc.2.2.2.2.2.1
  rw [hown] at hr
  obtain ⟨g', hop'⟩ := hr.of_wait_own hop
  obtain ⟨-, a, ha, hat, hai, ⟨rel, s', hao⟩, hlast⟩ := S.hT.own _ hc.1 hown o g acq sc hop
  obtain ⟨-, a'', ha'', ha''t, ha''i, ⟨rel'', s'', ha''o⟩, hlast'⟩ := S.hT'.own e' he' hown' o g' acq sc hop'
  obtain ⟨a', ha', hca⟩ := S.ran ha (S.hR.pre a ha _ hc.1 hat hai ⟨e', he', hc.2.2⟩)
  have hph : PhysEdge es a (origOf es es' e') :=
    .target ha hc.1 hat hai (by rw [hao]; rfl) (by rw [hao, hop]; rfl)
  have hlt := S.hT'.phys a' e' (S.physEdge hca hc hph)
  have hcla := IH a' ha' (by rw [S.corr_access hca, hao]; rfl) hlt
  obtain ⟨-, hoa⟩ := S.same_of_claim ha' hcla (by rw [hca.2.2.2.2.2.1.barrierOp, hao]; rfl)
  have haa : a' = a := hoa.symm.trans (origOf_eq S.wf S.hR hca)
  subst haa
  have hc0 := corr_origOf S.hR ha''
  obtain ⟨g0, hao0⟩ := hc0.2.2.2.2.2.1.arrive_of ha''o
  have h0t : (origOf es es' a'').thread = (origOf es es' e').thread := by
    rw [← S.corr_thread hc0, ha''t, S.corr_thread hc]
  have h0i : (origOf es es' a'').idx < (origOf es es' e').idx := by
    rw [← S.corr_idx hc0, ← S.corr_idx hc]; exact ha''i
  have hle1 : (origOf es es' a'').idx ≤ a'.idx := by
    refine Nat.le_of_not_lt fun hlt' => hlast _ hc0.1 h0t hlt' h0i g0 rel'' s'' hao0
  have hle2 : a'.idx ≤ a''.idx := by
    refine Nat.le_of_not_lt fun hlt' => hlast' a' ha' (by rw [hat, ← S.corr_thread hc]) hlt'
      (by rw [S.corr_idx hc]; exact hai) g rel s' hao
  have hsame : origOf es es' a'' = a' := S.wf.unique _ hc0.1 a' ha (h0t.trans hat.symm)
    (Nat.le_antisymm hle1 (by rw [← S.corr_idx hc0]; exact hle2))
  rw [hsame] at hc0
  have := Corr.right_unique S.wf' hc0 hca
  subst this
  rw [hao] at ha''o
  simp only [Op.arrive.injEq] at ha''o
  obtain ⟨-, rfl, -, -⟩ := ha''o
  exact Event.ext' hc.2.2.1 hc.2.2.2.1 hc.2.2.2.2.1 (by rw [hop', hop])

/-- The position check (E3) of a Counter take, on `es`. -/
theorem Setting.count {b : Event} {w : Loc} {T : Int} {r : Nat} (hb : es.CounterRead b w T r) :
    ∃ s m, (s = 0 ∨ ∃ x, es.Reset x w s) ∧ es.NoResetBetween w s r ∧ s ≤ m ∧ m ≤ r ∧ es.valueAt w m = T ∧
      ∀ e' T' c, es.CounterGive e' w T' c → s < c → es.NoResetBetween w s c → (T' ≤ T ↔ c ≤ m) := by
  obtain ⟨s, m, hs, hnr, hsm, hmr, hv, hall⟩ := S.hp.counter.count b w T r (counterRead_pv.mpr hb)
  refine ⟨s, m, hs.imp id fun ⟨x, hx⟩ => ⟨x, reset_pv.mp hx⟩, noReset_pv.mp hnr, hsm, hmr, valueAt_pv ▸ hv,
    fun e' T' c he hsc hn => hall e' T' c (counterGive_pv.mpr he) hsc (noReset_pv.mpr hn)⟩

/-- Operations on a Counter word of `es` are gpu scope on the word's bytes. -/
theorem Setting.word_es {b : Event} {w : Loc} {T : Int} {r : Nat} (hb : es.CounterRead b w T r) :
    ∃ p : Loc × Nat, ∀ a ∈ es.events, a.op.target = some (false, w) → ∀ s, a.op.wordScope = some s →
      s = .gpu ∧ a.op.wordLocs = List.range' p.1 p.2 := by
  obtain ⟨p, hp⟩ := S.declared hb
  refine ⟨p, fun a ha ht s hs => ?_⟩
  obtain ⟨hsc, hl⟩ := S.d.wordsGpu a ha w (mem_wordLocs_of_target S.wf ha ht) p hp
  rw [hs] at hsc
  exact ⟨Option.some.inj hsc, hl⟩

/-- Two writes of a word at one position are one write. -/
theorem Setting.pos_unique {w : Loc} (hw : es.CounterWord w) {a b : Event} (ha : a ∈ es.events) (hb : b ∈ es.events)
    {c : Nat} {rel rel' rmw rmw' : Bool} {s s' : Scope} (hwa : a.op.wordWrite = some (w, c, rel, rmw, s))
    (hwb : b.op.wordWrite = some (w, c, rel', rmw', s')) : a = b := by
  have hma : a ∈ es.writesOf w := List.mem_filter.mpr ⟨ha, by simp [hwa]⟩
  have hmb : b ∈ es.writesOf w := List.mem_filter.mpr ⟨hb, by simp [hwb]⟩
  have pa := (S.hT.coherent w hw).1 a hma c rel rmw s hwa
  have pb := (S.hT.coherent w hw).1 b hmb c rel' rmw' s' hwb
  refine Classical.byContradiction fun hne => ?_
  have hna := isAccess_of_wordWrite hwa
  have hnb := isAccess_of_wordWrite hwb
  rcases Nat.lt_trichotomy (τ a) (τ b) with h | h | h
  · have := length_filter_lt (l := es.writesOf w) (p := fun y => decide (τ y < τ a)) (q := fun y => decide (τ y < τ b))
      (fun y _ hy => by simp at hy ⊢; omega) hma (by simp [h]) (by simp)
    omega
  · exact hne (S.hT.inj a ha b hb hna hnb h)
  · have := length_filter_lt (l := es.writesOf w) (p := fun y => decide (τ y < τ b)) (q := fun y => decide (τ y < τ a))
      (fun y _ hy => by simp at hy ⊢; omega) hmb (by simp [h]) (by simp)
    omega

theorem Setting.pos_pos {w : Loc} (hw : es.CounterWord w) {a : Event} (ha : a ∈ es.events) {c : Nat}
    {rel rmw : Bool} {sc : Scope} (hwa : a.op.wordWrite = some (w, c, rel, rmw, sc)) : 1 ≤ c := by
  have := (S.hT.coherent w hw).1 a (List.mem_filter.mpr ⟨ha, by simp [hwa]⟩) c rel rmw sc hwa
  omega

/-- In `es` itself, the Counter's own edge is a release sequence by the position check. -/
theorem Setting.counter_rs {l : Loc} {a b x y : Event} {w k r : Nat} {rel acq : Bool} {sa sb sx sy : Scope}
    (hce : es.CounterEdge a b) (hw : a.op.wordWrite = some (w, k, rel, true, sa))
    (hr : b.op.wordRead = some (w, r, acq, sb)) (hx : RelPoint es l x a rel sa sx) (hy : AcqPoint es l b y acq sb sy)
    (hs' : es.strongPair sx x sy y) : SyncEdge es l x y := by
    obtain ⟨w0, k0, r0, T, T', hgv, hrd, hT, hseg⟩ := id hce
    obtain ⟨ha, hca, rel0, s0, hw0⟩ := id hgv
    obtain ⟨hb, hcb, acq0, s1, n0, hl0⟩ := id hrd
    rw [hw] at hw0
    simp only [Option.some.injEq, Prod.mk.injEq] at hw0
    obtain ⟨rfl, rfl, -, -, -⟩ := hw0
    have hr0 : r0 = r := by
      rw [hl0] at hr; simp only [Op.wordRead, Option.some.injEq, Prod.mk.injEq] at hr; exact hr.2.1
    subst hr0
    have hcw : es.CounterWord w := ⟨b, hb, T, hcb⟩
    obtain ⟨s, m, hs, hnr, hsm, hmr, -, hall⟩ := S.count hrd
    have hk1 := S.pos_pos hcw ha hw
    have hsk : s < k := by
      refine Classical.byContradiction fun hn => ?_
      rcases hs with rfl | ⟨x, hx⟩
      · omega
      · rcases Nat.lt_or_eq_of_le (Nat.le_of_not_lt hn) with hlt | heq
        · exact hseg x s hx ⟨by simp [Nat.min_def]; split <;> omega, by simp [Nat.max_def]; split <;> omega⟩
        · subst heq
          obtain ⟨hxm, relx, sx', hxw⟩ := hx
          have := S.pos_unique hcw ha hxm hw hxw
          subst this
          rw [hw] at hxw; simp at hxw
    have hnsk : es.NoResetBetween w s k := by
      intro x c hx ⟨h1, h2⟩
      by_cases hcr : c ≤ r0
      · exact hnr x c hx ⟨h1, hcr⟩
      · exact hseg x c hx ⟨by simp [Nat.min_def]; split <;> omega, by simp [Nat.max_def]; split <;> omega⟩
    have hkm := (hall a T' k hgv hsk hnsk).mp hT
    obtain ⟨p, hp⟩ := S.word_es hrd
    have strong : ∀ {a1 a2 : Event}, a1 ∈ es.events → a2 ∈ es.events → a1.op.target = some (false, w) →
        a2.op.target = some (false, w) → ∀ {s1 s2}, a1.op.wordScope = some s1 → a2.op.wordScope = some s2 →
        es.strongWith s1 a1 s2 a2 := by
      intro a1 a2 h1 h2 ht1 ht2 s1 s2 hs1 hs2
      obtain ⟨rfl, hl1⟩ := hp a1 h1 ht1 s1 hs1
      obtain ⟨rfl, hl2⟩ := hp a2 h2 ht2 s2 hs2
      exact ⟨⟨trivial, trivial⟩, hl1.trans hl2.symm⟩
    have hsb : b.op.wordScope = some sb := by
      rw [hl0] at hr ⊢; simp only [Op.wordRead, Option.some.injEq, Prod.mk.injEq] at hr; simp [Op.wordScope, hr.2.2.2]
    refine .rs ha hb hw hr (Nat.le_trans hkm hmr) ⟨fun e he c rel' rmw s' hwe hkc hcr => ⟨?_, fun e2 he2 rel2 rmw2 s2 hwe2 =>
      strong he2 he (Op.target_of_wordWrite hwe2) (Op.target_of_wordWrite hwe) (Op.wordScope_of_wordWrite hwe2)
        (Op.wordScope_of_wordWrite hwe)⟩, fun e he rel' rmw s' hwe =>
      strong he hb (Op.target_of_wordWrite hwe) (by rw [hl0]; rfl) (Op.wordScope_of_wordWrite hwe) hsb⟩ hx hy hs'
    cases rmw
    · exact absurd ⟨Nat.lt_of_lt_of_le hsk (Nat.le_of_lt hkc), hcr⟩ (hnr e c ⟨he, rel', s', hwe⟩)
    · rfl

/-- In `es` itself, `PHB` is part of `HB`: the Counter's own edge is a release sequence by the position check. -/
theorem Setting.phb_hb {l : Loc} {a b : Event} (h : PHB es l a b) : HB es l a b := by
  induction h with
  | po ha hb ht hi => exact .po ha hb ht hi
  | sw ha hb hoa hob hx hy h1 h2 h3 => exact .sw ha hb hoa hob hx hy h1 h2 h3
  | observe ha hb h => exact .observe ha hb h
  | trans _ _ ih1 ih2 => exact .trans ih1 ih2
  | counter hce hw hr hx hy hs' => exact (S.counter_rs hce hw hr hx hy hs').hb
  | fenced h => exact .fenced h
  | carry e ht hb =>
    refine .carry ?_ ht hb
    cases e with
    | sw ha hb hoa hob hx hy h1 h2 h3 => exact .sw ha hb hoa hob hx hy h1 h2 h3
    | counter hce hw hr hx hy hs' => exact S.counter_rs hce hw hr hx hy hs'
    | observe ha hb h => exact .observe ha hb h

/-- A blocking operation that, in `es`, comes at or before an event its thread runs before `e` (in synchronization
order) ran in `es'` before `e'`. -/
theorem Setting.blocking_before {e' : Event} (he' : e' ∈ es'.events)
    (IH : ∀ z' ∈ es'.events, z'.op.isAccess = false → τ' z' < τ' e' → Claim es es' τ' ex z')
    (hea : e'.op.isAccess = false) {y p : Event} (hy : y ∈ es.events) (hyb : es.Blocking y) (hp : p ∈ es.events)
    (hpt : p.thread = (origOf es es' e').thread) (hpi : p.idx < (origOf es es' e').idx) (hyp : y = p ∨ SBw es True ex y p) :
    ∃ y' ∈ es'.events, Corr es es' y y' ∧ τ' y' < τ' e' := by
  have hc := corr_origOf S.hR he'
  have hna : (origOf es es' e').op.isAccess = false := by rw [← S.corr_access hc]; exact hea
  obtain ⟨k, hk, hke, hyk⟩ : ∃ k ∈ es.events, (PhysEdge es k (origOf es es' e') ∨ ex k (origOf es es' e')) ∧
      (k = y ∨ SBw es True ex y k) := by
    rcases hyp with rfl | hyp
    · exact ⟨y, hy, .inl (.block hy hc.1 hpt hpi hyb hna), .inl rfl⟩
    · rcases last_blocking S.hex hyb hyp with ⟨i, hi, hio, hiy⟩ | ⟨z, hz, hzb, hzr, hzy⟩
      · refine ⟨i, hi, .inl (.issue hi hc.1 (by rw [hio, hpt]) hna), ?_⟩
        rcases hiy with rfl | hiy
        · exact .inl rfl
        · exact .inr hiy
      · refine ⟨z, hz, ?_, ?_⟩
        · rcases hzr with ⟨hzt, hzi⟩ | hzp
          · exact .inl (.block hz hc.1 (hzt.trans hpt) (Nat.lt_of_le_of_lt hzi hpi) hzb hna)
          · exact .inr ((S.hex _ _ hzp).2.2.2.2 _ hc.1 hpt.symm hpi hna)
        · rcases hzy with rfl | hzy
          · exact .inl rfl
          · exact .inr hzy
  obtain ⟨k', hk', hck, hlt⟩ : ∃ k' ∈ es'.events, Corr es es' k k' ∧ τ' k' < τ' e' := by
    rcases hke with hph | hex
    · obtain ⟨k', hk', hck⟩ := S.ran_phys hph hc
      exact ⟨k', hk', hck, S.hT'.phys k' e' (S.physEdge hck hc hph)⟩
    · obtain ⟨k', hk', hs, hlt⟩ := S.exTime' k _ hex e' he' hc.2.2
      exact ⟨k', hk', ⟨hk, hk', hs⟩, hlt⟩
  have hka : k'.op.isAccess = false := by
    rw [S.corr_access hck]
    rcases hke with hph | hex
    · exact hph.not_access.1
    · exact (S.hex _ _ hex).2.2.1.not_access
  rcases hyk with rfl | hyk
  · exact ⟨k', hk', hck, hlt⟩
  · obtain ⟨y', hy', hcy, hlt'⟩ := (IH k' hk' hka hlt).2.2 y hy (by rw [origOf_eq S.wf S.hR hck]; exact hyk)
    exact ⟨y', hy', hcy, Nat.lt_trans hlt' hlt⟩

/-- A path of `PHB` into an event processed before `e'` is a path of `HB` in `es'`. -/
theorem Setting.realize_before {e' : Event}
    (IH : ∀ z' ∈ es'.events, z'.op.isAccess = false → τ' z' < τ' e' → Claim es es' τ' ex z')
    {l : Loc} {u v v' : Event} (hu : u ∈ es.events) (hua : u.op.isAccess = false) (hva : v.op.isAccess = false)
    (huv : PHB es l u v) (hv : Corr es es' v v') (hlt : τ' v' < τ' e') :
    ∃ u', Corr es es' u u' ∧ HB es' l u' v' := by
  refine S.realize (Proc := fun z => τ' z < τ' e') (fun z hz hza hp => IH z hz hza hp)
    (fun x y hy hxy => Nat.lt_trans hxy hy) hu hua hva huv hv fun y hy _ hyv => ?_
  rcases hyv with rfl | hyv
  · exact ⟨v', hv.2.1, hv, hlt⟩
  · have hclv := IH v' hv.2.1 (by rw [S.corr_access hv]; exact hva) hlt
    obtain ⟨y', hy', hcy, hlt'⟩ := hclv.2.2 y hy (by rw [origOf_eq S.wf S.hR hv]; exact hyv)
    exact ⟨y', hy', hcy, Nat.lt_trans hlt' hlt⟩

/-- Two operations on a Counter word ordered by `PHB` in `es` take effect in that order in `es'`, when the later
one is processed. -/
theorem Setting.pair_order {e' : Event}
    (IH : ∀ z' ∈ es'.events, z'.op.isAccess = false → τ' z' < τ' e' → Claim es es' τ' ex z')
    {w : Loc} (hcw : es'.CounterWord w) {u v v' : Event} (hu : u ∈ es.events) (hut : u.op.target = some (false, w))
    (hvt : v.op.target = some (false, w)) (huv : PHB es w u v) (hv : Corr es es' v v') (hlt : τ' v' < τ' e') :
    ∃ u' ∈ es'.events, Corr es es' u u' ∧ τ' u' < τ' v' := by
  obtain ⟨u', hcu, hb⟩ := S.realize_before IH hu (isAccess_of_target (by rw [hut]; rfl))
    (isAccess_of_target (by rw [hvt]; rfl)) huv hv hlt
  exact ⟨u', hcu.2.1, hcu, S.hT'.hbTime w hcw u' v' (by rw [hcu.2.2.2.2.2.1.target, hut])
    (by rw [hv.2.2.2.2.2.1.target, hvt]) hb⟩

/-- An operation on the word that `es` issues before the take's load (`CounterFixed.resetTake`) takes effect before it
in `es'`. -/
theorem Setting.before_load {e' : Event} (he' : e' ∈ es'.events)
    (IH : ∀ z' ∈ es'.events, z'.op.isAccess = false → τ' z' < τ' e' → Claim es es' τ' ex z')
    {w : Loc} (hcw : es'.CounterWord w) (het : (origOf es es' e').op.target = some (false, w))
    {x p : Event} (hx : x ∈ es.events) (hxt : x.op.target = some (false, w)) (hp : p ∈ es.events)
    (hpt : p.thread = (origOf es es' e').thread) (hpi : p.idx < (origOf es es' e').idx) (hpa : p.op.isAccess = false)
    (hxp : p = x ∨ PHB es w x p) : ∃ x' ∈ es'.events, Corr es es' x x' ∧ τ' x' < τ' e' := by
  have hc := corr_origOf S.hR he'
  have hea : e'.op.isAccess = false := by rw [S.corr_access hc]; exact isAccess_of_target (by rw [het]; rfl)
  rcases hxp with rfl | hxp
  · have hph : PhysEdge es p (origOf es es' e') := .target hp hc.1 hpt hpi (by rw [hxt]; rfl) (by rw [hxt, het])
    obtain ⟨x', hx', hcx⟩ := S.ran_phys hph hc
    exact ⟨x', hx', hcx, S.hT'.phys x' e' (S.physEdge hcx hc hph)⟩
  · obtain ⟨p', hp', hcp⟩ := S.ran hp (S.hR.pre p hp _ hc.1 hpt hpi ⟨e', he', hc.2.2⟩)
    obtain ⟨x', hcx, hxp'⟩ := S.realize (Proc := fun z => τ' z < τ' e') (fun z hz hza hpr => IH z hz hza hpr)
      (fun x y hy hxy => Nat.lt_trans hxy hy) hx (isAccess_of_target (by rw [hxt]; rfl)) hpa hxp hcp
      fun y hy hyb hyv => S.blocking_before he' IH hea hy hyb hp hpt hpi hyv
    have hpe : HB es' w p' e' := .po hp' he' (by rw [S.corr_thread hcp, S.corr_thread hc, hpt])
      (by rw [S.corr_idx hcp, S.corr_idx hc]; exact hpi)
    exact ⟨x', hcx.2.1, hcx, S.hT'.hbTime w hcw x' e' (by rw [hcx.2.2.2.2.2.1.target, hxt])
      (by rw [hc.2.2.2.2.2.1.target, het]) (.trans hxp' hpe)⟩

/-- An operation on the word that comes after the take's load in `es` (by `PHB`) takes effect after it in `es'`. -/
theorem Setting.after_load {e' : Event} (he' : e' ∈ es'.events)
    (IH : ∀ z' ∈ es'.events, z'.op.isAccess = false → τ' z' < τ' e' → Claim es es' τ' ex z')
    {w : Loc} (hcw0 : es.CounterWord w) (hcw : es'.CounterWord w) (het : (origOf es es' e').op.target = some (false, w))
    {y y' : Event} (hyt : y.op.target = some (false, w)) (hey : PHB es w (origOf es es' e') y)
    (hy : Corr es es' y y') : τ' e' < τ' y' := by
  have hc := corr_origOf S.hR he'
  have hya : y.op.isAccess = false := isAccess_of_target (by rw [hyt]; rfl)
  have hea : (origOf es es' e').op.isAccess = false := isAccess_of_target (by rw [het]; rfl)
  refine Classical.byContradiction fun hn => ?_
  rcases Nat.lt_or_eq_of_le (Nat.le_of_not_lt hn) with hlt | heq
  · obtain ⟨e'', hce, hb⟩ := S.realize_before IH hc.1 hea hya hey hy hlt
    have := Corr.right_unique S.wf' hce hc
    subst this
    exact Nat.lt_asymm hlt (S.hT'.hbTime w hcw e'' y' (by rw [hc.2.2.2.2.2.1.target, het])
      (by rw [hy.2.2.2.2.2.1.target, hyt]) hb)
  · have hy'a : y'.op.isAccess = false := by rw [S.corr_access hy]; exact hya
    have he'a : e'.op.isAccess = false := by rw [S.corr_access hc]; exact hea
    have hyy : y' = e' := S.hT'.inj y' hy.2.1 e' he' hy'a he'a heq
    subst hyy
    have := Corr.left_unique S.wf hy hc
    rw [← this] at hey
    exact Nat.lt_irrefl _ (S.hT.hbTime w hcw0 y y hyt hyt (S.phb_hb hey))

/-- Writes of a Counter word of `es`: a give's read-modify-write, or a reset storing 0. -/
theorem Setting.writes_es {b : Event} {w : Loc} {T : Int} {r : Nat} (hb : es.CounterRead b w T r) {z : Event}
    (hz : z ∈ es.events) {c : Nat} {rel rmw : Bool} {sc : Scope} (hwz : z.op.wordWrite = some (w, c, rel, rmw, sc)) :
    (rmw = true ∧ ∃ T', es.counterCall z = some (w, T')) ∨ (rmw = false ∧ sc = .gpu ∧ es.value z = 0) :=
  S.hp.counter.writes z (mem_pv.mpr ⟨hz, isAccess_of_wordWrite hwz⟩) w c rel rmw sc hwz (S.counterWord_pv hb)

/-- In `es`, an operation on the word `PHB`-before or after the take's load sits at a position at most, or beyond,
what the load read. -/
theorem Setting.pos_of_phb {b : Event} {w : Loc} {T : Int} {r : Nat} (hb : es.CounterRead b w T r) {x : Event}
    (hx : x ∈ es.writesOf w) : (PHB es w x b → wpos x ≤ r) ∧ (PHB es w b x → r < wpos x) := by
  have hcw : es.CounterWord w := ⟨b, hb.1, T, hb.2.1⟩
  obtain ⟨-, -, acq, sc, n, hl⟩ := id hb
  have hbt : b.op.target = some (false, w) := by rw [hl]; rfl
  obtain ⟨hxm, c, rel, rmw, sc', hwx⟩ := mem_writesOf.mp hx
  have hxt := Op.target_of_wordWrite hwx
  refine ⟨fun h => ?_, fun h => ?_⟩
  · exact (S.hT.pos_le_read S.wf hcw hx hb.1 hl).mpr (S.hT.hbTime w hcw x b hxt hbt (S.phb_hb h))
  · have := S.hT.hbTime w hcw b x hbt hxt (S.phb_hb h)
    refine Nat.lt_of_not_le fun hle => ?_
    have := (S.hT.pos_le_read S.wf hcw hx hb.1 hl).mp hle
    omega

/-- A reset at or before what the take read was issued before the take's load, so it took effect before it in `es'`.
-/
theorem Setting.reset_before {e' : Event} (he' : e' ∈ es'.events)
    (IH : ∀ z' ∈ es'.events, z'.op.isAccess = false → τ' z' < τ' e' → Claim es es' τ' ex z')
    {w : Loc} {T : Int} {r : Nat} (hb : es.CounterRead (origOf es es' e') w T r) (hcw : es'.CounterWord w)
    {x : Event} {c : Nat} (hx : es.Reset x w c) (hcr : c ≤ r) :
    ∃ x' ∈ es'.events, Corr es es' x x' ∧ τ' x' < τ' e' := by
  obtain ⟨hxm, rel, sc, hwx⟩ := id hx
  have hxw : x ∈ es.writesOf w := mem_writesOf.mpr ⟨hxm, c, rel, false, sc, hwx⟩
  obtain ⟨-, -, acq, sc', n, hl⟩ := id hb
  have het : (origOf es es' e').op.target = some (false, w) := by rw [hl]; rfl
  rcases S.hc.resetTake x w c hx _ T r hb with h | ⟨p, hp, hpt, hpi, hpa, hxp⟩
  · have := (S.pos_of_phb hb hxw).2 h
    rw [wpos_eq hwx] at this
    omega
  · exact S.before_load he' IH hcw het hxm (Op.target_of_wordWrite hwx) hp hpt hpi hpa hxp

/-- A reset beyond what the take read follows the take's load in `es`. -/
theorem Setting.reset_after {w : Loc} {T : Int} {r : Nat} {b : Event} (hb : es.CounterRead b w T r)
    {x : Event} {c : Nat} (hx : es.Reset x w c) (hcr : r < c) : PHB es w b x := by
  obtain ⟨hxm, rel, sc, hwx⟩ := id hx
  have hxw : x ∈ es.writesOf w := mem_writesOf.mpr ⟨hxm, c, rel, false, sc, hwx⟩
  have hcw : es.CounterWord w := ⟨b, hb.1, T, hb.2.1⟩
  obtain ⟨-, -, acq, sc', n, hl⟩ := id hb
  rcases S.hc.resetTake x w c hx b T r hb with h | ⟨p, hp, hpt, hpi, hpa, hxp⟩
  · exact h
  · exfalso
    have hxb : HB es w x b := by
      rcases hxp with rfl | hxp
      · exact .po hp hb.1 hpt hpi
      · exact .trans (S.phb_hb hxp) (.po hp hb.1 hpt hpi)
    have := (S.hT.pos_le_read S.wf hcw hxw hb.1 hl).mpr
      (S.hT.hbTime w hcw x b (Op.target_of_wordWrite hwx) (by rw [hl]; rfl) hxb)
    rw [wpos_eq hwx] at this
    omega

/-- A read-modify-write of a Counter word adds to what it read, in either execution. -/
theorem Setting.hadd_es {b : Event} {w : Loc} {T : Int} {r : Nat} (hb : es.CounterRead b w T r) :
    ∀ z ∈ es.writesOf w, ∀ c rel sc, z.op.wordWrite = some (w, c, rel, true, sc) →
      es.value z = es.valueAt w (c - 1) + es.addend z := by
  intro z hz c rel sc hwz
  obtain ⟨hzm, -⟩ := mem_writesOf.mp hz
  rcases S.writes_es hb hzm hwz with ⟨-, T', hcz⟩ | ⟨h, -⟩
  · exact S.hT.adds z w T' c ⟨hzm, hcz, rel, sc, hwz⟩
  · exact Bool.noConfusion h

theorem Setting.hadd_es' {b : Event} {w : Loc} {T : Int} {r : Nat} (hb : es.CounterRead b w T r) :
    ∀ z ∈ es'.writesOf w, ∀ c rel sc, z.op.wordWrite = some (w, c, rel, true, sc) →
      es'.value z = es'.valueAt w (c - 1) + es'.addend z := by
  intro z hz c rel sc hwz
  obtain ⟨hzm, -⟩ := mem_writesOf.mp hz
  have hcz := corr_origOf S.hR hzm
  obtain ⟨c0, hw0⟩ : ∃ c0, (origOf es es' z).op.wordWrite = some (w, c0, rel, true, sc) := by
    have hs := hcz.2.2.2.2.2.1.shape
    cases h1 : (origOf es es' z).op <;> cases h2 : z.op <;> simp_all [Op.shape, Op.wordWrite]
  rcases S.writes_es hb hcz.1 hw0 with ⟨-, T', hc0⟩ | ⟨h, -⟩
  · exact S.hT'.adds z w T' c ⟨hzm, (S.hR.counterCall hcz.2.2).trans hc0, rel, sc, hwz⟩
  · exact Bool.noConfusion h

/-- A Counter take's load reads, in `es'`, after every give of its segment up to its target, with no reset in
between. -/
theorem Setting.g_load {e' : Event} (he' : e' ∈ es'.events)
    (IH : ∀ z' ∈ es'.events, z'.op.isAccess = false → τ' z' < τ' e' → Claim es es' τ' ex z')
    {w : Loc} {T : Int} {r : Nat} (hb : es.CounterRead (origOf es es' e') w T r) {r' : Nat} {acq : Bool}
    {sc : Scope} {n : Nat} (hl' : e'.op = .wordLoad w r' acq sc n) : LoadGood es es' (origOf es es' e') w T r r' := by
  have hc := corr_origOf S.hR he'
  have hcw0 : es.CounterWord w := ⟨_, hb.1, T, hb.2.1⟩
  have hcw : es'.CounterWord w := ⟨e', he', T, (S.hR.counterCall hc.2.2).trans hb.2.1⟩
  obtain ⟨-, -, acq0, sc0, n0, hl0⟩ := id hb
  have het : (origOf es es' e').op.target = some (false, w) := by rw [hl0]; rfl
  obtain ⟨s, m, hs, hnr, hsm, hmr, hvm, hall⟩ := S.count hb
  -- positions in `es'` against the load
  have F1 : ∀ z' ∈ es'.writesOf w, wpos z' ≤ r' ↔ τ' z' < τ' e' := fun z' hz' =>
    S.hT'.pos_le_read S.wf' hcw hz' he' hl'
  -- the origin of a write of `es'`
  have orig : ∀ z' ∈ es'.writesOf w, origOf es es' z' ∈ es.writesOf w ∧ Corr es es' (origOf es es' z') z' ∧
      ∃ c0 rel rmw sc', (origOf es es' z').op.wordWrite = some (w, c0, rel, rmw, sc') ∧
        z'.op.wordWrite = some (w, wpos z', rel, rmw, sc') := by
    intro z' hz'
    obtain ⟨hzm, c, rel, rmw, sc', hwz⟩ := mem_writesOf.mp hz'
    have hcz := corr_origOf S.hR hzm
    obtain ⟨c0, hw0⟩ := hcz.2.2.2.2.2.1.wordWrite_rev hwz
    exact ⟨mem_writesOf.mpr ⟨hcz.1, c0, rel, rmw, sc', hw0⟩, hcz, c0, rel, rmw, sc', hw0, by rw [wpos_eq hwz]; exact hwz⟩
  -- a reset that took effect before the load comes from a reset at or before the segment's start
  have F3 : ∀ z' ∈ es'.writesOf w, isReset z' = true → τ' z' < τ' e' →
      ∃ c0, es.Reset (origOf es es' z') w c0 ∧ c0 ≤ s := by
    intro z' hz' hzr hlt
    obtain ⟨hzo, hcz, c0, rel, rmw, sc', hw0, hwz⟩ := orig z' hz'
    have hrmw : rmw = false := by cases rmw <;> simp_all [isReset]
    subst hrmw
    have hx : es.Reset (origOf es es' z') w c0 := ⟨hcz.1, rel, sc', hw0⟩
    refine ⟨c0, hx, ?_⟩
    have hcr : c0 ≤ r := by
      refine Nat.le_of_not_lt fun hgt => ?_
      have := S.after_load he' IH hcw0 hcw het (Op.target_of_wordWrite hw0) (S.reset_after hb hx hgt) hcz
      omega
    refine Nat.le_of_not_lt fun hgt => ?_
    exact hnr _ c0 hx ⟨hgt, hcr⟩
  have hr'N : r' ≤ (es'.writesOf w).length := by
    rw [(S.hT'.coherent w hcw).2 e' he' r' acq sc n hl']
    exact List.length_filter_le _ _
  have hrN : r ≤ (es.writesOf w).length := by
    rw [(S.hT.coherent w hcw0).2 _ hb.1 r acq0 sc0 n0 hl0]
    exact List.length_filter_le _ _
  -- the value where each segment starts
  have hstart : es'.valueAt w (lastResetPos es' w r') = es.valueAt w s := by
    rcases hs with rfl | ⟨xs, hxs⟩
    · rcases lastResetPos_cases (E := es') (w := w) (r := r') with h0 | ⟨z, hz, hzr, hzp⟩
      · rw [h0]; simp [Execution.valueAt, S.hR.launchValue]
      · exfalso
        have hle := lastResetPos_le (E := es') (w := w) (r := r')
        obtain ⟨c0, hx, hc0⟩ := F3 z hz hzr ((F1 z hz).mp (by omega))
        obtain ⟨hxm, rel, sc', hwx⟩ := hx
        have := S.pos_pos hcw0 hxm hwx
        omega
    · obtain ⟨hxm, rel, sc', hwx⟩ := id hxs
      have hxw : xs ∈ es.writesOf w := mem_writesOf.mpr ⟨hxm, s, rel, false, sc', hwx⟩
      have hs1 := S.pos_pos hcw0 hxm hwx
      have hv0 : es.valueAt w s = 0 := by
        rw [← wpos_eq hwx, S.hT.valueAt_of S.wf hcw0 hxw]
        rcases S.writes_es hb hxm hwx with ⟨h, -⟩ | ⟨-, -, h⟩
        · exact Bool.noConfusion h
        · exact h
      rw [hv0]
      obtain ⟨xs', hxs', hcx, hltx⟩ := S.reset_before he' IH hb hcw hxs (by omega)
      obtain ⟨k', hwx'⟩ := hcx.2.2.2.2.2.1.wordWrite hwx
      have hxw' : xs' ∈ es'.writesOf w := mem_writesOf.mpr ⟨hxs', k', rel, false, sc', hwx'⟩
      have hp1 := le_lastResetPos hxw' (isReset_of hwx') ((F1 xs' hxw').mpr hltx)
      have hpos1 := (S.hT'.pos_le S.wf' hcw hxw').1
      rcases lastResetPos_cases (E := es') (w := w) (r := r') with h0 | ⟨z, hz, hzr, hzp⟩
      · omega
      · rw [← hzp, S.hT'.valueAt_of S.wf' hcw hz]
        obtain ⟨hzo, hcz, c0, rel0, rmw0, sc1, hw0, hwz⟩ := orig z hz
        have hrmw : rmw0 = false := by cases rmw0 <;> simp_all [isReset]
        subst hrmw
        rw [hcz.2.2.2.2.2.2.2.2.2.2.2.2 w c0 rel0 sc1 hw0]
        rcases S.writes_es hb hcz.1 hw0 with ⟨h, -⟩ | ⟨-, -, h⟩
        · exact Bool.noConfusion h
        · exact h
  -- the value the load read, and the target, as sums over the segment
  have hple := lastResetPos_le (E := es') (w := w) (r := r')
  have hV' := S.hT'.value_stretch S.wf' hcw (S.hadd_es' hb) (a := lastResetPos es' w r') (r' - lastResetPos es' w r')
    (by omega) (by rw [show lastResetPos es' w r' + (r' - lastResetPos es' w r') = r' by omega]; exact noReset_last)
  rw [show lastResetPos es' w r' + (r' - lastResetPos es' w r') = r' by omega] at hV'
  have hV := S.hT.value_stretch S.wf hcw0 (S.hadd_es hb) (a := s) (m - s) (by omega)
    (fun x c hx hc => hnr x c hx ⟨hc.1, by omega⟩)
  rw [show s + (m - s) = m by omega] at hV
  have hpoll := S.hT'.poll e' w T r' ⟨he', (S.hR.counterCall hc.2.2).trans hb.2.1, acq, sc, n, hl'⟩
  -- the writes of `es'` in that stretch are gives of the load's segment in `es`
  have seg : ∀ z' ∈ es'.writesOf w, lastResetPos es' w r' < wpos z' → wpos z' ≤ r' →
      τ' z' < τ' e' ∧ ∃ Tz, es.CounterGive (origOf es es' z') w Tz (wpos (origOf es es' z')) ∧
        s < wpos (origOf es es' z') ∧ es.NoResetBetween w s (wpos (origOf es es' z')) := by
    intro z' hz' h1 h2
    have hlt := (F1 z' hz').mp h2
    obtain ⟨hzo, hcz, c0, rel, rmw, sc', hw0, hwz⟩ := orig z' hz'
    have hrmw : rmw = true := by
      cases rmw
      · exact absurd ⟨h1, h2⟩ (noReset_last z' (wpos z') ⟨hcz.2.1, rel, sc', hwz⟩)
      · rfl
    subst hrmw
    obtain ⟨Tz, hcc⟩ : ∃ Tz, es.counterCall (origOf es es' z') = some (w, Tz) := by
      rcases S.writes_es hb hcz.1 hw0 with ⟨-, h⟩ | ⟨h, -⟩
      · exact h
      · exact Bool.noConfusion h
    have hp0 : wpos (origOf es es' z') = c0 := wpos_eq hw0
    have hgive : es.CounterGive (origOf es es' z') w Tz (wpos (origOf es es' z')) := ⟨hcz.1, hcc, rel, sc', hp0 ▸ hw0⟩
    have hzt : (origOf es es' z').op.target = some (false, w) := Op.target_of_wordWrite hw0
    have hseg1 : s < wpos (origOf es es' z') := by
      refine Nat.lt_of_not_le fun hle => ?_
      have hpos := (S.hT.pos_le S.wf hcw0 hzo).1
      rcases hs with rfl | ⟨xs, hxs⟩
      · omega
      obtain ⟨hxm, relx, scx, hwx⟩ := id hxs
      have hxw : xs ∈ es.writesOf w := mem_writesOf.mpr ⟨hxm, s, relx, false, scx, hwx⟩
      rcases Nat.lt_or_eq_of_le hle with hlt' | heq
      · rcases S.hc.resetGive xs w s hxs _ Tz _ hgive with h | h
        · have := S.hT.pos_lt S.wf hcw0 hxw hzo
            (S.hT.hbTime w hcw0 xs _ (Op.target_of_wordWrite hwx) hzt (S.phb_hb h))
          rw [wpos_eq hwx] at this
          omega
        · obtain ⟨xs', hxs', hcx, hltx⟩ := S.reset_before he' IH hb hcw hxs (by omega)
          obtain ⟨z'', -, hcz'', hlt''⟩ := S.pair_order IH hcw hcz.1 hzt (Op.target_of_wordWrite hwx) h hcx hltx
          have := Corr.right_unique S.wf' hcz'' hcz
          subst this
          obtain ⟨k', hwx'⟩ := hcx.2.2.2.2.2.1.wordWrite hwx
          have hxw' : xs' ∈ es'.writesOf w := mem_writesOf.mpr ⟨hxs', k', relx, false, scx, hwx'⟩
          have := S.hT'.pos_lt S.wf' hcw hz' hxw' hlt''
          have := le_lastResetPos hxw' (isReset_of hwx') ((F1 xs' hxw').mpr hltx)
          omega
      · have := S.hT.pos_inj S.wf hcw0 hzo hxw (by rw [heq, wpos_eq hwx])
        rw [this, hwx] at hw0
        simp at hw0
    refine ⟨hlt, Tz, hgive, hseg1, fun y c hy hyc => ?_⟩
    have hcr : r < c := by
      refine Nat.lt_of_not_le fun hle => hnr y c hy ⟨hyc.1, hle⟩
    obtain ⟨hym, rely, scy, hwy⟩ := id hy
    have hyw : y ∈ es.writesOf w := mem_writesOf.mpr ⟨hym, c, rely, false, scy, hwy⟩
    have hby := S.reset_after hb hy hcr
    rcases S.hc.resetGive y w c hy _ Tz _ hgive with h | h
    · have := S.after_load he' IH hcw0 hcw het hzt (.trans hby h) hcz
      omega
    · have := S.hT.pos_lt S.wf hcw0 hzo hyw (S.hT.hbTime w hcw0 _ y hzt (Op.target_of_wordWrite hwy) (S.phb_hb h))
      rw [wpos_eq hwy] at this
      omega
  -- the gives of the segment up to the target, and those of `es'`'s stretch, by their instructions
  obtain ⟨X', hX'⟩ : ∃ X', X' = (es'.writesOf w).filter fun z => decide (lastResetPos es' w r' < wpos z ∧ wpos z ≤ r') :=
    ⟨_, rfl⟩
  obtain ⟨G, hG⟩ : ∃ G, G = (es.writesOf w).filter fun z => decide (s < wpos z ∧ wpos z ≤ m) := ⟨_, rfl⟩
  rw [← hX'] at hV'
  rw [← hG] at hV
  have hX'n : X'.Nodup := hX' ▸ (S.wf'.nodup.filter _).filter _
  have hGn : G.Nodup := hG ▸ (S.wf.nodup.filter _).filter _
  have hX0n : (X'.map (origOf es es')).Nodup := nodup_map_of_inj hX'n fun a ha b hb h =>
    origOf_inj S.wf' S.hR (mem_writesOf.mp (List.mem_filter.mp (hX' ▸ ha)).1).1
      (mem_writesOf.mp (List.mem_filter.mp (hX' ▸ hb)).1).1 h
  have hsumX : (X'.map es'.addend).sum = ((X'.map (origOf es es')).map es.addend).sum := by
    rw [List.map_map]
    congr 1
    refine List.map_congr_left fun z hz => ?_
    have hcz := corr_origOf S.hR (mem_writesOf.mp (List.mem_filter.mp (hX' ▸ hz)).1).1
    exact hcz.2.2.2.2.2.2.2.2.2.1
  have hGgive : ∀ z ∈ G, 0 < es.addend z := by
    intro z hz
    obtain ⟨hzw, hzp⟩ := List.mem_filter.mp (hG ▸ hz)
    simp only [decide_eq_true_eq] at hzp
    obtain ⟨hzm, c, rel, rmw, sc', hwz⟩ := mem_writesOf.mp hzw
    rw [wpos_eq hwz] at hzp
    rcases S.writes_es hb hzm hwz with ⟨rfl, T'', hcz⟩ | ⟨rfl, -, -⟩
    · exact S.hc.positive z w T'' c ⟨hzm, hcz, rel, sc', hwz⟩
    · exact absurd ⟨hzp.1, by omega⟩ (hnr z c ⟨hzm, rel, sc', hwz⟩)
  have hle : (G.map es.addend).sum ≤ ((X'.map (origOf es es')).map es.addend).sum := by
    rw [← hsumX]
    have : es.valueAt w m ≤ es'.valueAt w r' := by rw [hvm]; exact hpoll
    rw [hV, hV', hstart] at this
    omega
  intro g hg T' k hgv hT hseg
  obtain ⟨-, hcg0, relg, scg, hwg⟩ := id hgv
  have hgt : g.op.target = some (false, w) := Op.target_of_wordWrite hwg
  have hk1 := S.pos_pos hcw0 hg hwg
  have hgw : g ∈ es.writesOf w := mem_writesOf.mpr ⟨hg, k, relg, true, scg, hwg⟩
  have hsk : s < k := by
    refine Classical.byContradiction fun hn => ?_
    rcases hs with rfl | ⟨x, hx⟩
    · omega
    · rcases Nat.lt_or_eq_of_le (Nat.le_of_not_lt hn) with hlt | heq
      · exact hseg x s hx ⟨by simp [Nat.min_def]; split <;> omega, by simp [Nat.max_def]; split <;> omega⟩
      · subst heq
        obtain ⟨hxm, relx, sx', hxw⟩ := hx
        have := S.pos_unique hcw0 hg hxm hwg hxw
        subst this
        rw [hwg] at hxw; simp at hxw
  have hnsk : es.NoResetBetween w s k := by
    intro x c hx ⟨h1, h2⟩
    by_cases hcr : c ≤ r
    · exact hnr x c hx ⟨h1, hcr⟩
    · exact hseg x c hx ⟨by simp [Nat.min_def]; split <;> omega, by simp [Nat.max_def]; split <;> omega⟩
  have hkm := (hall g T' k hgv hsk hnsk).mp hT
  have hgG : g ∈ G := hG ▸ List.mem_filter.mpr ⟨hgw, by simp [wpos_eq hwg, hsk, hkm]⟩
  have hgX : g ∈ X'.map (origOf es es') := by
    refine Classical.byContradiction fun hn => ?_
    by_cases hsub : ∀ z ∈ X'.map (origOf es es'), z ∈ G
    · have := sum_lt_of_missing_int es.addend hX0n hGn hsub (fun z hz => Int.le_of_lt (hGgive z hz)) hgG hn
        (hGgive g hgG)
      omega
    · obtain ⟨z0, hz0, hz0G⟩ : ∃ z0 ∈ X'.map (origOf es es'), z0 ∉ G :=
        Classical.byContradiction fun h => hsub fun z hz => Classical.byContradiction fun h' => h ⟨z, hz, h'⟩
      obtain ⟨z', hz', rfl⟩ := List.mem_map.mp hz0
      obtain ⟨hz'w, hz'p⟩ := List.mem_filter.mp (hX' ▸ hz')
      simp only [decide_eq_true_eq] at hz'p
      obtain ⟨hlt', Tz, hgz, hs1, hns⟩ := seg z' hz'w hz'p.1 hz'p.2
      have hzo := (orig z' hz'w).1
      have hpm : m < wpos (origOf es es' z') := Nat.lt_of_not_le fun hle =>
        hz0G (hG ▸ List.mem_filter.mpr ⟨hzo, by simp [hs1, hle]⟩)
      have hTz : T < Tz := by
        refine Classical.byContradiction fun hle => ?_
        have := (hall _ Tz _ hgz hs1 hns).mp (by omega)
        omega
      obtain ⟨-, -, relz, scz, hwz0⟩ := id hgz
      have hzt := Op.target_of_wordWrite hwz0
      have hround := S.hc.round g _ w T' Tz k _ hgv hgz (Int.lt_of_le_of_lt hT hTz) (by
        intro y c hy ⟨h1, h2⟩
        by_cases hck : c ≤ k
        · exact hnsk y c hy ⟨by simp [Nat.min_def] at h1; split at h1 <;> omega, hck⟩
        · exact hns y c hy ⟨by simp [Nat.min_def] at h1; split at h1 <;> omega,
            by simp [Nat.max_def] at h2; split at h2 <;> omega⟩)
      have hcz := (orig z' hz'w).2.1
      obtain ⟨g'', hg'', hcg'', hltg⟩ := S.pair_order IH hcw hg hgt hzt hround hcz hlt'
      obtain ⟨k'', hwg''⟩ := hcg''.2.2.2.2.2.1.wordWrite hwg
      have hg''w : g'' ∈ es'.writesOf w := mem_writesOf.mpr ⟨hg'', k'', relg, true, scg, hwg''⟩
      have hg''r : wpos g'' ≤ r' := (F1 g'' hg''w).mpr (Nat.lt_trans hltg hlt')
      have hg''p : lastResetPos es' w r' < wpos g'' := by
        rcases lastResetPos_cases (E := es') (w := w) (r := r') with h0 | ⟨zs, hzs, hzsr, hzsp⟩
        · rw [h0]; exact (S.hT'.pos_le S.wf' hcw hg''w).1
        · obtain ⟨c0, hy, hc0⟩ := F3 zs hzs hzsr ((F1 zs hzs).mp (by rw [hzsp]; exact hple))
          obtain ⟨hym, rely, scy, hwy⟩ := id hy
          have hyt := Op.target_of_wordWrite hwy
          rcases S.hc.resetGive _ w c0 hy g T' k hgv with h | h
          · obtain ⟨y'', -, hcy'', hlty⟩ := S.pair_order IH hcw hym hyt hgt h hcg'' (Nat.lt_trans hltg hlt')
            have := Corr.right_unique S.wf' hcy'' (corr_origOf S.hR (mem_writesOf.mp hzs).1)
            subst this
            have := S.hT'.pos_lt S.wf' hcw hzs hg''w hlty
            omega
          · exfalso
            have hyw : origOf es es' zs ∈ es.writesOf w := mem_writesOf.mpr ⟨hym, c0, rely, false, scy, hwy⟩
            have := S.hT.pos_lt S.wf hcw0 hgw hyw (S.hT.hbTime w hcw0 g _ hgt hyt (S.phb_hb h))
            rw [wpos_eq hwg, wpos_eq hwy] at this
            omega
      exact hn (List.mem_map.mpr ⟨g'', hX' ▸ List.mem_filter.mpr ⟨hg''w, by simp [hg''p, hg''r]⟩,
        origOf_eq S.wf S.hR hcg''⟩)
  obtain ⟨g', hg'X, hgo⟩ := List.mem_map.mp hgX
  obtain ⟨hg'w, hg'p⟩ := List.mem_filter.mp (hX' ▸ hg'X)
  simp only [decide_eq_true_eq] at hg'p
  have hcg : Corr es es' g g' := hgo ▸ corr_origOf S.hR (mem_writesOf.mp hg'w).1
  obtain ⟨k', hwg'⟩ := hcg.2.2.2.2.2.1.wordWrite hwg
  refine ⟨g', hcg.2.1, hcg, k', ⟨relg, scg, hwg'⟩, wpos_eq hwg' ▸ hg'p.2, fun y c hy hyc => ?_⟩
  have := wpos_eq hwg'
  exact noReset_last y c hy ⟨by omega, hyc.2⟩

/-- One step of the induction: the claim for `e'`, from the claims for the events before it. -/
theorem Setting.claim_step {e' : Event} (he' : e' ∈ es'.events) (hea : e'.op.isAccess = false)
    (IH : ∀ z' ∈ es'.events, z'.op.isAccess = false → τ' z' < τ' e' → Claim es es' τ' ex z') :
    Claim es es' τ' ex e' := by
  have G1 : BarrierOp (origOf es es' e').op = true → e' = origOf es es' e' := by
    intro hb
    cases hop : (origOf es es' e').op with
    | arrive o g rel sc => exact S.g_contrib he' IH (o := o) (g := g) (by rw [hop]; rfl)
    | expectTx o g => exact S.g_contrib he' IH (o := o) (g := g) (by rw [hop]; rfl)
    | wait o g acq sc =>
      cases hown : es.ownPhase (origOf es es' e')
      · exact S.g_parity he' IH hea hop hown
      · exact S.g_own he' IH hop hown
    | initWait o acq sc => exact S.g_init he' IH hop
    | _ => rw [hop] at hb; simp [BarrierOp] at hb
  have G2 : ∀ w T r, es.CounterRead (origOf es es' e') w T r → ∀ r' acq s n, e'.op = .wordLoad w r' acq s n →
      LoadGood es es' (origOf es es' e') w T r r' :=
    fun w T r hb r' acq s n hl' => S.g_load he' IH hb hl'
  exact ⟨G1, G2, S.preds he' IH (fun o g acq sc h => G1 (by rw [h]; rfl)) G2⟩

/-- Every synchronization event of `es'` behaves as its instruction did in `es`. -/
theorem Setting.claims : ∀ e' ∈ es'.events, e'.op.isAccess = false → Claim es es' τ' ex e' := by
  have key : ∀ N, ∀ e' ∈ es'.events, e'.op.isAccess = false → τ' e' < N → Claim es es' τ' ex e' := by
    intro N
    induction N with
    | zero => intro e' _ _ h; exact absurd h (Nat.not_lt_zero _)
    | succ N ih =>
      intro e' he' hea hlt
      exact S.claim_step he' hea fun z' hz' hza hz => ih z' hz' hza (by omega)
  exact fun e' he' hea => key (τ' e' + 1) e' he' hea (Nat.lt_succ_self _)

/-- Every path of `PHB` into an event that ran is a path of `HB` in `es'`. -/
theorem Setting.realize_all {l : Loc} {u v v' : Event} (huv : PHB es l u v) (hv : Corr es es' v v') :
    ∃ u', Corr es es' u u' ∧ HB es' l u' v' := by
  have hproc : ∀ z' ∈ es'.events, z'.op.isAccess = false → (fun _ => True) z' → Claim es es' τ' ex z' :=
    fun z hz hza _ => S.claims z hz hza
  have hyp : ∀ {v v'}, Corr es es' v v' → ∀ y ∈ es.events, es.Blocking y → (y = v ∨ SBw es True ex y v) →
      ∃ y' ∈ es'.events, Corr es es' y y' ∧ (fun _ => True) y' := by
    intro v v' hv y hy _ hyv
    rcases hyv with rfl | hyv
    · exact ⟨v', hv.2.1, hv, trivial⟩
    · have hva := (SBw.not_access (fun a b h => ⟨(S.hex a b h).2.2.1.not_access, (S.hex a b h).2.2.2.1⟩) hyv).2
      have hcl := S.claims v' hv.2.1 (by rw [S.corr_access hv]; exact hva)
      obtain ⟨y', hy', hcy, -⟩ := hcl.2.2 y hy (by rw [origOf_eq S.wf S.hR hv]; exact hyv)
      exact ⟨y', hy', hcy, trivial⟩
  induction huv generalizing v' with
  | po ha hb ht hi => exact S.realize_edge hproc (fun _ _ _ _ => trivial) (.po ha hb ht hi) hv (hyp hv)
  | sw ha hb hoa hob hx hy h1 h2 h3 =>
    exact S.realize_edge hproc (fun _ _ _ _ => trivial) (.sw ha hb hoa hob hx hy h1 h2 h3) hv (hyp hv)
  | counter hce hw hr hx hy hs' =>
    exact S.realize_edge hproc (fun _ _ _ _ => trivial) (.counter hce hw hr hx hy hs') hv (hyp hv)
  | observe ha hb h => exact S.realize_edge hproc (fun _ _ _ _ => trivial) (.observe ha hb h) hv (hyp hv)
  | carry e ht hb => exact S.realize_edge hproc (fun _ _ _ _ => trivial) (.carry e ht hb) hv (hyp hv)
  | fenced h => exact S.realize_edge hproc (fun _ _ _ _ => trivial) (.fenced h) hv (hyp hv)
  | trans _ _ ih1 ih2 =>
    obtain ⟨m', hcm, hmv⟩ := ih2 hv
    obtain ⟨u', hcu, hum⟩ := ih1 hcm
    exact ⟨u', hcu, .trans hum hmv⟩

theorem Setting.before_all {l : Loc} {x b b' : Event} (h : BeforeP es l x b) (hb : Corr es es' b b') :
    ∃ x', Corr es es' x x' ∧ Before es' l x' b' := by
  rcases h with h | ⟨i, hi, hop, hxi⟩
  · obtain ⟨x', hcx, hxb⟩ := S.realize_all h hb
    exact ⟨x', hcx, .inl hxb⟩
  · obtain ⟨i', hi', hci⟩ := S.ran hi (S.hR.issued i hi b hb.1 hop ⟨b', hb.2.1, hb.2.2⟩)
    have hii : i' = i := hci.eq_of_fixed (by simp [hop, Op.fixed])
    subst hii
    have hop' : i'.op = .issue b'.thread := by rw [hop, S.corr_thread hb]
    rcases hxi with rfl | hxi
    · exact ⟨x, hci, .inr ⟨x, hi', hop', .inl rfl⟩⟩
    · obtain ⟨x', hcx, hxi'⟩ := S.realize_all hxi hci
      exact ⟨x', hcx, .inr ⟨i', hi', hop', .inr hxi'⟩⟩

theorem Setting.kind_eq {a a' : Event} (h : Corr es es' a a') (l : Loc) : es'.kind a' l = es.kind a l := by
  unfold Execution.kind Execution.async
  rw [S.hR.asyncAgents, S.corr_thread h, h.2.2.2.2.2.1.reads, h.2.2.2.2.2.1.writes]

theorem Setting.needsFence_iff {b b' : Event} (h : Corr es es' b b') (k : Kind) (l : Loc) :
    es'.needsFence k b' l ↔ es.needsFence k b l := by
  cases k <;> simp only [Execution.needsFence, Execution.async, S.hR.asyncAgents, S.hR.region, S.corr_thread h,
    h.2.2.2.2.2.1.reads, h.2.2.2.2.2.1.writes]

theorem Setting.conflict_iff {a a' b b' : Event} (ha : Corr es es' a a') (hb : Corr es es' b b') (l : Loc) :
    ConflictAt es' a' b' l ↔ ConflictAt es a b l := by
  have hms : es'.morallyStrong a' b' ↔ es.morallyStrong a b := by
    simp only [Execution.morallyStrong, Execution.strongWith, S.strongPair, ha.2.2.2.2.2.1.wordScope,
      hb.2.2.2.2.2.1.wordScope, ha.2.2.2.2.2.1.wordLocs, hb.2.2.2.2.2.1.wordLocs]
    simp only [Execution.strongPair, Execution.covers, S.corr_thread ha, S.corr_thread hb]
  simp only [ConflictAt, hms, ha.2.2.2.2.2.1.reads, ha.2.2.2.2.2.1.writes, hb.2.2.2.2.2.1.reads,
    hb.2.2.2.2.2.1.writes]

/-- Every timing of a disciplined program is race-free. -/
theorem Setting.raceFree : RaceFree es' := by
  intro a' ha' b' hb' hne l hc'
  have hca := corr_origOf S.hR ha'
  have hcb := corr_origOf S.hR hb'
  have hc := (S.conflict_iff hca hcb l).mp hc'
  have hne0 : (origOf es es' a').thread ≠ (origOf es es' b').thread := by
    rw [← S.corr_thread hca, ← S.corr_thread hcb]; exact hne
  have transfer : ∀ {x x' y y'}, Corr es es' x x' → Corr es es' y y' → OrderedP es l x y → OrderedAt es' l x' y' := by
    intro x x' y y' hx hy ⟨hxy, hf⟩
    obtain ⟨x'', hcx, hb⟩ := S.before_all hxy hy
    have := Corr.right_unique S.wf' hcx hx
    subst this
    refine ⟨hb, fun k hk hn => ?_⟩
    rw [S.kind_eq hx] at hk
    obtain ⟨f, hf', hff, hxf, hfy⟩ := hf k hk ((S.needsFence_iff hy k l).mp hn)
    obtain ⟨f', hcf, hfy'⟩ := S.before_all hfy hy
    have hff' : f' = f := hcf.eq_of_fixed (by obtain ⟨_, _, hop, -⟩ := hff; simp [hop, Op.fixed])
    subst hff'
    obtain ⟨x3, hcx3, hxf'⟩ := S.before_all hxf hcf
    have := Corr.right_unique S.wf' hcx3 hcx
    subst this
    refine ⟨f', hcf.2.1, ?_, hxf', hfy'⟩
    obtain ⟨g2a, sp, hop, hk', hcov⟩ := hff
    exact ⟨g2a, sp, hop, hk', by rw [S.fenceCovers]; exact hcov⟩
  rcases S.d.conflicts _ hca.1 _ hcb.1 hne0 l hc with h | h
  · exact .inl (transfer hca hcb h)
  · exact .inr (transfer hcb hca h)

theorem Setting.wordsUntouched : WordsUntouched es' := by
  intro a' ha' m locs hop l hl
  have hca := corr_origOf S.hR ha'
  have : a' = origOf es es' a' := by
    have := hca.eq_of_fixed (by rw [← Op.fixed_shape, hca.2.2.2.2.2.1.shape, Op.fixed_shape, hop]; rfl)
    exact this
  rw [S.hR.words]
  exact S.d.wordsApart _ hca.1 m locs (by rw [← this]; exact hop) l hl

/-- An instruction of `es` that did not run in `es'` is preceded (or is) a stuck thread's blocked instruction. -/
theorem Setting.ran_or_blocked : ∀ x ∈ es.events, x.op.isAccess = false → es.Ran es' x ∨
    ∃ t ∈ es'.stuck, ∃ b ∈ es.events, b.thread = t ∧ ¬ es.Ran es' b ∧ es.Blocking b ∧ Blocked es es' b ∧
      (∀ e ∈ es.events, e.thread = t → e.idx < b.idx → es.Ran es' e) ∧ τ b ≤ τ x := by
  have key : ∀ N, ∀ x ∈ es.events, x.op.isAccess = false → τ x < N → es.Ran es' x ∨
      ∃ t ∈ es'.stuck, ∃ b ∈ es.events, b.thread = t ∧ ¬ es.Ran es' b ∧ es.Blocking b ∧ Blocked es es' b ∧
        (∀ e ∈ es.events, e.thread = t → e.idx < b.idx → es.Ran es' e) ∧ τ b ≤ τ x := by
    intro N
    induction N with
    | zero => intro x _ _ h; exact absurd h (Nat.not_lt_zero _)
    | succ N ih =>
      intro x hx hxa hlt
      by_cases hr : es.Ran es' x
      · exact .inl hr
      · right
        by_cases hst : x.thread ∈ es'.stuck
        · obtain ⟨b, hb, hbt, hbr, hbl, hbk, hpre⟩ := S.hR.stuck x.thread hst
          refine ⟨x.thread, hst, b, hb, hbt, hbr, hbl, hbk, hpre, ?_⟩
          rcases Nat.lt_trichotomy x.idx b.idx with h | h | h
          · exact absurd (hpre x hx rfl h) hr
          · have : x = b := S.wf.unique x hx b hb hbt.symm h
            subst this; exact Nat.le_refl _
          · exact Nat.le_of_lt (S.hT.phys b x (.block hb hx hbt h hbl hxa))
        · have : ¬ ∀ i ∈ es.events, i.op = .issue x.thread → es.Ran es' i :=
            fun hall => hr (S.hR.finished x hx hst hall)
          obtain ⟨i, hi, hop, hir⟩ : ∃ i ∈ es.events, i.op = .issue x.thread ∧ ¬ es.Ran es' i :=
            Classical.byContradiction fun hn => this fun i hi hop => Classical.byContradiction fun h' => hn ⟨i, hi, hop, h'⟩
          have hix := S.hT.phys i x (.issue hi hx hop hxa)
          rcases ih i hi (by simp [hop, Op.isAccess]) (by omega) with h | ⟨t, ht, b, hb, hbt, hbr, hbl, hbk, hpre, hle⟩
          · exact absurd h hir
          · exact ⟨t, ht, b, hb, hbt, hbr, hbl, hbk, hpre, by omega⟩
  exact fun x hx hxa => key (τ x + 1) x hx hxa (Nat.lt_succ_self _)

/-- A barrier operation of `es'` is the instruction of `es`, unchanged. -/
theorem Setting.barrier_same {c' : Event} (hc' : c' ∈ es'.events) (hb : BarrierOp c'.op = true) :
    c' ∈ es.events ∧ origOf es es' c' = c' :=
  S.same_of_claim hc' (S.claims c' hc' (by cases h : c'.op <;> simp_all [BarrierOp, Op.isAccess])) hb

/-- A barrier operation of `es` that ran is in `es'`, unchanged. -/
theorem Setting.ran_same {x : Event} (hx : x ∈ es.events) (hb : BarrierOp x.op = true) (hr : es.Ran es' x) :
    x ∈ es'.events := by
  obtain ⟨x', hx', hcx⟩ := S.ran hx hr
  have hb' : BarrierOp x'.op = true := by rw [hcx.2.2.2.2.2.1.barrierOp]; exact hb
  have := (S.barrier_same hx' hb').2
  rw [origOf_eq S.wf S.hR hcx] at this
  exact this ▸ hx'

/-- A generation of `es` all of whose contributions ran closes in `es'`. -/
theorem Setting.closed_transfer {o : Obj} {g : Nat} (hcl : es.Closed o g)
    (hran : ∀ x ∈ es.contribs o g, es.Ran es' x) : es'.Closed o g := by
  have hsub : es.contribs o g ⊆ es'.contribs o g := by
    intro x hx
    obtain ⟨hxm, hxo⟩ := contribs_mem.mp hx
    exact contribs_mem.mpr ⟨S.ran_same hxm (S.barrierOp_of_contrib hxo) (hran x hx), hxo⟩
  have hsup : es'.contribs o g ⊆ es.contribs o g := by
    intro c hc
    obtain ⟨hcm, hco⟩ := contribs_mem.mp hc
    exact contribs_mem.mpr ⟨(S.barrier_same hcm (S.barrierOp_of_contrib hco)).1, hco⟩
  have hperm : (es.contribs o g).Perm (es'.contribs o g) :=
    (List.perm_ext_iff_of_nodup (S.wf.nodup.filter _) (S.wf'.nodup.filter _)).mpr fun x => ⟨fun h => hsub h, fun h => hsup h⟩
  have hsame : ∀ c ∈ es'.contribs o g, es.SameInstr es' c c := by
    intro c hc
    obtain ⟨hcm, hco⟩ := contribs_mem.mp hc
    have := (corr_origOf S.hR hcm).2.2
    rwa [(S.barrier_same hcm (S.barrierOp_of_contrib hco)).2] at this
  have hmap : ∀ f f' : Event → Nat, (∀ c ∈ es'.contribs o g, f' c = f c) →
      (es'.contribs o g).map f' = (es'.contribs o g).map f := fun f f' h => List.map_congr_left h
  obtain ⟨h1, h2⟩ := hcl
  refine ⟨?_, ?_⟩
  · rw [hmap es.weight es'.weight (fun c hc => S.hR.weight (hsame c hc)), S.hR.count,
      ← List.Perm.sum_nat (hperm.map _)]
    exact h1
  · rw [hmap es.expected es'.expected (fun c hc => S.hR.expected (hsame c hc)),
      hmap es.completed es'.completed (fun c hc => S.hR.completed (hsame c hc)),
      ← List.Perm.sum_nat (hperm.map _), ← List.Perm.sum_nat (hperm.map _)]
    exact h2

theorem Setting.bound_all : ∀ z' ∈ es'.events, τ' z' < (es'.events.map τ').foldr max 0 + 1 :=
  fun z' hz' => Nat.lt_succ_of_le (foldr_max_ge (List.mem_map_of_mem hz'))

/-- The generation after the one a parity wait that never ran would observe does not close in `es'`. -/
theorem Setting.not_closed_after {b : Event} (hb : b ∈ es.events) (hbr : ¬ es.Ran es' b)
    (hown : es.ownPhase b = false) {o n : Nat} (hng : b.op.nextGen = some (o, n)) : ¬ es'.Closed o n := by
  intro hcl
  obtain ⟨-, hall, hclo⟩ := S.contribs_complete (fun z' hz' hza _ => S.claims z' hz' hza)
    (fun c' hc' => S.bound_all c' (contribs_mem.mp hc').1) hcl
  obtain ⟨c, hcm, hco, hsb⟩ := S.hg.notOvertaken b hb hown o n hng hclo
  obtain ⟨hc', -⟩ := contribs_mem.mp (hall (contribs_mem.mpr ⟨hcm, hco⟩))
  have hcl' := S.claims c hc' (isAccess_of_contrib hco)
  obtain ⟨-, hoc⟩ := S.same_of_claim hc' hcl' (S.barrierOp_of_contrib hco)
  obtain ⟨b', hb', hcb, -⟩ := hcl'.2.2 b hb (by rw [hoc]; exact hsb)
  exact hbr ⟨b', hb', hcb.2.2⟩

/-- A Counter take that never returns in `es'` would see the word reach its target. -/
theorem Setting.not_blocked_counter {b : Event} (hb : b ∈ es.events) (hbr : ¬ es.Ran es' b) {w : Loc} {T : Int}
    {r : Nat} (hrd : es.CounterRead b w T r) (hbk : es'.valueAt w (es'.writesOf w).length < T)
    (hPre : ∀ x ∈ es.events, x.op.isAccess = false → τ x < τ b → es.Ran es' x) : False := by
  have hcw0 : es.CounterWord w := ⟨b, hb, T, hrd.2.1⟩
  obtain ⟨s, m, hs, hnr, hsm, hmr, hvm, hall⟩ := S.count hrd
  obtain ⟨-, -, acq0, sc0, n0, hl0⟩ := id hrd
  have ran_le : ∀ z ∈ es.writesOf w, wpos z ≤ r → es.Ran es' z := fun z hz hzr => by
    obtain ⟨hzm, c, rel, rmw, sc', hwz⟩ := mem_writesOf.mp hz
    exact hPre z hzm (isAccess_of_wordWrite hwz) ((S.hT.pos_le_read S.wf hcw0 hz hb hl0).mp hzr)
  have notran_gt : ∀ y c, es.Reset y w c → r < c → ¬ es.Ran es' y := fun y c hy hcr ⟨y', hy', hs'⟩ => by
    obtain ⟨b', hcb, -⟩ := S.realize_all (l := w) (S.reset_after hrd hy hcr) ⟨hy.1, hy', hs'⟩
    exact hbr ⟨b', hcb.2.1, hcb.2.2⟩
  have hrN : r ≤ (es.writesOf w).length := by
    rw [(S.hT.coherent w hcw0).2 b hb r acq0 sc0 n0 hl0]; exact List.length_filter_le _ _
  have hV := S.hT.value_stretch S.wf hcw0 (S.hadd_es hrd) (a := s) (m - s) (by omega)
    (fun x c hx hc => hnr x c hx ⟨hc.1, by omega⟩)
  rw [show s + (m - s) = m by omega, hvm] at hV
  -- the gives of the segment up to the target are the writes at positions (s, m]
  have hGgive : ∀ z ∈ es.writesOf w, s < wpos z → wpos z ≤ m →
      ∃ c rel sc' T', z.op.wordWrite = some (w, c, rel, true, sc') ∧ es.counterCall z = some (w, T') := by
    intro z hz h1 h2
    obtain ⟨hzm, c, rel, rmw, sc', hwz⟩ := mem_writesOf.mp hz
    rw [wpos_eq hwz] at h1 h2
    rcases S.writes_es hrd hzm hwz with ⟨rfl, T', hcz⟩ | ⟨rfl, -, -⟩
    · exact ⟨c, rel, sc', T', hwz, hcz⟩
    · exact absurd ⟨h1, by omega⟩ (hnr z c ⟨hzm, rel, sc', hwz⟩)
  -- the origin of a write of `es'`
  have orig : ∀ z' ∈ es'.writesOf w, origOf es es' z' ∈ es.writesOf w ∧ Corr es es' (origOf es es' z') z' ∧
      ∃ c0 rel rmw sc', (origOf es es' z').op.wordWrite = some (w, c0, rel, rmw, sc') ∧
        z'.op.wordWrite = some (w, wpos z', rel, rmw, sc') := by
    intro z' hz'
    obtain ⟨hzm, c, rel, rmw, sc', hwz⟩ := mem_writesOf.mp hz'
    have hcz := corr_origOf S.hR hzm
    obtain ⟨c0, hw0⟩ := hcz.2.2.2.2.2.1.wordWrite_rev hwz
    exact ⟨mem_writesOf.mpr ⟨hcz.1, c0, rel, rmw, sc', hw0⟩, hcz, c0, rel, rmw, sc', hw0, by rw [wpos_eq hwz]; exact hwz⟩
  -- a reset of `es'` comes from a reset at or before the segment's start
  have resetOrig : ∀ z' ∈ es'.writesOf w, isReset z' = true → ∃ c0, es.Reset (origOf es es' z') w c0 ∧ c0 ≤ s ∧ 1 ≤ c0 := by
    intro z' hz' hzr
    obtain ⟨hzo, hcz, c0, rel, rmw, sc', hw0, hwz⟩ := orig z' hz'
    have hrmw : rmw = false := by cases rmw <;> simp_all [isReset]
    subst hrmw
    have hx : es.Reset (origOf es es' z') w c0 := ⟨hcz.1, rel, sc', hw0⟩
    have hcr : c0 ≤ r := Nat.le_of_not_lt fun hgt => notran_gt _ c0 hx hgt ⟨z', hcz.2.1, hcz.2.2⟩
    exact ⟨c0, hx, Nat.le_of_not_lt fun hgt => hnr _ c0 hx ⟨hgt, hcr⟩, S.pos_pos hcw0 hcz.1 hw0⟩
  by_cases hcw : es'.CounterWord w
  · have hP := lastResetPos_le (E := es') (w := w) (r := (es'.writesOf w).length)
    have hV' := S.hT'.value_stretch S.wf' hcw (S.hadd_es' hrd) (a := lastResetPos es' w (es'.writesOf w).length)
      ((es'.writesOf w).length - lastResetPos es' w (es'.writesOf w).length) (by omega)
      (by rw [show lastResetPos es' w (es'.writesOf w).length + ((es'.writesOf w).length -
        lastResetPos es' w (es'.writesOf w).length) = (es'.writesOf w).length by omega]; exact noReset_last)
    rw [show lastResetPos es' w (es'.writesOf w).length + ((es'.writesOf w).length -
      lastResetPos es' w (es'.writesOf w).length) = (es'.writesOf w).length by omega] at hV'
    have hstart : es'.valueAt w (lastResetPos es' w (es'.writesOf w).length) = es.valueAt w s := by
      rcases hs with rfl | ⟨xs, hxs⟩
      · rcases lastResetPos_cases (E := es') (w := w) (r := (es'.writesOf w).length) with h0 | ⟨z, hz, hzr, -⟩
        · rw [h0]; simp [Execution.valueAt, S.hR.launchValue]
        · obtain ⟨c0, -, hc0, hc1⟩ := resetOrig z hz hzr; omega
      · obtain ⟨hxm, rel, sc', hwx⟩ := id hxs
        have hxw : xs ∈ es.writesOf w := mem_writesOf.mpr ⟨hxm, s, rel, false, sc', hwx⟩
        have hv0 : es.valueAt w s = 0 := by
          rw [← wpos_eq hwx, S.hT.valueAt_of S.wf hcw0 hxw]
          rcases S.writes_es hrd hxm hwx with ⟨h, -⟩ | ⟨-, -, h⟩
          · exact Bool.noConfusion h
          · exact h
        rw [hv0]
        obtain ⟨xs', hxs', hcx⟩ := S.ran hxm (ran_le xs hxw (by rw [wpos_eq hwx]; omega))
        obtain ⟨k', hwx'⟩ := hcx.2.2.2.2.2.1.wordWrite hwx
        have hxw' : xs' ∈ es'.writesOf w := mem_writesOf.mpr ⟨hxs', k', rel, false, sc', hwx'⟩
        have hp1 := le_lastResetPos hxw' (isReset_of hwx') (S.hT'.pos_le S.wf' hcw hxw').2
        have hpos1 := (S.hT'.pos_le S.wf' hcw hxw').1
        rcases lastResetPos_cases (E := es') (w := w) (r := (es'.writesOf w).length) with h0 | ⟨z, hz, hzr, hzp⟩
        · omega
        · rw [← hzp, S.hT'.valueAt_of S.wf' hcw hz]
          obtain ⟨hzo, hcz, c0, rel0, rmw0, sc1, hw0, hwz⟩ := orig z hz
          have hrmw : rmw0 = false := by cases rmw0 <;> simp_all [isReset]
          subst hrmw
          rw [hcz.2.2.2.2.2.2.2.2.2.2.2.2 w c0 rel0 sc1 hw0]
          rcases S.writes_es hrd hcz.1 hw0 with ⟨h, -⟩ | ⟨-, -, h⟩
          · exact Bool.noConfusion h
          · exact h
    obtain ⟨X, hX⟩ : ∃ X, X = (es'.writesOf w).filter fun z =>
        decide (lastResetPos es' w (es'.writesOf w).length < wpos z ∧ wpos z ≤ (es'.writesOf w).length) := ⟨_, rfl⟩
    obtain ⟨G, hG⟩ : ∃ G, G = (es.writesOf w).filter fun z => decide (s < wpos z ∧ wpos z ≤ m) := ⟨_, rfl⟩
    rw [← hX] at hV'
    rw [← hG] at hV
    have hXn : X.Nodup := hX ▸ (S.wf'.nodup.filter _).filter _
    have hGn : G.Nodup := hG ▸ (S.wf.nodup.filter _).filter _
    have hX0n : (X.map (origOf es es')).Nodup := nodup_map_of_inj hXn fun a ha b hb h =>
      origOf_inj S.wf' S.hR (mem_writesOf.mp (List.mem_filter.mp (hX ▸ ha)).1).1
        (mem_writesOf.mp (List.mem_filter.mp (hX ▸ hb)).1).1 h
    have hsumX : (X.map es'.addend).sum = ((X.map (origOf es es')).map es.addend).sum := by
      rw [List.map_map]
      congr 1
      refine List.map_congr_left fun z hz => ?_
      exact (corr_origOf S.hR (mem_writesOf.mp (List.mem_filter.mp (hX ▸ hz)).1).1).2.2.2.2.2.2.2.2.2.1
    have hnonneg : ∀ z ∈ X.map (origOf es es'), 0 ≤ es.addend z := by
      intro z hz
      obtain ⟨z', hz', rfl⟩ := List.mem_map.mp hz
      obtain ⟨hz'w, hz'p⟩ := List.mem_filter.mp (hX ▸ hz')
      simp only [decide_eq_true_eq] at hz'p
      obtain ⟨hzo, hcz, c0, rel, rmw, sc', hw0, hwz⟩ := orig z' hz'w
      cases rmw
      · exact absurd ⟨hz'p.1, hz'p.2⟩ (noReset_last z' (wpos z') ⟨hcz.2.1, rel, sc', hwz⟩)
      · rcases S.writes_es hrd hcz.1 hw0 with ⟨-, T', hcc⟩ | ⟨h, -⟩
        · exact Int.le_of_lt (S.hc.positive _ w T' c0 ⟨hcz.1, hcc, rel, sc', hw0⟩)
        · exact Bool.noConfusion h
    have hsub : G ⊆ X.map (origOf es es') := by
      intro g hg
      obtain ⟨hgw, hgp⟩ := List.mem_filter.mp (hG ▸ hg)
      simp only [decide_eq_true_eq] at hgp
      obtain ⟨c, rel, sc', T', hwg, hcg0⟩ := hGgive g hgw hgp.1 hgp.2
      obtain ⟨g', hg', hcg⟩ := S.ran (mem_writesOf.mp hgw).1 (ran_le g hgw (by omega))
      obtain ⟨k', hwg'⟩ := hcg.2.2.2.2.2.1.wordWrite hwg
      have hg'w : g' ∈ es'.writesOf w := mem_writesOf.mpr ⟨hg', k', rel, true, sc', hwg'⟩
      have hgt := Op.target_of_wordWrite hwg
      have hp1 : lastResetPos es' w (es'.writesOf w).length < wpos g' := by
        rcases lastResetPos_cases (E := es') (w := w) (r := (es'.writesOf w).length) with h0 | ⟨z, hz, hzr, hzp⟩
        · rw [h0]; exact (S.hT'.pos_le S.wf' hcw hg'w).1
        · obtain ⟨c0, hy, hc0, -⟩ := resetOrig z hz hzr
          obtain ⟨hym, rely, scy, hwy⟩ := id hy
          rcases S.hc.resetGive _ w c0 hy g T' c ⟨(mem_writesOf.mp hgw).1, hcg0, rel, sc', hwg⟩ with h | h
          · obtain ⟨y'', hcy'', hyg⟩ := S.realize_all h hcg
            have := Corr.right_unique S.wf' hcy'' (orig z hz).2.1
            subst this
            have := S.hT'.pos_lt S.wf' hcw hz hg'w
              (S.hT'.hbTime w hcw y'' g' (by rw [hcy''.2.2.2.2.2.1.target, Op.target_of_wordWrite hwy])
                (by rw [hcg.2.2.2.2.2.1.target, hgt]) hyg)
            omega
          · exfalso
            have hyw : origOf es es' z ∈ es.writesOf w := mem_writesOf.mpr ⟨hym, c0, rely, false, scy, hwy⟩
            have := S.hT.pos_lt S.wf hcw0 hgw hyw (S.hT.hbTime w hcw0 g _ hgt (Op.target_of_wordWrite hwy) (S.phb_hb h))
            rw [wpos_eq hwg, wpos_eq hwy] at this
            rw [wpos_eq hwg] at hgp
            omega
      refine List.mem_map.mpr ⟨g', hX ▸ List.mem_filter.mpr ⟨hg'w, by simp [hp1, (S.hT'.pos_le S.wf' hcw hg'w).2]⟩,
        origOf_eq S.wf S.hR hcg⟩
    have hsplit := sum_split_int es.addend hGn hX0n hsub
    have hrest := sum_nonneg_int (l := (X.map (origOf es es')).filter fun x => x ∉ G) (f := es.addend)
      fun x hx => hnonneg x (List.mem_filter.mp hx).1
    rw [hV', hstart] at hbk
    omega
  · have hnogive : ∀ g ∈ es.events, ∀ T', es.counterCall g = some (w, T') → ¬ es.Ran es' g := by
      rintro g hg T' hcg ⟨g', hg', hs'⟩
      exact hcw ⟨g', hg', T', (S.hR.counterCall hs').trans hcg⟩
    have hms : m = s := by
      refine Nat.le_antisymm (Nat.le_of_not_lt fun hlt => ?_) hsm
      obtain ⟨z, hz, hzp⟩ := S.hT.cover S.wf hcw0 (j := s + 1) (by omega) (by omega)
      obtain ⟨c, rel, sc', T', hwz, hcz⟩ := hGgive z hz (by omega) (by omega)
      exact hnogive z (mem_writesOf.mp hz).1 T' hcz (ran_le z hz (by omega))
    subst hms
    have hwr : ∀ z' ∈ es'.writesOf w, isReset z' = true := by
      intro z' hz'
      obtain ⟨hzo, hcz, c0, rel, rmw, sc', hw0, hwz⟩ := orig z' hz'
      cases rmw
      · exact isReset_of hwz
      · exfalso
        rcases S.writes_es hrd hcz.1 hw0 with ⟨-, T', hcc⟩ | ⟨h, -⟩
        · exact hnogive _ hcz.1 T' hcc ⟨z', hcz.2.1, hcz.2.2⟩
        · exact Bool.noConfusion h
    rcases hs with rfl | ⟨xs, hxs⟩
    · have hnil : es'.writesOf w = [] := by
        cases hl : es'.writesOf w with
        | nil => rfl
        | cons z zs =>
          exfalso
          have hz : z ∈ es'.writesOf w := by rw [hl]; exact List.mem_cons_self
          obtain ⟨c0, -, hc0, hc1⟩ := resetOrig z hz (hwr z hz)
          omega
      rw [hnil] at hbk
      simp [Execution.valueAt, S.hR.launchValue] at hbk
      simp [Execution.valueAt] at hvm
      omega
    · obtain ⟨hxm, rel, sc', hwx⟩ := id hxs
      have hxw : m ≠ 0 := by have := S.pos_pos hcw0 hxm hwx; omega
      have hT0 : T = 0 := by
        rw [← hvm, ← wpos_eq hwx, S.hT.valueAt_of S.wf hcw0 (mem_writesOf.mpr ⟨hxm, m, rel, false, sc', hwx⟩)]
        rcases S.writes_es hrd hxm hwx with ⟨h, -⟩ | ⟨-, -, h⟩
        · exact Bool.noConfusion h
        · exact h
      obtain ⟨xs', hxs', hcx⟩ := S.ran hxm (ran_le xs (mem_writesOf.mpr ⟨hxm, m, rel, false, sc', hwx⟩)
        (by rw [wpos_eq hwx]; omega))
      obtain ⟨k', hwx'⟩ := hcx.2.2.2.2.2.1.wordWrite hwx
      have hN : (es'.writesOf w).length ≠ 0 := by
        have : xs' ∈ es'.writesOf w := mem_writesOf.mpr ⟨hxs', k', rel, false, sc', hwx'⟩
        intro h; rw [List.length_eq_zero_iff] at h; rw [h] at this; simp at this
      rcases valueAt_cases (E := es') (w := w) hN with h | ⟨z, hz, -, hzv⟩
      · rw [h, hT0] at hbk; exact Int.lt_irrefl _ hbk
      · obtain ⟨hzo, hcz, c0, rel0, rmw0, sc1, hw0, hwz⟩ := orig z hz
        have hrmw : rmw0 = false := by
          have h := hwr z hz
          cases rmw0
          · rfl
          · simp only [isReset, hwz] at h; exact absurd h Bool.false_ne_true
        subst hrmw
        rw [hzv, hcz.2.2.2.2.2.2.2.2.2.2.2.2 w c0 rel0 sc1 hw0, hT0] at hbk
        rcases S.writes_es hrd hcz.1 hw0 with ⟨h, -⟩ | ⟨-, -, h⟩
        · exact Bool.noConfusion h
        · rw [h] at hbk; exact Int.lt_irrefl _ hbk

/-- A stuck thread's blocked instruction whose predecessors in `es`'s order all ran cannot be blocked. -/
theorem Setting.not_blocked {b : Event} (hb : b ∈ es.events) (hbr : ¬ es.Ran es' b) (hbl : es.Blocking b)
    (hbk : Blocked es es' b) (hpre : ∀ e ∈ es.events, e.thread = b.thread → e.idx < b.idx → es.Ran es' e)
    (hPre : ∀ x ∈ es.events, x.op.isAccess = false → τ x < τ b → es.Ran es' x) : False := by
  obtain ⟨B1, B2, B3, B4, B5⟩ := hbk
  have contribs_ran : ∀ {o g}, es.ClosedBefore τ o g (τ b) → es'.Closed o g := fun hcb =>
    S.closed_transfer hcb.1 fun x hx => hPre x (contribs_mem.mp hx).1
      (isAccess_of_contrib (contribs_mem.mp hx).2) (hcb.2 x hx)
  rcases hbl with ⟨o, g, acq, sc, hop⟩ | ⟨o, acq, sc, hop⟩ | ⟨t', r, hop⟩ | ⟨w, T, r, hrd⟩
  · cases hown : es.ownPhase b
    · obtain ⟨hcb, -⟩ := (S.hT.parity b hb hown).1 o g acq sc hop
      have hcl := contribs_ran hcb
      have hcur : es'.CurrentAtEnd o (g + 1) := by
        refine ⟨fun g'' hg'' => ?_, S.not_closed_after hb hbr hown (by rw [hop]; rfl)⟩
        rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hg'') with h | h
        · exact S.hT'.closed_lt S.countPos' hcl h
        · exact h ▸ hcl
      obtain ⟨c, hc, hpar⟩ := B1 o g acq sc hop hown
      have := CurrentAtEnd.unique hc hcur
      omega
    · obtain ⟨hcb, a0, ha0, ha0t, ha0i, ⟨rel, s', ha0o⟩, hlast⟩ := S.hT.own b hb hown o g acq sc hop
      obtain ⟨a, ha, hat, hai, ⟨g', rel', s'', hao, hncl⟩, hlast'⟩ := B3 o g acq sc hop hown
      obtain ⟨ham, hao0⟩ := S.barrier_same ha (by rw [hao]; rfl)
      have ha0' := S.ran_same ha0 (by rw [ha0o]; rfl) (hpre a0 ha0 ha0t ha0i)
      have h1 : a.idx ≤ a0.idx := Nat.le_of_not_lt fun hlt => hlast a ham hat hlt hai g' rel' s'' hao
      have h2 : a0.idx ≤ a.idx := Nat.le_of_not_lt fun hlt => hlast' a0 ha0' ha0t hlt ha0i g rel s' ha0o
      have := S.wf.unique a ham a0 ha0 (hat.trans ha0t.symm) (Nat.le_antisymm h1 h2)
      subst this
      rw [hao] at ha0o
      simp only [Op.arrive.injEq] at ha0o
      obtain ⟨-, rfl, -, -⟩ := ha0o
      exact hncl (contribs_ran hcb)
  · have hown := S.wf.initParity b hb o acq sc hop
    have hcur : es'.CurrentAtEnd o 0 :=
      ⟨fun _ h => absurd h (Nat.not_lt_zero _), S.not_closed_after hb hbr hown (by rw [hop]; rfl)⟩
    obtain ⟨c, hc, hpar⟩ := B2 o acq sc hop
    have := CurrentAtEnd.unique hc hcur
    omega
  · obtain ⟨d, hd, hdt, hdo⟩ := S.hT.observed b hb t' r hop
    have hph : PhysEdge es d b := by
      refine .observe hd hb ?_
      rcases hdo with ⟨rfl, h⟩ | ⟨rfl, h⟩
      · exact .inl ⟨h, by rw [hop, hdt]⟩
      · exact .inr ⟨h, by rw [hop, hdt]⟩
    have hdr := hPre d hd hph.not_access.1 (S.hT.phys d b hph)
    obtain ⟨d', hd', hcd⟩ := S.ran hd hdr
    have hfix : d.op.fixed = true := by rcases hdo with ⟨-, h⟩ | ⟨-, h⟩ <;> simp [h, Op.fixed]
    have := hcd.eq_of_fixed hfix
    subst this
    exact B4 t' r hop ⟨d', hd', hdt, hdo⟩
  · exact S.not_blocked_counter hb hbr hrd (B5 w T r hrd) hPre

/-- No timing of a disciplined program gets stuck. -/
theorem Setting.deadlockFree : es'.stuck = [] := by
  have desc : ∀ N, ∀ t ∈ es'.stuck, ∀ b ∈ es.events, b.thread = t → ¬ es.Ran es' b → es.Blocking b →
      Blocked es es' b → (∀ e ∈ es.events, e.thread = t → e.idx < b.idx → es.Ran es' e) → τ b < N → False := by
    intro N
    induction N with
    | zero => intro _ _ _ _ _ _ _ _ _ h; exact absurd h (Nat.not_lt_zero _)
    | succ N ih =>
      intro t ht b hb hbt hbr hbl hbk hpre hlt
      refine S.not_blocked hb hbr hbl hbk (hbt ▸ hpre) fun x hx hxa hxb => ?_
      rcases S.ran_or_blocked x hx hxa with h | ⟨t2, ht2, b2, hb2, hb2t, hb2r, hb2l, hb2k, hpre2, hle⟩
      · exact h
      · exact (ih t2 ht2 b2 hb2 hb2t hb2r hb2l hb2k hpre2 (by omega)).elim
  cases hst : es'.stuck with
  | nil => rfl
  | cons t ts =>
    exfalso
    obtain ⟨b, hb, hbt, hbr, hbl, hbk, hpre⟩ := S.hR.stuck t (by rw [hst]; exact List.mem_cons_self)
    exact desc (τ b + 1) t (by rw [hst]; exact List.mem_cons_self) b hb hbt hbr hbl hbk hpre (Nat.lt_succ_self _)

/-- Every synchronization instruction of `es` ran in `es'`. -/
theorem Setting.all_ran {x : Event} (hx : x ∈ es.events) (hxa : x.op.isAccess = false) : es.Ran es' x := by
  rcases S.ran_or_blocked x hx hxa with h | ⟨t, ht, -⟩
  · exact h
  · rw [S.deadlockFree] at ht; simp at ht

theorem Setting.orig_fixed {e : Event} (he : e ∈ es'.events) (hf : e.op.fixed = true) :
    e ∈ es.events ∧ origOf es es' e = e := by
  have hc := corr_origOf S.hR he
  have h := hc.eq_of_fixed (by rw [← Op.fixed_shape, hc.2.2.2.2.2.1.shape, Op.fixed_shape]; exact hf)
  have h1 := hc.1
  rw [← h] at h1
  exact ⟨h1, h.symm⟩

theorem Setting.barrier_self {c : Event} (hc : c ∈ es'.events) (hb : BarrierOp c.op = true) : Corr es es' c c := by
  have h := corr_origOf S.hR hc
  rwa [(S.barrier_same hc hb).2] at h

theorem Setting.ran_fixed {x : Event} (hx : x ∈ es.events) (hxa : x.op.isAccess = false) (hf : x.op.fixed = true) :
    x ∈ es'.events := by
  obtain ⟨x', hx', hcx⟩ := S.ran hx (S.all_ran hx hxa)
  have := hcx.eq_of_fixed hf
  exact this ▸ hx'

theorem Setting.barrierOK : BarrierOK (protocolView es') := by
  have hb0 := S.hp.barrier
  have fixedGT : ∀ {e : Event} {h owns}, (e.op = .give h owns ∨ e.op = .take h owns) → e.op.fixed = true := by
    intro e h owns hgt; rcases hgt with hgt | hgt <;> simp [hgt, Op.fixed]
  have viaEq : ∀ h, (protocolView es').via h = (protocolView es).via h := fun h => by
    show es'.via h = es.via h; rw [S.hR.via]
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro a ha o g rel s hop htx hbo
    have ha' := (mem_pv.mp ha).1
    have hca := S.barrier_self ha' (by rw [hop]; rfl)
    obtain ⟨e, he, h, owns, gs, g0, hgt, hvia, hmem⟩ := hbo
    have he' := mem_pv.mp he
    have he0 := (S.orig_fixed he'.1 (fixedGT hgt)).1
    have hbo0 : (protocolView es).boundaryObj o :=
      ⟨e, mem_pv.mpr ⟨he0, he'.2⟩, h, owns, gs, g0, hgt, by rw [← viaEq]; exact hvia, hmem⟩
    obtain ⟨h1, gs1, hc1, hv1, hm1⟩ := hb0.arrivals a (mem_pv.mpr ⟨hca.1, (mem_pv.mp ha).2⟩) o g rel s hop
      (by show a.thread ∉ es.txAgents; rw [← S.hR.txAgents]; exact htx) hbo0
    refine ⟨h1, gs1, ?_, by rw [viaEq]; exact hv1, hm1⟩
    show es'.call a = some h1
    rw [hca.2.2.2.2.2.2.1]; exact hc1
  · intro gv hgv h owns gs hop hvia o g hmem
    have hg0 := (S.orig_fixed (mem_pv.mp hgv).1 (by simp [hop, Op.fixed])).1
    obtain ⟨a, ha, hca0, rel, s, hop'⟩ := hb0.released gv (mem_pv.mpr ⟨hg0, (mem_pv.mp hgv).2⟩) h owns gs hop
      (by rw [← viaEq]; exact hvia) o g hmem
    have ha0 := mem_pv.mp ha
    have ha' := S.ran_same ha0.1 (by rw [hop']; rfl) (S.all_ran ha0.1 ha0.2)
    have hca := S.barrier_self ha' (by rw [hop']; rfl)
    refine ⟨a, mem_pv.mpr ⟨ha', ha0.2⟩, ?_, rel, s, hop'⟩
    show es'.call a = some h
    rw [hca.2.2.2.2.2.2.1]; exact hca0
  · intro t ht h owns gs hop hvia hnone
    have ht0 := (S.orig_fixed (mem_pv.mp ht).1 (by simp [hop, Op.fixed])).1
    obtain ⟨w, hw, hcw0, hwt, hwi, o, g, acq, s, hmem, hop'⟩ := hb0.waited t (mem_pv.mpr ⟨ht0, (mem_pv.mp ht).2⟩)
      h owns gs hop (by rw [← viaEq]; exact hvia) hnone
    have hw0 := mem_pv.mp hw
    have hw' := S.ran_same hw0.1 (by rw [hop']; rfl) (S.all_ran hw0.1 hw0.2)
    have hcw := S.barrier_self hw' (by rw [hop']; rfl)
    refine ⟨w, mem_pv.mpr ⟨hw', hw0.2⟩, ?_, hwt, hwi, o, g, acq, s, hmem, hop'⟩
    show es'.call w = some h
    rw [hcw.2.2.2.2.2.2.1]; exact hcw0
  · intro o g
    rw [contribs_pv, weight_pv]
    show ((es'.contribs o g).map es'.weight).sum ≤ es'.count o g
    have hsup : es'.contribs o g ⊆ es.contribs o g := by
      intro c hc
      obtain ⟨hcm, hco⟩ := contribs_mem.mp hc
      exact contribs_mem.mpr ⟨(S.barrier_same hcm (S.barrierOp_of_contrib hco)).1, hco⟩
    have hmap : (es'.contribs o g).map es'.weight = (es'.contribs o g).map es.weight :=
      List.map_congr_left fun c hc => by
        obtain ⟨hcm, hco⟩ := contribs_mem.mp hc
        exact S.hR.weight (S.barrier_self hcm (S.barrierOp_of_contrib hco)).2.2
    have h0 := hb0.bounded o g
    rw [contribs_pv, weight_pv] at h0
    rw [hmap, S.hR.count]
    exact Nat.le_trans (sum_le_of_subset _ (S.wf'.nodup.filter _) (S.wf.nodup.filter _) hsup) h0

theorem Setting.exitClean : ExitClean (protocolView es') := by
  intro i hi t hop hbulk
  have hi0 := (S.orig_fixed (mem_pv.mp hi).1 (by simp [hop, Op.fixed])).1
  obtain ⟨d, hd, hdt, hdo⟩ := S.hp.exit i (mem_pv.mpr ⟨hi0, (mem_pv.mp hi).2⟩) t hop
    (by show t ∉ es.bulkAgents; rw [← S.hR.bulkAgents]; exact hbulk)
  have hd0 := mem_pv.mp hd
  exact ⟨d, mem_pv.mpr ⟨S.ran_fixed hd0.1 hd0.2 (by simp [hdo, Op.fixed]), hd0.2⟩, hdt, hdo⟩

theorem Setting.orig_write {w : Loc} {z' : Event} (hz' : z' ∈ es'.writesOf w) :
    origOf es es' z' ∈ es.writesOf w ∧ Corr es es' (origOf es es' z') z' ∧
      ∃ c0 rel rmw sc, (origOf es es' z').op.wordWrite = some (w, c0, rel, rmw, sc) ∧
        z'.op.wordWrite = some (w, wpos z', rel, rmw, sc) := by
  obtain ⟨hzm, c, rel, rmw, sc', hwz⟩ := mem_writesOf.mp hz'
  have hcz := corr_origOf S.hR hzm
  obtain ⟨c0, hw0⟩ := hcz.2.2.2.2.2.1.wordWrite_rev hwz
  exact ⟨mem_writesOf.mpr ⟨hcz.1, c0, rel, rmw, sc', hw0⟩, hcz, c0, rel, rmw, sc', hw0, by rw [wpos_eq hwz]; exact hwz⟩

theorem Setting.image_write {w : Loc} {z : Event} (hz : z ∈ es.events) {c : Nat} {rel rmw : Bool} {sc : Scope}
    (hw : z.op.wordWrite = some (w, c, rel, rmw, sc)) :
    ∃ z' ∈ es'.writesOf w, Corr es es' z z' ∧ z'.op.wordWrite = some (w, wpos z', rel, rmw, sc) := by
  obtain ⟨z', hz', hcz⟩ := S.ran hz (S.all_ran hz (isAccess_of_wordWrite hw))
  obtain ⟨k, hwz⟩ := hcz.2.2.2.2.2.1.wordWrite hw
  exact ⟨z', mem_writesOf.mpr ⟨hz', k, rel, rmw, sc, hwz⟩, hcz, by rw [wpos_eq hwz]; exact hwz⟩

theorem Setting.pos_es {w : Loc} (hw : es.CounterWord w) {x y : Event} (hx : x ∈ es.writesOf w)
    (hy : y ∈ es.writesOf w) (h : PHB es w x y) : wpos x < wpos y := by
  obtain ⟨-, cx, relx, rmwx, scx, hwx⟩ := mem_writesOf.mp hx
  obtain ⟨-, cy, rely, rmwy, scy, hwy⟩ := mem_writesOf.mp hy
  exact S.hT.pos_lt S.wf hw hx hy
    (S.hT.hbTime w hw x y (Op.target_of_wordWrite hwx) (Op.target_of_wordWrite hwy) (S.phb_hb h))

theorem Setting.pos_es' {w : Loc} (hw : es'.CounterWord w) {x y x' y' : Event} (h : PHB es w x y)
    (hcx : Corr es es' x x') (hcy : Corr es es' y y') (hx' : x' ∈ es'.writesOf w) (hy' : y' ∈ es'.writesOf w) :
    wpos x' < wpos y' := by
  obtain ⟨x'', hcx'', hb⟩ := S.realize_all h hcy
  have := Corr.right_unique S.wf' hcx'' hcx
  subst this
  obtain ⟨-, cx, relx, rmwx, scx, hwx⟩ := mem_writesOf.mp hx'
  obtain ⟨-, cy, rely, rmwy, scy, hwy⟩ := mem_writesOf.mp hy'
  exact S.hT'.pos_lt S.wf' hw hx' hy'
    (S.hT'.hbTime w hw x'' y' (Op.target_of_wordWrite hwx) (Op.target_of_wordWrite hwy) hb)

/-- A reset and a give of a word come in the same order in `es` and `es'`. -/
theorem Setting.reset_give_order {w : Loc} (hw : es.CounterWord w) (hw' : es'.CounterWord w) {y g y' g' : Event}
    {cy cg : Nat} {T : Int} (hy : es.Reset y w cy) (hg : es.CounterGive g w T cg) (hcy : Corr es es' y y')
    (hcg : Corr es es' g g') (hy' : y' ∈ es'.writesOf w) (hg' : g' ∈ es'.writesOf w) :
    (cy < cg ↔ wpos y' < wpos g') := by
  obtain ⟨hym, rely, scy, hwy⟩ := id hy
  obtain ⟨hgm, -, relg, scg, hwg⟩ := id hg
  have hyw : y ∈ es.writesOf w := mem_writesOf.mpr ⟨hym, cy, rely, false, scy, hwy⟩
  have hgw : g ∈ es.writesOf w := mem_writesOf.mpr ⟨hgm, cg, relg, true, scg, hwg⟩
  rcases S.hc.resetGive y w cy hy g T cg hg with h | h
  · have h1 := S.pos_es hw hyw hgw h
    rw [wpos_eq hwy, wpos_eq hwg] at h1
    have h2 := S.pos_es' hw' h hcy hcg hy' hg'
    exact ⟨fun _ => h2, fun _ => h1⟩
  · have h1 := S.pos_es hw hgw hyw h
    rw [wpos_eq hwy, wpos_eq hwg] at h1
    have h2 := S.pos_es' hw' h hcg hcy hg' hy'
    exact ⟨fun h => by omega, fun h => by omega⟩

/-- A reset sits at or before what a take read in `es` exactly when it does in `es'`. -/
theorem Setting.reset_take_order {e' : Event} (he' : e' ∈ es'.events) {w : Loc} {T : Int} {r r' : Nat}
    (hb : es.CounterRead (origOf es es' e') w T r) {acq : Bool} {sc : Scope} {n : Nat}
    (hl' : e'.op = .wordLoad w r' acq sc n) {y y' : Event} {cy : Nat} (hy : es.Reset y w cy)
    (hcy : Corr es es' y y') (hy' : y' ∈ es'.writesOf w) : (cy ≤ r ↔ wpos y' ≤ r') := by
  have IH : ∀ z' ∈ es'.events, z'.op.isAccess = false → τ' z' < τ' e' → Claim es es' τ' ex z' :=
    fun z hz hza _ => S.claims z hz hza
  have hcw : es'.CounterWord w :=
    ⟨e', he', T, by rw [S.hR.counterCall (corr_origOf S.hR he').2.2]; exact hb.2.1⟩
  have hcw0 : es.CounterWord w := ⟨_, hb.1, T, hb.2.1⟩
  obtain ⟨-, -, acq0, sc0, n0, hl⟩ := id hb
  have het : (origOf es es' e').op.target = some (false, w) := by rw [hl]; rfl
  obtain ⟨hym, rely, scy, hwy⟩ := id hy
  constructor
  · intro hcr
    obtain ⟨y'', -, hcy'', hlt⟩ := S.reset_before he' IH hb hcw hy hcr
    have := Corr.right_unique S.wf' hcy'' hcy
    subst this
    exact (S.hT'.pos_le_read S.wf' hcw hy' he' hl').mpr hlt
  · intro hle
    refine Nat.le_of_not_lt fun hlt => ?_
    have h1 := S.after_load he' IH hcw0 hcw het (Op.target_of_wordWrite hwy) (S.reset_after hb hy hlt) hcy
    have h2 := (S.hT'.pos_le_read S.wf' hcw hy' he' hl').mp hle
    omega

theorem Setting.read_orig {e' : Event} {w : Loc} {T : Int} {r' : Nat} (he : es'.CounterRead e' w T r') :
    ∃ r, es.CounterRead (origOf es es' e') w T r := by
  obtain ⟨he', hcc', acq, sc, n, hl'⟩ := id he
  have hc := corr_origOf S.hR he'
  obtain ⟨r, hl⟩ := hc.2.2.2.2.2.1.wordLoad_rev hl'
  exact ⟨r, hc.1, by rw [← S.hR.counterCall hc.2.2]; exact hcc', acq, sc, n, hl⟩

theorem Setting.give_orig {g' : Event} {w : Loc} {T : Int} {c : Nat} (hg : es'.CounterGive g' w T c) :
    ∃ c0, es.CounterGive (origOf es es' g') w T c0 := by
  obtain ⟨hg', hcc', rel, sc, hw'⟩ := id hg
  have hc := corr_origOf S.hR hg'
  obtain ⟨c0, hw⟩ := hc.2.2.2.2.2.1.wordWrite_rev hw'
  exact ⟨c0, hc.1, by rw [← S.hR.counterCall hc.2.2]; exact hcc', rel, sc, hw⟩

/-- C-count in `es'`: a take's load reads a segment whose gives up to its target are a prefix reaching it. -/
theorem Setting.count' {e' : Event} {w : Loc} {T : Int} {r' : Nat} (he : es'.CounterRead e' w T r') :
    ∃ s m, (s = 0 ∨ ∃ x, es'.Reset x w s) ∧ es'.NoResetBetween w s r' ∧ s ≤ m ∧ m ≤ r' ∧ es'.valueAt w m = T ∧
      ∀ e2 T2 c, es'.CounterGive e2 w T2 c → s < c → es'.NoResetBetween w s c → (T2 ≤ T ↔ c ≤ m) := by
  obtain ⟨he', hcc', acq, sc, n, hl'⟩ := id he
  obtain ⟨r, hrd⟩ := S.read_orig he
  have hcw0 : es.CounterWord w := ⟨_, hrd.1, T, hrd.2.1⟩
  have hcw : es'.CounterWord w := ⟨e', he', T, hcc'⟩
  obtain ⟨s, m, hs, hnr, hsm, hmr, hvm, hall⟩ := S.count hrd
  have hLG := (S.claims e' he' (by rw [hl']; rfl)).2.1 w T r hrd r' acq sc n hl'
  obtain ⟨s', hs'⟩ : ∃ s', s' = lastResetPos es' w r' := ⟨_, rfl⟩
  have hnr' : es'.NoResetBetween w s' r' := hs' ▸ noReset_last
  have hs'r : s' ≤ r' := hs' ▸ lastResetPos_le
  have hr'N : r' ≤ (es'.writesOf w).length := by
    rw [(S.hT'.coherent w hcw).2 e' he' r' acq sc n hl']; exact List.length_filter_le _ _
  -- a give in the segment of `es'` comes from a give in the segment of `es`
  have segA : ∀ g2' T2, es'.CounterGive g2' w T2 (wpos g2') → s' < wpos g2' →
      es'.NoResetBetween w s' (wpos g2') →
      ∃ c2, es.CounterGive (origOf es es' g2') w T2 c2 ∧ s < c2 ∧ es.NoResetBetween w s c2 := by
    intro g2' T2 hg2 hsc hnrc
    obtain ⟨c2, hgive⟩ := S.give_orig hg2
    obtain ⟨hg2m, -, rel2, sc2, hw2⟩ := id hg2
    obtain ⟨hg0m, -, rel20, sc20, hw20⟩ := id hgive
    have hcg := corr_origOf S.hR hg2m
    have hg2w' : g2' ∈ es'.writesOf w := mem_writesOf.mpr ⟨hg2m, _, rel2, true, sc2, hw2⟩
    have hg2w : origOf es es' g2' ∈ es.writesOf w := mem_writesOf.mpr ⟨hg0m, c2, rel20, true, sc20, hw20⟩
    refine ⟨c2, hgive, Nat.lt_of_not_le fun hle => ?_, ?_⟩
    · rcases hs with rfl | ⟨xs, hxs⟩
      · have := S.pos_pos hcw0 hg0m hw20; omega
      · obtain ⟨hxm, relx, scx, hwx⟩ := id hxs
        obtain ⟨xs', hxs', hcx, hwx'⟩ := S.image_write hxm hwx
        have hord := S.reset_give_order hcw0 hcw hxs hgive hcx hcg hxs' hg2w'
        have hne := write_kind_ne S.wf' S.hT' hcw hxs' hg2w' hwx' hw2
        have h1 : ¬ wpos xs' < wpos g2' := fun h => absurd (hord.mpr h) (by omega)
        have hxr := (S.reset_take_order he' hrd hl' hxs hcx hxs').mp (by omega)
        exact hnr' xs' (wpos xs') ⟨(mem_writesOf.mp hxs').1, relx, scx, hwx'⟩ ⟨by omega, hxr⟩
    · rintro y cy hy ⟨h1, h2⟩
      have hyr : r < cy := Nat.lt_of_not_le fun hle => hnr y cy hy ⟨h1, hle⟩
      obtain ⟨hym, rely, scy, hwy⟩ := id hy
      obtain ⟨y', hy', hcy, hwy'⟩ := S.image_write hym hwy
      have hyw : y ∈ es.writesOf w := mem_writesOf.mpr ⟨hym, cy, rely, false, scy, hwy⟩
      have hne := write_kind_ne S.wf S.hT hcw0 hyw hg2w hwy hw20
      have hlt : wpos y' < wpos g2' := (S.reset_give_order hcw0 hcw hy hgive hcy hcg hy' hg2w').mp (by omega)
      have hry : ¬ wpos y' ≤ r' := fun h => by
        have := (S.reset_take_order he' hrd hl' hy hcy hy').mpr h; omega
      exact hnrc y' (wpos y') ⟨(mem_writesOf.mp hy').1, rely, scy, hwy'⟩ ⟨by omega, by omega⟩
  -- the last give up to the target in the segment of `es'`
  obtain ⟨M, hM⟩ : ∃ M : List Event, M = (es'.writesOf w).filter fun z =>
      decide (s' < wpos z ∧ wpos z ≤ r') && loBool es' w T z := ⟨_, rfl⟩
  have memM : ∀ z, z ∈ M ↔ z ∈ es'.writesOf w ∧ s' < wpos z ∧ wpos z ≤ r' ∧
      ∃ T2, es'.counterCall z = some (w, T2) ∧ T2 ≤ T := by
    intro z
    rw [hM, List.mem_filter, Bool.and_eq_true, decide_eq_true_eq, loBool_iff]
    constructor
    · rintro ⟨h1, ⟨h2, h3⟩, h4⟩; exact ⟨h1, h2, h3, h4⟩
    · rintro ⟨h1, h2, h3, h4⟩; exact ⟨h1, ⟨h2, h3⟩, h4⟩
  obtain ⟨m', hm'⟩ : ∃ m', m' = max s' ((M.map wpos).foldr max 0) := ⟨_, rfl⟩
  have hsm' : s' ≤ m' := hm' ▸ Nat.le_max_left _ _
  have hm'r : m' ≤ r' := hm' ▸ Nat.max_le.mpr ⟨hs'r, foldr_max_le fun x hx => by
    obtain ⟨z, hz, rfl⟩ := List.mem_map.mp hx
    exact ((memM z).mp hz).2.2.1⟩
  have leM : ∀ z ∈ M, wpos z ≤ m' := fun z hz =>
    hm' ▸ Nat.le_trans (foldr_max_ge (List.mem_map_of_mem hz)) (Nat.le_max_right _ _)
  have m'cases : m' = s' ∨ ∃ z ∈ M, wpos z = m' := by
    rcases foldr_max_mem (l := M.map wpos) with h | h
    · left; rw [hm', h]; exact Nat.max_eq_left (Nat.zero_le _)
    · rcases Nat.le_total ((M.map wpos).foldr max 0) s' with h' | h'
      · left; rw [hm']; exact Nat.max_eq_left h'
      · right
        obtain ⟨z, hz, hzp⟩ := List.mem_map.mp h
        exact ⟨z, hz, by rw [hm', Nat.max_eq_right h', hzp]⟩
  have gives_iff : ∀ e2 T2, es'.CounterGive e2 w T2 (wpos e2) → s' < wpos e2 →
      es'.NoResetBetween w s' (wpos e2) → (T2 ≤ T ↔ wpos e2 ≤ m') := by
    intro e2 T2 hg2 hsc hnrc
    obtain ⟨c2, hgive, hsc2, hnr2⟩ := segA e2 T2 hg2 hsc hnrc
    have hce := corr_origOf S.hR hg2.1
    obtain ⟨-, -, rel2, sc2, hw2⟩ := id hg2
    have he2w' : e2 ∈ es'.writesOf w := mem_writesOf.mpr ⟨hg2.1, _, rel2, true, sc2, hw2⟩
    constructor
    · intro hT2
      have hc2m : c2 ≤ m := (hall _ T2 c2 hgive hsc2 hnr2).mp hT2
      have hseg : es.SameSegment w c2 r :=
        sameSegment_of hsc2 (by omega) hnr2 (fun y c hy hc => hnr y c hy hc)
      obtain ⟨g', -, hcg', k', ⟨relk, sck, hwk⟩, hk'r, -⟩ := hLG _ hgive.1 T2 c2 hgive hT2 hseg
      have := Corr.right_unique S.wf' hcg' hce
      subst this
      have hkpos : wpos g' = k' := wpos_eq hwk
      exact leM g' ((memM g').mpr ⟨he2w', hsc, by omega, T2, hg2.2.1, hT2⟩)
    · intro hle
      refine Classical.byContradiction fun hnT => ?_
      rcases m'cases with h | ⟨z, hzM, hzp⟩
      · omega
      · obtain ⟨hzw, hz1, hz2, T1, hzc, hT1⟩ := (memM z).mp hzM
        rcases Nat.lt_or_eq_of_le hle with hlt | heq
        · obtain ⟨hzo, hcz, cz, relz, rmwz, scz, hw0, hwz⟩ := S.orig_write hzw
          cases rmwz
          · exact hnr' z (wpos z) ⟨(mem_writesOf.mp hzw).1, relz, scz, hwz⟩ ⟨hz1, hz2⟩
          · have hgz : es'.CounterGive z w T1 (wpos z) := ⟨(mem_writesOf.mp hzw).1, hzc, relz, scz, hwz⟩
            obtain ⟨cz0, hgz0, hscz, hnrz⟩ := segA z T1 hgz hz1 (fun y c hy hc => hnr' y c hy ⟨hc.1, by omega⟩)
            have hphb := S.hc.round _ _ w T1 T2 cz0 c2 hgz0 hgive (by omega)
              (sameSegment_of hscz hsc2 hnrz hnr2)
            have := S.pos_es' hcw hphb hcz hce hzw he2w'
            omega
        · have := S.hT'.pos_inj S.wf' hcw hzw he2w' (by omega)
          rw [this] at hzc
          have := hzc.symm.trans hg2.2.1
          simp only [Option.some.injEq, Prod.mk.injEq, true_and] at this
          omega
  have resetVal : ∀ z' ∈ es'.writesOf w, isReset z' = true → es'.value z' = 0 := by
    intro z' hz' hzr
    obtain ⟨rel, sc1, hwz⟩ := reset_of_isReset hz' hzr
    obtain ⟨hzo, hcz, c0, rel0, rmw0, sc0, hw0, hwz'⟩ := S.orig_write hz'
    rw [hwz] at hwz'
    simp only [Option.some.injEq, Prod.mk.injEq, true_and] at hwz'
    obtain ⟨rfl, rfl, rfl⟩ := hwz'
    rw [hcz.2.2.2.2.2.2.2.2.2.2.2.2 w c0 rel sc1 hw0]
    rcases S.writes_es hrd hcz.1 hw0 with ⟨h, -⟩ | ⟨-, -, h⟩
    · exact Bool.noConfusion h
    · exact h
  have hstart : es'.valueAt w s' = es.valueAt w s := by
    rcases hs with rfl | ⟨xs, hxs⟩
    · have : s' = 0 := by
        rcases lastResetPos_cases (E := es') (w := w) (r := r') with h0 | ⟨zr, hzr, hzrR, hzrp⟩
        · rw [hs']; exact h0
        · exfalso
          obtain ⟨hzo, hcz, c0, rel0, rmw0, sc0, hw0, hwz⟩ := S.orig_write hzr
          obtain ⟨rel, sc1, hwz2⟩ := reset_of_isReset hzr hzrR
          rw [hwz2] at hwz
          simp only [Option.some.injEq, Prod.mk.injEq, true_and] at hwz
          obtain ⟨rfl, rfl, rfl⟩ := hwz
          have hy : es.Reset (origOf es es' zr) w c0 := ⟨hcz.1, rel, sc1, hw0⟩
          have hc0 := S.pos_pos hcw0 hcz.1 hw0
          have hle := (S.reset_take_order he' hrd hl' hy hcz hzr).mpr (by rw [hzrp, ← hs']; exact hs'r)
          exact hnr _ c0 hy ⟨hc0, hle⟩
      rw [this]; simp [Execution.valueAt, S.hR.launchValue]
    · obtain ⟨hxm, relx, scx, hwx⟩ := id hxs
      have hxw : xs ∈ es.writesOf w := mem_writesOf.mpr ⟨hxm, s, relx, false, scx, hwx⟩
      have hv0 : es.valueAt w s = 0 := by
        rw [← wpos_eq hwx, S.hT.valueAt_of S.wf hcw0 hxw]
        rcases S.writes_es hrd hxm hwx with ⟨h, -⟩ | ⟨-, -, h⟩
        · exact Bool.noConfusion h
        · exact h
      rw [hv0]
      obtain ⟨xs', hxs', hcx, hwx'⟩ := S.image_write hxm hwx
      have hxr := (S.reset_take_order he' hrd hl' hxs hcx hxs').mp (by omega)
      have hp1 := le_lastResetPos hxs' (isReset_of hwx') hxr
      have hpos1 := (S.hT'.pos_le S.wf' hcw hxs').1
      rcases lastResetPos_cases (E := es') (w := w) (r := r') with h0 | ⟨zr, hzr, hzrR, hzrp⟩
      · omega
      · rw [hs', ← hzrp, S.hT'.valueAt_of S.wf' hcw hzr]
        exact resetVal zr hzr hzrR
  have hvalue : es'.valueAt w m' = T := by
    have hV := S.hT.value_stretch S.wf hcw0 (S.hadd_es hrd) (a := s) (m - s) (by
        have := (S.hT.coherent w hcw0).2 _ hrd.1 r _ _ _ hrd.2.2.choose_spec.choose_spec.choose_spec
        have h2 : r ≤ (es.writesOf w).length := by rw [this]; exact List.length_filter_le _ _
        omega)
      (fun x c hx hc => hnr x c hx ⟨hc.1, by omega⟩)
    rw [show s + (m - s) = m by omega] at hV
    have hV' := S.hT'.value_stretch S.wf' hcw (S.hadd_es' hrd) (a := s') (m' - s') (by omega)
      (fun x c hx hc => hnr' x c hx ⟨hc.1, by omega⟩)
    rw [show s' + (m' - s') = m' by omega] at hV'
    obtain ⟨X, hX⟩ : ∃ X, X = (es'.writesOf w).filter fun z => decide (s' < wpos z ∧ wpos z ≤ m') := ⟨_, rfl⟩
    obtain ⟨G, hG⟩ : ∃ G, G = (es.writesOf w).filter fun z => decide (s < wpos z ∧ wpos z ≤ m) := ⟨_, rfl⟩
    rw [← hX] at hV'
    rw [← hG] at hV
    have hXn : X.Nodup := hX ▸ (S.wf'.nodup.filter _).filter _
    have hGn : G.Nodup := hG ▸ (S.wf.nodup.filter _).filter _
    have hX0n : (X.map (origOf es es')).Nodup := nodup_map_of_inj hXn fun a ha b hb h =>
      origOf_inj S.wf' S.hR (mem_writesOf.mp (List.mem_filter.mp (hX ▸ ha)).1).1
        (mem_writesOf.mp (List.mem_filter.mp (hX ▸ hb)).1).1 h
    have hsumX : (X.map es'.addend).sum = ((X.map (origOf es es')).map es.addend).sum := by
      rw [List.map_map]
      congr 1
      refine List.map_congr_left fun z hz => ?_
      exact (corr_origOf S.hR (mem_writesOf.mp (List.mem_filter.mp (hX ▸ hz)).1).1).2.2.2.2.2.2.2.2.2.1
    have hperm : (X.map (origOf es es')).Perm G := by
      refine (List.perm_ext_iff_of_nodup hX0n hGn).mpr fun z => ⟨fun hz => ?_, fun hz => ?_⟩
      · obtain ⟨z', hz', rfl⟩ := List.mem_map.mp hz
        obtain ⟨hz'w, hz'p⟩ := List.mem_filter.mp (hX ▸ hz')
        simp only [decide_eq_true_eq] at hz'p
        obtain ⟨hzo, hcz, c0, rel, rmw, sc1, hw0, hwz⟩ := S.orig_write hz'w
        cases rmw
        · exact absurd ⟨hz'p.1, by omega⟩ (hnr' z' (wpos z') ⟨hcz.2.1, rel, sc1, hwz⟩)
        · obtain ⟨T2, hcc⟩ : ∃ T2, es.counterCall (origOf es es' z') = some (w, T2) := by
            rcases S.writes_es hrd hcz.1 hw0 with ⟨-, h⟩ | ⟨h, -⟩
            · exact h
            · exact Bool.noConfusion h
          have hgz : es'.CounterGive z' w T2 (wpos z') :=
            ⟨hcz.2.1, by rw [S.hR.counterCall hcz.2.2]; exact hcc, rel, sc1, hwz⟩
          have hnrz : es'.NoResetBetween w s' (wpos z') := fun y c hy hc => hnr' y c hy ⟨hc.1, by omega⟩
          have hT2 := (gives_iff z' T2 hgz hz'p.1 hnrz).mpr hz'p.2
          obtain ⟨c2, hgive, hsc2, hnr2⟩ := segA z' T2 hgz hz'p.1 hnrz
          have hc2m := (hall _ T2 c2 hgive hsc2 hnr2).mp hT2
          obtain ⟨-, -, relg, scg, hwg⟩ := id hgive
          refine hG ▸ List.mem_filter.mpr ⟨hzo, ?_⟩
          rw [wpos_eq hwg]
          simp [hsc2, hc2m]
      · obtain ⟨hzw, hzp⟩ := List.mem_filter.mp (hG ▸ hz)
        simp only [decide_eq_true_eq] at hzp
        obtain ⟨hzm, c, rel, rmw, sc1, hwz⟩ := mem_writesOf.mp hzw
        rw [wpos_eq hwz] at hzp
        cases rmw
        · exact absurd ⟨hzp.1, by omega⟩ (hnr z c ⟨hzm, rel, sc1, hwz⟩)
        · obtain ⟨T', hcc⟩ : ∃ T', es.counterCall z = some (w, T') := by
            rcases S.writes_es hrd hzm hwz with ⟨-, h⟩ | ⟨h, -⟩
            · exact h
            · exact Bool.noConfusion h
          have hgive : es.CounterGive z w T' c := ⟨hzm, hcc, rel, sc1, hwz⟩
          have hnrc : es.NoResetBetween w s c := fun y c' hy hc => hnr y c' hy ⟨hc.1, by omega⟩
          have hT' := (hall z T' c hgive hzp.1 hnrc).mpr hzp.2
          have hseg : es.SameSegment w c r :=
            sameSegment_of hzp.1 (by omega) hnrc (fun y c hy hc => hnr y c hy hc)
          obtain ⟨g', hg', hcg', k', ⟨relk, sck, hwk⟩, hk'r, hnrk⟩ := hLG z hzm T' c hgive hT' hseg
          have hg'w : g' ∈ es'.writesOf w := mem_writesOf.mpr ⟨hg', k', relk, true, sck, hwk⟩
          have hkp : wpos g' = k' := wpos_eq hwk
          have hsk : s' < k' := by
            rcases lastResetPos_cases (E := es') (w := w) (r := r') with h0 | ⟨zr, hzr, hzrR, hzrp⟩
            · have := (S.hT'.pos_le S.wf' hcw hg'w).1; omega
            · obtain ⟨relr, scr, hwr⟩ := reset_of_isReset hzr hzrR
              have hne := write_kind_ne S.wf' S.hT' hcw hzr hg'w hwr hwk
              refine Nat.lt_of_not_le fun hle => ?_
              exact hnrk zr (wpos zr) ⟨(mem_writesOf.mp hzr).1, relr, scr, hwr⟩
                ⟨by omega, by omega⟩
          have hgz : es'.CounterGive g' w T' (wpos g') :=
            ⟨hg', by rw [S.hR.counterCall hcg'.2.2]; exact hcc, relk, sck, by rw [hkp]; exact hwk⟩
          have hle := (gives_iff g' T' hgz (by omega) (fun y c hy hc => hnr' y c hy ⟨hc.1, by omega⟩)).mp hT'
          refine List.mem_map.mpr ⟨g', hX ▸ List.mem_filter.mpr ⟨hg'w, by simp; omega⟩, origOf_eq S.wf S.hR hcg'⟩
    rw [hV', hsumX, perm_sum_int (hperm.map _), hstart, ← hV, hvm]
  refine ⟨s', m', ?_, hnr', hsm', hm'r, hvalue, fun e2 T2 c hg2 hsc hnrc => ?_⟩
  · rcases lastResetPos_cases (E := es') (w := w) (r := r') with h0 | ⟨zr, hzr, hzrR, hzrp⟩
    · exact .inl (hs' ▸ h0)
    · obtain ⟨rel, sc1, hwz⟩ := reset_of_isReset hzr hzrR
      exact .inr ⟨zr, (mem_writesOf.mp hzr).1, rel, sc1, by rw [hs', ← hzrp]; exact hwz⟩
  · have hc : wpos e2 = c := by obtain ⟨-, -, rel, sc1, hw⟩ := hg2; exact wpos_eq hw
    subst hc
    exact gives_iff e2 T2 hg2 hsc hnrc

theorem Setting.counterWord_back {w : Loc} (h : (protocolView es').CounterWord w) :
    (protocolView es).CounterWord w := by
  obtain ⟨e, he, T, hc⟩ := h
  have he' := mem_pv.mp he
  have hce := corr_origOf S.hR he'.1
  exact ⟨origOf es es' e, mem_pv.mpr ⟨hce.1, by rw [← S.corr_access hce]; exact he'.2⟩, T,
    by show es.counterCall _ = _; rw [← S.hR.counterCall hce.2.2]; exact hc⟩

/-- A give with no reset before it in `es'` has none before it in `es`. -/
theorem Setting.noReset0_give {e : Event} {w : Loc} {T : Int} {c : Nat} (hg : es'.CounterGive e w T c)
    (hnr : es'.NoResetBetween w 0 c) {c0 : Nat} (hg0 : es.CounterGive (origOf es es' e) w T c0) :
    es.NoResetBetween w 0 c0 := by
  rintro y cy hy ⟨h1, h2⟩
  have hcw0 : es.CounterWord w := ⟨_, hg0.1, T, hg0.2.1⟩
  have hcw : es'.CounterWord w := ⟨e, hg.1, T, hg.2.1⟩
  obtain ⟨hym, rely, scy, hwy⟩ := id hy
  obtain ⟨y', hy', hcy, hwy'⟩ := S.image_write hym hwy
  obtain ⟨-, -, rel0, sc0, hw0⟩ := id hg0
  obtain ⟨hem, -, rel1, sc1, hw1⟩ := id hg
  have hew : e ∈ es'.writesOf w := mem_writesOf.mpr ⟨hem, c, rel1, true, sc1, hw1⟩
  have hyw : y ∈ es.writesOf w := mem_writesOf.mpr ⟨hym, cy, rely, false, scy, hwy⟩
  have hgw : origOf es es' e ∈ es.writesOf w := mem_writesOf.mpr ⟨hg0.1, c0, rel0, true, sc0, hw0⟩
  have hne := write_kind_ne S.wf S.hT hcw0 hyw hgw hwy hw0
  have hlt := (S.reset_give_order hcw0 hcw hy hg0 hcy (corr_origOf S.hR hem) hy' hew).mp (by omega)
  have hpos := (S.hT'.pos_le S.wf' hcw hy').1
  rw [wpos_eq hw1] at hlt
  exact hnr y' (wpos y') ⟨(mem_writesOf.mp hy').1, rely, scy, hwy'⟩ ⟨by omega, by omega⟩

theorem Setting.counterOK : CounterOK (protocolView es') := by
  have hc0 := S.hp.counter
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro w h
    obtain ⟨n, hn⟩ := hc0.declaredWord w (S.counterWord_back h)
    exact ⟨n, by show (w, n) ∈ es'.words; rw [S.hR.words]; exact hn⟩
  · intro e he w c rel rmw sc hw hcw
    have hce := corr_origOf S.hR (mem_pv.mp he).1
    obtain ⟨c0, hw0⟩ := hce.2.2.2.2.2.1.wordWrite_rev hw
    rcases hc0.writes _ (mem_pv.mpr ⟨hce.1, isAccess_of_wordWrite hw0⟩) w c0 rel rmw sc hw0 (S.counterWord_back hcw)
      with ⟨h1, T, h2⟩ | ⟨h1, h2, h3⟩
    · exact .inl ⟨h1, T, by show es'.counterCall e = _; rw [S.hR.counterCall hce.2.2]; exact h2⟩
    · subst h1
      exact .inr ⟨rfl, h2, by show es'.value e = 0; rw [hce.2.2.2.2.2.2.2.2.2.2.2.2 w c0 rel sc hw0]; exact h3⟩
  · intro e he w r acq sc n hl hcw
    have hce := corr_origOf S.hR (mem_pv.mp he).1
    obtain ⟨r0, hl0⟩ := hce.2.2.2.2.2.1.wordLoad_rev hl
    obtain ⟨T, hT⟩ := hc0.reads _ (mem_pv.mpr ⟨hce.1, by rw [hl0]; rfl⟩) w r0 acq sc n hl0 (S.counterWord_back hcw)
    exact ⟨T, by show es'.counterCall e = _; rw [S.hR.counterCall hce.2.2]; exact hT⟩
  · intro e w T c hg
    rw [counterGive_pv] at hg
    rw [valueAt_pv]
    show _ < es'.value e
    rw [S.hT'.adds e w T c hg]
    obtain ⟨c0, hg0⟩ := S.give_orig hg
    have h1 := S.hc.positive _ w T c0 hg0
    have h2 : es'.addend e = es.addend (origOf es es' e) := (corr_origOf S.hR hg.1).2.2.2.2.2.2.2.2.2.1
    omega
  · intro e w T r hrd
    rw [counterRead_pv] at hrd
    obtain ⟨s, m, hs, hnr, hsm, hmr, hv, hall⟩ := S.count' hrd
    exact ⟨s, m, hs.imp id fun ⟨x, hx⟩ => ⟨x, reset_pv.mpr hx⟩, noReset_pv.mpr hnr, hsm, hmr,
      by rw [valueAt_pv]; exact hv,
      fun e' T' c hg hsc hn => hall e' T' c (counterGive_pv.mp hg) hsc (noReset_pv.mp hn)⟩
  · intro e1 e2 w T1 T2 c1 c2 hg1 hg2 hlt hnr
    rw [counterGive_pv] at hg1 hg2
    rw [noReset_pv] at hnr
    obtain ⟨d1, hg01⟩ := S.give_orig hg1
    obtain ⟨d2, hg02⟩ := S.give_orig hg2
    have hcw0 : es.CounterWord w := ⟨_, hg01.1, T1, hg01.2.1⟩
    have hcw : es'.CounterWord w := ⟨e1, hg1.1, T1, hg1.2.1⟩
    have hc1 := corr_origOf S.hR hg1.1
    have hc2 := corr_origOf S.hR hg2.1
    obtain ⟨-, -, r1, s1, hw1⟩ := id hg1
    obtain ⟨-, -, r2, s2, hw2⟩ := id hg2
    obtain ⟨-, -, r01, s01, hw01⟩ := id hg01
    obtain ⟨-, -, r02, s02, hw02⟩ := id hg02
    have he1w : e1 ∈ es'.writesOf w := mem_writesOf.mpr ⟨hg1.1, c1, r1, true, s1, hw1⟩
    have he2w : e2 ∈ es'.writesOf w := mem_writesOf.mpr ⟨hg2.1, c2, r2, true, s2, hw2⟩
    have hd1w : origOf es es' e1 ∈ es.writesOf w := mem_writesOf.mpr ⟨hg01.1, d1, r01, true, s01, hw01⟩
    have hd2w : origOf es es' e2 ∈ es.writesOf w := mem_writesOf.mpr ⟨hg02.1, d2, r02, true, s02, hw02⟩
    rw [← wpos_eq hw1, ← wpos_eq hw2] at hnr
    have hseg : es.SameSegment w d1 d2 := by
      rintro y cy hy ⟨h1, h2⟩
      obtain ⟨hym, rely, scy, hwy⟩ := id hy
      obtain ⟨y', hy', hcy, hwy'⟩ := S.image_write hym hwy
      have hyw : y ∈ es.writesOf w := mem_writesOf.mpr ⟨hym, cy, rely, false, scy, hwy⟩
      have o1 := S.reset_give_order hcw0 hcw hy hg01 hcy hc1 hy' he1w
      have o2 := S.reset_give_order hcw0 hcw hy hg02 hcy hc2 hy' he2w
      have n1 := write_kind_ne S.wf S.hT hcw0 hyw hd1w hwy hw01
      have n2 := write_kind_ne S.wf S.hT hcw0 hyw hd2w hwy hw02
      have m1 := write_kind_ne S.wf' S.hT' hcw hy' he1w hwy' hw1
      have m2 := write_kind_ne S.wf' S.hT' hcw hy' he2w hwy' hw2
      have q1 := wpos_eq hw1
      have q2 := wpos_eq hw2
      have hyr : es'.Reset y' w (wpos y') := ⟨(mem_writesOf.mp hy').1, rely, scy, hwy'⟩
      rcases Nat.le_total d1 d2 with h | h
      · rw [Nat.min_eq_left h] at h1
        rw [Nat.max_eq_right h] at h2
        have a1 : ¬ wpos y' < wpos e1 := fun hh => absurd (o1.mpr hh) (by omega)
        have a2 : wpos y' < wpos e2 := o2.mp (by omega)
        exact hnr y' _ hyr ⟨Nat.lt_of_le_of_lt (Nat.min_le_left _ _) (by omega),
          Nat.le_trans (Nat.le_of_lt a2) (Nat.le_max_right _ _)⟩
      · rw [Nat.min_eq_right h] at h1
        rw [Nat.max_eq_left h] at h2
        have a2 : ¬ wpos y' < wpos e2 := fun hh => absurd (o2.mpr hh) (by omega)
        have a1 : wpos y' < wpos e1 := o1.mp (by omega)
        exact hnr y' _ hyr ⟨Nat.lt_of_le_of_lt (Nat.min_le_right _ _) (by omega),
          Nat.le_trans (Nat.le_of_lt a1) (Nat.le_max_left _ _)⟩
    obtain ⟨u', hcu, hb⟩ := S.realize_all (S.hc.round _ _ w T1 T2 d1 d2 hg01 hg02 hlt hseg) hc2
    rw [Corr.right_unique S.wf' hcu hc1] at hb
    exact hb_pv hb hg1.1 hg2.1 (CounterGive.not_access hg1) (CounterGive.not_access hg2)
  · intro x w c hx hcw e he
    rw [reset_pv] at hx
    have hcx := corr_origOf S.hR hx.1
    obtain ⟨-, relx, scx, hwx⟩ := id hx
    obtain ⟨c0, hwx0⟩ := hcx.2.2.2.2.2.1.wordWrite_rev hwx
    have hx0 : es.Reset (origOf es es' x) w c0 := ⟨hcx.1, relx, scx, hwx0⟩
    have hxa := Reset.not_access hx
    rcases he with ⟨T, c', hg⟩ | ⟨T, r, hrd⟩
    · rw [counterGive_pv] at hg
      obtain ⟨c0', hg0⟩ := S.give_orig hg
      have hcg := corr_origOf S.hR hg.1
      rcases S.hc.resetGive _ w c0 hx0 _ T c0' hg0 with h | h
      · obtain ⟨u', hcu, hb⟩ := S.realize_all h hcg
        rw [Corr.right_unique S.wf' hcu hcx] at hb
        exact .inl (hb_pv hb hx.1 hg.1 hxa (CounterGive.not_access hg))
      · obtain ⟨u', hcu, hb⟩ := S.realize_all h hcx
        rw [Corr.right_unique S.wf' hcu hcg] at hb
        exact .inr (hb_pv hb hg.1 hx.1 (CounterGive.not_access hg) hxa)
    · rw [counterRead_pv] at hrd
      obtain ⟨r0, hrd0⟩ := S.read_orig hrd
      have hce := corr_origOf S.hR hrd.1
      have hea := CounterRead.not_access hrd
      rcases S.hc.resetTake _ w c0 hx0 _ T r0 hrd0 with h | ⟨p, hp, hpt, hpi, hpa, hxp⟩
      · obtain ⟨u', hcu, hb⟩ := S.realize_all h hcx
        rw [Corr.right_unique S.wf' hcu hce] at hb
        exact .inr (hb_pv hb hrd.1 hx.1 hea hxa)
      · obtain ⟨p', hp', hcp⟩ := S.ran hp (S.all_ran hp hpa)
        have hpe : HB es' w p' e := .po hp' hrd.1 (by rw [S.corr_thread hcp, S.corr_thread hce, hpt])
          (by rw [S.corr_idx hcp, S.corr_idx hce]; exact hpi)
        rcases hxp with rfl | hxp
        · rw [Corr.right_unique S.wf' hcp hcx] at hpe
          exact .inl (hb_pv hpe hx.1 hrd.1 hxa hea)
        · obtain ⟨u', hcu, hb⟩ := S.realize_all hxp hcp
          rw [Corr.right_unique S.wf' hcu hcx] at hb
          exact .inl (hb_pv (.trans hb hpe) hx.1 hrd.1 hxa hea)
  · intro e w T c he hnr
    rw [noReset_pv] at hnr
    show es'.launchValue w = (es'.declared w).getD 0
    rw [S.hR.launchValue, S.hR.declared]
    rcases he with hg | hrd
    · rw [counterGive_pv] at hg
      obtain ⟨c0, hg0⟩ := S.give_orig hg
      exact hc0.launch _ w T c0 (.inl (counterGive_pv.mpr hg0)) (noReset_pv.mpr (S.noReset0_give hg hnr hg0))
    · rw [counterRead_pv] at hrd
      obtain ⟨r0, hrd0⟩ := S.read_orig hrd
      refine hc0.launch _ w T r0 (.inr (counterRead_pv.mpr hrd0)) (noReset_pv.mpr ?_)
      rintro y cy hy ⟨h1, h2⟩
      obtain ⟨hym, rely, scy, hwy⟩ := id hy
      obtain ⟨y', hy', hcy, hwy'⟩ := S.image_write hym hwy
      obtain ⟨-, -, acq, sc, n, hl⟩ := id hrd
      have hcw : es'.CounterWord w := ⟨e, hrd.1, T, hrd.2.1⟩
      have hle := (S.reset_take_order hrd.1 hrd0 hl hy hcy hy').mp h2
      have hpos := (S.hT'.pos_le S.wf' hcw hy').1
      exact hnr y' (wpos y') ⟨(mem_writesOf.mp hy').1, rely, scy, hwy'⟩ ⟨by omega, hle⟩
  · intro e w T c hg hnr hdecl
    rw [counterGive_pv] at hg
    rw [noReset_pv] at hnr
    obtain ⟨c0, hg0⟩ := S.give_orig hg
    have hcw0 : es.CounterWord w := ⟨_, hg0.1, T, hg0.2.1⟩
    have hcw0p : (protocolView es).CounterWord w := ⟨_, mem_pv.mpr ⟨hg0.1, CounterGive.not_access hg0⟩, T, hg0.2.1⟩
    have hcw : es'.CounterWord w := ⟨e, hg.1, T, hg.2.1⟩
    obtain ⟨x, cx, hx, hlast⟩ := hc0.resetAtEnd _ w T c0 (counterGive_pv.mpr hg0)
      (noReset_pv.mpr (S.noReset0_give hg hnr hg0)) (by show es.declared w = none; rw [← S.hR.declared]; exact hdecl)
    rw [reset_pv] at hx
    obtain ⟨hxm, relx, scx, hwx⟩ := id hx
    obtain ⟨x', hx', hcx, hwx'⟩ := S.image_write hxm hwx
    obtain ⟨-, -, rel1, sc1, hw1⟩ := id hg
    have hew : e ∈ es'.writesOf w := mem_writesOf.mpr ⟨hg.1, c, rel1, true, sc1, hw1⟩
    have hN := (S.hT'.pos_le S.wf' hcw hew).2
    have hN1 := (S.hT'.pos_le S.wf' hcw hew).1
    obtain ⟨z, hz, hzp⟩ := S.hT'.cover S.wf' hcw (j := (es'.writesOf w).length) (by omega) (Nat.le_refl _)
    obtain ⟨hzo, hcz, cz, relz, rmwz, scz, hw0, hwz⟩ := S.orig_write hz
    cases rmwz
    · refine ⟨z, (es'.writesOf w).length, reset_pv.mpr ⟨(mem_writesOf.mp hz).1, relz, scz, by rw [← hzp]; exact hwz⟩,
        fun e2 he2 c'' rel rmw s hw2 => ?_⟩
      have he2w : e2 ∈ es'.writesOf w := mem_writesOf.mpr ⟨(mem_pv.mp he2).1, c'', rel, rmw, s, hw2⟩
      rw [← wpos_eq hw2]
      exact (S.hT'.pos_le S.wf' hcw he2w).2
    · exfalso
      obtain ⟨T2, hcc⟩ : ∃ T2, es.counterCall (origOf es es' z) = some (w, T2) := by
        rcases hc0.writes _ (mem_pv.mpr ⟨hcz.1, isAccess_of_wordWrite hw0⟩) w cz relz true scz hw0 hcw0p
          with ⟨-, h⟩ | ⟨h, -⟩
        · exact h
        · exact Bool.noConfusion h
      have hgz0 : es.CounterGive (origOf es es' z) w T2 cz := ⟨hcz.1, hcc, relz, scz, hw0⟩
      have hle := hlast _ (mem_pv.mpr ⟨hcz.1, isAccess_of_wordWrite hw0⟩) cz relz true scz hw0
      have hxw : x ∈ es.writesOf w := mem_writesOf.mpr ⟨hxm, cx, relx, false, scx, hwx⟩
      have hne := write_kind_ne S.wf S.hT hcw0 hxw hzo hwx hw0
      have hne' := write_kind_ne S.wf' S.hT' hcw hx' hz hwx' hwz
      have o := S.reset_give_order hcw0 hcw hx hgz0 hcx hcz hx' hz
      have a1 : ¬ wpos x' < wpos z := fun hh => absurd (o.mpr hh) (by omega)
      have := (S.hT'.pos_le S.wf' hcw hx').2
      omega

theorem Setting.protocolOK : ProtocolOK es' :=
  ⟨S.barrierOK, S.counterOK, S.deadlockFree, S.exitClean⟩

/-- Every timing of a disciplined program is correct. -/
theorem Setting.correct : Correct es' := ⟨S.raceFree, S.protocolOK, S.wordsUntouched⟩

end Induction

end MkSpec
