import MkSpec.Spec.Discipline

namespace MkSpec

theorem ConflictAt.touches {es : Execution} {a b : Event} {l : Loc} (hc : ConflictAt es a b l) :
    (l ∈ a.op.reads ∨ l ∈ a.op.writes) ∧ (l ∈ b.op.reads ∨ l ∈ b.op.writes) := by
  obtain ⟨_, ⟨h1, h2⟩ | ⟨h1, h2⟩⟩ := hc
  · exact ⟨.inr h1, h2⟩
  · exact ⟨.inl h2, .inr h1⟩

theorem Op.mem_access {m : Mode} {ls : List Loc} {l : Loc}
    (h : l ∈ (Op.access m ls).reads ∨ l ∈ (Op.access m ls).writes) : l ∈ ls := by
  cases m <;> simp_all [Op.reads, Op.writes]

theorem Op.mem_wordLocs {o : Op} {l : Loc} (h : l ∈ o.reads ∨ l ∈ o.writes) (hn : o.isAccess = false) :
    l ∈ o.wordLocs := by
  cases o <;> simp_all [Op.reads, Op.writes, Op.wordLocs, Op.isAccess]

/-- On one byte, a conflict is between two data accesses, a data access and a strong operation on a word, or two
strong operations on it. -/
theorem conflictAt_cases {es : Execution} {a b : Event} {l : Loc} (hc : ConflictAt es a b l) :
    (∃ ma la mb lb, a.op = .access ma la ∧ b.op = .access mb lb ∧ (ma = .write ∨ mb = .write) ∧
      l ∈ la ∧ l ∈ lb) ∨
    (∃ ma la, a.op = .access ma la ∧ l ∈ la ∧ l ∈ b.op.wordLocs) ∨
    (∃ mb lb, b.op = .access mb lb ∧ l ∈ lb ∧ l ∈ a.op.wordLocs) ∨
    (l ∈ a.op.wordLocs ∧ l ∈ b.op.wordLocs) := by
  obtain ⟨hta, htb⟩ := hc.touches
  obtain ⟨-, h⟩ := hc
  cases ha : a.op with
  | access ma la =>
    rw [ha] at hta h
    cases hb : b.op with
    | access mb lb =>
      rw [hb] at htb h
      refine .inl ⟨ma, la, mb, lb, rfl, rfl, ?_, Op.mem_access hta, Op.mem_access htb⟩
      cases ma <;> cases mb <;> simp_all [Op.reads, Op.writes]
    | _ =>
      have hn : b.op.isAccess = false := by simp [hb, Op.isAccess]
      have := Op.mem_wordLocs htb hn
      rw [hb] at this
      exact .inr (.inl ⟨ma, la, rfl, Op.mem_access hta, this⟩)
  | _ =>
    have hna : a.op.isAccess = false := by simp [ha, Op.isAccess]
    have hwa := Op.mem_wordLocs hta hna
    cases hb : b.op with
    | access mb lb =>
      rw [hb] at htb
      exact .inr (.inr (.inl ⟨mb, lb, rfl, Op.mem_access htb, ha ▸ hwa⟩))
    | _ =>
      have hwb := Op.mem_wordLocs htb (by simp [hb, Op.isAccess])
      rw [ha] at hwa
      rw [hb] at hwb
      exact .inr (.inr (.inr ⟨ha ▸ hwa, hb ▸ hwb⟩))

theorem Execution.morallyStrong.symm {es : Execution} {a b : Event} (h : es.morallyStrong a b) :
    es.morallyStrong b a :=
  let ⟨sa, sb, ha, hb, ⟨h1, h2⟩, h3⟩ := h
  ⟨sb, sa, hb, ha, ⟨h2, h1⟩, h3.symm⟩

theorem ConflictAt.symm' {es : Execution} {a b : Event} {l : Loc} (hc : ConflictAt es a b l) :
    ConflictAt es b a l := by
  obtain ⟨hs, ⟨h1, h2 | h2⟩ | ⟨h1, h2⟩⟩ := hc
  · exact ⟨fun h => hs h.symm, .inr ⟨h1, h2⟩⟩
  · exact ⟨fun h => hs h.symm, .inl ⟨h2, .inr h1⟩⟩
  · exact ⟨fun h => hs h.symm, .inl ⟨h1, .inl h2⟩⟩

/-- `OrderedAt` through `PHB`: what the discipline gives, in every timing (`Schedule.lean`). -/
def OrderedP (es : Execution) (l : Loc) (a b : Event) : Prop :=
  BeforeP es l a b ∧ ∀ k, es.kind a l = some k → es.needsFence k b l →
    ∃ f ∈ es.events, FenceFor es f k l ∧ BeforeP es l a f ∧ BeforeP es l f b

/-- All the discipline gives the proof of correctness in every timing (`Schedule.lean`): conflicts across threads are
ordered, and synchronization words are touched only by gpu-scope atomics. -/
structure Orderly (es : Execution) : Prop where
  conflicts : ∀ a ∈ es.events, ∀ b ∈ es.events, a.thread ≠ b.thread → ∀ l, ConflictAt es a b l →
    OrderedP es l a b ∨ OrderedP es l b a
  wordsApart : ∀ a ∈ es.events, ∀ m locs, a.op = .access m locs → ∀ l ∈ locs, wordAt es.words l = none
  wordsGpu : ∀ a ∈ es.events, ∀ l ∈ a.op.wordLocs, ∀ p, wordAt es.words l = some p →
    a.op.wordScope = some .gpu ∧ a.op.wordLocs = List.range' p.1 p.2

theorem BeforeP.of_hb {es : Execution} {l : Loc} {x b : Event} (h : PHB es l x b) : BeforeP es l x b := .inl h

/-- `PHB` composes on the left of `BeforeP`. -/
theorem BeforeP.of_hb_left {es : Execution} {l : Loc} {x y b : Event} (hxy : PHB es l x y) (h : BeforeP es l y b) :
    BeforeP es l x b := by
  rcases h with h | ⟨i, hi, hop, rfl | hyi⟩
  · exact .inl (.trans hxy h)
  · exact .inr ⟨y, hi, hop, .inr hxy⟩
  · exact .inr ⟨i, hi, hop, .inr (.trans hxy hyi)⟩

theorem ConflictAt.writes {es : Execution} {a b : Event} {l : Loc} (hc : ConflictAt es a b l) : l ∈ a.op.writes ∨ l ∈ b.op.writes := by
  obtain ⟨_, ⟨h1, _⟩ | ⟨h1, _⟩⟩ := hc
  · exact .inl h1
  · exact .inr h1

theorem Op.reads_access {m : Mode} {ls : List Loc} {l : Loc} (h : l ∈ ls) (hm : m = .read) :
    l ∈ (Op.access m ls).reads := by
  subst hm; simpa [Op.reads] using h

theorem Op.not_writes_access_read {ls : List Loc} {l : Loc} : l ∉ (Op.access .read ls).writes := by
  simp [Op.writes]

section Generic

variable {es : Execution} {R : Order}

/-- `R` composes on the left of `BeforeR`. -/
theorem BeforeR.of_left (htr : ∀ l a b c, R l a b → R l b c → R l a c) {l : Loc} {x y b : Event}
    (hxy : R l x y) (h : BeforeR es R l y b) : BeforeR es R l x b := by
  rcases h with h | ⟨i, hi, hop, rfl | hyi⟩
  · exact .inl (htr _ _ _ _ hxy h)
  · exact .inr ⟨y, hi, hop, .inr hxy⟩
  · exact .inr ⟨i, hi, hop, .inr (htr _ _ _ _ hxy hyi)⟩

/-- On byte `l`, `a` comes before `b` through `R`, with any proxy fence it needs. -/
def OrderedR (es : Execution) (R : Order) (l : Loc) (a b : Event) : Prop :=
  BeforeR es R l a b ∧ ∀ k, es.kind a l = some k → es.needsFence k b l →
    ∃ f ∈ es.events, FenceFor es f k l ∧ BeforeR es R l a f ∧ BeforeR es R l f b

theorem OrderedInR.toR {l : Loc} {a b : Event} (h : OrderedInR es R l a b) : OrderedR es R l a b :=
  ⟨h.1, fun k hk hn => let ⟨f, hf, _, hff, haf, hfb⟩ := h.2 k hk hn; ⟨f, hf, hff, haf, hfb⟩⟩

theorem BeforeR.toP (hsub : ∀ l a b, R l a b → PHB es l a b) {l : Loc} {x b : Event} (h : BeforeR es R l x b) :
    BeforeP es l x b := by
  rcases h with h | ⟨i, hi, hop, hx⟩
  · exact .inl (hsub _ _ _ h)
  · exact .inr ⟨i, hi, hop, hx.imp id (hsub _ _ _)⟩

theorem OrderedR.toP (hsub : ∀ l a b, R l a b → PHB es l a b) {l : Loc} {a b : Event} (h : OrderedR es R l a b) :
    OrderedP es l a b :=
  ⟨h.1.toP hsub, fun k hk hn => let ⟨f, hf, hff, haf, hfb⟩ := h.2 k hk hn; ⟨f, hf, hff, haf.toP hsub, hfb.toP hsub⟩⟩

/-- A Residual event conflicting with an instance's data access comes after it: only a Tensor Memory access after the
instance gave the byte back can conflict at all. -/
theorem residual_vs_inst (htr : ∀ l a b c, R l a b → R l b c → R l a c) (d : DisciplinedWith es R) {a b : Event}
    {l : Loc} {j : Inst} (ha : a ∈ es.events) (hai : a.inst = none) (hb : b ∈ es.events) (hbj : b.inst = some j)
    (mb : Mode) (lb : List Loc) (hob : b.op = .access mb lb) (hlb : l ∈ lb) (hc : ConflictAt es a b l) :
    OrderedR es R l b a := by
  have hab : AccessOf es j mb l b := ⟨hb, hbj, lb, hob, hlb⟩
  obtain ⟨q, tb, hqb, htb, -, hlast⟩ := d.covered j mb l b hab
  rcases d.residualApart a ha hai l hc.touches.1 j q tb htb with ⟨haw, rfl⟩ | ⟨htm, -, h, ⟨g, hg, hgt⟩, hall⟩
  · exfalso
    have hmb : mb = .read := by cases mb <;> simp_all [Perm.allows]
    rcases hc.writes with h | h
    · exact haw h
    · rw [hob, hmb] at h; exact Op.not_writes_access_read h
  · obtain ⟨g', hg', hbg'⟩ := d.quiescent _ _ _ _ _ _ hab hg fun hgb => hgt (hlast h g hg hgb)
    exact ⟨.inl (htr _ _ _ _ hbg' (hall g' hg')), fun _ _ hn => absurd htm hn.1⟩

/-- The discipline over any transitive order orders every conflict through it. -/
theorem disciplinedWith_ordered (htr : ∀ l a b c, R l a b → R l b c → R l a c) (d : DisciplinedWith es R) :
    ∀ a ∈ es.events, ∀ b ∈ es.events, a.thread ≠ b.thread → ∀ l, ConflictAt es a b l →
      OrderedR es R l a b ∨ OrderedR es R l b a := by
  intro a ha b hb hne l hc
  by_cases hab : a.inst = b.inst
  · rcases d.instRaceFree a ha b hb hab hne l hc with h | h
    · exact .inl h.toR
    · exact .inr h.toR
  -- A strong operation inside an instance acts on a declared word, which no data access touches.
  have onWord : ∀ {x y : Event}, x ∈ es.events → y ∈ es.events → x.inst ≠ none → l ∈ x.op.wordLocs →
      ∀ my ly, y.op = .access my ly → l ∈ ly → False := by
    intro x y hx hy hxi hlx my ly hoy hly
    have h1 := d.wordsApart y hy my ly hoy l hly
    have h2 := d.strongOnWords x hx hxi l hlx
    rw [h1] at h2
    exact Bool.false_ne_true h2
  rcases conflictAt_cases hc with ⟨ma, la, mb, lb, hoa, hob, hw, hla, hlb⟩ | ⟨ma, la, hoa, hla, hlw⟩ |
      ⟨mb, lb, hob, hlb, hlw⟩ | ⟨hla, hlb⟩
  rotate_left
  · -- a data access, b a strong operation
    cases hbi : b.inst with
    | none =>
      cases hai : a.inst with
      | none => exact absurd (hai.trans hbi.symm) hab
      | some i => exact .inl (residual_vs_inst htr d hb hbi ha hai ma la hoa hla (ConflictAt.symm' hc))
    | some j => exact (onWord hb ha (by simp [hbi]) hlw ma la hoa hla).elim
  · cases hai : a.inst with
    | none =>
      cases hbi : b.inst with
      | none => exact absurd (hai.trans hbi.symm) hab
      | some j => exact .inr (residual_vs_inst htr d ha hai hb hbi mb lb hob hlb hc)
    | some i => exact (onWord ha hb (by simp [hai]) hlw mb lb hob hlb).elim
  · -- two strong operations in different groups: one is in an instance, so the word is declared and both are gpu
    have hw : (wordAt es.words l).isSome := by
      cases hai : a.inst with
      | some i => exact d.strongOnWords a ha (by simp [hai]) l hla
      | none =>
        cases hbi : b.inst with
        | some j => exact d.strongOnWords b hb (by simp [hbi]) l hlb
        | none => exact absurd (hai.trans hbi.symm) hab
    obtain ⟨p, hp⟩ := Option.isSome_iff_exists.mp hw
    obtain ⟨hsa, hfa⟩ := d.wordsGpu a ha l hla p hp
    obtain ⟨hsb, hfb⟩ := d.wordsGpu b hb l hlb p hp
    exact absurd ⟨.gpu, .gpu, hsa, hsb, ⟨trivial, trivial⟩, hfa.trans hfb.symm⟩ hc.1
  cases hi : a.inst with
  | none =>
    cases hj : b.inst with
    | none => exact absurd (hi.trans hj.symm) hab
    | some j => exact .inr (residual_vs_inst htr d ha hi hb hj mb lb hob hlb hc)
  | some i =>
  cases hj : b.inst with
  | none => exact .inl (residual_vs_inst htr d hb hj ha hi ma la hoa hla (ConflictAt.symm' hc))
  | some j =>
  have hij : i ≠ j := fun h => hab (hi.trans (h ▸ hj.symm))
  have aa : AccessOf es i ma l a := ⟨ha, hi, la, hoa, hla⟩
  have ab : AccessOf es j mb l b := ⟨hb, hj, lb, hob, hlb⟩
  obtain ⟨p, ta, hpa, hta, hta_a, hlast_a⟩ := d.covered _ _ _ _ aa
  obtain ⟨q, tb, hqb, htb, htb_b, hlast_b⟩ := d.covered _ _ _ _ ab
  have hpq : p = .write ∨ q = .write := by
    rcases hw with rfl | rfl
    · left; cases p <;> simp_all [Perm.allows]
    · right; cases q <;> simp_all [Perm.allows]
  rcases d.separated i j p q l ta tb hij hta htb hpq with ⟨h, g, hg, hgt, hgtb⟩ | ⟨h, g, hg, hgt, hgta⟩
  · obtain ⟨g', hg', hag', hg'tb⟩ :=
      d.reaches _ _ _ _ _ _ _ _ _ aa hg (fun hga => hgt (hlast_a h g hg hga)) htb (Ne.symm hij)
        (hw.imp id fun hm => by subst hm; cases q <;> simp_all [Perm.allows]) hgtb
    have hatb : R l a tb := htr _ _ _ _ hag' hg'tb
    refine .inl ⟨BeforeR.of_left htr hatb htb_b, fun k hk hn => ?_⟩
    obtain ⟨f, hf, hff, ⟨haf, hfg⟩ | ⟨hgf, hfb⟩⟩ :=
      d.proxyFenced i j l a b g' h q tb k hij ha hi hb hj hk hn hg' hag' hg'tb htb htb_b
    · exact ⟨f, hf, hff, .inl haf, BeforeR.of_left htr (htr _ _ _ _ hfg hg'tb) htb_b⟩
    · exact ⟨f, hf, hff, .inl (htr _ _ _ _ hag' hgf), hfb⟩
  · obtain ⟨g', hg', hbg', hg'ta⟩ :=
      d.reaches _ _ _ _ _ _ _ _ _ ab hg (fun hgb => hgt (hlast_b h g hg hgb)) hta hij
        (hw.symm.imp id fun hm => by subst hm; cases p <;> simp_all [Perm.allows]) hgta
    have hbta : R l b ta := htr _ _ _ _ hbg' hg'ta
    refine .inr ⟨BeforeR.of_left htr hbta hta_a, fun k hk hn => ?_⟩
    obtain ⟨f, hf, hff, ⟨hbf, hfg⟩ | ⟨hgf, hfa⟩⟩ :=
      d.proxyFenced j i l b a g' h p ta k (Ne.symm hij) hb hj ha hi hk hn hg' hbg' hg'ta hta hta_a
    · exact ⟨f, hf, hff, .inl hbf, BeforeR.of_left htr (htr _ _ _ _ hfg hg'ta) hta_a⟩
    · exact ⟨f, hf, hff, .inl (htr _ _ _ _ hbg' hgf), hfa⟩

/-- What the discipline orders through any transitive order inside `PHB`, every timing orders (`Schedule.lean`): so
a checker that computes less of `XHB` than there is stays sound. -/
theorem DisciplinedWith.orderly (htr : ∀ l a b c, R l a b → R l b c → R l a c)
    (hsub : ∀ l a b, R l a b → PHB es l a b) (d : DisciplinedWith es R) : Orderly es where
  conflicts := fun a ha b hb hne l hc => (disciplinedWith_ordered htr d a ha b hb hne l hc).imp (·.toP hsub) (·.toP hsub)
  wordsApart := d.wordsApart
  wordsGpu := d.wordsGpu

end Generic

theorem Disciplined.orderly {es : Execution} (d : Disciplined es) : Orderly es :=
  DisciplinedWith.orderly (fun _ _ _ _ h1 h2 => .trans h1 h2) (fun _ _ _ h => h.toPHB) d

end MkSpec
