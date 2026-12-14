import MkSpec.Proof.Locality
import MkSpec.Spec.Discipline

/-! `GenOrder` and `CounterFixed` see only synchronization events: they hold of an execution iff of its protocol
view, so the protocol judgment can check them. -/

namespace MkSpec

theorem protocolView_eq (es : Execution) : protocolView es = dropAccesses es fun _ => false := by
  simp [protocolView, dropAccesses]

theorem mem_pv {es : Execution} {e : Event} : e ∈ (protocolView es).events ↔ e ∈ es.events ∧ e.op.isAccess = false := by
  simp [protocolView]

theorem isAccess_of_contrib {o : Op} {x : Obj × Nat} (h : o.contrib = some x) : o.isAccess = false := by
  cases o <;> simp_all [Op.contrib, Op.isAccess]

theorem isAccess_of_target {o : Op} (h : o.target.isSome = true) : o.isAccess = false := by
  cases o <;> simp_all [Op.target, Op.isAccess]

theorem Execution.Blocking.not_access {es : Execution} {e : Event} (h : es.Blocking e) : e.op.isAccess = false := by
  rcases h with ⟨_, _, _, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, _, _, _, _, h⟩ <;> simp [h, Op.isAccess]

theorem PhysEdge.not_access {es : Execution} {a b : Event} (h : PhysEdge es a b) :
    a.op.isAccess = false ∧ b.op.isAccess = false := by
  cases h with
  | block _ _ _ _ hbl hn => exact ⟨hbl.not_access, hn⟩
  | target _ _ _ _ hs he => exact ⟨isAccess_of_target hs, isAccess_of_target (he ▸ hs)⟩
  | release _ _ _ _ _ hs hr => exact ⟨isAccess_of_target hs, Op.isAccess_of_releases hr⟩
  | agent _ _ _ _ _ hna hnb _ => exact ⟨hna, hnb⟩
  | issue _ _ hop hn => exact ⟨by simp [hop, Op.isAccess], hn⟩
  | observe _ _ h => rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> simp [h1, h2, Op.isAccess]

theorem CounterEdge.not_access {es : Execution} {a b : Event} (h : es.CounterEdge a b) :
    a.op.isAccess = false ∧ b.op.isAccess = false := by
  obtain ⟨_, _, _, _, _, ⟨_, _, _, _, hw⟩, ⟨_, _, _, _, _, hl⟩, _⟩ := h
  exact ⟨isAccess_of_wordWrite hw, by simp [hl, Op.isAccess]⟩

theorem SBw.not_access {es : Execution} {c : Prop} {ex : Event → Event → Prop}
    (hex : ∀ a b, ex a b → a.op.isAccess = false ∧ b.op.isAccess = false) {a b : Event} (h : SBw es c ex a b) :
    a.op.isAccess = false ∧ b.op.isAccess = false := by
  induction h with
  | phys h => exact h.not_access
  | gen _ _ hc hw => exact ⟨isAccess_of_contrib hc, by simp [hw, Op.isAccess]⟩
  | counter h _ => exact CounterEdge.not_access h
  | extra h => exact hex _ _ h
  | trans _ _ ih1 ih2 => exact ⟨ih1.1, ih2.2⟩

theorem SB.not_access {es : Execution} {a b : Event} (h : SB es a b) : a.op.isAccess = false ∧ b.op.isAccess = false :=
  SBw.not_access (fun _ _ h => h.elim) h

theorem blocking_pv {es : Execution} {e : Event} (he : e.op.isAccess = false) :
    (protocolView es).Blocking e ↔ es.Blocking e := by
  constructor
  · rintro (h | h | h | ⟨w, T, r, hm, hc, h⟩)
    · exact .inl h
    · exact .inr (.inl h)
    · exact .inr (.inr (.inl h))
    · exact .inr (.inr (.inr ⟨w, T, r, (mem_pv.mp hm).1, hc, h⟩))
  · rintro (h | h | h | ⟨w, T, r, hm, hc, h⟩)
    · exact .inl h
    · exact .inr (.inl h)
    · exact .inr (.inr (.inl h))
    · exact .inr (.inr (.inr ⟨w, T, r, mem_pv.mpr ⟨hm, he⟩, hc, h⟩))

theorem isAgent_pv {es : Execution} {t : Thread} : (protocolView es).IsAgent t ↔ es.IsAgent t :=
  ⟨fun ⟨i, hi, hop⟩ => ⟨i, (mem_pv.mp hi).1, hop⟩,
   fun ⟨i, hi, hop⟩ => ⟨i, mem_pv.mpr ⟨hi, by simp [hop, Op.isAccess]⟩, hop⟩⟩

theorem counterEdge_pv {es : Execution} {a b : Event} : (protocolView es).CounterEdge a b ↔ es.CounterEdge a b := by
  rw [protocolView_eq]
  exact ⟨CounterEdge.undrop, CounterEdge.drop⟩

theorem physEdge_pv {es : Execution} {a b : Event} : PhysEdge (protocolView es) a b ↔ PhysEdge es a b := by
  constructor
  · intro h
    cases h with
    | block ha hb ht hi hbl hn =>
      exact .block (mem_pv.mp ha).1 (mem_pv.mp hb).1 ht hi ((blocking_pv (mem_pv.mp ha).2).mp hbl) hn
    | target ha hb ht hi hs he => exact .target (mem_pv.mp ha).1 (mem_pv.mp hb).1 ht hi hs he
    | release ha hb ht hi hag hs hr =>
      exact .release (mem_pv.mp ha).1 (mem_pv.mp hb).1 ht hi (fun h => hag (isAgent_pv.mpr h)) hs hr
    | agent ha hb ht hi hag hna hnb hob =>
      exact .agent (mem_pv.mp ha).1 (mem_pv.mp hb).1 ht hi (isAgent_pv.mp hag) hna hnb hob
    | issue ha hb hop hn => exact .issue (mem_pv.mp ha).1 (mem_pv.mp hb).1 hop hn
    | observe ha hb h => exact .observe (mem_pv.mp ha).1 (mem_pv.mp hb).1 h
  · intro h
    obtain ⟨hna, hnb⟩ := h.not_access
    cases h with
    | block ha hb ht hi hbl hn =>
      exact .block (mem_pv.mpr ⟨ha, hna⟩) (mem_pv.mpr ⟨hb, hnb⟩) ht hi ((blocking_pv hna).mpr hbl) hn
    | target ha hb ht hi hs he => exact .target (mem_pv.mpr ⟨ha, hna⟩) (mem_pv.mpr ⟨hb, hnb⟩) ht hi hs he
    | release ha hb ht hi hag hs hr =>
      exact .release (mem_pv.mpr ⟨ha, hna⟩) (mem_pv.mpr ⟨hb, hnb⟩) ht hi (fun h => hag (isAgent_pv.mp h)) hs hr
    | agent ha hb ht hi hag _ _ hob =>
      exact .agent (mem_pv.mpr ⟨ha, hna⟩) (mem_pv.mpr ⟨hb, hnb⟩) ht hi (isAgent_pv.mpr hag) hna hnb hob
    | issue ha hb hop hn => exact .issue (mem_pv.mpr ⟨ha, hna⟩) (mem_pv.mpr ⟨hb, hnb⟩) hop hn
    | observe ha hb h => exact .observe (mem_pv.mpr ⟨ha, hna⟩) (mem_pv.mpr ⟨hb, hnb⟩) h

theorem sbw_pv {es : Execution} {c : Prop} {exv ex : Event → Event → Prop} (hiff : ∀ a b, exv a b ↔ ex a b)
    (hex : ∀ a b, ex a b → a.op.isAccess = false ∧ b.op.isAccess = false)
    (hmem : ∀ a b, ex a b → a ∈ es.events ∧ b ∈ es.events) {a b : Event} :
    SBw (protocolView es) c exv a b ↔ SBw es c ex a b := by
  constructor
  · intro h
    induction h with
    | phys h => exact .phys (physEdge_pv.mp h)
    | gen hc hw hco hwo => exact .gen (mem_pv.mp hc).1 (mem_pv.mp hw).1 hco hwo
    | counter h hc => exact .counter (counterEdge_pv.mp h) hc
    | extra h => exact .extra ((hiff _ _).mp h)
    | trans _ _ ih1 ih2 => exact .trans ih1 ih2
  · intro h
    induction h with
    | phys h => exact .phys (physEdge_pv.mpr h)
    | gen hc hw hco hwo =>
      exact .gen (mem_pv.mpr ⟨hc, isAccess_of_contrib hco⟩) (mem_pv.mpr ⟨hw, by simp [hwo, Op.isAccess]⟩) hco hwo
    | counter h hc => exact .counter (counterEdge_pv.mpr h) hc
    | extra h => exact .extra ((hiff _ _).mpr h)
    | trans _ _ ih1 ih2 => exact .trans ih1 ih2

theorem sb_pv {es : Execution} {a b : Event} : SB (protocolView es) a b ↔ SB es a b :=
  sbw_pv (fun _ _ => Iff.rfl) (fun _ _ h => h.elim) (fun _ _ h => h.elim)

theorem convEdge_pv {es : Execution} {a b : Event} : (protocolView es).ConvEdge a b ↔ es.ConvEdge a b := by
  constructor
  · rintro ⟨ha, hb, hw, hbl, hs, hn, hact, hna, hnb⟩
    exact ⟨(mem_pv.mp ha).1, (mem_pv.mp hb).1, hw, (blocking_pv (mem_pv.mp ha).2).mp hbl, hs, hn, hact,
      fun h => hna (isAgent_pv.mpr h), fun h => hnb (isAgent_pv.mpr h)⟩
  · rintro ⟨ha, hb, hw, hbl, hs, hn, hact, hna, hnb⟩
    exact ⟨mem_pv.mpr ⟨ha, hbl.not_access⟩, mem_pv.mpr ⟨hb, hn⟩, hw, (blocking_pv hbl.not_access).mpr hbl, hs, hn,
      hact, fun h => hna (isAgent_pv.mp h), fun h => hnb (isAgent_pv.mp h)⟩

theorem convEdge_not_access {es : Execution} {a b : Event} (h : es.ConvEdge a b) :
    a.op.isAccess = false ∧ b.op.isAccess = false :=
  ⟨h.2.2.2.1.not_access, h.2.2.2.2.2.1⟩

theorem sbc_pv {es : Execution} {a b : Event} : SBc (protocolView es) a b ↔ SBc es a b :=
  sbw_pv (fun _ _ => convEdge_pv) (fun _ _ h => convEdge_not_access h) (fun _ _ h => ⟨h.1, h.2.1⟩)

theorem SBc.not_access {es : Execution} {a b : Event} (h : SBc es a b) : a.op.isAccess = false ∧ b.op.isAccess = false :=
  SBw.not_access (fun _ _ h => convEdge_not_access h) h

theorem contribs_pv {es : Execution} {o : Obj} {g : Nat} : (protocolView es).contribs o g = es.contribs o g := by
  simp only [Execution.contribs, protocolView, List.filter_filter]
  apply List.filter_congr
  intro e _
  cases h : e.op.contrib with
  | none => simp
  | some x => simp [isAccess_of_contrib h]

theorem closed_pv {es : Execution} {o : Obj} {g : Nat} : (protocolView es).Closed o g ↔ es.Closed o g := by
  simp only [Execution.Closed, contribs_pv]
  rfl

theorem weight_pv {es : Execution} : (protocolView es).weight = es.weight := rfl

theorem genOrderWith_view {es : Execution} {sbv sb : Event → Event → Prop} (hiff : ∀ a b, sbv a b ↔ sb a b)
    (hna : ∀ a b, sb a b → a.op.isAccess = false ∧ b.op.isAccess = false) :
    GenOrderWith (protocolView es) sbv ↔ GenOrderWith es sb := by
  have hsum : ∀ o g, ((protocolView es).contribs o g).map (protocolView es).weight = (es.contribs o g).map es.weight := by
    intro o g; rw [contribs_pv]; rfl
  constructor
  · rintro ⟨hj, hi, hn, he, ho, hpos⟩
    refine ⟨fun c hc o g hco => ?_, fun w hw o g acq s hop hown => ?_, fun w hw hown o n hng hcl => ?_,
      fun c hc o g hco hp hcount => ?_, fun o g => ?_, fun c hc o g hco => ?_⟩
    · obtain ⟨w, hwm, hwo, hsb⟩ := hj c (mem_pv.mpr ⟨hc, isAccess_of_contrib hco⟩) o g hco
      exact ⟨w, (mem_pv.mp hwm).1, hwo, (hiff _ _).mp hsb⟩
    · obtain ⟨v, hv, hvo, p, hp, hpt, hpi, hvp⟩ := hi w (mem_pv.mpr ⟨hw, by simp [hop, Op.isAccess]⟩) o g acq s hop hown
      exact ⟨v, (mem_pv.mp hv).1, hvo, p, (mem_pv.mp hp).1, hpt, hpi, hvp.imp id (hiff _ _).mp⟩
    · have hwa : w.op.isAccess = false := by cases hop : w.op <;> simp_all [Op.nextGen, Op.isAccess]
      obtain ⟨c, hc, hco, hsb⟩ := hn w (mem_pv.mpr ⟨hw, hwa⟩) hown o n hng (closed_pv.mpr hcl)
      exact ⟨c, (mem_pv.mp hc).1, hco, (hiff _ _).mp hsb⟩
    · obtain ⟨a, ha, hao, hac, hca⟩ := he c (mem_pv.mpr ⟨hc, isAccess_of_contrib hco⟩) o g hco hp
        (by rw [hsum]; exact hcount)
      exact ⟨a, (mem_pv.mp ha).1, hao, hac, hca.imp id (hiff _ _).mp⟩
    · have := ho o g
      rw [contribs_pv] at this
      exact this
    · exact hpos c (mem_pv.mpr ⟨hc, isAccess_of_contrib hco⟩) o g hco
  · rintro ⟨hj, hi, hn, he, ho, hpos⟩
    refine ⟨fun c hc o g hco => ?_, fun w hw o g acq s hop hown => ?_, fun w hw hown o n hng hcl => ?_,
      fun c hc o g hco hp hcount => ?_, fun o g => ?_, fun c hc o g hco => ?_⟩
    · obtain ⟨w, hwm, ⟨acq, s, hwo⟩, hsb⟩ := hj c (mem_pv.mp hc).1 o g hco
      exact ⟨w, mem_pv.mpr ⟨hwm, by simp [hwo, Op.isAccess]⟩, ⟨acq, s, hwo⟩, (hiff _ _).mpr hsb⟩
    · obtain ⟨v, hv, ⟨acq', s', hvo⟩, p, hp, hpt, hpi, hvp⟩ := hi w (mem_pv.mp hw).1 o g acq s hop hown
      have hpa : p.op.isAccess = false := by
        rcases hvp with rfl | hsb
        · simp [hvo, Op.isAccess]
        · exact (hna _ _ hsb).2
      exact ⟨v, mem_pv.mpr ⟨hv, by simp [hvo, Op.isAccess]⟩, ⟨acq', s', hvo⟩, p, mem_pv.mpr ⟨hp, hpa⟩, hpt, hpi,
        hvp.imp id (hiff _ _).mpr⟩
    · obtain ⟨c, hc, hco, hsb⟩ := hn w (mem_pv.mp hw).1 hown o n hng (closed_pv.mp hcl)
      exact ⟨c, mem_pv.mpr ⟨hc, isAccess_of_contrib hco⟩, hco, (hiff _ _).mpr hsb⟩
    · obtain ⟨a, ha, hao, hac, hca⟩ := he c (mem_pv.mp hc).1 o g hco hp (by rw [← hsum]; exact hcount)
      exact ⟨a, mem_pv.mpr ⟨ha, isAccess_of_contrib hao⟩, hao, hac, hca.imp id (hiff _ _).mpr⟩
    · rw [contribs_pv]
      exact ho o g
    · exact hpos c (mem_pv.mp hc).1 o g hco

theorem genOrder_view {es : Execution} : GenOrder (protocolView es) ↔ GenOrder es :=
  genOrderWith_view (fun _ _ => sb_pv) (fun _ _ h => SB.not_access h)

theorem genOrderC_view {es : Execution} : GenOrderC (protocolView es) ↔ GenOrderC es :=
  genOrderWith_view (fun _ _ => sbc_pv) (fun _ _ h => SBc.not_access h)

theorem counterGive_pv {es : Execution} {e : Event} {w : Loc} {T : Int} {c : Nat} :
    (protocolView es).CounterGive e w T c ↔ es.CounterGive e w T c := by
  rw [protocolView_eq]
  constructor
  · rintro ⟨he, hc, rel, s, hw⟩
    exact ⟨(mem_drop.mp he).1, hc, rel, s, hw⟩
  · rintro ⟨he, hc, rel, s, hw⟩
    exact ⟨mem_drop_of_not_access he (isAccess_of_wordWrite hw), hc, rel, s, hw⟩

theorem counterRead_pv {es : Execution} {e : Event} {w : Loc} {T : Int} {r : Nat} :
    (protocolView es).CounterRead e w T r ↔ es.CounterRead e w T r := by
  rw [protocolView_eq]
  constructor
  · rintro ⟨he, hc, acq, s, n, hl⟩
    exact ⟨(mem_drop.mp he).1, hc, acq, s, n, hl⟩
  · rintro ⟨he, hc, acq, s, n, hl⟩
    exact ⟨mem_drop_of_not_access he (by simp [hl, Op.isAccess]), hc, acq, s, n, hl⟩

theorem reset_pv {es : Execution} {x : Event} {w : Loc} {c : Nat} :
    (protocolView es).Reset x w c ↔ es.Reset x w c := by
  rw [protocolView_eq]
  constructor
  · rintro ⟨hx, rel, s, hw⟩
    exact ⟨(mem_drop.mp hx).1, rel, s, hw⟩
  · rintro ⟨hx, rel, s, hw⟩
    exact ⟨mem_drop_of_not_access hx (isAccess_of_wordWrite hw), rel, s, hw⟩

theorem sameSegment_pv {es : Execution} {w : Loc} {k r : Nat} :
    (protocolView es).SameSegment w k r ↔ es.SameSegment w k r := by
  rw [protocolView_eq]
  exact ⟨NoResetBetween.undrop, NoResetBetween.drop⟩

theorem phb_pv {es : Execution} {l : Loc} {a b : Event} (ha : a.op.isAccess = false) (hb : b.op.isAccess = false)
    (ham : a ∈ es.events) (hbm : b ∈ es.events) : PHB (protocolView es) l a b ↔ PHB es l a b := by
  rw [protocolView_eq]
  exact hb_drop_iff (mem_drop_of_not_access ham ha) (mem_drop_of_not_access hbm hb)

theorem xhb_pv {es : Execution} {l : Loc} {a b : Event} (ha : a.op.isAccess = false) (hb : b.op.isAccess = false)
    (ham : a ∈ es.events) (hbm : b ∈ es.events) : XHB (protocolView es) l a b ↔ XHB es l a b := by
  rw [protocolView_eq]
  exact xhb_drop_iff (mem_drop_of_not_access ham ha) (mem_drop_of_not_access hbm hb)

theorem CounterGive.not_access {es : Execution} {e : Event} {w : Loc} {T : Int} {c : Nat}
    (h : es.CounterGive e w T c) : e.op.isAccess = false :=
  let ⟨_, _, _, _, hw⟩ := h
  isAccess_of_wordWrite hw

theorem CounterRead.not_access {es : Execution} {e : Event} {w : Loc} {T : Int} {r : Nat}
    (h : es.CounterRead e w T r) : e.op.isAccess = false := by
  obtain ⟨_, _, _, _, _, hl⟩ := h
  simp [hl, Op.isAccess]

theorem Reset.not_access {es : Execution} {x : Event} {w : Loc} {c : Nat} (h : es.Reset x w c) :
    x.op.isAccess = false :=
  let ⟨_, _, _, hw⟩ := h
  isAccess_of_wordWrite hw

theorem counterFixed_view {es : Execution} : CounterFixed (protocolView es) ↔ CounterFixed es := by
  constructor
  · rintro ⟨hr, hg, ht, hp⟩
    refine ⟨fun e1 e2 w T1 T2 c1 c2 h1 h2 hT hs => ?_, fun x w c hx e T c' he => ?_, fun x w c hx e T r he => ?_,
      fun e w T c h => hp e w T c (counterGive_pv.mpr h)⟩
    · exact (xhb_pv (CounterGive.not_access h1) (CounterGive.not_access h2) h1.1 h2.1).mp
        (hr e1 e2 w T1 T2 c1 c2 (counterGive_pv.mpr h1) (counterGive_pv.mpr h2) hT (sameSegment_pv.mpr hs))
    · exact (hg x w c (reset_pv.mpr hx) e T c' (counterGive_pv.mpr he)).imp
        (xhb_pv (Reset.not_access hx) (CounterGive.not_access he) hx.1 he.1).mp
        (xhb_pv (CounterGive.not_access he) (Reset.not_access hx) he.1 hx.1).mp
    · rcases ht x w c (reset_pv.mpr hx) e T r (counterRead_pv.mpr he) with h | ⟨p, hp, hpt, hpi, hpa, hxp⟩
      · exact .inl ((xhb_pv (CounterRead.not_access he) (Reset.not_access hx) he.1 hx.1).mp h)
      · refine .inr ⟨p, (mem_pv.mp hp).1, hpt, hpi, hpa, hxp.imp id ?_⟩
        exact (xhb_pv (Reset.not_access hx) hpa hx.1 (mem_pv.mp hp).1).mp
  · rintro ⟨hr, hg, ht, hp⟩
    refine ⟨fun e1 e2 w T1 T2 c1 c2 h1 h2 hT hs => ?_, fun x w c hx e T c' he => ?_, fun x w c hx e T r he => ?_,
      fun e w T c h => hp e w T c (counterGive_pv.mp h)⟩
    · have h1' := counterGive_pv.mp h1
      have h2' := counterGive_pv.mp h2
      exact (xhb_pv (CounterGive.not_access h1') (CounterGive.not_access h2') h1'.1 h2'.1).mpr
        (hr e1 e2 w T1 T2 c1 c2 h1' h2' hT (sameSegment_pv.mp hs))
    · have hx' := reset_pv.mp hx
      have he' := counterGive_pv.mp he
      exact (hg x w c hx' e T c' he').imp (xhb_pv (Reset.not_access hx') (CounterGive.not_access he') hx'.1 he'.1).mpr
        (xhb_pv (CounterGive.not_access he') (Reset.not_access hx') he'.1 hx'.1).mpr
    · have hx' := reset_pv.mp hx
      have he' := counterRead_pv.mp he
      rcases ht x w c hx' e T r he' with h | ⟨p, hp, hpt, hpi, hpa, hxp⟩
      · exact .inl ((xhb_pv (CounterRead.not_access he') (Reset.not_access hx') he'.1 hx'.1).mpr h)
      · exact .inr ⟨p, mem_pv.mpr ⟨hp, hpa⟩, hpt, hpi, hpa,
          hxp.imp id (xhb_pv (Reset.not_access hx') hpa hx'.1 hp).mpr⟩

theorem earlier_pv {es : Execution} {a b : Event} : (protocolView es).Earlier a b ↔ es.Earlier a b := by
  unfold Execution.Earlier
  refine or_congr Iff.rfl ⟨fun ⟨p, hp, h1, h2, h3⟩ => ⟨p, (mem_pv.mp hp).1, h1, h2, sbc_pv.mp h3⟩,
    fun ⟨p, hp, h1, h2, h3⟩ => ⟨p, mem_pv.mpr ⟨hp, (SBc.not_access h3).1⟩, h1, h2, sbc_pv.mpr h3⟩⟩

/-- Gives and takes are not data accesses, so the protocol view keeps every one of them. -/
theorem noSelfHandoff_view {es : Execution} : NoSelfHandoff (protocolView es) ↔ NoSelfHandoff es := by
  have keep : ∀ {e : Event} {h o}, (e.op = .give h o ∨ e.op = .take h o) →
      (e ∈ (protocolView es).events ↔ e ∈ es.events) := by
    intro e h o he
    rw [mem_pv]
    rcases he with he | he <;> simp [he, Op.isAccess]
  have hl : (protocolView es).launchHandoff = es.launchHandoff := rfl
  constructor
  · intro hn g hg t ht i h h' og ot hgi hti hgo hto
    have := hn g ((keep (.inl hgo)).mpr hg) t ((keep (.inr hto)).mpr ht) i h h' og ot hgi hti hgo hto
    rw [hl, earlier_pv] at this
    exact this
  · intro hn g hg t ht i h h' og ot hgi hti hgo hto
    have := hn g ((keep (.inl hgo)).mp hg) t ((keep (.inr hto)).mp ht) i h h' og ot hgi hti hgo hto
    rw [hl, earlier_pv]
    exact this

theorem find?_filter_of {α : Type} {l : List α} {p q : α → Bool} (h : ∀ x ∈ l, p x = true → q x = true) :
    (l.filter q).find? p = l.find? p := by
  induction l with
  | nil => rfl
  | cons a t ih =>
    have ih' := ih fun x hx => h x (List.mem_cons_of_mem _ hx)
    by_cases hp : p a = true
    · simp [List.filter_cons, h a List.mem_cons_self hp, hp]
    · by_cases hq : q a = true
      · simp [List.filter_cons, hq, hp, ih']
      · simp [List.filter_cons, hq, hp, ih']

theorem valueAt_pv {es : Execution} {w : Loc} {c : Nat} : (protocolView es).valueAt w c = es.valueAt w c := by
  unfold Execution.valueAt
  split
  · rfl
  · simp only [protocolView]
    rw [find?_filter_of]
    intro x _ hx
    split at hx
    · rename_i w' c' rel rmw s hw
      simp [isAccess_of_wordWrite hw]
    · simp at hx


theorem filter_filter_of {α : Type} {l : List α} {p q : α → Bool} (h : ∀ x ∈ l, p x = true → q x = true) :
    (l.filter q).filter p = l.filter p := by
  induction l with
  | nil => rfl
  | cons a t ih =>
    have ih' := ih fun x hx => h x (List.mem_cons_of_mem _ hx)
    by_cases hp : p a = true
    · simp [List.filter_cons, h a List.mem_cons_self hp, hp, ih']
    · by_cases hq : q a = true
      · simp [List.filter_cons, hq, hp, ih']
      · simp [List.filter_cons, hq, hp, ih']

theorem writesOf_pv {es : Execution} {w : Loc} : (protocolView es).writesOf w = es.writesOf w := by
  unfold Execution.writesOf
  simp only [protocolView]
  apply filter_filter_of
  intro x _ hx
  split at hx
  · rename_i w' c' rel rmw s hw
    simp [isAccess_of_wordWrite hw]
  · simp at hx

/-- A thread's last read-modify-write of a sense word is the same in the protocol view: read-modify-writes are no
data accesses. -/
theorem lastSenseRmw_pv {es : Execution} {e g : Event} :
    (protocolView es).LastSenseRmw e g ↔ es.LastSenseRmw e g := by
  constructor
  · rintro ⟨hg, ht, hi, hop, hall⟩
    refine ⟨(mem_pv.mp hg).1, ht, hi, hop, fun g' hg' ht' h1 h2 w c rel acq s n ret hop' => ?_⟩
    exact hall g' (mem_pv.mpr ⟨hg', by simp [hop', Op.isAccess]⟩) ht' h1 h2 w c rel acq s n ret hop'
  · rintro ⟨hg, ht, hi, ⟨w, c, rel, acq, s, n, ret, hop, hs⟩, hall⟩
    exact ⟨mem_pv.mpr ⟨hg, by simp [hop, Op.isAccess]⟩, ht, hi, ⟨w, c, rel, acq, s, n, ret, hop, hs⟩,
      fun g' hg' => hall g' (mem_pv.mp hg').1⟩

/-- The sense-reversing Counter's conditions read synchronization events and Counter word values only. -/
theorem senseFixed_view {es : Execution} : SenseFixed (protocolView es) ↔ SenseFixed es := by
  constructor
  · rintro ⟨hl, ht, hcn, hsum, hn, hk, hx, he⟩
    refine ⟨fun e w T c hg hs => hl e w T c (counterGive_pv.mpr hg) hs,
      fun e w T c hc hs => ht e w T c (hc.imp counterGive_pv.mpr counterRead_pv.mpr) hs,
      fun g w T c hg hs => ?_, fun g w T c hg hs => ?_,
      fun x w c hr => hn x w c (reset_pv.mpr hr), fun e w T r hr hs => ?_, fun e w T r hr hs => ?_,
      fun e w T c hg hs => ?_⟩
    · rcases hcn g w T c (counterGive_pv.mpr hg) hs with h | ⟨g', c', hg'⟩
      · exact .inl h
      · exact .inr ⟨g', c', counterGive_pv.mp hg'⟩
    · obtain ⟨e, r, hr⟩ := hsum g w T c (counterGive_pv.mpr hg) hs
      exact ⟨e, r, counterRead_pv.mp hr⟩
    · obtain ⟨g, c, hlr, hgv⟩ := hk e w T r (counterRead_pv.mpr hr) hs
      exact ⟨g, c, lastSenseRmw_pv.mp hlr, counterGive_pv.mp hgv⟩
    · rcases hx e w T r (counterRead_pv.mpr hr) hs with h | ⟨g, c, hg, hxhb⟩
      · exact .inl fun g T' c hg => h g T' c (counterGive_pv.mpr hg)
      · have hg' := counterGive_pv.mp hg
        exact .inr ⟨g, c, hg', (xhb_pv (CounterRead.not_access hr) (CounterGive.not_access hg') hr.1 hg'.1).mp hxhb⟩
    · have := he e w T c (counterGive_pv.mpr hg) hs
      rwa [writesOf_pv, valueAt_pv] at this
  · rintro ⟨hl, ht, hcn, hsum, hn, hk, hx, he⟩
    refine ⟨fun e w T c hg hs => hl e w T c (counterGive_pv.mp hg) hs,
      fun e w T c hc hs => ht e w T c (hc.imp counterGive_pv.mp counterRead_pv.mp) hs,
      fun g w T c hg hs => ?_, fun g w T c hg hs => ?_,
      fun x w c hr => hn x w c (reset_pv.mp hr), fun e w T r hr hs => ?_, fun e w T r hr hs => ?_,
      fun e w T c hg hs => ?_⟩
    · rcases hcn g w T c (counterGive_pv.mp hg) hs with h | ⟨g', c', hg'⟩
      · exact .inl h
      · exact .inr ⟨g', c', counterGive_pv.mpr hg'⟩
    · obtain ⟨e, r, hr⟩ := hsum g w T c (counterGive_pv.mp hg) hs
      exact ⟨e, r, counterRead_pv.mpr hr⟩
    · obtain ⟨g, c, hlr, hgv⟩ := hk e w T r (counterRead_pv.mp hr) hs
      exact ⟨g, c, lastSenseRmw_pv.mpr hlr, counterGive_pv.mpr hgv⟩
    · have hr' := counterRead_pv.mp hr
      rcases hx e w T r hr' hs with h | ⟨g, c, hg, hxhb⟩
      · exact .inl fun g T' c hg => h g T' c (counterGive_pv.mp hg)
      · exact .inr ⟨g, c, counterGive_pv.mpr hg,
          (xhb_pv (CounterRead.not_access hr') (CounterGive.not_access hg) hr'.1 hg.1).mpr hxhb⟩
    · have := he e w T c (counterGive_pv.mp hg) hs
      rwa [writesOf_pv, valueAt_pv]

/-- The publication Counter's conditions read synchronization events only. -/
theorem publicationFixed_view {es : Execution} : PublicationFixed (protocolView es) ↔ PublicationFixed es := by
  constructor
  · rintro ⟨hw, hn, hq⟩
    refine ⟨fun g g' w T T' c c' h1 h2 hp => hw g g' w T T' c c' (counterGive_pv.mpr h1) (counterGive_pv.mpr h2) hp,
      fun x w c hr => hn x w c (reset_pv.mpr hr), fun e w T r hr hp g T' c hg hlt => ?_⟩
    have := hq e w T r (counterRead_pv.mpr hr) hp g T' c (counterGive_pv.mpr hg) hlt
    exact (xhb_pv (CounterRead.not_access hr) (CounterGive.not_access hg) hr.1 hg.1).mp this
  · rintro ⟨hw, hn, hq⟩
    refine ⟨fun g g' w T T' c c' h1 h2 hp => hw g g' w T T' c c' (counterGive_pv.mp h1) (counterGive_pv.mp h2) hp,
      fun x w c hr => hn x w c (reset_pv.mp hr), fun e w T r hr hp g T' c hg hlt => ?_⟩
    have hr' := counterRead_pv.mp hr
    have hg' := counterGive_pv.mp hg
    exact (xhb_pv (CounterRead.not_access hr') (CounterGive.not_access hg') hr'.1 hg'.1).mpr
      (hq e w T r hr' hp g T' c hg' hlt)

end MkSpec
