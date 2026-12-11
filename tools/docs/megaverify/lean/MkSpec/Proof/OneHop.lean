import MkSpec.Spec.OneHop
import MkSpec.Proof.Clock

/-!
一手交接的规则够用：对得上账的执行（`OneHopWith`），跨线程的冲突都排好了序（`OneHopWith.orderly`），所以在任何时序下都无竞争
（`Guarantee.lean` 的 `correct_of_oneHop`）。

走法：字节 `l` 的第 `s` 份从一次持有交到下一次持有（`Next`），不分叉（`noFork`、`once`），都从开局那一份出发，所以拿过这一份的持有
排成一条线（`OneHopWith.line`）。两个冲突的访问总算在共同的一份头上（`OneHopWith.common`），所以在同一条线上。顺着线走：前一个访问赶上自己的收尾，
收尾一手一手往下传（`relay`，`OneHopWith.passed`），最后 HB 后一个的 take（`close`，`OneHopWith.reach`）；proxy fence 要么前一个
自己做了，也这样传过去，要么"欠着"的记号一手一手传到后一个（`OneHopWith.owed`），由它自己补。
-/

namespace MkSpec

theorem Relation.TransGen.head_cases {α : Sort _} {r : α → α → Prop} {a b : α} (h : Relation.TransGen r a b) :
    ∃ c, r a c ∧ (c = b ∨ Relation.TransGen r c b) := by
  induction h with
  | single h => exact ⟨_, h, .inl rfl⟩
  | tail _ hbc ih =>
    obtain ⟨c, hac, rfl | hcb⟩ := ih
    · exact ⟨_, hac, .inr (.single hbc)⟩
    · exact ⟨c, hac, .inr (hcb.tail hbc)⟩

/-- 每个点至多有一个后继：从同一点出发能到的两个点，一个能到另一个。 -/
theorem Relation.TransGen.line {α : Sort _} {r : α → α → Prop} (hf : ∀ a b c, r a b → r a c → b = c) {f a b : α}
    (ha : Relation.TransGen r f a) (hb : Relation.TransGen r f b) :
    a = b ∨ Relation.TransGen r a b ∨ Relation.TransGen r b a := by
  induction ha with
  | single h =>
    obtain ⟨c, hc, rfl | hcb⟩ := Relation.TransGen.head_cases hb
    · exact .inl (hf _ _ _ h hc)
    · exact .inr (.inl ((hf _ _ _ h hc) ▸ hcb))
  | tail _ hbc ih =>
    rcases ih with rfl | h | h
    · exact .inr (.inr (.single hbc))
    · obtain ⟨c, hc, rfl | hcb⟩ := Relation.TransGen.head_cases h
      · exact .inl (hf _ _ _ hbc hc)
      · exact .inr (.inl ((hf _ _ _ hbc hc) ▸ hcb))
    · exact .inr (.inr (h.tail hbc))

/-- 字节 `l` 的第 `s` 份从持有 `w` 交到了持有 `v`。 -/
def Ledger.Next (L : Ledger) (es : Execution) (l : Loc) (s : Nat) (w v : Hold) : Prop :=
  ∃ p t, L.Take es v p l t ∧ L.carries t l s ∧ L.Passes es w l s (L.src t l s)

section OneHop

variable {es : Execution} {R : Order} {L : Ledger}

theorem R_of_eq_or (htr : ∀ l a b c, R l a b → R l b c → R l a c) {l : Loc} {g y x : Event} (h : g = y ∨ R l g y)
    (hyx : R l y x) : R l g x := by
  rcases h with rfl | h
  · exact hyx
  · exact htr _ _ _ _ h hyx

theorem OneHopWith.src_unique (D : OneHopWith es R L) {w : Hold} {p p' : Perm} {l : Loc} {t t' : Event} {s : Nat}
    (ht : L.Take es w p l t) (ht' : L.Take es w p' l t') (hc : L.carries t l s) (hc' : L.carries t' l s) :
    L.src t l s = L.src t' l s :=
  (D .noFork w w p p' l t t' s ht ht' hc hc').mpr rfl

/-- 交出一份的持有，交出之前拿着它。 -/
theorem OneHopWith.holds (D : OneHopWith es R L) {w : Hold} {l : Loc} {s : Nat} {d : Source} (h : L.Passes es w l s d) :
    L.Holds es w l s :=
  let ⟨h', g, hg, hc, _⟩ := h
  let ⟨p, t, ht, htc, _⟩ := (D .held w h' l g hg).2 s hc
  ⟨p, t, ht, htc⟩

theorem OneHopWith.next_unique (D : OneHopWith es R L) {l : Loc} {s : Nat} (w v v' : Hold) (h : L.Next es l s w v)
    (h' : L.Next es l s w v') : v = v' := by
  obtain ⟨p, t, ht, hc, hp⟩ := h
  obtain ⟨p', t', ht', hc', hp'⟩ := h'
  exact (D .noFork v v' p p' l t t' s ht ht' hc hc').mp (D .once w l s _ _ hp hp')

/-- 一份的来处：开局，或者上家，而且上家有一个 give HB 这个 take。 -/
theorem OneHopWith.prev (D : OneHopWith es R L) {v : Hold} {p : Perm} {l : Loc} {u : Event} {s : Nat}
    (hu : L.Take es v p l u) (hc : L.carries u l s) : L.src u l s = .fresh ∨
      ∃ w h g, L.Give es w h l g ∧ L.carries g l s ∧ L.src u l s = es.dest w h ∧ R l g u := by
  obtain ⟨⟨-, -, h, owns, hop, -⟩, -⟩ := id hu
  cases hl : es.launchHandoff h with
  | false =>
    rcases D .fedLink v p l u h owns s hu hop hl hc with ⟨hs, -⟩ | ⟨hs, w, g, hg, hgc, hgu⟩
    · exact .inl hs
    · exact .inr ⟨w, h, g, hg, hgc, by simp [hs, Execution.dest, hl], hgu⟩
  | true =>
    rcases D .fedLaunch v p l u h owns s hu hop hl hc with hs | ⟨w, h', g, hs, hg, hgc, hl', -, hgu⟩
    · exact .inl hs
    · exact .inr ⟨w, h', g, hg, hgc, by simp [hs, Execution.dest, hl'], hgu⟩

/-- 拿着一份的持有都是从开局拿到它的那一次传下来的。 -/
theorem OneHopWith.root (D : OneHopWith es R L) {clk : Event → Nat}
    (hclk : ∀ l, ∀ x ∈ es.events, ∀ y, BeforeR es R l x y → clk x < clk y) {l : Loc} {s : Nat} :
    ∀ n v p u, clk u < n → L.Take es v p l u → L.carries u l s →
      ∃ f p0 t0, L.Take es f p0 l t0 ∧ L.carries t0 l s ∧ L.src t0 l s = .fresh ∧
        (f = v ∨ Relation.TransGen (L.Next es l s) f v) := by
  intro n
  induction n with
  | zero => intro v p u h; exact absurd h (Nat.not_lt_zero _)
  | succ n ih =>
    intro v p u hn hu hc
    rcases D.prev hu hc with hs | ⟨w, h, g, hg, hgc, hs, hgu⟩
    · exact ⟨v, p, u, hu, hc, hs, .inl rfl⟩
    · obtain ⟨q, t, ht, htc, htg⟩ := (D .held w h l g hg).2 s hgc
      have h1 := hclk l t ht.1.1 g htg
      have h2 := hclk l g hg.1.1 u (.inl hgu)
      have hnx : L.Next es l s w v := ⟨p, u, hu, hc, h, g, hg, hgc, hs⟩
      obtain ⟨f, p0, t0, ht0, hc0, hs0, hf⟩ := ih w q t (by omega) ht htc
      refine ⟨f, p0, t0, ht0, hc0, hs0, .inr ?_⟩
      rcases hf with rfl | hf
      · exact .single hnx
      · exact hf.tail hnx

/-- 拿过同一份的两次持有在一条线上。 -/
theorem OneHopWith.line (D : OneHopWith es R L) {clk : Event → Nat}
    (hclk : ∀ l, ∀ x ∈ es.events, ∀ y, BeforeR es R l x y → clk x < clk y) {l : Loc} {s : Nat} {w v : Hold}
    (hw : L.Holds es w l s) (hv : L.Holds es v l s) :
    w = v ∨ Relation.TransGen (L.Next es l s) w v ∨ Relation.TransGen (L.Next es l s) v w := by
  obtain ⟨p, t, ht, hc⟩ := hw
  obtain ⟨q, u, hu, hc'⟩ := hv
  obtain ⟨f, p0, t0, ht0, hc0, hs0, hf⟩ := D.root hclk _ w p t (Nat.lt_succ_self _) ht hc
  obtain ⟨f', p1, t1, ht1, hc1, hs1, hf'⟩ := D.root hclk _ v q u (Nat.lt_succ_self _) hu hc'
  obtain rfl : f = f' := (D .noFork f f' p0 p1 l t0 t1 s ht0 ht1 hc0 hc1).mp (hs0.trans hs1.symm)
  rcases hf with rfl | hf
  · exact hf'.imp id .inl
  · rcases hf' with rfl | hf'
    · exact .inr (.inr hf)
    · exact Relation.TransGen.line D.next_unique hf hf'

/-- 一手：赶上了 `w` 的收尾，`w` 交给 `v`，`v` 又交了出去，那么也赶上了 `v` 的收尾。 -/
theorem OneHopWith.step (D : OneHopWith es R L) (htr : ∀ l a b c, R l a b → R l b c → R l a c) {l : Loc} {s : Nat}
    {w v : Hold} {x : Event} {d : Source} (h : L.Next es l s w v) (hx : L.Closed R w l s x) (hd : L.Passes es v l s d) :
    L.Closed R v l s x := by
  obtain ⟨p, t, ht, htc, hp⟩ := h
  obtain ⟨c, hc, hxc⟩ := hx
  obtain ⟨c', hc', hcc⟩ := D .relay w v p l t s d c ht htc hp hd hc
  refine ⟨c', hc', ?_⟩
  rcases hxc with rfl | hxc
  · exact hcc
  · rcases hcc with rfl | hcc
    · exact .inr hxc
    · exact .inr (htr _ _ _ _ hxc hcc)

/-- 顺着线往下：赶上了 `w` 的收尾，也就赶上了后面每个交出这一份的持有的收尾。 -/
theorem OneHopWith.passed (D : OneHopWith es R L) (htr : ∀ l a b c, R l a b → R l b c → R l a c) {l : Loc} {s : Nat}
    {w v : Hold} (h : Relation.TransGen (L.Next es l s) w v) {x : Event} (hx : L.Closed R w l s x) :
    ∀ {d}, L.Passes es v l s d → L.Closed R v l s x := by
  induction h with
  | single hn => exact D.step htr hn hx
  | tail _ hn ih =>
    obtain ⟨p, t, ht, htc, hp⟩ := id hn
    exact D.step htr hn (ih hp)

/-- 顺着线往下：赶上了 `w` 的收尾，就 HB `v` 的每一个拿到这一份的 take。 -/
theorem OneHopWith.reach (D : OneHopWith es R L) (htr : ∀ l a b c, R l a b → R l b c → R l a c) {l : Loc} {s : Nat}
    {w v : Hold} (h : Relation.TransGen (L.Next es l s) w v) {x : Event} (hx : L.Closed R w l s x) {p : Perm} {u : Event}
    (hu : L.Take es v p l u) (huc : L.carries u l s) : R l x u := by
  have last : ∀ b, L.Next es l s b v → L.Closed R b l s x → R l x u := by
    rintro b ⟨q, t, ht, htc, hp⟩ ⟨c, hc, hxc⟩
    exact R_of_eq_or htr hxc (D .close b v p l u s c hu huc (D.src_unique ht hu htc huc ▸ hp) hc)
  cases h with
  | single hn => exact last w hn hx
  | tail hw hn =>
    obtain ⟨q, t, ht, htc, hp⟩ := id hn
    exact last _ hn (D.passed htr hw hx hp)

/-- 欠的 fence 顺着线传下去。 -/
theorem OneHopWith.owed (D : OneHopWith es R L) {l : Loc} {s : Nat} {w v : Hold} {κ : Kind}
    (h : Relation.TransGen (L.Next es l s) w v) (hd : ∀ d, L.Passes es w l s d → L.dirty d l κ) :
    ∀ p u, L.Take es v p l u → L.carries u l s → L.dirty (L.src u l s) l κ := by
  induction h with
  | single hn =>
    intro p u hu hc
    obtain ⟨q, t, ht, htc, hp⟩ := hn
    exact hd _ (D.src_unique ht hu htc hc ▸ hp)
  | tail _ hn ih =>
    intro p u hu hc
    obtain ⟨q, t, ht, htc, hp⟩ := hn
    have hp' := D.src_unique ht hu htc hc ▸ hp
    obtain ⟨p', u', hu', hc'⟩ := D.holds hp'
    exact D .fenceOn _ p' l u' s κ _ hu' hc' (ih p' u' hu' hc') hp'

/-- 线上一前一后的两次持有，前一个的访问（算在这一份头上）排在后一个的访问前面，需要的 proxy fence 也在中间。 -/
theorem OneHopWith.ordered (D : OneHopWith es R L) (htr : ∀ l a b c, R l a b → R l b c → R l a c) {l : Loc} {s : Nat}
    {w v : Hold} (h : Relation.TransGen (L.Next es l s) w v) {m m' : Use} {a b : Event} (ha : L.Access es w m l a)
    (hon : L.On m l a s) (hb : L.Access es v m' l b) {p : Perm} {u : Event} (hu : L.Take es v p l u)
    (hc : L.carries u l s) (hub : BeforeR es R l u b) : OrderedR es R l a b := by
  obtain ⟨v1, ⟨q, t, ht, htc, hp⟩, -⟩ := Relation.TransGen.head_cases h
  have hau : R l a u := D.reach htr h (D .released w m l a s _ ha hon hp).2 hu hc
  refine ⟨BeforeR.of_left htr hau hub, fun k hk hn => ?_⟩
  rcases D .fenceOut w m l a s _ k ha hon hp hk with ⟨f, hf, -, hff, haf, -, hfc⟩ | hdirty
  · exact ⟨f, hf, hff, .inl haf, BeforeR.of_left htr (D.reach htr h hfc hu hc) hub⟩
  · have hdu := D.owed h (fun d hd => D .once w l s d _ hd hp ▸ hdirty) p u hu hc
    obtain ⟨q', u', hu', hc', f, hf, -, hff, huf, hfb⟩ := D .fenceIn v m' l b k p u s hb hn hu hc hdu
    exact ⟨f, hf, hff, .inl (htr _ _ _ _ (D.reach htr h (D .released w m l a s _ ha hon hp).2 hu' hc') huf), hfb⟩

theorem BeforeR.of_eq_or (htr : ∀ l a b c, R l a b → R l b c → R l a c) {l : Loc} {t' t a : Event}
    (h : t' = t ∨ R l t' t) (hta : BeforeR es R l t a) : BeforeR es R l t' a := by
  rcases h with rfl | h
  · exact hta
  · exact BeforeR.of_left htr h hta

/-- 一次访问要一起拿着的份，它都算在上面，在访问之前也都拿到了。 -/
theorem OneHopWith.mates (D : OneHopWith es R L) (htr : ∀ l a b c, R l a b → R l b c → R l a c) {w : Hold} {m : Use}
    {l : Loc} {a : Event} (ha : L.Access es w m l a) : ∃ s < L.count l, ∀ s' < L.count l, L.Mate l s s' m →
      L.On m l a s' ∧ ∃ p t, L.Take es w p l t ∧ L.carries t l s' ∧ BeforeR es R l t a := by
  obtain ⟨p, t, s, hpm, ht, hts, has, hta, hall⟩ := D .covered w m l a ha
  refine ⟨s, (D .someShare w p l t ht).2 s hts, fun s' hs' hm => ⟨.inr ⟨s, has, hm⟩, ?_⟩⟩
  rcases hall with hp | hall
  · obtain ⟨p', t', ht', hc, htt⟩ := D .whole w p m l t s s' ht hp hpm hts hs' hm
    exact ⟨p', t', ht', hc, .of_eq_or htr htt hta⟩
  · exact hall s' hs' hm

/-- 一列和一行总有一格相交。 -/
theorem Ledger.cross {l : Loc} {s : Nat} (hs : s < L.count l) (s' : Nat) :
    ∃ c < L.count l, L.Mate l s c .read ∧ L.Mate l s' c .atomic := by
  have hA : 0 < L.adders l := by
    rcases Nat.eq_zero_or_pos (L.adders l) with h | h
    · simp [Ledger.count, h] at hs
    · exact h
  have hm := Nat.mod_lt s' hA
  have hq : s / L.adders l < L.shares l := (Nat.div_lt_iff_lt_mul hA).mpr hs
  refine ⟨L.adders l * (s / L.adders l) + s' % L.adders l, ?_, ?_, ?_⟩
  · calc _ < L.adders l * (s / L.adders l) + L.adders l := by omega
      _ = L.adders l * (s / L.adders l + 1) := (Nat.mul_succ ..).symm
      _ ≤ L.adders l * L.shares l := Nat.mul_le_mul_left _ hq
      _ = L.count l := Nat.mul_comm ..
  · simp only [Ledger.Mate, Nat.mul_add_div hA, Nat.div_eq_of_lt hm, Nat.add_zero]
  · simp only [Ledger.Mate, Nat.mul_add_mod, Nat.mod_mod]

/-- 不都是读的两件事，要一起拿着的份里总有共同的一份（都是原子操作的话，表要只有一行）。 -/
theorem Ledger.meet {l : Loc} {s s' : Nat} {ma mb : Use} (hs : s < L.count l) (hs' : s' < L.count l)
    (hr : ¬(ma = .read ∧ mb = .read)) (hat : ma = .atomic → mb = .atomic → L.adders l = 1) :
    ∃ c < L.count l, L.Mate l s c ma ∧ L.Mate l s' c mb := by
  obtain ⟨c, hc, h1, h2⟩ := L.cross hs s'
  obtain ⟨d, hd, h3, h4⟩ := L.cross hs' s
  cases ma <;> cases mb
  case read.read => exact absurd ⟨rfl, rfl⟩ hr
  case read.atomic => exact ⟨c, hc, h1, h2⟩
  case atomic.read => exact ⟨d, hd, h4, h3⟩
  case atomic.atomic => exact ⟨s, hs, rfl, by simp [Ledger.Mate, hat rfl rfl, Nat.mod_one]⟩
  all_goals first
    | exact ⟨s, hs, by simp [Ledger.Mate], trivial⟩
    | exact ⟨s', hs', trivial, by simp [Ledger.Mate]⟩

/-- 两个冲突的访问，算在共同的一份头上，都在访问之前拿到了这一份。 -/
theorem OneHopWith.common (D : OneHopWith es R L) (htr : ∀ l a b c, R l a b → R l b c → R l a c) {w v : Hold}
    {ma mb : Use} {l : Loc} {a b : Event} (ha : L.Access es w ma l a) (hb : L.Access es v mb l b)
    (hr : ¬(ma = .read ∧ mb = .read)) (hat : ma = .atomic → mb = .atomic → L.adders l = 1) :
    ∃ s, L.On ma l a s ∧ L.On mb l b s ∧ (∃ p t, L.Take es w p l t ∧ L.carries t l s ∧ BeforeR es R l t a) ∧
      ∃ q u, L.Take es v q l u ∧ L.carries u l s ∧ BeforeR es R l u b := by
  obtain ⟨s, hs, hall⟩ := D.mates htr ha
  obtain ⟨s', hs', hall'⟩ := D.mates htr hb
  obtain ⟨c, hc, hm, hm'⟩ := L.meet hs hs' hr hat
  obtain ⟨hon, ht⟩ := hall c hc hm
  obtain ⟨hon', hu⟩ := hall' c hc hm'
  exact ⟨c, hon, hon', ht, hu⟩

/-- 事件对 `l` 做的事，从它读写哪些字节看出来。 -/
theorem Op.use_of_touch {o : Op} {l : Loc} (h : l ∈ o.reads ∨ l ∈ o.writes) : ∃ m locs, o.use = some (m, locs) ∧ l ∈ locs := by
  cases o with
  | access m ls => cases m <;> exact ⟨_, _, rfl, by simpa [Op.reads, Op.writes] using h⟩
  | _ => first
    | exact ⟨_, _, rfl, by simpa [Op.reads, Op.writes] using h⟩
    | simp [Op.reads, Op.writes] at h

@[simp] theorem Mode.use_eq_read {m : Mode} : m.use = .read ↔ m = .read := by cases m <;> simp [Mode.use]
@[simp] theorem Mode.use_eq_write {m : Mode} : m.use = .write ↔ m = .write := by cases m <;> simp [Mode.use]
@[simp] theorem Mode.use_ne_atomic {m : Mode} : m.use ≠ .atomic := by cases m <;> simp [Mode.use]

theorem Op.not_writes_of_read {o : Op} {l : Loc} {locs : List Loc} (h : o.use = some (.read, locs)) : l ∉ o.writes := by
  cases o with
  | access m ls => cases m <;> simp_all [Op.use, Op.writes]
  | _ => simp_all [Op.use, Op.writes]

theorem Op.wordLocs_of_atomic {o : Op} {locs : List Loc} (h : o.use = some (.atomic, locs)) : o.wordLocs = locs := by
  cases o with
  | access m ls => cases m <;> simp_all [Op.use]
  | _ => simp_all [Op.use, Op.wordLocs]

theorem AccessOf.useOf {i : Inst} {m : Mode} {l : Loc} {a : Event} (h : AccessOf es i m l a)
    (hw : wordAt es.words l = none) : UseOf es i m.use l a :=
  let ⟨he, hi, ls, hop, hl⟩ := h
  ⟨he, hi, ls, by rw [hop]; rfl, hl, hw⟩

/-- 实例里的原子操作（strong load、strong store 也是）都在已声明的同步字上：那么实例碰到数据的都是普通访问。 -/
def StrongOnWords (es : Execution) : Prop := ∀ a ∈ es.events, a.inst ≠ none → ∀ l ∈ a.op.wordLocs, (wordAt es.words l).isSome

theorem UseOf.accessOf (hs : StrongOnWords es) {i : Inst} {m : Use} {l : Loc} {a : Event} (h : UseOf es i m l a) :
    ∃ m' : Mode, m = m'.use ∧ AccessOf es i m' l a := by
  obtain ⟨he, hi, ls, hu, hl, hw⟩ := h
  have word : l ∈ a.op.wordLocs → False := fun hwl => by
    have := hs a he (by simp [hi]) l hwl
    rw [hw] at this
    exact Bool.noConfusion this
  cases hop : a.op with
  | access m' ls' =>
    rw [hop] at hu
    cases hu
    exact ⟨m', rfl, he, hi, ls, hop, hl⟩
  | _ =>
    rw [hop] at hu word
    first
      | exact (word (by cases hu; exact hl)).elim
      | cases hu

/-- 没有数据上的原子操作：规则 1 就是"访问之前有一个权限够的 take，算在它拿到的某一份头上"。 -/
theorem Rule.covered_of_data (hs : StrongOnWords es)
    (h : ∀ w (m : Mode) l a, AccessOf es w.1 m l a → L.turn a l = w.2 →
      ∃ p t s, p.allows m ∧ L.Take es w p l t ∧ L.carries t l s ∧ L.carries a l s ∧ BeforeR es R l t a) :
    Rule.covered.Holds es R L := by
  rintro w m l a ⟨ha, hk⟩
  obtain ⟨m', rfl, ha'⟩ := ha.accessOf hs
  obtain ⟨p, t, s, hp, ht, hts, has, hta⟩ := h w m' l a ha' hk
  cases p with
  | write => exact ⟨.write, t, s, trivial, ht, hts, has, hta, .inl (by decide)⟩
  | read => exact ⟨.read, t, s, by obtain rfl : m' = .read := hp; rfl, ht, hts, has, hta, .inl (by decide)⟩
  | _ => exact hp.elim

/-- 没有 ADD，每个字节的表只有一行：规则 6 就是"W 要拿齐所有的份"。 -/
theorem Rule.whole_of_data (hA : ∀ l, L.adders l = 1) (hn : ∀ i p l t, TakeOf es i p l t → p ≠ .add)
    (h : ∀ w l t, L.Take es w .write l t → ∀ s < L.count l,
      ∃ p t', L.Take es w p l t' ∧ L.carries t' l s ∧ (t' = t ∨ R l t' t)) : Rule.whole.Holds es R L := by
  intro w p m l t s s' ht hp hm hs hs' hmate
  cases p with
  | write => exact h w l t ht s' hs'
  | read =>
    obtain rfl : m = .read := hm
    obtain rfl : s = s' := by simpa [Ledger.Mate, hA l] using hmate
    exact ⟨.read, t, ht, hs, .inl rfl⟩
  | add => exact absurd rfl (hn _ _ _ _ ht.1)
  | append => exact absurd rfl hp

/-- 没有 ADD、APPEND，也没有数据上的原子操作的执行，只要对上原来的规则（规则 17 就是 `StrongOnWords`）。 -/
theorem OneHopWith.of_data (hA : ∀ l, L.adders l = 1) (hs : StrongOnWords es)
    (hn : ∀ i p l t, TakeOf es i p l t → p ≠ .add)
    (covered : ∀ w (m : Mode) l a, AccessOf es w.1 m l a → L.turn a l = w.2 →
      ∃ p t s, p.allows m ∧ L.Take es w p l t ∧ L.carries t l s ∧ L.carries a l s ∧ BeforeR es R l t a)
    (whole : ∀ w l t, L.Take es w .write l t → ∀ s < L.count l,
      ∃ p t', L.Take es w p l t' ∧ L.carries t' l s ∧ (t' = t ∨ R l t' t))
    (rest : ∀ r : Rule, r ≠ .covered → r ≠ .whole → r ≠ .atomics → r.Holds es R L) : OneHopWith es R L := fun r => by
  by_cases h1 : r = .covered
  · exact h1 ▸ Rule.covered_of_data hs covered
  by_cases h2 : r = .whole
  · exact h2 ▸ Rule.whole_of_data hA hn whole
  by_cases h3 : r = .atomics
  · exact h3 ▸ fun _ l _ _ => .inl (hA l)
  · exact rest r h1 h2 h3

/-- 不能同时拿着的权限（都不是 APPEND，不都是 R，也不都是 ADD；字节只有一行时，ADD 也只能一个人拿）：两次持有都拿过的话，是同一次持有，
或者一个交出来、一手一手传到了另一个。 -/
theorem OneHopWith.exclusive (D : OneHopWith es R L) {clk : Event → Nat}
    (hclk : ∀ l, ∀ x ∈ es.events, ∀ y, BeforeR es R l x y → clk x < clk y) {w v : Hold} {p q : Perm} {l : Loc}
    {t u : Event} (ht : L.Take es w p l t) (hu : L.Take es v q l u) (hp : p ≠ .append) (hq : q ≠ .append)
    (hr : ¬(p = .read ∧ q = .read)) (ha : p = .add → q = .add → L.adders l = 1) :
    ∃ s, w = v ∨ Relation.TransGen (L.Next es l s) w v ∨ Relation.TransGen (L.Next es l s) v w := by
  have use : ∀ p : Perm, p ≠ .append → ∃ m, p.permits m ∧ (m = .read → p = .read) ∧ (m = .atomic → p = .add) := by
    intro p hp
    cases p with
    | read => exact ⟨.read, rfl, fun _ => rfl, nofun⟩
    | write => exact ⟨.write, trivial, nofun, nofun⟩
    | add => exact ⟨.atomic, rfl, nofun, fun _ => rfl⟩
    | append => exact absurd rfl hp
  have hold : ∀ {w p t}, L.Take es w p l t → p ≠ .append → ∀ {m}, p.permits m → ∃ s < L.count l,
      ∀ c < L.count l, L.Mate l s c m → L.Holds es w l c := by
    intro w p t ht hp m hm
    obtain ⟨hne, hlt⟩ := D .someShare w p l t ht
    obtain ⟨s, hs⟩ := hne.resolve_right hp
    exact ⟨s, hlt s hs, fun c hc hmate =>
      let ⟨q, t', ht', hc', _⟩ := D .whole w p m l t s c ht hp hm hs hc hmate
      ⟨q, t', ht', hc'⟩⟩
  obtain ⟨m, hm, hmr, hma⟩ := use p hp
  obtain ⟨m', hm', hmr', hma'⟩ := use q hq
  obtain ⟨s, hs, hall⟩ := hold ht hp hm
  obtain ⟨s', hs', hall'⟩ := hold hu hq hm'
  obtain ⟨c, hc, h1, h2⟩ := L.meet hs hs' (fun ⟨h, h'⟩ => hr ⟨hmr h, hmr' h'⟩) fun h h' => ha (hma h) (hma' h')
  exact ⟨c, D.line hclk (hall c hc h1) (hall' c hc h2)⟩

/-- 两个实例的冲突访问排好了序。 -/
theorem OneHopWith.inst_ordered (D : OneHopWith es R L) (htr : ∀ l a b c, R l a b → R l b c → R l a c)
    {clk : Event → Nat} (hclk : ∀ l, ∀ x ∈ es.events, ∀ y, BeforeR es R l x y → clk x < clk y) {i j : Inst} (hij : i ≠ j)
    {ma mb : Use} {l : Loc} {a b : Event} (ha : UseOf es i ma l a) (hb : UseOf es j mb l b)
    (hc : ConflictAt es a b l) : OrderedR es R l a b ∨ OrderedR es R l b a := by
  have ha' : L.Access es (i, L.turn a l) ma l a := ⟨ha, rfl⟩
  have hb' : L.Access es (j, L.turn b l) mb l b := ⟨hb, rfl⟩
  have hr : ¬(ma = .read ∧ mb = .read) := by
    rintro ⟨rfl, rfl⟩
    obtain ⟨-, -, la, hua, -⟩ := ha
    obtain ⟨-, -, lb, hub, -⟩ := hb
    exact hc.writes.elim (Op.not_writes_of_read hua) (Op.not_writes_of_read hub)
  have hat : ma = .atomic → mb = .atomic → L.adders l = 1 := by
    rintro rfl rfl
    rcases D .atomics _ l a ha' with h | ⟨hsa, hA⟩
    · exact h
    rcases D .atomics _ l b hb' with h | ⟨hsb, hB⟩
    · exact h
    exact absurd ⟨.gpu, .gpu, hsa, hsb, ⟨trivial, trivial⟩, congrArg Prod.snd (hA.symm.trans hB)⟩ hc.1
  obtain ⟨s, hona, honb, ⟨p, t, ht, hc, hta⟩, q, u, hu, hc', hub⟩ := D.common htr ha' hb' hr hat
  rcases D.line hclk ⟨p, t, ht, hc⟩ ⟨q, u, hu, hc'⟩ with h | h | h
  · exact absurd (congrArg Prod.fst h) hij
  · exact .inl (D.ordered htr h ha' hona hb' hu hc' hub)
  · exact .inr (D.ordered htr h hb' honb ha' ht hc hta)

/-- task 之外的事件和实例的访问冲突，只能是 TMEM 的释放，排在那个访问后面。 -/
theorem OneHopWith.residual_ordered (D : OneHopWith es R L) (htr : ∀ l a b c, R l a b → R l b c → R l a c)
    {clk : Event → Nat} (hclk : ∀ l, ∀ x ∈ es.events, ∀ y, BeforeR es R l x y → clk x < clk y) {a b : Event} {l : Loc}
    {j : Inst} (ha : a ∈ es.events) (hai : a.inst = none) {mb : Use} (hb : UseOf es j mb l b)
    (hc : ConflictAt es a b l) : OrderedR es R l b a := by
  have hb' : L.Access es (j, L.turn b l) mb l b := ⟨hb, rfl⟩
  obtain ⟨q, tb, s, hqb, htb, hs, hbs, -⟩ := D .covered _ _ _ _ hb'
  have hon : L.On mb l b s := .inr ⟨s, hbs, by cases mb <;> simp [Ledger.Mate]⟩
  rcases D .residual a ha hai l hc.touches.1 _ q tb htb with ⟨haw, rfl⟩ | ⟨htm, -, hall⟩
  · exfalso
    obtain rfl : mb = .read := hqb
    obtain ⟨-, -, lb, hub, -⟩ := hb
    exact hc.writes.elim haw (Op.not_writes_of_read hub)
  refine ⟨.inl ?_, fun _ _ hn => absurd htm hn.1⟩
  obtain ⟨w', d, hp, hlast, hcl⟩ := hall s hs
  have done : L.Closed R w' l s b → R l b a := fun ⟨c, hc, hbc⟩ => R_of_eq_or htr hbc (hcl c hc)
  rcases D.line hclk ⟨q, tb, htb, hs⟩ (D.holds hp) with rfl | h | h
  · exact done (D .released _ mb l b s d hb' hon hp).2
  · obtain ⟨v1, ⟨q', t, ht, htc, hp'⟩, -⟩ := Relation.TransGen.head_cases h
    exact done (D.passed htr h (D .released _ mb l b s _ hb' hon hp').2 hp)
  · obtain ⟨v1, ⟨q', t, ht, htc, hp'⟩, -⟩ := Relation.TransGen.head_cases h
    exact absurd (D .once w' l s _ _ hp' hp) (hlast v1 q' t ht htc)

/-- 跨线程的冲突都排好了序。 -/
theorem OneHopWith.conflicts (D : OneHopWith es R L) (htr : ∀ l a b c, R l a b → R l b c → R l a c)
    {clk : Event → Nat} (hclk : ∀ l, ∀ x ∈ es.events, ∀ y, BeforeR es R l x y → clk x < clk y) :
    ∀ a ∈ es.events, ∀ b ∈ es.events, a.thread ≠ b.thread → ∀ l, ConflictAt es a b l →
      OrderedR es R l a b ∨ OrderedR es R l b a := by
  intro a ha b hb hne l hc
  by_cases hab : a.inst = b.inst
  · rcases D .instRaceFree a ha b hb hab hne l hc with h | h
    · exact .inl h.toR
    · exact .inr h.toR
  cases hw : wordAt es.words l with
  | some p =>
    -- 已声明的同步字：只有原子操作碰它（`wordsApart`），任意两个都道义上强（`wordsGpu`），不冲突。
    have onWord : ∀ x ∈ es.events, (l ∈ x.op.reads ∨ l ∈ x.op.writes) →
        x.op.wordScope = some .gpu ∧ x.op.wordLocs = List.range' p.1 p.2 := by
      intro x hx hl
      refine D .wordsGpu x hx l ?_ p hw
      cases hop : x.op with
      | access m ls =>
        have h := D .wordsApart x hx m ls hop l
        rw [hw] at h
        cases m <;> simp_all [Op.reads, Op.writes]
      | _ => simp_all [Op.reads, Op.writes, Op.wordLocs]
    obtain ⟨hsa, hfa⟩ := onWord a ha hc.touches.1
    obtain ⟨hsb, hfb⟩ := onWord b hb hc.touches.2
    exact absurd ⟨.gpu, .gpu, hsa, hsb, ⟨trivial, trivial⟩, hfa.trans hfb.symm⟩ hc.1
  | none =>
    have use : ∀ x ∈ es.events, ∀ i, x.inst = some i → (l ∈ x.op.reads ∨ l ∈ x.op.writes) → ∃ m, UseOf es i m l x :=
      fun x hx i hi hl => let ⟨m, locs, hu, hm⟩ := Op.use_of_touch hl; ⟨m, hx, hi, locs, hu, hm, hw⟩
    cases hi : a.inst with
    | none =>
      cases hj : b.inst with
      | none => exact absurd (hi.trans hj.symm) hab
      | some j =>
        obtain ⟨mb, hub⟩ := use b hb j hj hc.touches.2
        exact .inr (D.residual_ordered htr hclk ha hi hub hc)
    | some i =>
      obtain ⟨ma, hua⟩ := use a ha i hi hc.touches.1
      cases hj : b.inst with
      | none => exact .inl (D.residual_ordered htr hclk hb hj hua hc.symm')
      | some j =>
        obtain ⟨mb, hub⟩ := use b hb j hj hc.touches.2
        exact D.inst_ordered htr hclk (fun h => hab (by rw [hi, hj, h])) hua hub hc

/-- 主定理：对得上账，任何时序下冲突都排好序。`R` 可以是 `PHB` 里任何可传递的序，所以 checker 少算一些 HB 也不会漏报。 -/
theorem OneHopWith.orderly (wf : IsExecution es) {τ : Event → Nat} (hT : Timed es τ) (hp : ProtocolOK es)
    (htr : ∀ l a b c, R l a b → R l b c → R l a c) (hsub : ∀ l a b, R l a b → PHB es l a b) (D : OneHopWith es R L) :
    Orderly es := by
  obtain ⟨clk, hclk⟩ := exists_clock hT wf hp
  exact ⟨fun a ha b hb hne l hc =>
    (D.conflicts htr (fun l x hx y h => hclk l x hx y (h.toP hsub)) a ha b hb hne l hc).imp (·.toP hsub) (·.toP hsub),
    D .wordsApart, D .wordsGpu⟩

end OneHop

end MkSpec
