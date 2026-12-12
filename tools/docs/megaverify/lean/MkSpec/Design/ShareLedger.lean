import MkSpec.Proof.OneHop

/-!
The checker's run-time share ledger, at the level of the information it decides on (`inter.rs`, `intra/`). Where it
differs from the rules: `README.md`, "What the ledger does not check".

The checker runs a kernel once in the engine and records as it goes:

- for every byte, how many shares of permission it has, and for each share who holds it, which handoff it was given
  to, or which threads returned it to the launch (`Cell`);
- every instance's own accesses, to check "take before access" (C1) and "give after the accesses complete" (C3).

Here a byte's account is a small machine: each take or give is one step (`Cell.step`), and a step that cannot be made
is a rejection. It differs from the spec's ledger (`Ledger`): in the spec every share has a fixed identity and the
number of shares is fixed at the start; in the checker the number of shares changes as it runs (a second reader
taking from the same handoff gets one more share).

Main theorem `Accepts.oneHop`: if the checker accepts (`Accepts`) and the conditions it does not check, or checks more
loosely (`Unchecked`), hold, then every rule holds.

Not modeled: the ADD and APPEND permissions, and atomics an instance applies to data (not to declared synchronization
words, `Accepts.words`); a take that names the same byte twice. When an instance takes R of the same byte from two
places one after the other, the checker records two shares to be given twice; here they are two holds.
-/

namespace MkSpec.Shares

/-- Where a take takes from and a give gives to: a handoff of a link, or the launch (with the executing threads). -/
inductive Port where
  | link (h : Handoff)
  | launch (ts : List Thread)
  deriving DecidableEq, Repr

/-- Whether a take from `d` reaches a share given to `c`, and which threads get it: the same handoff; for the launch,
the taking threads that returned it themselves. -/
def Port.meet : Port → Port → Option Port
  | .link h, .link h' => if h = h' then some (.link h') else none
  | .launch us, .launch ts => if (ts.filter us.contains).isEmpty then none else some (.launch (ts.filter us.contains))
  | _, _ => none

/-- One hop of a share: from whom (`none`: held from the start), through where, to whom. -/
structure Hop where
  giver : Option Hold
  via : Port
  hold : Hold
  deriving DecidableEq, Repr

/-- A share of permission. -/
structure Share where
  /-- The last hold that took it; `none`: nobody has taken it yet (given by an init give outside the tasks). -/
  last : Option Hold
  /-- Where it is; `none`: still held by `last`. -/
  place : Option Port
  /-- The paths it took, latest hop first (one per share merged into it). For the proof only: the ledger does not
  read them to decide. -/
  paths : List (List Hop)
  deriving DecidableEq, Repr

/-- The account of one byte. -/
structure Cell where
  /-- Whether the shares out now are R or W. -/
  mode : Perm
  /-- The launch can still issue R: never written, never given by an init give. -/
  root : Bool
  /-- All the shares. -/
  live : List Share
  /-- The R shares taken since the account entered its current `mode` (vouchers): a later reader takes another share
  on one. -/
  vouchers : List Share
  /-- The link handoffs someone has taken from. -/
  taken : List Handoff
  /-- The holds that took this byte. -/
  seen : List Hold
  deriving DecidableEq, Repr

/-- One step of the account. A take is a group of one instance's threads taking together; so is a give. -/
inductive Move where
  | take (w : Hold) (p : Perm) (d : Port)
  | give (w : Hold) (d : Port)
  deriving DecidableEq, Repr

/-- Which threads of a take from `d` reach this share. -/
def Share.reach (d : Port) (x : Share) : Option Port := x.place.bind (·.meet d)

/-- Every thread of a take from `d` reaches this share. -/
def Share.isFor (d : Port) (x : Share) : Bool := x.reach d == some d

def Share.heldBy (w : Hold) (x : Share) : Bool := x.last == some w && x.place.isNone

/-- A share the launch issues itself. -/
def launchShare : Share := ⟨none, none, [[]]⟩

def Port.isLaunch : Port → Bool
  | .launch _ => true
  | .link _ => false

def Port.note : Port → List Handoff → List Handoff
  | .link h, hs => h :: hs
  | .launch _, hs => hs

/-- The paths of `x` once `w` takes it: one more hop; unchanged if `w` already held it. -/
def Share.on (w : Hold) (d : Port) (x : Share) : List (List Hop) :=
  if x.heldBy w then x.paths else x.paths.map (⟨x.last, (x.reach d).getD d, w⟩ :: ·)

/-- Take every share of `xs` and merge them into one. -/
def gather (w : Hold) (d : Port) (xs : List Share) : Share := ⟨some w, none, xs.flatMap (·.on w d)⟩

/-- Whether this take needs no give: from the launch, R always and W only on bytes nobody touched; from a link, R of
bytes someone took from the launch and nobody ever wrote, with no give on this handoff, which the checker admits too
(rule 7 does not). -/
def Cell.free (c : Cell) (p : Perm) (d : Port) : Bool :=
  match d with
  | .launch _ => p == .read || c.seen.isEmpty
  | .link _ => p == .read && !c.seen.isEmpty && !(c.live ++ c.vouchers).any (·.isFor d)

def Cell.fresh (c : Cell) (p : Perm) (d : Port) : List Share :=
  if c.root = true ∧ c.free p d = true then [launchShare] else []

/-- Already holding an R share, taking W from a link. -/
def Cell.upgrade (c : Cell) (w : Hold) (p : Perm) (d : Port) : Bool :=
  p == .write && c.mode == .read && !d.isLaunch && c.live.any (·.heldBy w) && c.live.any (·.isFor d)

/-- Take (`launcher_take`, `occurrence_take`).

- All R: if every thread of the take reaches some share, or such a voucher, or the launch can still issue, one more
  share is issued; every share reached is collected and merged into one.
- Otherwise (a W is wanted, or R and W switch): every thread of the take must reach every share. A W take from a link
  also counts the R the instance holds (`upgrade`). -/
def Cell.take (c : Cell) (w : Hold) (p : Perm) (d : Port) : Option Cell :=
  if c.mode = .read ∧ p = .read then
    let xs := c.fresh p d ++ c.live.filter (fun x => (x.reach d).isSome) ++ c.vouchers.filter (·.isFor d)
    if w ∉ c.seen ∧ ∃ x ∈ xs, x = launchShare ∨ x.isFor d = true then
      some { c with live := gather w d xs :: c.live.filter (fun x => (x.reach d).isNone)
                    vouchers := c.live.filter (fun x => (x.reach d).isSome) ++ c.vouchers
                    taken := d.note c.taken, seen := w :: c.seen }
    else none
  else
    let xs := c.fresh p d ++ c.live
    if (w ∈ c.seen → c.upgrade w p d = true) ∧ xs ≠ [] ∧ ∀ x ∈ c.live, x.isFor d = true ∨ (w ∈ c.seen ∧ x.heldBy w = true) then
      some { mode := p, root := false, live := [gather w d xs], vouchers := if p = .read then c.live else []
             taken := d.note c.taken, seen := w :: c.seen }
    else none

def Port.closed : Port → List Handoff → Bool
  | .link h, hs => hs.contains h
  | .launch _, _ => false

/-- Give: held, and nobody has taken from that handoff yet. -/
def Cell.give (c : Cell) (w : Hold) (d : Port) : Option Cell :=
  if c.live.any (·.heldBy w) && !d.closed c.taken then
    some { c with live := c.live.map fun x => if x.heldBy w then { x with place := some d } else x }
  else none

def Cell.step (c : Cell) : Move → Option Cell
  | .take w p d => c.take w p d
  | .give w d => c.give w d

def replay (c : Cell) : List Move → Option Cell
  | [] => some c
  | m :: ms => (c.step m).bind (replay · ms)

/-- The start: a byte without an init give can be issued by the launch; one with init gives has one share each. -/
def start (es : Execution) (l : Loc) : Cell :=
  let xs := es.initGives.filterMap fun (h, owns) =>
    if owns.any (·.2 == l) then some (⟨none, some (.link h), [[]]⟩ : Share) else none
  { mode := if es.initGives.any (fun (_, owns) => owns.any (· == (.write, l))) then .write else .read
    root := xs.isEmpty, live := xs, vouchers := [], taken := [], seen := [] }

/-! ### Facts every step of the ledger preserves -/

/-- Every hop of a path is taken from the hold of the hop before it. -/
def Linked : List Hop → Prop
  | [] => True
  | hop :: pa => hop.giver = pa.head?.map (·.hold) ∧ Linked pa

/-- After `ms`, a take from `d` reaches through `via`: held from the start, or given by `u`. -/
def Supplied (ms : List Move) (d via : Port) : Option Hold → Prop
  | none => via = d
  | some u => ∃ d', .give u d' ∈ ms ∧ d'.meet d = some via

/-- The ledger has this hop: the take happened, and the hold before it gave to where the take reaches. -/
def Fed (ms : List Move) (hop : Hop) : Prop :=
  ∃ pre p d post, ms = pre ++ .take hop.hold p d :: post ∧ Supplied pre d hop.via hop.giver

theorem Fed.mono {ms : List Move} {hop : Hop} (h : Fed ms hop) (ms' : List Move) :
    Fed (ms ++ ms') hop := by
  obtain ⟨pre, p, d, post, rfl, h⟩ := h
  exact ⟨pre, p, d, post ++ ms', by simp, h⟩

/-- A path is valid. -/
structure GoodPath (ms : List Move) (c : Cell) (pa : List Hop) : Prop where
  linked : Linked pa
  holds : (pa.map (·.hold)).Nodup
  links : pa.Pairwise fun a b => ∀ h, a.via = .link h → b.via ≠ .link h
  seen : ∀ hop ∈ pa, hop.hold ∈ c.seen
  fed : ∀ hop ∈ pa, Fed ms hop
  taken : ∀ hop ∈ pa, ∀ h, hop.via = .link h → h ∈ c.taken

structure GoodShare (es : Execution) (l : Loc) (ms : List Move) (c : Cell) (x : Share) : Prop where
  some_path : x.paths ≠ []
  path : ∀ pa ∈ x.paths, x.last = pa.head?.map (·.hold) ∧ GoodPath ms c pa
  given : ∀ d w, x.place = some d → x.last = some w → .give w d ∈ ms
  init : ∀ d, x.place = some d → x.last = none → ∃ h, d = .link h ∧ es.InitGive h l
  open_ : ∀ h, x.place = some (.link h) → ∀ pa ∈ x.paths, ∀ hop ∈ pa, hop.via ≠ .link h
  /-- Every hold a path passes gave the share on. -/
  passed : ∀ pa ∈ x.paths, ∀ hop ∈ pa, x.heldBy hop.hold = true ∨ ∃ d, .give hop.hold d ∈ ms

structure Inv (es : Execution) (l : Loc) (ms : List Move) (c : Cell) : Prop where
  share : ∀ x, x ∈ c.live ∨ x ∈ c.vouchers → GoodShare es l ms c x
  seen : ∀ w p d, .take w p d ∈ ms → w ∈ c.seen
  /-- Every hold lies on at least one live path. -/
  shown : ∀ w p d, .take w p d ∈ ms → ∃ x ∈ c.live, ∃ pa ∈ x.paths, ∃ hop ∈ pa, hop.hold = w ∧ hop.via = d
  /-- A W take collected everything: every later path passes it. -/
  whole : ∀ w d, .take w .write d ∈ ms → c.root = false ∧
    ∀ x, x ∈ c.live ∨ x ∈ c.vouchers → ∀ pa ∈ x.paths, ∃ hop ∈ pa, hop.hold = w
  gone : ∀ w d, .give w d ∈ ms → w ∈ c.seen ∧ ∀ x ∈ c.live, x.heldBy w = false
  /-- A hold has one give. -/
  giveOnce : ∀ w d d', .give w d ∈ ms → .give w d' ∈ ms → d = d'

theorem GoodPath.mono {ms : List Move} {c c' : Cell} {pa : List Hop} (h : GoodPath ms c pa)
    (ms' : List Move) (hs : ∀ w ∈ c.seen, w ∈ c'.seen) (ht : ∀ h ∈ c.taken, h ∈ c'.taken) :
    GoodPath (ms ++ ms') c' pa where
  linked := h.linked
  holds := h.holds
  links := h.links
  seen hop hm := hs _ (h.seen hop hm)
  fed hop hm := (h.fed hop hm).mono ms'
  taken hop hm k hk := ht _ (h.taken hop hm k hk)

theorem GoodShare.mono {es : Execution} {l : Loc} {ms : List Move} {c c' : Cell} {x : Share} (h : GoodShare es l ms c x)
    (ms' : List Move) (hs : ∀ w ∈ c.seen, w ∈ c'.seen) (ht : ∀ h ∈ c.taken, h ∈ c'.taken) :
    GoodShare es l (ms ++ ms') c' x where
  some_path := h.some_path
  path pa hm := ⟨(h.path pa hm).1, (h.path pa hm).2.mono ms' hs ht⟩
  given d w hd hw := List.mem_append_left _ (h.given d w hd hw)
  init := h.init
  open_ := h.open_
  passed pa hpa hop hhop := (h.passed pa hpa hop hhop).imp id fun ⟨d, hd⟩ => ⟨d, List.mem_append_left _ hd⟩

theorem Port.mem_note {d : Port} {hs : List Handoff} {h : Handoff} (hm : h ∈ hs) : h ∈ d.note hs := by
  cases d <;> simp [Port.note, hm]

theorem Port.meet_link {c v : Port} {h : Handoff} (hm : c.meet (.link h) = some v) : c = .link h ∧ v = .link h := by
  cases c with
  | link k =>
    simp only [Port.meet] at hm
    split at hm
    · rename_i e
      subst e
      exact ⟨rfl, (Option.some.inj hm).symm⟩
    · exact absurd hm (by simp)
  | launch us => simp [Port.meet] at hm

theorem Port.meet_launch {c v : Port} {ts : List Thread} (hm : c.meet (.launch ts) = some v) :
    ∃ us, c = .launch us ∧ v = .launch (ts.filter us.contains) := by
  cases c with
  | link k => simp [Port.meet] at hm
  | launch us =>
    simp only [Port.meet] at hm
    split at hm
    · exact absurd hm (by simp)
    · exact ⟨us, rfl, (Option.some.inj hm).symm⟩

theorem Port.meet_via {c d : Port} {h : Handoff} (hm : c.meet d = some (.link h)) : c = .link h ∧ d = .link h := by
  cases d with
  | link k =>
    obtain ⟨rfl, e⟩ := Port.meet_link hm
    exact ⟨e.symm, e.symm⟩
  | launch ts =>
    obtain ⟨us, rfl, e⟩ := Port.meet_launch hm
    exact absurd e (by simp)

theorem Share.reach_iff {d v : Port} {x : Share} : x.reach d = some v ↔ ∃ c, x.place = some c ∧ c.meet d = some v := by
  unfold Share.reach
  exact Option.bind_eq_some_iff

theorem Share.isFor_iff {d : Port} {x : Share} : x.isFor d = true ↔ x.reach d = some d := by
  simp [Share.isFor]

theorem Share.heldBy_iff {w : Hold} {x : Share} : x.heldBy w = true ↔ x.last = some w ∧ x.place = none := by
  simp [Share.heldBy]

theorem Share.on_held {w : Hold} {d : Port} {x : Share} (h : x.heldBy w = true) : x.on w d = x.paths := by
  simp [Share.on, h]

theorem Share.on_of_not {w : Hold} {d : Port} {x : Share} (h : ¬ x.heldBy w = true) :
    x.on w d = x.paths.map (⟨x.last, (x.reach d).getD d, w⟩ :: ·) := by
  simp [Share.on, h]

theorem Share.on_mem {w : Hold} {d : Port} {x : Share} {pa : List Hop} (h : pa ∈ x.on w d) :
    (x.heldBy w = true ∧ pa ∈ x.paths) ∨ ∃ pa' ∈ x.paths, pa = ⟨x.last, (x.reach d).getD d, w⟩ :: pa' := by
  by_cases hh : x.heldBy w = true
  · rw [Share.on_held hh] at h
    exact .inl ⟨hh, h⟩
  · rw [Share.on_of_not hh] at h
    obtain ⟨pa', hpa, rfl⟩ := List.mem_map.mp h
    exact .inr ⟨pa', hpa, rfl⟩

/-- A path from before is still there once `w` takes (with one more hop, or unchanged). -/
theorem Share.on_of_mem {w : Hold} {d : Port} {x : Share} {pa : List Hop} (h : pa ∈ x.paths) :
    ∃ pa' ∈ x.on w d, ∀ hop ∈ pa, hop ∈ pa' := by
  by_cases hh : x.heldBy w = true
  · exact ⟨pa, by rw [Share.on_held hh]; exact h, fun _ h => h⟩
  · exact ⟨_, by rw [Share.on_of_not hh]; exact List.mem_map_of_mem h, fun _ h => List.mem_cons_of_mem _ h⟩

/-- The share a take merges is valid: each of its paths is the path of a share taken, with this hop added. -/
theorem gather_good {es : Execution} {l : Loc} {ms : List Move} {c c' : Cell} {w : Hold} {p : Perm} {d : Port}
    {xs : List Share} (hne : xs ≠ [])
    (hxs : ∀ y ∈ xs, y = launchShare ∨ (GoodShare es l ms c y ∧ (y.heldBy w = true ∨
      ((y.reach d).isSome = true ∧ ∀ pa ∈ y.paths, w ∉ pa.map (·.hold)))))
    (hs : c'.seen = w :: c.seen) (ht : c'.taken = d.note c.taken) :
    GoodShare es l (ms ++ [.take w p d]) c' (gather w d xs) := by
  have hs' : ∀ v ∈ c.seen, v ∈ c'.seen := fun v hv => hs ▸ List.mem_cons_of_mem _ hv
  have ht' : ∀ k ∈ c.taken, k ∈ c'.taken := fun k hk => ht ▸ Port.mem_note hk
  -- Each path: already held, or with this hop added
  have key : ∀ pa ∈ (gather w d xs).paths, some w = pa.head?.map (·.hold) ∧ GoodPath (ms ++ [.take w p d]) c' pa ∧
      ∀ hop ∈ pa, hop.hold = w ∨ ∃ e, .give hop.hold e ∈ ms := by
    intro pa hm
    obtain ⟨y, hy, hm⟩ := List.mem_flatMap.mp hm
    rcases hxs y hy with rfl | ⟨h, hheld | ⟨hr, hw⟩⟩
    · obtain rfl : pa = [⟨none, d, w⟩] := by simpa [Share.on, launchShare, Share.heldBy, Share.reach] using hm
      refine ⟨rfl, ⟨⟨rfl, trivial⟩, by simp, by simp, by simp [hs], ?_, ?_⟩, by simp⟩
      · intro hop hhop
        obtain rfl := List.mem_singleton.mp hhop
        exact ⟨ms, p, d, [], rfl, rfl⟩
      · intro hop hhop h hv
        obtain rfl := List.mem_singleton.mp hhop
        obtain rfl : d = .link h := hv
        simp [ht, Port.note]
    · rw [Share.on_held hheld] at hm
      have hl := (Share.heldBy_iff.mp hheld).1
      refine ⟨hl ▸ (h.path pa hm).1, (h.path pa hm).2.mono _ hs' ht', fun hop hhop => ?_⟩
      refine (h.passed pa hm hop hhop).imp (fun hh => ?_) id
      have := (Share.heldBy_iff.mp hh).1
      rw [hl] at this
      exact (Option.some.inj this).symm
    · obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp hr
      obtain ⟨e, he, hmeet⟩ := Share.reach_iff.mp hv
      have hnot : ¬ y.heldBy w = true := fun hh => by simp [(Share.heldBy_iff.mp hh).2] at he
      rw [Share.on_of_not hnot] at hm
      obtain ⟨pa, hpa, rfl⟩ := List.mem_map.mp hm
      rw [hv, Option.getD_some]
      obtain ⟨hlast, good⟩ := h.path pa hpa
      have good' := good.mono (c' := c') [.take w p d] hs' ht'
      refine ⟨rfl, ⟨⟨hlast, good.linked⟩, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
      · rw [List.map_cons, List.nodup_cons]
        exact ⟨hw pa hpa, good.holds⟩
      · rw [List.pairwise_cons]
        refine ⟨fun b hb k hk => ?_, good.links⟩
        obtain rfl : v = .link k := hk
        exact h.open_ k (by rw [he, (Port.meet_via hmeet).1]) pa hpa b hb
      · intro hop hhop
        rcases List.mem_cons.mp hhop with rfl | hhop
        · simp [hs]
        · exact good'.seen hop hhop
      · intro hop hhop
        rcases List.mem_cons.mp hhop with rfl | hhop
        · refine ⟨ms, p, d, [], rfl, ?_⟩
          cases hl : y.last with
          | none =>
            obtain ⟨k, rfl, -⟩ := h.init e he hl
            cases d with
            | link j =>
              obtain ⟨-, rfl⟩ := Port.meet_link hmeet
              rfl
            | launch ts => simp [Port.meet] at hmeet
          | some u => exact ⟨e, h.given e u he hl, hmeet⟩
        · exact good'.fed hop hhop
      · intro hop hhop k hk
        rcases List.mem_cons.mp hhop with rfl | hhop
        · obtain rfl : v = .link k := hk
          rw [ht, (Port.meet_via hmeet).2]
          simp [Port.note]
        · exact good'.taken hop hhop k hk
      · intro hop hhop
        rcases List.mem_cons.mp hhop with rfl | hhop
        · exact .inl rfl
        · refine .inr ((h.passed pa hpa hop hhop).resolve_left fun hh => ?_)
          simp [(Share.heldBy_iff.mp hh).2] at he
  refine ⟨?_, fun pa hpa => ⟨(key pa hpa).1, (key pa hpa).2.1⟩, ?_, ?_, ?_, ?_⟩
  · obtain ⟨y, ys, rfl⟩ := List.exists_cons_of_ne_nil hne
    have hy : y.paths ≠ [] := by
      rcases hxs y (by simp) with rfl | ⟨h, -⟩
      · simp [launchShare]
      · exact h.some_path
    obtain ⟨pa, pas, hp⟩ := List.exists_cons_of_ne_nil hy
    obtain ⟨pa', hpa', -⟩ := Share.on_of_mem (w := w) (d := d) (x := y) (pa := pa) (by simp [hp])
    exact List.ne_nil_of_mem (List.mem_flatMap.mpr ⟨y, by simp, hpa'⟩)
  · intro d' w' hd
    simp [gather] at hd
  · intro d' hd
    simp [gather] at hd
  · intro h hd
    simp [gather] at hd
  · intro pa hpa hop hhop
    rcases (key pa hpa).2.2 hop hhop with h | ⟨e, he⟩
    · exact .inl (by rw [Share.heldBy_iff]; exact ⟨congrArg some h.symm, rfl⟩)
    · exact .inr ⟨e, List.mem_append_left _ he⟩

theorem Cell.mem_fresh {c : Cell} {p : Perm} {d : Port} {y : Share} (h : y ∈ c.fresh p d) :
    y = launchShare ∧ c.root = true := by
  unfold Cell.fresh at h
  split at h
  · rename_i hc
    exact ⟨List.mem_singleton.mp h, hc.1⟩
  · exact absurd h (by simp)

/-- What one take does. -/
theorem Cell.take_cases {c c' : Cell} {w : Hold} {p : Perm} {d : Port} (h : c.take w p d = some c') :
    c'.seen = w :: c.seen ∧ c'.taken = d.note c.taken ∧ (w ∈ c.seen → ∃ y ∈ c.live, y.heldBy w = true) ∧
    ∃ xs rest, c'.live = gather w d xs :: rest ∧ (∃ x ∈ xs, x = launchShare ∨ x.isFor d = true) ∧
      (∀ y ∈ xs, (y = launchShare ∧ c.root = true) ∨
        (y ∈ c.live ∨ y ∈ c.vouchers) ∧ (y.heldBy w = true ∨ (y.reach d).isSome = true)) ∧
      (∀ y ∈ rest, y ∈ c.live) ∧ (∀ y ∈ c.live, y ∈ xs ∨ y ∈ rest) ∧ (∀ y ∈ c'.vouchers, y ∈ c.live ∨ y ∈ c.vouchers) ∧
      (c'.root = true → c.root = true) ∧ (w ∈ c.seen → rest = []) ∧
      (p = .write → rest = [] ∧ c'.vouchers = [] ∧ c'.root = false) := by
  unfold Cell.take at h
  by_cases hm : c.mode = .read ∧ p = .read
  · simp only [ite_eq_left hm] at h
    split at h
    case isFalse => exact absurd h (by simp)
    rename_i hok
    obtain rfl := Option.some.inj h
    refine ⟨rfl, rfl, fun hw => absurd hw hok.1, _, _, rfl, hok.2, ?_, fun y hy => (List.mem_filter.mp hy).1, ?_, ?_, id,
      fun hw => absurd hw hok.1, ?_⟩
    · intro y hy
      simp only [List.mem_append, List.mem_filter] at hy
      rcases hy with (hy | hy) | hy
      · exact .inl (Cell.mem_fresh hy)
      · exact .inr ⟨.inl hy.1, .inr hy.2⟩
      · exact .inr ⟨.inr hy.1, .inr (by rw [Share.isFor_iff.mp hy.2]; rfl)⟩
    · intro y hy
      cases hr : (y.reach d).isSome with
      | true => exact .inl (by simp [hy, hr])
      | false => exact .inr (List.mem_filter.mpr ⟨hy, by simpa using hr⟩)
    · intro y hy
      rcases List.mem_append.mp hy with h | h
      · exact .inl (List.mem_filter.mp h).1
      · exact .inr h
    · rintro rfl
      simp at hm
  · simp only [ite_eq_right hm] at h
    split at h
    case isFalse => exact absurd h (by simp)
    rename_i hok
    obtain ⟨hup, hne, hall⟩ := hok
    obtain rfl := Option.some.inj h
    refine ⟨rfl, rfl, fun hw => ?_, _, [], rfl, ?_, ?_, by simp, ?_, ?_, by simp, by simp, ?_⟩
    · have := hup hw
      simp only [Cell.upgrade, Bool.and_eq_true] at this
      exact List.any_eq_true.mp this.1.2
    · by_cases hw : w ∈ c.seen
      · have := hup hw
        simp only [Cell.upgrade, Bool.and_eq_true] at this
        obtain ⟨x, hx, hf⟩ := List.any_eq_true.mp this.2
        exact ⟨x, List.mem_append_right _ hx, .inr hf⟩
      · obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ hne
        refine ⟨x, hx, ?_⟩
        rcases List.mem_append.mp hx with hx | hx
        · exact .inl (Cell.mem_fresh hx).1
        · exact .inr ((hall x hx).resolve_right fun h => hw h.1)
    · intro y hy
      rcases List.mem_append.mp hy with hy | hy
      · exact .inl (Cell.mem_fresh hy)
      · refine .inr ⟨.inl hy, ?_⟩
        rcases hall y hy with h | h
        · exact .inr (by rw [Share.isFor_iff.mp h]; rfl)
        · exact .inl h.2
    · exact fun y hy => .inl (List.mem_append_right _ hy)
    · intro y hy
      dsimp only at hy
      split at hy
      · exact .inl hy
      · simp at hy
    · rintro rfl
      simp

theorem take_inv {es : Execution} {l : Loc} {ms : List Move} {c c' : Cell} {w : Hold} {p : Perm} {d : Port}
    (I : Inv es l ms c) (h : c.take w p d = some c') : Inv es l (ms ++ [.take w p d]) c' := by
  obtain ⟨hs, ht, hown, xs, rest, hlive, ⟨x1, hx1, hx1'⟩, hxs, hrest, hall, hv, hroot, hseen, hwrite⟩ := Cell.take_cases h
  have hs' : ∀ v ∈ c.seen, v ∈ c'.seen := fun v hv => hs ▸ List.mem_cons_of_mem _ hv
  have ht' : ∀ k ∈ c.taken, k ∈ c'.taken := fun k hk => ht ▸ Port.mem_note hk
  -- `w` has not given yet
  have hgive : ∀ e, .give w e ∉ ms := by
    intro e he
    obtain ⟨hw, hg⟩ := I.gone w e he
    obtain ⟨y, hy, hh⟩ := hown hw
    simp [hg y hy] at hh
  have hmem : ∀ x, x ∈ c'.live ∨ x ∈ c'.vouchers → x = gather w d xs ∨ x ∈ c.live ∨ x ∈ c.vouchers := by
    rintro x (hx | hx)
    · rw [hlive] at hx
      rcases List.mem_cons.mp hx with rfl | hx
      · exact .inl rfl
      · exact .inr (.inl (hrest x hx))
    · exact .inr (hv x hx)
  have hgood : GoodShare es l (ms ++ [.take w p d]) c' (gather w d xs) := by
    refine gather_good (List.ne_nil_of_mem hx1) (fun y hy => ?_) hs ht
    rcases hxs y hy with ⟨hy, -⟩ | ⟨hy, hr⟩
    · exact .inl hy
    · have G := I.share y hy
      refine .inr ⟨G, hr.imp id fun hr => ⟨hr, fun pa hpa hw => ?_⟩⟩
      obtain ⟨hop, hhop, hhold⟩ := List.mem_map.mp hw
      rw [← hhold] at hgive
      rcases G.passed pa hpa hop hhop with hh | ⟨e, he⟩
      · obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp hr
        obtain ⟨e, he, -⟩ := Share.reach_iff.mp hv
        simp [(Share.heldBy_iff.mp hh).2] at he
      · exact hgive e he
  have hold : ∀ {v q e}, .take v q e ∈ ms ++ [Move.take w p d] → .take v q e ∈ ms ∨ v = w ∧ q = p ∧ e = d := by
    intro v q e hm
    simpa using hm
  have hin : ∀ {y pa}, y ∈ xs → pa ∈ y.on w d → pa ∈ (gather w d xs).paths := fun hy hpa =>
    List.mem_flatMap.mpr ⟨_, hy, hpa⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro x hx
    rcases hmem x hx with rfl | hx
    · exact hgood
    · exact (I.share x hx).mono _ hs' ht'
  · intro v q e hm
    rcases hold hm with hm | ⟨rfl, -⟩
    · exact hs' v (I.seen v q e hm)
    · simp [hs]
  · intro v q e hm
    rcases hold hm with hm | ⟨rfl, -, rfl⟩
    · obtain ⟨x, hx, pa, hpa, hop, hhop, hv⟩ := I.shown v q e hm
      rcases hall x hx with hx | hx
      · obtain ⟨pa', hpa', hsub⟩ := Share.on_of_mem (w := w) (d := d) hpa
        exact ⟨_, by simp [hlive], pa', hin hx hpa', hop, hsub hop hhop, hv⟩
      · exact ⟨x, by simp [hlive, hx], pa, hpa, hop, hhop, hv⟩
    · -- the share every thread of the take reaches
      have hp1 : x1.paths ≠ [] ∧ ¬ x1.heldBy v = true ∧ (x1.reach e).getD e = e := by
        rcases hx1' with rfl | hf
        · exact ⟨by simp [launchShare], by simp [launchShare, Share.heldBy], rfl⟩
        · have hr := Share.isFor_iff.mp hf
          obtain ⟨k, hk, -⟩ := Share.reach_iff.mp hr
          refine ⟨?_, fun hh => by simp [(Share.heldBy_iff.mp hh).2] at hk, by rw [hr]; rfl⟩
          rcases hxs x1 hx1 with ⟨rfl, -⟩ | ⟨hy, -⟩
          · simp [launchShare]
          · exact (I.share x1 hy).some_path
      obtain ⟨pa, hpa⟩ := List.exists_mem_of_ne_nil _ hp1.1
      refine ⟨_, by simp [hlive], ⟨x1.last, e, v⟩ :: pa, hin hx1 ?_, _, List.mem_cons_self .., rfl, rfl⟩
      rw [Share.on_of_not hp1.2.1, hp1.2.2]
      exact List.mem_map_of_mem hpa
  · intro v e hm
    rcases hold hm with hm | ⟨rfl, rfl, rfl⟩
    · obtain ⟨hr, hW⟩ := I.whole v e hm
      refine ⟨Bool.eq_false_iff.mpr fun h => by simp [hroot h] at hr, ?_⟩
      intro x hx pa hpa
      rcases hmem x hx with rfl | hx
      · obtain ⟨y, hy, hpa⟩ := List.mem_flatMap.mp hpa
        rcases hxs y hy with ⟨-, h⟩ | ⟨hy, -⟩
        · simp [h] at hr
        · rcases Share.on_mem hpa with ⟨-, hpa⟩ | ⟨pa', hpa', rfl⟩
          · exact hW y hy pa hpa
          · obtain ⟨hop, hhop, rfl⟩ := hW y hy pa' hpa'
            exact ⟨hop, List.mem_cons_of_mem _ hhop, rfl⟩
      · exact hW x hx pa hpa
    · obtain ⟨rfl, hv0, hr⟩ := hwrite rfl
      refine ⟨hr, ?_⟩
      rintro x hx pa hpa
      simp only [hlive, hv0, List.mem_singleton, List.not_mem_nil, or_false] at hx
      subst hx
      have := (hgood.path pa hpa).1
      cases pa with
      | nil => simp [gather] at this
      | cons hop pa => exact ⟨hop, List.mem_cons_self .., by simpa [gather] using this.symm⟩
  · intro v e hm
    have hm : .give v e ∈ ms := by simpa using hm
    obtain ⟨hv, hg⟩ := I.gone v e hm
    refine ⟨hs' v hv, fun x hx => ?_⟩
    rw [hlive] at hx
    rcases List.mem_cons.mp hx with rfl | hx
    · have : w ≠ v := fun h => hgive e (h ▸ hm)
      simp [gather, Share.heldBy, this]
    · exact hg x (hrest x hx)
  · intro v e e' hm hm'
    exact I.giveOnce v e e' (by simpa using hm) (by simpa using hm')

theorem give_inv {es : Execution} {l : Loc} {ms : List Move} {c c' : Cell} {w : Hold} {d : Port}
    (I : Inv es l ms c) (h : c.give w d = some c') : Inv es l (ms ++ [.give w d]) c' := by
  unfold Cell.give at h
  split at h
  case isFalse => exact absurd h (by simp)
  rename_i hok
  obtain rfl := Option.some.inj h
  simp only [Bool.and_eq_true, List.any_eq_true, Bool.not_eq_true'] at hok
  obtain ⟨⟨x0, hx0, hheld⟩, hclosed⟩ := hok
  have hnone : ∀ {v}, x0.heldBy v = true → x0.last = some v ∧ x0.place = none := by
    intro v hv
    simpa [Share.heldBy, Option.isNone_iff_eq_none] using hv
  have hopen : ∀ h, d = .link h → h ∉ c.taken := by
    rintro h rfl hm
    simp [Port.closed, hm] at hclosed
  let f : Share → Share := fun x => if x.heldBy w then { x with place := some d } else x
  have hf : ∀ x, x.heldBy w = true → f x = { x with place := some d } := fun x h => ite_eq_left h
  have hf' : ∀ x, ¬ x.heldBy w = true → f x = x := fun x h => ite_eq_right h
  have hpaths : ∀ x, (f x).paths = x.paths := fun x => by dsimp only [f]; split <;> rfl
  have hlast : ∀ x, (f x).last = x.last := fun x => by dsimp only [f]; split <;> rfl
  have hmem : ∀ x, x ∈ c.live.map f ∨ x ∈ c.vouchers → (∃ y ∈ c.live, f y = x) ∨ x ∈ c.vouchers := fun x hx =>
    hx.imp List.mem_map.mp id
  -- no path changes
  have hpath : ∀ x, x ∈ c.live.map f ∨ x ∈ c.vouchers → ∃ y, (y ∈ c.live ∨ y ∈ c.vouchers) ∧ x.paths = y.paths := by
    intro x hx
    rcases hmem x hx with ⟨y, hy, rfl⟩ | hx
    · exact ⟨y, .inl hy, hpaths y⟩
    · exact ⟨x, .inr hx, rfl⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro x hx
    rcases hmem x hx with ⟨y, hy, rfl⟩ | hx
    · have G := (I.share y (.inl hy)).mono (c' := c) [.give w d] (fun _ h => h) (fun _ h => h)
      by_cases hh : y.heldBy w = true
      · have hl : y.last = some w := by simpa [Share.heldBy] using (And.left (by simpa [Share.heldBy] using hh) : y.last = some w)
        refine ⟨by rw [hpaths]; exact G.some_path, fun pa hpa => ?_, ?_, ?_, ?_, ?_⟩
        · rw [hpaths] at hpa
          rw [hlast]
          have := G.path pa hpa
          exact ⟨this.1, this.2.linked, this.2.holds, this.2.links, this.2.seen, this.2.fed, this.2.taken⟩
        · intro e v he hv
          rw [hlast, hl] at hv
          obtain rfl := Option.some.inj hv
          simp only [hf y hh, Option.some.injEq] at he
          simp [he]
        · intro e he hv
          rw [hlast, hl] at hv
          exact absurd hv (by simp)
        · intro k he pa hpa hop hhop hvia
          simp only [hf y hh, Option.some.injEq] at he
          rw [hpaths] at hpa
          exact hopen k he ((I.share y (.inl hy)).path pa hpa |>.2.taken hop hhop k hvia)
        · intro pa hpa hop hhop
          rw [hpaths] at hpa
          rcases (I.share y (.inl hy)).passed pa hpa hop hhop with h | ⟨e, he⟩
          · have := (Share.heldBy_iff.mp h).1
            rw [hl] at this
            exact .inr ⟨d, by rw [← Option.some.inj this]; simp⟩
          · exact .inr ⟨e, List.mem_append_left _ he⟩
      · rw [hf' y hh]
        exact ⟨G.some_path, fun pa hpa => ⟨(G.path pa hpa).1, (G.path pa hpa).2.linked, (G.path pa hpa).2.holds,
          (G.path pa hpa).2.links, (G.path pa hpa).2.seen, (G.path pa hpa).2.fed, (G.path pa hpa).2.taken⟩, G.given, G.init, G.open_, G.passed⟩
    · have G := (I.share x (.inr hx)).mono (c' := c) [.give w d] (fun _ h => h) (fun _ h => h)
      exact ⟨G.some_path, fun pa hpa => ⟨(G.path pa hpa).1, (G.path pa hpa).2.linked, (G.path pa hpa).2.holds,
          (G.path pa hpa).2.links, (G.path pa hpa).2.seen, (G.path pa hpa).2.fed, (G.path pa hpa).2.taken⟩, G.given, G.init, G.open_, G.passed⟩
  · intro v q e hm
    exact I.seen v q e (by simpa using hm)
  · intro v q e hm
    obtain ⟨x, hx, pa, hpa, hop, hhop, hv⟩ := I.shown v q e (by simpa using hm)
    exact ⟨f x, List.mem_map_of_mem hx, pa, by rw [hpaths]; exact hpa, hop, hhop, hv⟩
  · intro v e hm
    obtain ⟨hr, hW⟩ := I.whole v e (by simpa using hm)
    refine ⟨hr, fun x hx pa hpa => ?_⟩
    obtain ⟨y, hy, hp⟩ := hpath x hx
    exact hW y hy pa (hp ▸ hpa)
  · intro v e hm
    have hlive : v = w ∨ .give v e ∈ ms := by
      rcases List.mem_append.mp hm with hm | hm
      · exact .inr hm
      · simp only [List.mem_singleton, Move.give.injEq] at hm
        exact .inl hm.1
    refine ⟨?_, fun x hx => ?_⟩
    · rcases hlive with rfl | hm
      · obtain ⟨pa, pas, hpa⟩ := List.exists_cons_of_ne_nil (I.share x0 (.inl hx0)).some_path
        have hp := (I.share x0 (.inl hx0)).path pa (by simp [hpa])
        rw [(hnone hheld).1] at hp
        cases pa with
        | nil => exact absurd hp.1 (by simp)
        | cons hop pa =>
          have : v = hop.hold := by simpa using hp.1
          exact this ▸ hp.2.seen hop (by simp)
      · exact (I.gone v e hm).1
    · obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
      change (f y).heldBy v = false
      by_cases hh : y.heldBy w = true
      · rw [hf y hh]
        simp [Share.heldBy]
      · rw [hf' y hh]
        rcases hlive with rfl | hm
        · simpa using hh
        · exact (I.gone v e hm).2 y hy
  · have hno : ∀ e, .give w e ∉ ms := fun e hm => by
      have := (I.gone w e hm).2 x0 hx0
      simp [hheld] at this
    intro v e e' hm hm'
    simp only [List.mem_append, List.mem_singleton, Move.give.injEq] at hm hm'
    rcases hm with hm | ⟨rfl, he⟩ <;> rcases hm' with hm' | ⟨h', he'⟩
    · exact I.giveOnce v e e' hm hm'
    · exact absurd (h' ▸ hm) (hno _)
    · exact absurd hm' (hno _)
    · exact he.trans he'.symm

theorem replay_inv {es : Execution} {l : Loc} : ∀ {ms' ms : List Move} {c c' : Cell}, Inv es l ms c →
    replay c ms' = some c' → Inv es l (ms ++ ms') c'
  | [], ms, c, c', I, h => by simpa using (Option.some.inj h) ▸ I
  | m :: ms', ms, c, c', I, h => by
    simp only [replay] at h
    obtain ⟨c1, h1, h2⟩ := Option.bind_eq_some_iff.mp h
    have I1 : Inv es l (ms ++ [m]) c1 := by
      cases m with
      | take w p d => exact take_inv I h1
      | give w d => exact give_inv I h1
    simpa using replay_inv I1 h2

theorem start_inv (es : Execution) (l : Loc) : Inv es l [] (start es l) := by
  refine ⟨?_, by simp, by simp, by simp, by simp, by simp⟩
  rintro x (hx | hx)
  · simp only [start, List.mem_filterMap] at hx
    obtain ⟨⟨h, owns⟩, hm, hx⟩ := hx
    dsimp only at hx
    split at hx
    · rename_i hl
      obtain rfl := Option.some.inj hx
      refine ⟨by simp, ?_, by simp, ?_, ?_, ?_⟩
      · intro pa hpa
        obtain rfl := List.mem_singleton.mp hpa
        exact ⟨rfl, trivial, by simp, by simp, by simp, by simp, by simp⟩
      · rintro d hd -
        obtain ⟨⟨p, k⟩, hk, hkl⟩ := List.any_eq_true.mp hl
        obtain rfl : k = l := by simpa using hkl
        exact ⟨h, (Option.some.inj hd).symm, owns, p, hm, hk⟩
      · intro k _ pa hpa
        obtain rfl := List.mem_singleton.mp hpa
        simp
      · intro pa hpa
        obtain rfl := List.mem_singleton.mp hpa
        simp
    · exact absurd hx (by simp)
  · exact absurd hx (by simp [start])

/-! ### No two hops of a path come from the same place -/

/-- Where a hop comes from, as a `Source` of the spec's ledger. -/
def Hop.src (hop : Hop) : Source := match hop.giver, hop.via with
  | none, _ => .fresh
  | some _, .link h => .link h
  | some u, .launch _ => .back u.1 u.2

theorem Hop.src_link {hop : Hop} {h : Handoff} (e : hop.src = .link h) : hop.via = .link h := by
  unfold Hop.src at e
  split at e <;> simp_all

theorem Hop.src_back {hop : Hop} {u : Hold} (e : hop.src = .back u.1 u.2) :
    hop.giver = some u ∧ ∃ ts, hop.via = .launch ts := by
  unfold Hop.src at e
  split at e
  · simp at e
  · simp at e
  · rename_i v ts hg hv
    simp only [Source.back.injEq] at e
    exact ⟨by rw [hg, Prod.ext e.1 e.2], ts, hv⟩

theorem eq_of_nodup {α β : Type _} {f : α → β} : ∀ {pa : List α}, (pa.map f).Nodup → ∀ {a b}, a ∈ pa → b ∈ pa → f a = f b →
    a = b
  | [], _, _, _, h, _, _ => absurd h (by simp)
  | x :: pa, hn, a, b, ha, hb, e => by
    rw [List.map_cons, List.nodup_cons] at hn
    rcases List.mem_cons.mp ha with ha' | ha' <;> rcases List.mem_cons.mp hb with hb' | hb'
    · exact ha'.trans hb'.symm
    · exact absurd (List.mem_map.mpr ⟨b, hb', e.symm.trans (congrArg f ha')⟩) hn.1
    · exact absurd (List.mem_map.mpr ⟨a, ha', e.trans (congrArg f hb')⟩) hn.1
    · exact eq_of_nodup hn.2 ha' hb' e

/-- The hold that gave to me is before me on the path. -/
theorem Linked.giver_mem : ∀ {pa : List Hop}, Linked pa → ∀ {hop u}, hop ∈ pa → hop.giver = some u →
    u ∈ pa.tail.map (·.hold)
  | [], _, _, _, h, _ => absurd h (by simp)
  | x :: pa, hl, hop, u, hm, hu => by
    obtain ⟨hx, hl⟩ := hl
    rcases List.mem_cons.mp hm with rfl | hm
    · rw [hu] at hx
      cases pa with
      | nil => simp at hx
      | cons y pa => simp at hx; simp [hx]
    · have := hl.giver_mem hm hu
      exact List.mem_map.mpr ((List.mem_map.mp this).imp fun _ h => ⟨List.mem_of_mem_tail h.1, h.2⟩)

theorem GoodPath.src_inj {ms : List Move} {c : Cell} {pa : List Hop}
    (h : GoodPath ms c pa) {a b : Hop} (ha : a ∈ pa) (hb : b ∈ pa) (e : a.src = b.src) : a = b := by
  have hl := h.linked
  have hn := h.holds
  have hk := h.links
  clear h
  induction pa with
  | nil => exact absurd ha (by simp)
  | cons x pa ih =>
    have head : ∀ {y}, y ∈ pa → x.src ≠ y.src := by
      intro y hy e
      obtain ⟨z, pa, rfl⟩ := List.exists_cons_of_ne_nil (List.ne_nil_of_mem hy)
      have hx : x.giver = some z.hold := hl.1
      rw [List.map_cons, List.map_cons, List.nodup_cons, List.nodup_cons] at hn
      rw [List.pairwise_cons] at hk
      cases hv : x.via with
      | link k =>
        have : x.src = .link k := by simp [Hop.src, hx, hv]
        exact hk.1 y hy k hv (Hop.src_link (e ▸ this))
      | launch ts =>
        have : x.src = .back z.hold.1 z.hold.2 := by simp [Hop.src, hx, hv]
        have := hl.2.giver_mem hy (Hop.src_back (e ▸ this)).1
        exact hn.2.1 this
    rcases List.mem_cons.mp ha with ha' | ha' <;> rcases List.mem_cons.mp hb with hb' | hb'
    · exact ha'.trans hb'.symm
    · exact absurd (ha' ▸ e) (head hb')
    · exact absurd (hb' ▸ e.symm) (head ha')
    · exact ih ha' hb' hl.2 (by rw [List.map_cons, List.nodup_cons] at hn; exact hn.2) (List.pairwise_cons.mp hk).2

/-! ### The checker accepts an execution -/

/-- A take or give of thread `τ` names handoff `h`, and the ledger records `d`. -/
def Port.Is (es : Execution) (d : Port) (h : Handoff) (τ : Thread) : Prop := match d with
  | .link k => h = k ∧ es.launchHandoff h = false
  | .launch ts => es.launchHandoff h = true ∧ τ ∈ ts

/-- The ledger the checker records over one run of a kernel. -/
structure Run where
  /-- Which of its instance's holds of the byte an event belongs to. -/
  turn : Event → Loc → Nat
  /-- Every byte's takes and gives, in the order delivered to the ledger. -/
  moves : Loc → List Move

namespace Run

variable (r : Run) (es : Execution)

def Did (w : Hold) (m : Mode) (l : Loc) (a : Event) : Prop := AccessOf es w.1 m l a ∧ r.turn a l = w.2

def Took (w : Hold) (p : Perm) (l : Loc) (t : Event) : Prop := TakeOf es w.1 p l t ∧ r.turn t l = w.2

def Gave (w : Hold) (h : Handoff) (l : Loc) (g : Event) : Prop := GiveOf es w.1 h l g ∧ r.turn g l = w.2

/-- `t` is a take of `w`, and what the ledger has coming through `via` is what it took. -/
def TookVia (w : Hold) (p : Perm) (l : Loc) (via : Port) (t : Event) : Prop :=
  r.Took es w p l t ∧ ∃ h owns, t.op = .take h owns ∧ via.Is es h t.thread

/-- `x` has completed at the give: for a give to a link, `x` reaches some thread's give; for a return to the launch,
every thread's give (checker-design §3.5, §3.7). -/
def Released (R : Order) (w : Hold) (l : Loc) (x : Event) : Prop := ∀ h g, r.Gave es w h l g →
  (es.launchHandoff h = true → R l x g) ∧ (es.launchHandoff h = false → ∃ g', r.Gave es w h l g' ∧ R l x g')

/-- After the run, the paths of every share of byte `l`. -/
def paths (l : Loc) : List (List Hop) := match replay (start es l) (r.moves l) with
  | some c => c.live.flatMap (·.paths)
  | none => []

/-- A byte given here owes a proxy fence: the giver made an access of kind `κ` and did not fence before giving, or
it already owed one when it took the byte. -/
inductive Owes (R : Order) (l : Loc) : Source → Kind → Prop
  | own {w : Hold} {m : Mode} {a : Event} {κ : Kind} {h : Handoff} {g : Event} : r.Did es w m l a → es.kind a l = some κ →
      r.Gave es w h l g →
      ¬ (∃ f ∈ es.events, f.inst = some w.1 ∧ FenceFor es f κ l ∧ R l a f ∧ r.Released es R w l f) → Owes R l (es.dest w h) κ
  | on {pa : List Hop} {hop : Hop} {κ : Kind} {h : Handoff} {g : Event} : pa ∈ r.paths es l → hop ∈ pa → Owes R l hop.src κ →
      r.Gave es hop.hold h l g → Owes R l (es.dest hop.hold h) κ

end Run

/-- The checker accepts: the ledger runs to the end, and accesses and handoffs are in order. `R` is the order it
recognizes. -/
structure Accepts (es : Execution) (R : Order) (r : Run) : Prop where
  -- The ledger
  /-- Every byte's account runs to the end: no step is refused. -/
  ledger : ∀ l, (replay (start es l) (r.moves l)).isSome = true
  /-- The ledger records exactly the execution's takes and gives. -/
  took : ∀ w p l t, r.Took es w p l t → ∃ d, .take w p d ∈ r.moves l ∧ r.TookVia es w p l d t
  gave : ∀ w h l g, r.Gave es w h l g → ∃ d, .give w d ∈ r.moves l ∧ d.Is es h g.thread
  gaveSome : ∀ w d l, .give w d ∈ r.moves l → ∃ h g, r.Gave es w h l g
  gaveAll : ∀ w ts l τ, .give w (.launch ts) ∈ r.moves l → τ ∈ ts → ∃ h g, r.Gave es w h l g ∧ g.thread = τ
  -- An instance's own accesses
  /-- C1: take before use. -/
  covered : ∀ w m l a, r.Did es w m l a → ∃ p t, p.allows m ∧ r.Took es w p l t ∧ BeforeR es R l t a
  /-- C3: give after the accesses complete. -/
  released : ∀ w m l a, r.Did es w m l a → r.Released es R w l a
  /-- C3: a take from a link completes for some thread before the give. -/
  releasedTake : ∀ w p l h t, r.TookVia es w p l (.link h) t → ∃ q t', r.TookVia es w q l (.link h) t' ∧ r.Released es R w l t'
  -- The two ends of a one-hop handoff
  /-- Link: every give of a handoff happens before each of its takes (the checker relies on barrier generations and
  Counter words). -/
  order : ∀ w v p h l g t, r.Gave es w h l g → r.TookVia es v p l (.link h) t → R l g t
  /-- Launch: the same thread returns before it takes. -/
  relaunch : ∀ l pre v p ts post w d h g q t, r.moves l = pre ++ .take v p (.launch ts) :: post → .give w d ∈ pre →
    r.Gave es w h l g → es.launchHandoff h = true → r.TookVia es v q l (.launch ts) t → g.thread = t.thread → R l g t
  -- Checked elsewhere
  /-- Races inside an instance (`shadow.rs`) and synchronization words (the Counter's C-excl). -/
  elsewhere : ∀ q ∈ [Rule.instRaceFree, .wordsApart, .wordsGpu], ∀ L, q.Holds es R L
  /-- Only executions without atomics on data and without ADD are modeled. -/
  words : StrongOnWords es
  noAdd : ∀ i p l t, TakeOf es i p l t → p ≠ .add

/-- What the checker does not check, or checks more loosely than the rule (`README.md` gives each field's status in
the Rust). -/
structure Unchecked (es : Execution) (R : Order) (r : Run) : Prop where
  /-- Likewise for a share taken from the launch: the take of one of the threads that got it completes before the give
  (rule 11). The checker only asks whether the giving thread took the share itself, so a give at an asynchronous
  operation's completion is not checked. -/
  released : ∀ w p l ts t, r.TookVia es w p l (.launch ts) t → ∃ q t', r.TookVia es w q l (.launch ts) t' ∧ r.Released es R w l t'
  /-- A share taken from a link was given there (rule 7). For bytes never written, the checker lets any link take R once
  someone has taken them from the launch. -/
  given : ∀ l, ∀ pa ∈ r.paths es l, ∀ hop ∈ pa, hop.giver = none → ∀ h, hop.via = .link h → es.InitGive h l
  /-- A thread that gives a share is ordered after the thread that took it (rule 3). When a group of threads takes from
  the launch and only some of them returned the share, the checker treats the whole group as having taken it. -/
  after : ∀ w h l g, r.Gave es w h l g → (∃ p t, r.Took es w p l t) ∧
    ∀ pa ∈ r.paths es l, ∀ hop ∈ pa, hop.hold = w → ∃ p t, r.TookVia es w p l hop.via t ∧ BeforeR es R l t g
  /-- When an instance takes W, each share it counts is taken by this take or before it (rule 6). The checker does not
  check the order. -/
  own : ∀ w l t, r.Took es w .write l t → ∀ pa ∈ r.paths es l, ∀ hop ∈ pa, hop.hold = w →
    r.TookVia es w .write l hop.via t ∨ ∃ p t', r.TookVia es w p l hop.via t' ∧ R l t' t
  /-- The instance that receives a share makes the proxy fence it owes (rule 14). The checker accepts a fence anywhere
  on the handoff path. -/
  fenced : ∀ m l b κ pa hop, r.Did es hop.hold m l b → es.needsFence κ b l → pa ∈ r.paths es l → hop ∈ pa →
    r.Owes es R l hop.src κ → ∃ q u, r.TookVia es hop.hold q l hop.via u ∧
      ∃ f ∈ es.events, f.inst = some hop.hold.1 ∧ FenceFor es f κ l ∧ R l u f ∧ BeforeR es R l f b
  /-- Accesses outside every task and takes of the same bytes are all reads; freeing TMEM needs every share given back,
  every give happening before the free (rule 19). The checker misses one case: a read outside the tasks, then a W take
  from a link. It also does not require the shares to be given back before freeing TMEM. -/
  outside : ∀ a ∈ es.events, a.inst = none → ∀ l, (l ∈ a.op.reads ∨ l ∈ a.op.writes) → ∀ w p t, r.Took es w p l t →
    (l ∉ a.op.writes ∧ p = .read) ∨
      (es.region l = .tmem ∧ a.op.isAccess = true ∧ (∀ c, replay (start es l) (r.moves l) = some c → ∀ x ∈ c.live, x.place ≠ none) ∧
        ∀ v h g, r.Gave es v h l g → R l g a)

/-! ### The spec's ledger from the checker's

A share of the spec is a path of the checker's ledger after the run: an R that two readers each take a share of on a
voucher is two paths. -/

namespace Run

variable (r : Run) (es : Execution)

/-- Path `s` passes hold `w`. -/
def OnPath (w : Hold) (l : Loc) (s : Nat) : Prop := ∃ pa, (r.paths es l)[s]? = some pa ∧ ∃ hop ∈ pa, hop.hold = w

/-- Event `e` belongs to hold `w`. -/
def By (e : Event) (l : Loc) (w : Hold) : Prop := e.inst = some w.1 ∧ r.turn e l = w.2

def carries (e : Event) (l : Loc) (s : Nat) : Prop := ∃ w, r.By e l w ∧ ∃ pa, (r.paths es l)[s]? = some pa ∧
  ∃ hop ∈ pa, hop.hold = w ∧ ∀ h owns, e.op = .take h owns → hop.via.Is es h e.thread

def src (e : Event) (l : Loc) (s : Nat) : Source := match (r.paths es l)[s]? with
  | some pa => match pa.find? (fun hop => e.inst == some hop.hold.1 && r.turn e l == hop.hold.2) with
    | some hop => hop.src
    | none => .fresh
  | none => .fresh

/-- `w` gave share `s` to `d`. -/
def passes (w : Hold) (l : Loc) (s : Nat) (d : Source) : Prop := ∃ h g, r.Gave es w h l g ∧ r.carries es g l s ∧ d = es.dest w h

/-- Completion: the events ordered before every take of the next hold (for the last hold, before the events every
give reaches). -/
def ledger (R : Order) : Ledger where
  shares l := (r.paths es l).length
  turn := r.turn
  carries := r.carries es
  src := r.src es
  close w l s c := (∀ v p t, r.Took es v p l t → r.carries es t l s → r.passes es w l s (r.src es t l s) → R l c t) ∧
    ∀ a, (∀ v h g, r.Gave es v h l g → R l g a) → R l c a
  dirty d l κ := r.Owes es R l d κ

end Run

theorem Run.By.unique {r : Run} {e : Event} {l : Loc} {w v : Hold} (h : r.By e l w) (h' : r.By e l v) : w = v := by
  have h1 := h.1.symm.trans h'.1
  exact Prod.ext (Option.some.inj h1) (h.2.symm.trans h'.2)

theorem Run.Took.by {r : Run} {es : Execution} {w : Hold} {p : Perm} {l : Loc} {t : Event} (h : r.Took es w p l t) : r.By t l w :=
  ⟨h.1.2.1, h.2⟩

theorem Run.Gave.by {r : Run} {es : Execution} {w : Hold} {h : Handoff} {l : Loc} {g : Event} (hg : r.Gave es w h l g) :
    r.By g l w := ⟨hg.1.2.1, hg.2⟩

theorem Run.Did.by {r : Run} {es : Execution} {w : Hold} {m : Mode} {l : Loc} {a : Event} (h : r.Did es w m l a) : r.By a l w :=
  ⟨h.1.2.1, h.2⟩

theorem Run.Gave.carries_iff {r : Run} {es : Execution} {w : Hold} {h : Handoff} {l : Loc} {g : Event}
    (hg : r.Gave es w h l g) {s : Nat} : r.carries es g l s ↔ r.OnPath es w l s := by
  constructor
  · rintro ⟨v, h', pa, hpa, hop, hhop, hv, -⟩
    obtain rfl := hg.by.unique h'
    exact ⟨pa, hpa, hop, hhop, hv⟩
  · rintro ⟨pa, hpa, hop, hhop, hw⟩
    obtain ⟨⟨-, -, owns, p, e, -⟩, -⟩ := id hg
    exact ⟨w, hg.by, pa, hpa, hop, hhop, hw, fun h owns e' => by simp [e] at e'⟩

theorem Run.Did.carries {r : Run} {es : Execution} {w : Hold} {m : Mode} {l : Loc} {a : Event} (ha : r.Did es w m l a)
    {s : Nat} (hs : r.OnPath es w l s) : r.carries es a l s := by
  obtain ⟨pa, hpa, hop, hhop, hw⟩ := hs
  obtain ⟨⟨-, -, ls, e, -⟩, -⟩ := id ha
  exact ⟨w, ha.by, pa, hpa, hop, hhop, hw, fun h owns e' => by simp [e] at e'⟩

theorem Run.TookVia.carries {r : Run} {es : Execution} {w : Hold} {p : Perm} {l : Loc} {t : Event} {s : Nat} {pa : List Hop}
    {hop : Hop} (hpa : (r.paths es l)[s]? = some pa) (hhop : hop ∈ pa) (hw : hop.hold = w)
    (ht : r.TookVia es w p l hop.via t) : r.carries es t l s := by
  obtain ⟨h1, h, owns, e, his⟩ := ht
  refine ⟨w, h1.by, pa, hpa, hop, hhop, hw, fun h' owns' e' => ?_⟩
  rw [e] at e'
  cases e'
  exact his

section

variable {es : Execution} {R : Order} {r : Run}

/-- A path is valid and belongs to a live share. -/
theorem Accepts.path (A : Accepts es R r) {l : Loc} {pa : List Hop} (h : pa ∈ r.paths es l) :
    ∃ c x, replay (start es l) (r.moves l) = some c ∧ Inv es l (r.moves l) c ∧ x ∈ c.live ∧ pa ∈ x.paths ∧
      GoodPath (r.moves l) c pa := by
  obtain ⟨c, hc⟩ := Option.isSome_iff_exists.mp (A.ledger l)
  have I : Inv es l (r.moves l) c := by simpa using replay_inv (start_inv es l) hc
  simp only [Run.paths, hc, List.mem_flatMap] at h
  obtain ⟨x, hx, hpa⟩ := h
  exact ⟨c, x, hc, I, hx, hpa, ((I.share x (.inl hx)).path pa hpa).2⟩

/-- Every take got a share. -/
theorem Accepts.onPath (A : Accepts es R r) {w : Hold} {p : Perm} {l : Loc} {t : Event} (ht : r.Took es w p l t) :
    ∃ s, r.OnPath es w l s ∧ r.carries es t l s := by
  obtain ⟨d, hm, hd⟩ := A.took w p l t ht
  obtain ⟨c, hc⟩ := Option.isSome_iff_exists.mp (A.ledger l)
  have I : Inv es l (r.moves l) c := by simpa using replay_inv (start_inv es l) hc
  obtain ⟨x, hx, pa, hpa, hop, hhop, hw, hv⟩ := I.shown w p d hm
  have : pa ∈ r.paths es l := by simp only [Run.paths, hc, List.mem_flatMap]; exact ⟨x, hx, hpa⟩
  obtain ⟨s, hs⟩ := List.mem_iff_getElem?.mp this
  exact ⟨s, ⟨pa, hs, hop, hhop, hw⟩, Run.TookVia.carries hs hhop hw (hv ▸ hd)⟩

/-- A take that got share `s` is a hop of path `s`. -/
theorem Accepts.hop (A : Accepts es R r) {v : Hold} {p : Perm} {l : Loc} {t : Event} {s : Nat} (ht : r.Took es v p l t)
    (hs : r.carries es t l s) : ∃ pa hop, (r.paths es l)[s]? = some pa ∧ pa ∈ r.paths es l ∧ hop ∈ pa ∧ hop.hold = v ∧
      r.src es t l s = hop.src ∧ r.TookVia es v p l hop.via t := by
  obtain ⟨v', hv', pa, hpa, hop, hhop, hv, hop'⟩ := hs
  obtain rfl := ht.by.unique hv'
  have hmem : pa ∈ r.paths es l := List.mem_of_getElem? hpa
  obtain ⟨c, x, hc, I, hx, hxp, good⟩ := A.path hmem
  obtain ⟨⟨-, -, h, owns, e, -⟩, -⟩ := id ht
  refine ⟨pa, hop, hpa, hmem, hhop, hv, ?_, ht, h, owns, e, hop' h owns e⟩
  have hfind : ∃ k, pa.find? (fun hop => t.inst == some hop.hold.1 && r.turn t l == hop.hold.2) = some k := by
    refine Option.isSome_iff_exists.mp (List.find?_isSome.mpr ⟨hop, hhop, ?_⟩)
    simp [hv, ht.by.1, ht.by.2]
  obtain ⟨k, hk⟩ := hfind
  have hk' := List.find?_some hk
  simp only [Bool.and_eq_true, beq_iff_eq] at hk'
  have e : k = hop := eq_of_nodup good.holds (List.mem_of_find?_eq_some hk) hhop (Run.By.unique (r := r) (e := t) (l := l) hk'
    (by rw [hv]; exact ht.by))
  simp only [Run.src, hpa, hk, e]

/-- The hold before `hop`, on the same path, gave here. -/
theorem Accepts.giver (A : Accepts es R r) {l : Loc} {s : Nat} {pa : List Hop} {hop : Hop} {u : Hold}
    (hpa : (r.paths es l)[s]? = some pa) (hhop : hop ∈ pa) (hu : hop.giver = some u) :
    r.OnPath es u l s ∧ ∃ pre p d post d', r.moves l = pre ++ .take hop.hold p d :: post ∧ .give u d' ∈ pre ∧
      .give u d' ∈ r.moves l ∧ d'.meet d = some hop.via := by
  obtain ⟨c, x, hc, I, hx, hxp, good⟩ := A.path (List.mem_of_getElem? hpa)
  constructor
  · obtain ⟨k, hk, rfl⟩ := List.mem_map.mp (good.linked.giver_mem hhop hu)
    exact ⟨pa, hpa, k, List.mem_of_mem_tail hk, rfl⟩
  · obtain ⟨pre, p, d, post, hms, hsup⟩ := good.fed hop hhop
    rw [hu] at hsup
    obtain ⟨d', hd, hf⟩ := hsup
    exact ⟨pre, p, d, post, d', hms, hd, by rw [hms]; simp [hd], hf⟩

/-- All gives of a hold go to the same place. -/
theorem Accepts.same (A : Accepts es R r) {w : Hold} {d : Port} {l : Loc} {h : Handoff} {g : Event}
    (hd : .give w d ∈ r.moves l) (hg : r.Gave es w h l g) : d.Is es h g.thread := by
  obtain ⟨c, hc⟩ := Option.isSome_iff_exists.mp (A.ledger l)
  have I : Inv es l (r.moves l) c := by simpa using replay_inv (start_inv es l) hc
  obtain ⟨d', hd', his⟩ := A.gave w h l g hg
  exact I.giveOnce w d d' hd hd' ▸ his

theorem Accepts.dest (A : Accepts es R r) {w : Hold} {l : Loc} {h h' : Handoff} {g g' : Event}
    (hg : r.Gave es w h l g) (hg' : r.Gave es w h' l g') : es.dest w h = es.dest w h' := by
  obtain ⟨d, hd, his⟩ := A.gave w h l g hg
  have his' := A.same hd hg'
  cases d with
  | link k =>
    obtain ⟨rfl, e⟩ := his
    obtain ⟨rfl, -⟩ := his'
    rfl
  | launch ts => simp [Execution.dest, his.1, his'.1]

/-- A hop through the launch: the taking thread returned the share itself, before taking. -/
theorem Accepts.back (A : Accepts es R r) {l : Loc} {s : Nat} {pa : List Hop} {hop : Hop} {u : Hold} {ts : List Thread}
    {q : Perm} {t : Event} (hpa : (r.paths es l)[s]? = some pa) (hhop : hop ∈ pa) (hu : hop.giver = some u)
    (hv : hop.via = .launch ts) (ht : r.TookVia es hop.hold q l hop.via t) :
    ∃ h g, r.Gave es u h l g ∧ es.launchHandoff h = true ∧ g.thread = t.thread ∧ R l g t := by
  obtain ⟨-, pre, p, d, post, d', hms, hd, hd', hf⟩ := A.giver hpa hhop hu
  rw [hv] at hf ht
  cases d with
  | link k => exact absurd (Port.meet_link hf).2 (by simp)
  | launch ts' =>
    obtain ⟨us, rfl, e⟩ := Port.meet_launch hf
    cases e
    obtain ⟨ht, k, owns, hop', hl, hts⟩ := ht
    obtain ⟨hts', hus⟩ := List.mem_filter.mp hts
    obtain ⟨h, g, hg, hgt⟩ := A.gaveAll u us l t.thread hd' (by simpa using hus)
    have hl' := (A.same hd' hg).1
    exact ⟨h, g, hg, hl', hgt, A.relaunch l pre hop.hold p ts' post u _ h g q t hms hd hg hl' ⟨ht, k, owns, hop', hl, hts'⟩ hgt⟩

/-- An event completed at the give is ordered before the next hold's take. -/
theorem Accepts.close (A : Accepts es R r) (htr : ∀ l a b c, R l a b → R l b c → R l a c) {w : Hold} {l : Loc} {s : Nat}
    {x : Event} {h : Handoff} {g : Event} (hx : r.Released es R w l x) (hg : r.Gave es w h l g) :
    (r.ledger es R).close w l s x := by
  refine ⟨?_, ?_⟩
  · rintro v p t ht hs ⟨k, g1, hg1, -, hsrc⟩
    obtain ⟨pa, hop, hpa, -, hhop, rfl, hsrc', hvia⟩ := A.hop ht hs
    rw [hsrc'] at hsrc
    cases hl : es.launchHandoff k with
    | true =>
      have e : es.dest w k = .back w.1 w.2 := by simp [Execution.dest, hl]
      obtain ⟨hu, ts, hv⟩ := Hop.src_back (hsrc.trans e)
      obtain ⟨h2, g2, hg2, hl2, -, hR⟩ := A.back hpa hhop hu hv hvia
      exact htr _ _ _ _ ((hx h2 g2 hg2).1 hl2) hR
    | false =>
      have e : es.dest w k = .link k := by simp [Execution.dest, hl]
      have hv := Hop.src_link (hsrc.trans e)
      rw [hv] at hvia
      obtain ⟨g2, hg2, hR⟩ := (hx k g1 hg1).2 hl
      exact htr _ _ _ _ hR (A.order w _ p k l g2 t hg2 hvia)
  · intro a ha
    cases hl : es.launchHandoff h with
    | true => exact htr _ _ _ _ ((hx h g hg).1 hl) (ha w h g hg)
    | false =>
      obtain ⟨g2, hg2, hR⟩ := (hx h g hg).2 hl
      exact htr _ _ _ _ hR (ha w h g2 hg2)

/-- An event completed at the give is ordered before a give. -/
theorem Run.Released.before {w : Hold} {l : Loc} {x : Event} {h : Handoff} {g : Event} (hx : r.Released es R w l x)
    (hg : r.Gave es w h l g) : ∃ g', r.Gave es w h l g' ∧ R l x g' := by
  cases hl : es.launchHandoff h with
  | true => exact ⟨g, hg, (hx h g hg).1 hl⟩
  | false => exact (hx h g hg).2 hl

theorem Accepts.takeReleased (A : Accepts es R r) (U : Unchecked es R r) {w : Hold} {p : Perm} {l : Loc} {d : Port} {t : Event}
    (ht : r.TookVia es w p l d t) : ∃ q t', r.TookVia es w q l d t' ∧ r.Released es R w l t' := by
  cases d with
  | link h => exact A.releasedTake w p l h t ht
  | launch ts => exact U.released w p l ts t ht

/-- Without ADD, one share per path. -/
theorem Run.count {l : Loc} : (r.ledger es R).count l = (r.paths es l).length := Nat.mul_one _

/-- **If the checker accepts and the conditions it does not check (`Unchecked`) hold, the spec's rules hold.** -/
theorem Accepts.oneHop (A : Accepts es R r) (U : Unchecked es R r) (htr : ∀ l a b c, R l a b → R l b c → R l a c) :
    OneHopWith es R (r.ledger es R) := by
  intro q
  cases q with
  | covered =>
    refine Rule.covered_of_data A.words fun w m l a ha hk => ?_
    obtain ⟨p, t, hp, ht, hb⟩ := A.covered w m l a ⟨ha, hk⟩
    obtain ⟨s, hs, hts⟩ := A.onPath ht
    exact ⟨p, t, s, hp, ht, hts, Run.Did.carries ⟨ha, hk⟩ hs, hb⟩
  | released =>
    rintro w m l a s d ⟨ha, hk⟩ - ⟨h, g, hg, hs, -⟩
    obtain ⟨m', -, ha'⟩ := ha.accessOf A.words
    have hx := A.released w m' l a ⟨ha', hk⟩
    obtain ⟨g', hg', hR⟩ := hx.before hg
    exact ⟨⟨h, g', hg', (Run.Gave.carries_iff hg').mpr ((Run.Gave.carries_iff hg).mp hs), hR⟩, a, A.close htr hx hg, .inl rfl⟩
  | held =>
    intro w h l g hg
    obtain ⟨⟨p, t, ht⟩, hall⟩ := U.after w h l g hg
    obtain ⟨s, hs, -⟩ := A.onPath ht
    refine ⟨.inl ⟨s, (Run.Gave.carries_iff hg).mpr hs⟩, fun s hs => ?_⟩
    obtain ⟨pa, hpa, hop, hhop, hw⟩ := (Run.Gave.carries_iff hg).mp hs
    obtain ⟨p, t, ht, hb⟩ := hall pa (List.mem_of_getElem? hpa) hop hhop hw
    exact ⟨p, t, ht.1, Run.TookVia.carries hpa hhop hw ht, hb⟩
  | once =>
    rintro w l s d d' ⟨h, g, hg, -, rfl⟩ ⟨h', g', hg', -, rfl⟩
    exact A.dest hg hg'
  | someShare =>
    intro w p l t ht
    obtain ⟨s, -, hs⟩ := A.onPath ht
    refine ⟨.inl ⟨s, hs⟩, fun s hs => ?_⟩
    obtain ⟨pa, hop, hpa, -⟩ := A.hop ht hs
    rw [Run.count]
    exact (List.getElem?_eq_some_iff.mp hpa).1
  | whole =>
    refine Rule.whole_of_data (fun _ => rfl) A.noAdd fun w l t ht s hs => ?_
    rw [Run.count] at hs
    obtain ⟨d, hm, -⟩ := A.took w .write l t ht
    have hpa : (r.paths es l)[s]? = some ((r.paths es l)[s]'hs) := List.getElem?_eq_getElem hs
    obtain ⟨c, x, hc, I, hx, hxp, good⟩ := A.path (List.getElem_mem hs)
    obtain ⟨hop, hhop, hw⟩ := (I.whole w d hm).2 x (.inl hx) _ hxp
    rcases U.own w l t ht _ (List.getElem_mem hs) hop hhop hw with h | ⟨p, t', h, hR⟩
    · exact ⟨.write, t, ht, Run.TookVia.carries hpa hhop hw h, .inl rfl⟩
    · exact ⟨p, t', h.1, Run.TookVia.carries hpa hhop hw h, .inr hR⟩
  | fedLink =>
    intro w p l t h owns s ht htop hl hs
    obtain ⟨pa, hop, hpa, hmem, hhop, rfl, hsrc, hvia⟩ := A.hop ht hs
    have hv : hop.via = .link h := by
      obtain ⟨-, j, owns', hop', his⟩ := hvia
      rw [htop] at hop'
      cases hop'
      cases hv : hop.via with
      | link k => rw [hv] at his; rw [his.1]
      | launch ts => rw [hv] at his; rw [his.1] at hl; simp at hl
    cases hu : hop.giver with
    | none =>
      exact .inl ⟨hsrc.trans (by simp [Hop.src, hu]), U.given l _ hmem hop hhop hu h hv⟩
    | some u =>
      right
      obtain ⟨hon, pre, q, d, post, d', -, -, hd, hf⟩ := A.giver hpa hhop hu
      rw [hv] at hf hvia
      obtain ⟨rfl, -⟩ := Port.meet_via hf
      obtain ⟨h', g, hg⟩ := A.gaveSome u _ l hd
      obtain ⟨rfl, -⟩ := A.same hd hg
      exact ⟨hsrc.trans (by simp [Hop.src, hu, hv]), u, g, hg, (Run.Gave.carries_iff hg).mpr hon, A.order u _ p h' l g t hg hvia⟩
  | fedLaunch =>
    intro w p l t h owns s ht htop hl hs
    obtain ⟨pa, hop, hpa, hmem, hhop, rfl, hsrc, hvia⟩ := A.hop ht hs
    cases hv : hop.via with
    | link k =>
      obtain ⟨-, j, owns', hop', his⟩ := hvia
      rw [htop] at hop'
      cases hop'
      rw [hv] at his
      rw [his.2] at hl
      simp at hl
    | launch ts =>
      cases hu : hop.giver with
      | none => exact .inl (hsrc.trans (by simp [Hop.src, hu]))
      | some u =>
        right
        obtain ⟨hon, -⟩ := A.giver hpa hhop hu
        obtain ⟨h', g, hg, hl', hgt, hR⟩ := A.back hpa hhop hu hv hvia
        exact ⟨u, h', g, hsrc.trans (by simp [Hop.src, hu, hv]), hg, (Run.Gave.carries_iff hg).mpr hon, hl', hgt, hR⟩
  | noFork =>
    intro w w' p p' l t t' s ht ht' hs hs'
    obtain ⟨pa, hop, hpa, hmem, hhop, rfl, hsrc, -⟩ := A.hop ht hs
    obtain ⟨pa', hop', hpa', -, hhop', rfl, hsrc', -⟩ := A.hop ht' hs'
    obtain rfl : pa = pa' := Option.some.inj (hpa.symm.trans hpa')
    obtain ⟨c, x, hc, I, hx, hxp, good⟩ := A.path hmem
    constructor
    · intro e
      exact congrArg Hop.hold (good.src_inj hhop hhop' (hsrc.symm.trans (Eq.trans e hsrc')))
    · intro e
      have := eq_of_nodup good.holds hhop hhop' e
      exact hsrc.trans (this ▸ hsrc'.symm)
  | close =>
    intro w w' p l t s c ht hs hp hc
    exact hc.1 w' p t ht hs hp
  | relay =>
    rintro v w p l u s d c hu hus hv ⟨h, g, hg, -, -⟩ hc
    obtain ⟨pa, hop, hpa, hmem, hhop, hw, hsrc, hvia⟩ := A.hop hu hus
    -- the take, among the threads that got this share, that completes before the give
    obtain ⟨q, u', hu', hx⟩ := A.takeReleased U hvia
    have hus' := Run.TookVia.carries hpa hhop hw hu'
    obtain ⟨pa', hop', hpa', -, hhop', hw', hsrc', -⟩ := A.hop hu'.1 hus'
    obtain rfl : pa = pa' := Option.some.inj (hpa.symm.trans hpa')
    obtain ⟨_, _, -, -, -, -, good⟩ := A.path hmem
    have e : hop' = hop := eq_of_nodup good.holds hhop' hhop (hw'.trans hw.symm)
    have hcu : R l c u' := hc.1 w q u' hu'.1 hus' (by rw [hsrc', e, ← hsrc]; exact hv)
    refine ⟨c, ⟨fun v' q t ht hs hp => ?_, hc.2⟩, .inl rfl⟩
    exact htr _ _ _ _ hcu ((A.close (s := s) htr hx hg).1 v' q t ht hs hp)
  | fenceOut =>
    rintro w m l a s d κ ⟨ha, hka⟩ - ⟨h, g, hg, hs, rfl⟩ hk
    obtain ⟨m', -, ha'⟩ := ha.accessOf A.words
    by_cases hf : ∃ f ∈ es.events, f.inst = some w.1 ∧ FenceFor es f κ l ∧ R l a f ∧ r.Released es R w l f
    · obtain ⟨f, hfm, hfi, hff, haf, hx⟩ := hf
      obtain ⟨g', hg', hR⟩ := hx.before hg
      exact .inl ⟨f, hfm, hfi, hff, haf,
        ⟨h, g', hg', (Run.Gave.carries_iff hg').mpr ((Run.Gave.carries_iff hg).mp hs), hR⟩, f, A.close htr hx hg, .inl rfl⟩
    · exact .inr (.own ⟨ha', hka⟩ hk hg hf)
  | fenceOn =>
    rintro w p l t s κ d ht hs hd ⟨h, g, hg, -, rfl⟩
    obtain ⟨pa, hop, hpa, hmem, hhop, rfl, hsrc, -⟩ := A.hop ht hs
    exact .on hmem hhop (hsrc ▸ hd) hg
  | fenceIn =>
    rintro w m l b κ p t s ⟨hb, hkb⟩ hn ht hs hd
    obtain ⟨m', -, hb'⟩ := hb.accessOf A.words
    obtain ⟨pa, hop, hpa, hmem, hhop, rfl, hsrc, -⟩ := A.hop ht hs
    obtain ⟨q, u, hu, f, hf⟩ := U.fenced m' l b κ pa hop ⟨hb', hkb⟩ hn hmem hhop (hsrc ▸ hd)
    exact ⟨q, u, hu.1, Run.TookVia.carries hpa hhop rfl hu, f, hf⟩
  | residual =>
    intro a ha hai l hl w p t ht
    rcases U.outside a ha hai l hl w p t ht with h | ⟨htm, hacc, hall, hgive⟩
    · exact .inl h
    refine .inr ⟨htm, hacc, fun s hs => ?_⟩
    obtain ⟨pa, hop, hpa, hmem, hhop, rfl, hsrc, -⟩ := A.hop ht hs
    obtain ⟨c, x, hc, I, hx, hxp, good⟩ := A.path hmem
    have G := I.share x (.inl hx)
    obtain ⟨z, pa, rfl⟩ := List.exists_cons_of_ne_nil (List.ne_nil_of_mem hhop)
    have hlast : x.last = some z.hold := (G.path _ hxp).1
    obtain ⟨d, hd⟩ := Option.ne_none_iff_exists'.mp (hall c hc x hx)
    have hgm := G.given d z.hold hd hlast
    obtain ⟨h, g, hg⟩ := A.gaveSome z.hold d l hgm
    have his := A.same hgm hg
    have hz : r.OnPath es z.hold l s := ⟨_, hpa, z, by simp, rfl⟩
    refine ⟨z.hold, es.dest z.hold h, ⟨h, g, hg, (Run.Gave.carries_iff hg).mpr hz, rfl⟩, ?_, fun c hc => hc.2 a hgive⟩
    intro v q u hu hus e
    obtain ⟨pa', k, hpa', -, hk, rfl, hsrc', -⟩ := A.hop hu hus
    obtain rfl : _ = pa' := Option.some.inj (hpa.symm.trans hpa')
    have e : k.src = es.dest z.hold h := hsrc'.symm.trans e
    cases d with
    | link n =>
      obtain ⟨rfl, hl⟩ := his
      have := Hop.src_link (h := h) (by rw [e]; simp [Execution.dest, hl])
      exact G.open_ h hd _ hxp k hk this
    | launch ts =>
      have := (Hop.src_back (u := z.hold) (hop := k) (by rw [e]; simp [Execution.dest, his.1])).1
      have := good.linked.giver_mem hk this
      have hn := good.holds
      rw [List.map_cons, List.nodup_cons] at hn
      exact hn.1 this
  | instRaceFree => exact A.elsewhere .instRaceFree (by simp) _
  | wordsApart => exact A.elsewhere .wordsApart (by simp) _
  | atomics => exact fun _ _ _ _ => .inl rfl
  | wordsGpu => exact A.elsewhere .wordsGpu (by simp) _

end

end MkSpec.Shares
