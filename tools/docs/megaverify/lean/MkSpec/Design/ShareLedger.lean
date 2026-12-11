import MkSpec.Proof.OneHop

/-!
PR77 的运行时账本，写到"它凭什么信息做决定"这一层（`inter.rs`、`intra/`）。和规则比出来的不同见 `ledger.md`。

PR77 在引擎里跑一次 kernel，边跑边记：

- 每个字节有几份权限，每份在谁手里，或者交到了哪个 handoff，或者被哪些线程还给了 launch（`Cell`）；
- 每个实例自己的访问，用来查"先 take 后访问"（C1）、"访问完了才 give"（C3）。

这里一个字节的账是一台小机器：来一个 take 或 give 走一步（`Cell.step`），走不动就是拒绝。它和 spec 的账本（`Ledger`）的区别：
spec 的每一份有固定的编号，一开始就定死分几份；PR77 的份数边跑边变（第二个 reader 来拿同一个 handoff，就多发一份）。

主定理 `Accepts.oneHop`：PR77 接受（`Accepts`），它没查、或者查得松的几条（`Unchecked`）也成立，规则就都成立。

没有写进来的：ADD、APPEND 这两种权限，和实例对数据（不是已声明的同步字）做的原子操作（`Accepts.words`）；一个 take 把同一个字节写两遍。一个实例先后从两处拿同一个字节的 R，PR77 记它有两份、要交两次，这里写成
两次持有。
-/

namespace MkSpec.Shares

/-- take 从哪里拿，give 交到哪里：link 的一个 handoff，或者 launch（带上执行的线程）。 -/
inductive Port where
  | link (h : Handoff)
  | launch (ts : List Thread)
  deriving DecidableEq, Repr

/-- 交到 `c` 的一份，从 `d` 拿的 take 拿得到吗，哪些线程拿到：同一个 handoff；launch 的话，是取的线程里自己还过的那些。 -/
def Port.meet : Port → Port → Option Port
  | .link h, .link h' => if h = h' then some (.link h') else none
  | .launch us, .launch ts => if (ts.filter us.contains).isEmpty then none else some (.launch (ts.filter us.contains))
  | _, _ => none

/-- 一份权限走过的一站：从谁（`none`：开局就有）、从哪里、到谁手里。 -/
structure Hop where
  giver : Option Hold
  via : Port
  hold : Hold
  deriving DecidableEq, Repr

/-- 一份权限。 -/
structure Share where
  /-- 最后拿过它的持有；`none`：还没人拿过（task 之外的 init give 交出来的）。 -/
  last : Option Hold
  /-- 在哪里；`none`：还在 `last` 手里。 -/
  place : Option Port
  /-- 它走过的路，从近到远（几份合成一份，就有几条）。只给证明用，账本做决定时不看。 -/
  paths : List (List Hop)
  deriving DecidableEq, Repr

/-- 一个字节的账。 -/
structure Cell where
  /-- 现在发出去的是 R 还是 W。 -/
  mode : Perm
  /-- launch 还能再发 R：从没写过，也没被 init give 交出过。 -/
  root : Bool
  /-- 所有的份。 -/
  live : List Share
  /-- 变成现在这个 `mode` 以来已经被拿走的 R（voucher）：后来的 reader 凭它再拿一份。 -/
  vouchers : List Share
  /-- 已经有人从中拿过的 link handoff。 -/
  taken : List Handoff
  /-- 拿过这个字节的持有。 -/
  seen : List Hold
  deriving DecidableEq, Repr

/-- 账上的一步。一次 take 是一个实例的一组线程一起拿；一次 give 同样。 -/
inductive Move where
  | take (w : Hold) (p : Perm) (d : Port)
  | give (w : Hold) (d : Port)
  deriving DecidableEq, Repr

/-- 从 `d` 拿的 take 里，哪些线程拿得到这一份。 -/
def Share.reach (d : Port) (x : Share) : Option Port := x.place.bind (·.meet d)

/-- 从 `d` 拿的 take，整组线程都拿得到这一份。 -/
def Share.isFor (d : Port) (x : Share) : Bool := x.reach d == some d

def Share.heldBy (w : Hold) (x : Share) : Bool := x.last == some w && x.place.isNone

/-- launch 自己发的一份。 -/
def launchShare : Share := ⟨none, none, [[]]⟩

def Port.isLaunch : Port → Bool
  | .launch _ => true
  | .link _ => false

def Port.note : Port → List Handoff → List Handoff
  | .link h, hs => h :: hs
  | .launch _, hs => hs

/-- `w` 拿到 `x` 以后，它走过的路：多一站；本来就在 `w` 手里的不变。 -/
def Share.on (w : Hold) (d : Port) (x : Share) : List (List Hop) :=
  if x.heldBy w then x.paths else x.paths.map (⟨x.last, (x.reach d).getD d, w⟩ :: ·)

/-- 把 `xs` 里的份都拿过来，合成一份。 -/
def gather (w : Hold) (d : Port) (xs : List Share) : Share := ⟨some w, none, xs.flatMap (·.on w d)⟩

/-- 这一个 take 可以不靠别人交吗：从 launch，R 随便发，W 只有没人碰过的字节；从 link，别人已经从 launch 拿过、从没写过的字节，没有人从
这个 handoff 交过，PR77 也让它拿 R（规则 7 不让）。 -/
def Cell.free (c : Cell) (p : Perm) (d : Port) : Bool :=
  match d with
  | .launch _ => p == .read || c.seen.isEmpty
  | .link _ => p == .read && !c.seen.isEmpty && !(c.live ++ c.vouchers).any (·.isFor d)

def Cell.fresh (c : Cell) (p : Perm) (d : Port) : List Share :=
  if c.root = true ∧ c.free p d = true then [launchShare] else []

/-- 手里已经有一份 R，再从 link 拿 W。 -/
def Cell.upgrade (c : Cell) (w : Hold) (p : Perm) (d : Port) : Bool :=
  p == .write && c.mode == .read && !d.isLaunch && c.live.any (·.heldBy w) && c.live.any (·.isFor d)

/-- 拿（`launcher_take`、`occurrence_take`）。

- 大家都是 R：有一份整组线程都拿得到的，或者这样的一张 voucher，或者 launch 还能发，就多发一份；拿得到的份都收过来合成一份。
- 否则（有人要 W，或者 R、W 换了）：每一份都得整组线程拿得到。从 link 拿 W 的，自己手里的 R 也算（`upgrade`）。 -/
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

/-- 交：手里有，而且那个 handoff 还没人拿过。 -/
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

/-- 开局：没有 init give 的字节，launch 可以发；有的，每个 init give 一份。 -/
def start (es : Execution) (l : Loc) : Cell :=
  let xs := es.initGives.filterMap fun (h, owns) =>
    if owns.any (·.2 == l) then some (⟨none, some (.link h), [[]]⟩ : Share) else none
  { mode := if es.initGives.any (fun (_, owns) => owns.any (· == (.write, l))) then .write else .read
    root := xs.isEmpty, live := xs, vouchers := [], taken := [], seen := [] }

/-! ### 账本走的每一步都留得住的事实 -/

/-- 路上的每一站都是从前一站手里接过来的。 -/
def Linked : List Hop → Prop
  | [] => True
  | hop :: pa => hop.giver = pa.head?.map (·.hold) ∧ Linked pa

/-- 走完 `ms` 以后，从 `d` 拿的 take 经 `via` 拿得到：开局就有的，或者 `u` 交出来的。 -/
def Supplied (ms : List Move) (d via : Port) : Option Hold → Prop
  | none => via = d
  | some u => ∃ d', .give u d' ∈ ms ∧ d'.meet d = some via

/-- 账上确实有这一站：有这次 take，而且它之前给的人交到了它拿得到的地方。 -/
def Fed (ms : List Move) (hop : Hop) : Prop :=
  ∃ pre p d post, ms = pre ++ .take hop.hold p d :: post ∧ Supplied pre d hop.via hop.giver

theorem Fed.mono {ms : List Move} {hop : Hop} (h : Fed ms hop) (ms' : List Move) :
    Fed (ms ++ ms') hop := by
  obtain ⟨pre, p, d, post, rfl, h⟩ := h
  exact ⟨pre, p, d, post ++ ms', by simp, h⟩

/-- 一条路是对的。 -/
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
  /-- 路过的人都交出去了。 -/
  passed : ∀ pa ∈ x.paths, ∀ hop ∈ pa, x.heldBy hop.hold = true ∨ ∃ d, .give hop.hold d ∈ ms

structure Inv (es : Execution) (l : Loc) (ms : List Move) (c : Cell) : Prop where
  share : ∀ x, x ∈ c.live ∨ x ∈ c.vouchers → GoodShare es l ms c x
  seen : ∀ w p d, .take w p d ∈ ms → w ∈ c.seen
  /-- 每次持有至少在一条还在走的路上。 -/
  shown : ∀ w p d, .take w p d ∈ ms → ∃ x ∈ c.live, ∃ pa ∈ x.paths, ∃ hop ∈ pa, hop.hold = w ∧ hop.via = d
  /-- W 拿齐了：以后的每条路都经过它。 -/
  whole : ∀ w d, .take w .write d ∈ ms → c.root = false ∧
    ∀ x, x ∈ c.live ∨ x ∈ c.vouchers → ∀ pa ∈ x.paths, ∃ hop ∈ pa, hop.hold = w
  gone : ∀ w d, .give w d ∈ ms → w ∈ c.seen ∧ ∀ x ∈ c.live, x.heldBy w = false
  /-- 一次持有只有一个 give。 -/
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

/-- 原来的一条路，`w` 拿到以后还在（前面多一站，或者没变）。 -/
theorem Share.on_of_mem {w : Hold} {d : Port} {x : Share} {pa : List Hop} (h : pa ∈ x.paths) :
    ∃ pa' ∈ x.on w d, ∀ hop ∈ pa, hop ∈ pa' := by
  by_cases hh : x.heldBy w = true
  · exact ⟨pa, by rw [Share.on_held hh]; exact h, fun _ h => h⟩
  · exact ⟨_, by rw [Share.on_of_not hh]; exact List.mem_map_of_mem h, fun _ h => List.mem_cons_of_mem _ h⟩

/-- take 合成的一份是好的：它的每一条路，都是拿来的一份的路，前面加上这一站。 -/
theorem gather_good {es : Execution} {l : Loc} {ms : List Move} {c c' : Cell} {w : Hold} {p : Perm} {d : Port}
    {xs : List Share} (hne : xs ≠ [])
    (hxs : ∀ y ∈ xs, y = launchShare ∨ (GoodShare es l ms c y ∧ (y.heldBy w = true ∨
      ((y.reach d).isSome = true ∧ ∀ pa ∈ y.paths, w ∉ pa.map (·.hold)))))
    (hs : c'.seen = w :: c.seen) (ht : c'.taken = d.note c.taken) :
    GoodShare es l (ms ++ [.take w p d]) c' (gather w d xs) := by
  have hs' : ∀ v ∈ c.seen, v ∈ c'.seen := fun v hv => hs ▸ List.mem_cons_of_mem _ hv
  have ht' : ∀ k ∈ c.taken, k ∈ c'.taken := fun k hk => ht ▸ Port.mem_note hk
  -- 每条路：要么本来就在手里，要么前面多了这一站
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

/-- 一次 take 做了什么。 -/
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
  -- `w` 还没交过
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
    · -- 整组线程拿到的那一份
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
  -- 走的路一条没变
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

/-! ### 一条路上没有两站的来处相同 -/

/-- 一站的来处，写成 spec 账本的 `Source`。 -/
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

/-- 交给我的人，在路上我的前面。 -/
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

/-! ### PR77 接受一次执行 -/

/-- 线程 `τ` 的一个 take 或 give 写的是 handoff `h`，账上记的是 `d`。 -/
def Port.Is (es : Execution) (d : Port) (h : Handoff) (τ : Thread) : Prop := match d with
  | .link k => h = k ∧ es.launchHandoff h = false
  | .launch ts => es.launchHandoff h = true ∧ τ ∈ ts

/-- PR77 跑一次 kernel 记下的账。 -/
structure Run where
  /-- 一个事件属于它的实例第几次拿着这个字节。 -/
  turn : Event → Loc → Nat
  /-- 每个字节的 take、give，按送到账本的先后。 -/
  moves : Loc → List Move

namespace Run

variable (r : Run) (es : Execution)

def Did (w : Hold) (m : Mode) (l : Loc) (a : Event) : Prop := AccessOf es w.1 m l a ∧ r.turn a l = w.2

def Took (w : Hold) (p : Perm) (l : Loc) (t : Event) : Prop := TakeOf es w.1 p l t ∧ r.turn t l = w.2

def Gave (w : Hold) (h : Handoff) (l : Loc) (g : Event) : Prop := GiveOf es w.1 h l g ∧ r.turn g l = w.2

/-- `t` 是 `w` 的一个 take，账上从 `via` 来的东西是它拿的。 -/
def TookVia (w : Hold) (p : Perm) (l : Loc) (via : Port) (t : Event) : Prop :=
  r.Took es w p l t ∧ ∃ h owns, t.op = .take h owns ∧ via.Is es h t.thread

/-- 交的时候 `x` 已经完了：交给 link 的，`x` 赶上某个线程的 give；还给 launch 的，`x` 赶上每个线程的 give（§3.5、§3.7）。 -/
def Released (R : Order) (w : Hold) (l : Loc) (x : Event) : Prop := ∀ h g, r.Gave es w h l g →
  (es.launchHandoff h = true → R l x g) ∧ (es.launchHandoff h = false → ∃ g', r.Gave es w h l g' ∧ R l x g')

/-- 跑完以后，字节 `l` 的每一份走过的路。 -/
def paths (l : Loc) : List (List Hop) := match replay (start es l) (r.moves l) with
  | some c => c.live.flatMap (·.paths)
  | none => []

/-- 交到这里的字节欠一个 proxy fence：交的人做过种类 `κ` 的访问，交出之前自己没有 fence；或者他拿来时就欠。 -/
inductive Owes (R : Order) (l : Loc) : Source → Kind → Prop
  | own {w : Hold} {m : Mode} {a : Event} {κ : Kind} {h : Handoff} {g : Event} : r.Did es w m l a → es.kind a l = some κ →
      r.Gave es w h l g →
      ¬ (∃ f ∈ es.events, f.inst = some w.1 ∧ FenceFor es f κ l ∧ R l a f ∧ r.Released es R w l f) → Owes R l (es.dest w h) κ
  | on {pa : List Hop} {hop : Hop} {κ : Kind} {h : Handoff} {g : Event} : pa ∈ r.paths es l → hop ∈ pa → Owes R l hop.src κ →
      r.Gave es hop.hold h l g → Owes R l (es.dest hop.hold h) κ

end Run

/-- PR77 接受：账本走得到底，访问和交接的先后对。`R` 是它认的先后。 -/
structure Accepts (es : Execution) (R : Order) (r : Run) : Prop where
  -- 【账本】
  /-- 每个字节的账走到底，没有一步走不动。 -/
  ledger : ∀ l, (replay (start es l) (r.moves l)).isSome = true
  /-- 账记的就是执行里的 take 和 give。 -/
  took : ∀ w p l t, r.Took es w p l t → ∃ d, .take w p d ∈ r.moves l ∧ r.TookVia es w p l d t
  gave : ∀ w h l g, r.Gave es w h l g → ∃ d, .give w d ∈ r.moves l ∧ d.Is es h g.thread
  gaveSome : ∀ w d l, .give w d ∈ r.moves l → ∃ h g, r.Gave es w h l g
  gaveAll : ∀ w ts l τ, .give w (.launch ts) ∈ r.moves l → τ ∈ ts → ∃ h g, r.Gave es w h l g ∧ g.thread = τ
  -- 【一个实例自己的访问】
  /-- C1：先拿后用。 -/
  covered : ∀ w m l a, r.Did es w m l a → ∃ p t, p.allows m ∧ r.Took es w p l t ∧ BeforeR es R l t a
  /-- C3：访问完了才交。 -/
  released : ∀ w m l a, r.Did es w m l a → r.Released es R w l a
  /-- C3：从 link 的 take，有一个线程的完了才交。 -/
  releasedTake : ∀ w p l h t, r.TookVia es w p l (.link h) t → ∃ q t', r.TookVia es w q l (.link h) t' ∧ r.Released es R w l t'
  -- 【一手交接的两头】
  /-- link：一个 handoff 的每个 give 都 HB 它的每个 take（PR77 靠 barrier 的代、Counter 的字）。 -/
  order : ∀ w v p h l g t, r.Gave es w h l g → r.TookVia es v p l (.link h) t → R l g t
  /-- launch：同一个线程先还后取。 -/
  relaunch : ∀ l pre v p ts post w d h g q t, r.moves l = pre ++ .take v p (.launch ts) :: post → .give w d ∈ pre →
    r.Gave es w h l g → es.launchHandoff h = true → r.TookVia es v q l (.launch ts) t → g.thread = t.thread → R l g t
  -- 【别处查的】
  /-- 实例内的 race（`shadow.rs`）、同步字（Counter 的 C-excl）。 -/
  elsewhere : ∀ q ∈ [Rule.instRaceFree, .wordsApart, .wordsGpu], ∀ L, q.Holds es R L
  /-- 这里只写了没有数据原子操作、没有 ADD 的执行。 -/
  words : StrongOnWords es
  noAdd : ∀ i p l t, TakeOf es i p l t → p ≠ .add

/-- PR77 没查、或者查得比规则松的地方。`ledger.md` 里每一条都有一个小例子。 -/
structure Unchecked (es : Execution) (R : Order) (r : Run) : Prop where
  /-- 从 launch 拿的一份也一样：拿到它的线程，有一个的 take 完了才交（规则 11）。PR77 只看交的线程自己取过没有，所以异步操作完成时交出的查不到。 -/
  released : ∀ w p l ts t, r.TookVia es w p l (.launch ts) t → ∃ q t', r.TookVia es w q l (.launch ts) t' ∧ r.Released es R w l t'
  /-- 从 link 拿到的份有人交（规则 7）。从没写过的字节，PR77 只要有人从 launch 拿过，就让任何 link 拿 R。 -/
  given : ∀ l, ∀ pa ∈ r.paths es l, ∀ hop ∈ pa, hop.giver = none → ∀ h, hop.via = .link h → es.InitGive h l
  /-- 一个线程交出去的每一份，它都排在拿到那一份的线程之后（规则 3）。一组线程从 launch 取，只有其中几个还过，PR77 就当整组都拿到了那一份。 -/
  after : ∀ w h l g, r.Gave es w h l g → (∃ p t, r.Took es w p l t) ∧
    ∀ pa ∈ r.paths es l, ∀ hop ∈ pa, hop.hold = w → ∃ p t, r.TookVia es w p l hop.via t ∧ BeforeR es R l t g
  /-- 一个实例拿 W 的时候，算上的份要么就是这次拿的，要么是它在这之前拿的（规则 6）。PR77 不管先后。 -/
  own : ∀ w l t, r.Took es w .write l t → ∀ pa ∈ r.paths es l, ∀ hop ∈ pa, hop.hold = w →
    r.TookVia es w .write l hop.via t ∨ ∃ p t', r.TookVia es w p l hop.via t' ∧ R l t' t
  /-- proxy fence 由拿到的实例自己做（规则 14）。PR77 接受交接路上任何位置的 fence。 -/
  fenced : ∀ m l b κ pa hop, r.Did es hop.hold m l b → es.needsFence κ b l → pa ∈ r.paths es l → hop ∈ pa →
    r.Owes es R l hop.src κ → ∃ q u, r.TookVia es hop.hold q l hop.via u ∧
      ∃ f ∈ es.events, f.inst = some hop.hold.1 ∧ FenceFor es f κ l ∧ R l u f ∧ BeforeR es R l f b
  /-- task 之外和 take 只能都读；释放 TMEM 的话，每一份都交出来了，所有的 give 都 HB 释放（规则 19）。PR77 漏了一种：task
  之外先读、后来别人从 link 取 W。释放 TMEM 它也不要求交出来。 -/
  outside : ∀ a ∈ es.events, a.inst = none → ∀ l, (l ∈ a.op.reads ∨ l ∈ a.op.writes) → ∀ w p t, r.Took es w p l t →
    (l ∉ a.op.writes ∧ p = .read) ∨
      (es.region l = .tmem ∧ a.op.isAccess = true ∧ (∀ c, replay (start es l) (r.moves l) = some c → ∀ x ∈ c.live, x.place ≠ none) ∧
        ∀ v h g, r.Gave es v h l g → R l g a)

/-! ### 从 PR77 的账记出 spec 的账本

spec 的一份就是 PR77 跑完以后的一条路：一个 R 被两个 reader 用 voucher 各拿一份，就是两条路。 -/

namespace Run

variable (r : Run) (es : Execution)

/-- 第 `s` 条路经过持有 `w`。 -/
def OnPath (w : Hold) (l : Loc) (s : Nat) : Prop := ∃ pa, (r.paths es l)[s]? = some pa ∧ ∃ hop ∈ pa, hop.hold = w

/-- 事件 `e` 属于持有 `w`。 -/
def By (e : Event) (l : Loc) (w : Hold) : Prop := e.inst = some w.1 ∧ r.turn e l = w.2

def carries (e : Event) (l : Loc) (s : Nat) : Prop := ∃ w, r.By e l w ∧ ∃ pa, (r.paths es l)[s]? = some pa ∧
  ∃ hop ∈ pa, hop.hold = w ∧ ∀ h owns, e.op = .take h owns → hop.via.Is es h e.thread

def src (e : Event) (l : Loc) (s : Nat) : Source := match (r.paths es l)[s]? with
  | some pa => match pa.find? (fun hop => e.inst == some hop.hold.1 && r.turn e l == hop.hold.2) with
    | some hop => hop.src
    | none => .fresh
  | none => .fresh

/-- `w` 把第 `s` 份交到了 `d`。 -/
def passes (w : Hold) (l : Loc) (s : Nat) (d : Source) : Prop := ∃ h g, r.Gave es w h l g ∧ r.carries es g l s ∧ d = es.dest w h

/-- 收尾：排在下家的每个 take 之前的事件（最后一手的，排在所有 give 都赶上的事件之前）。 -/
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

/-- 一条路是对的，并且它是活着的某一份的。 -/
theorem Accepts.path (A : Accepts es R r) {l : Loc} {pa : List Hop} (h : pa ∈ r.paths es l) :
    ∃ c x, replay (start es l) (r.moves l) = some c ∧ Inv es l (r.moves l) c ∧ x ∈ c.live ∧ pa ∈ x.paths ∧
      GoodPath (r.moves l) c pa := by
  obtain ⟨c, hc⟩ := Option.isSome_iff_exists.mp (A.ledger l)
  have I : Inv es l (r.moves l) c := by simpa using replay_inv (start_inv es l) hc
  simp only [Run.paths, hc, List.mem_flatMap] at h
  obtain ⟨x, hx, hpa⟩ := h
  exact ⟨c, x, hc, I, hx, hpa, ((I.share x (.inl hx)).path pa hpa).2⟩

/-- 每个 take 都拿到了一份。 -/
theorem Accepts.onPath (A : Accepts es R r) {w : Hold} {p : Perm} {l : Loc} {t : Event} (ht : r.Took es w p l t) :
    ∃ s, r.OnPath es w l s ∧ r.carries es t l s := by
  obtain ⟨d, hm, hd⟩ := A.took w p l t ht
  obtain ⟨c, hc⟩ := Option.isSome_iff_exists.mp (A.ledger l)
  have I : Inv es l (r.moves l) c := by simpa using replay_inv (start_inv es l) hc
  obtain ⟨x, hx, pa, hpa, hop, hhop, hw, hv⟩ := I.shown w p d hm
  have : pa ∈ r.paths es l := by simp only [Run.paths, hc, List.mem_flatMap]; exact ⟨x, hx, hpa⟩
  obtain ⟨s, hs⟩ := List.mem_iff_getElem?.mp this
  exact ⟨s, ⟨pa, hs, hop, hhop, hw⟩, Run.TookVia.carries hs hhop hw (hv ▸ hd)⟩

/-- 一个 take 拿到第 `s` 份：它就是第 `s` 条路上的一站。 -/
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

/-- 交给 `hop` 的上家，在同一条路上，交到了这里。 -/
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

/-- 一次持有的 give 都交到同一个地方。 -/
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

/-- launch 的一站：取的线程自己还过，还在取之前。 -/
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

/-- 交的时候已经完了的事件，排在下家的 take 之前。 -/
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

/-- 交的时候已经完了的事件，排在一个 give 之前。 -/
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

/-- 没有 ADD，一条路一份。 -/
theorem Run.count {l : Loc} : (r.ledger es R).count l = (r.paths es l).length := Nat.mul_one _

/-- **PR77 接受、它没查的几条（`Unchecked`）也成立，就满足 spec 的规则**。 -/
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
    -- 拿到这一份的线程里，完了才交的那个 take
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
