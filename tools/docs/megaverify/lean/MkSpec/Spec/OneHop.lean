import MkSpec.Spec.View

/-!
纪律 D：一手交接的规则。人话版和例子在 `spec/spec.md` 第 4 节。

每条规则只看一个实例，或者只看一个 give 和它喂的 take。办法是记一本账（`Ledger`）：每个字节的权限分成编好号的几份，
每一份在任何时候只在一个实例手里，于是它的行踪是一条线：开局 → 实例 A → handoff → 实例 B → …… 两个冲突的访问总有共同的一份
（写要拿齐所有的份；读和原子操作见 `Ledger.adders`），所以它们必在某一份的同一条线上，一先一后。每一手的先后靠"收尾"传：
我的访问赶在我的收尾之前，上家的收尾赶在我的收尾之前，我的收尾赶在下家的 take 之前；串起来，前一个访问就先于后一个访问（证明在 `Proof/OneHop.lean`）。
-/

namespace MkSpec

/-- 原来的 D 里，权限 `p` 允许普通访问 `m`。它只有 R 和 W：拿 ADD、APPEND 的实例不能做普通访问。 -/
def Perm.allows : Perm → Mode → Prop
  | .write, _ => True
  | .read, m => m = .read
  | .add, _ | .append, _ => False

/-- 一个实例对一个字节（不是已声明的同步字）做的事。 -/
inductive Use where
  | read
  | write
  /-- 读改写（`atom`、`red`，或者 TMA、bulk copy 的 reduce 对一个元素做的加）。 -/
  | atomic
  deriving DecidableEq, Repr

def Mode.use : Mode → Use
  | .read => .read
  | .write => .write

/-- 权限 `p` 允许做 `m`。 -/
def Perm.permits : Perm → Use → Prop
  | .write, _ => True
  | .read, m => m = .read
  | .add, m => m = .atomic
  | .append, m => m = .write ∨ m = .atomic

/-- 事件对哪些字节做了什么。strong load 算读，strong store 算写，读改写算原子操作。 -/
def Op.use : Op → Option (Use × List Loc)
  | .access m ls => some (m.use, ls)
  | .wordLoad w _ _ _ n => some (.read, List.range' w n)
  | .wordStore w _ _ _ n => some (.write, List.range' w n)
  | .wordRmw w _ _ _ _ n _ => some (.atomic, List.range' w n)
  | _ => none

/-- 实例 `i` 对 `l` 做了 `m`，`l` 不是已声明的同步字（同步字归规则 16、18 管）。 -/
def UseOf (es : Execution) (i : Inst) (m : Use) (l : Loc) (a : Event) : Prop :=
  a ∈ es.events ∧ a.inst = some i ∧ ∃ locs, a.op.use = some (m, locs) ∧ l ∈ locs ∧ wordAt es.words l = none

def AccessOf (es : Execution) (i : Inst) (m : Mode) (l : Loc) (a : Event) : Prop :=
  a ∈ es.events ∧ a.inst = some i ∧ ∃ locs, a.op = .access m locs ∧ l ∈ locs

def TakeOf (es : Execution) (i : Inst) (p : Perm) (l : Loc) (t : Event) : Prop :=
  t ∈ es.events ∧ t.inst = some i ∧ ∃ h owns, t.op = .take h owns ∧ (p, l) ∈ owns

def GiveOf (es : Execution) (i : Inst) (h : Handoff) (l : Loc) (g : Event) : Prop :=
  g ∈ es.events ∧ g.inst = some i ∧ ∃ owns p, g.op = .give h owns ∧ (p, l) ∈ owns

/-- `h` 有一个 init give 交出字节 `l`。 -/
def Execution.InitGive (es : Execution) (h : Handoff) (l : Loc) : Prop :=
  ∃ owns p, (h, owns) ∈ es.initGives ∧ (p, l) ∈ owns

/-- An order on each byte that the discipline is stated over: `XHB` (`OneHop`), or any transitive order inside `PHB`
(what it orders, every timing orders). -/
abbrev Order := Loc → Event → Event → Prop

/-- `Before` through `R`. -/
def BeforeR (es : Execution) (R : Order) (l : Loc) (x b : Event) : Prop :=
  R l x b ∨ ∃ i ∈ es.events, i.op = .issue b.thread ∧ (x = i ∨ R l x i)

/-- `OrderedAt` through `R`, with the proxy fence executed in `a`'s group (its instance, or outside every
instance). -/
def OrderedInR (es : Execution) (R : Order) (l : Loc) (a b : Event) : Prop :=
  BeforeR es R l a b ∧ ∀ k, es.kind a l = some k → es.needsFence k b l →
    ∃ f ∈ es.events, f.inst = a.inst ∧ FenceFor es f k l ∧ BeforeR es R l a f ∧ BeforeR es R l f b

/-! ### 账本 -/

/-- 一份权限的来处（take 从哪里拿到）或去处（give 交到哪里）。 -/
inductive Source where
  /-- 开局就有：launch 开始时的字节，或 task 之外 `completion="init"` 的 give 声明的字节。 -/
  | fresh
  /-- link 的 handoff `h`。 -/
  | link (h : Handoff)
  /-- 实例 `i` 第 `k` 次拿着之后还给 launch 的。launch 的 handoff 编号不说明是谁还的，所以这里记还的人。 -/
  | back (i : Inst) (k : Nat)
  deriving DecidableEq, Repr

/-- 一次持有：（实例，第几次拿到这个字节）。次数从 0 数；字节交出去以后又拿回来，次数加一。 -/
abbrev Hold := Inst × Nat

/-- 持有 `w` 交给 handoff `h` 的东西算交到了哪里。 -/
def Execution.dest (es : Execution) (w : Hold) (h : Handoff) : Source :=
  if es.launchHandoff h then .back w.1 w.2 else .link h

/-- 账本：checker（或者 Z3 的题）填的，不是程序写的。 -/
structure Ledger where
  /-- 字节 `l` 的权限排成一张表：`shares l` 列、`adders l` 行，一格是一份；第 `s` 份在第 `s / adders l` 列、第 `s % adders l` 行。
  拿 R 要拿齐一整列，拿 ADD 要拿齐一整行，拿 W 要拿齐整张表：所以几个实例可以各拿一列同时读，或者各拿一行同时加；而一列和一行总有一格相交，
  R 和 ADD 就不能同时拿着。没有 ADD 的字节只有一行，一列就是一份。 -/
  shares : Loc → Nat
  adders : Loc → Nat := fun _ => 1
  /-- 几个实例可以同时对字节 `l` 做原子操作时（`adders l ≠ 1`），这些操作在不在 async proxy 里，作用在哪些字节上。 -/
  atom : Loc → Bool × List Loc := fun l => (false, [l])
  /-- 一个事件（take、give、访问）属于它的实例第几次拿着字节 `l`。 -/
  turn : Event → Loc → Nat
  /-- 字节 `l` 的第 `s` 份：这个 take 拿到它，这个 give 交出它，或者这次访问算在它头上（连带算在哪几份头上，见 `Ledger.On`）。 -/
  carries : Event → Loc → Nat → Prop
  /-- 这个 take 的这一份从哪里来。 -/
  src : Event → Loc → Nat → Source
  /-- 持有 `w` 在字节 `l` 第 `s` 份上的收尾：几个事件，`w` 和它的前任算在这一份头上的访问，都是其中一个或者 HB 其中一个。
  一般就是交出这一份的 give。 -/
  close : Hold → Loc → Nat → Event → Prop
  /-- 交到这个去处的字节 `l` 还欠一个 proxy fence：它的某个前任对它做过种类 `κ` 的访问，交出之前自己没有 fence。 -/
  dirty : Source → Loc → Kind → Prop

namespace Ledger

variable (L : Ledger) (es : Execution)

/-- 字节 `l` 的份数。 -/
def count (l : Loc) : Nat := L.shares l * L.adders l

/-- 持有 `w` 期间对 `l` 的一次访问。 -/
def Access (w : Hold) (m : Use) (l : Loc) (a : Event) : Prop := UseOf es w.1 m l a ∧ L.turn a l = w.2

/-- 持有 `w` 的一个取得 `l` 的 take。 -/
def Take (w : Hold) (p : Perm) (l : Loc) (t : Event) : Prop := TakeOf es w.1 p l t ∧ L.turn t l = w.2

/-- 持有 `w` 的一个把 `l` 交给 handoff `h` 的 give。 -/
def Give (w : Hold) (h : Handoff) (l : Loc) (g : Event) : Prop := GiveOf es w.1 h l g ∧ L.turn g l = w.2

/-- 做 `m` 要一起拿着的份：读是同一列的，原子操作是同一行的，写是全部。 -/
def Mate (l : Loc) (s s' : Nat) : Use → Prop
  | .read => s / L.adders l = s' / L.adders l
  | .atomic => s % L.adders l = s' % L.adders l
  | .write => True

/-- 对 `l` 的一次 `m` 访问 `a` 算在第 `s` 份头上：写算在每一份头上；读和原子操作，账上记在哪一份，就算在那一列、那一行的每一份头上。 -/
def On (m : Use) (l : Loc) (a : Event) (s : Nat) : Prop := m = .write ∨ ∃ s0, L.carries a l s0 ∧ L.Mate l s0 s m

/-- 持有 `w` 有一个 take 拿到了字节 `l` 的第 `s` 份。 -/
def Holds (w : Hold) (l : Loc) (s : Nat) : Prop := ∃ p t, L.Take es w p l t ∧ L.carries t l s

/-- 持有 `w` 把 `l` 的第 `s` 份交到了去处 `d`。 -/
def Passes (w : Hold) (l : Loc) (s : Nat) (d : Source) : Prop :=
  ∃ h g, L.Give es w h l g ∧ L.carries g l s ∧ d = es.dest w h

/-- `x` HB 持有 `w` 交出 `l` 第 `s` 份的某个 give。 -/
def BeforeGive (R : Order) (w : Hold) (l : Loc) (s : Nat) (x : Event) : Prop :=
  ∃ h g, L.Give es w h l g ∧ L.carries g l s ∧ R l x g

/-- `x` 赶上了持有 `w` 在第 `s` 份上的收尾：`x` 就是其中某一个，或者 HB 它。 -/
def Closed (R : Order) (w : Hold) (l : Loc) (s : Nat) (x : Event) : Prop := ∃ c, L.close w l s c ∧ (x = c ∨ R l x c)

end Ledger

/-! ### 规则 -/

/-- 规则的名字；内容在 `Rule.Holds`。 -/
inductive Rule where
  -- 一个实例自己
  | covered | released | held | once | someShare | whole
  -- 一个 give 和它喂的 take
  | fedLink | fedLaunch | noFork | close | relay
  -- proxy fence
  | fenceOut | fenceOn | fenceIn
  -- 交接以外
  | instRaceFree | wordsApart | atomics | wordsGpu | residual
  deriving DecidableEq, Repr

/-- 每条规则说什么，对着账本 `L`。`R` 是 HB（`XHB`，或者包含在 `PHB` 里的任何可传递的序），`BeforeR` 是"先于"
（比 HB 多一条：异步操作的事件排在发出它的指令之后）。`w`、`w'`、`v` 都是一次持有。 -/
def Rule.Holds (es : Execution) (R : Order) (L : Ledger) : Rule → Prop
  -- 【一个实例自己】
  -- 1. 先拿后用：每个访问之前，这次持有有一个 take 拿到了够用的权限，访问算在它拿到的某一份头上。拿的是 APPEND 的话，要一起拿着的份
  -- （写是全部，原子操作是一整行）也都在访问之前拿到了；别的权限在拿的时候就拿齐了（规则 6）。
  | .covered => ∀ w m l a, L.Access es w m l a →
      ∃ p t s, p.permits m ∧ L.Take es w p l t ∧ L.carries t l s ∧ L.carries a l s ∧ BeforeR es R l t a ∧
        (p ≠ .append ∨ ∀ s' < L.count l, L.Mate l s s' m → ∃ q u, L.Take es w q l u ∧ L.carries u l s' ∧ BeforeR es R l u a)
  -- 2. 用完再交：访问算在哪一份头上，交出那一份的话，就要排在交出它的某个 give 之前，并赶上那一份的收尾。
  | .released => ∀ w m l a s d, L.Access es w m l a → L.On m l a s → L.Passes es w l s d →
      L.BeforeGive es R w l s a ∧ L.Closed R w l s a
  -- 3. 手里有才能交（规则 a）：give 至少交出一份（APPEND 可以一份也没有：它说"这里面有我写的"，不说是哪些）；交出的每一份，这次持有
  -- 在 give 之前已经拿到。
  | .held => ∀ w h l g, L.Give es w h l g → ((∃ s, L.carries g l s) ∨ ∃ owns, g.op = .give h owns ∧ (.append, l) ∈ owns) ∧
      ∀ s, L.carries g l s → ∃ p t, L.Take es w p l t ∧ L.carries t l s ∧ BeforeR es R l t g
  -- 4. 一份只交到一个去处：一个 link 的 handoff，或者 launch。（手里有几份的，可以各交各的。）
  | .once => ∀ w l s d d', L.Passes es w l s d → L.Passes es w l s d' → d = d'
  -- 5. 每个 take 拿到至少一份（APPEND 可以一份也没有），份号都在范围内。
  | .someShare => ∀ w p l t, L.Take es w p l t → ((∃ s, L.carries t l s) ∨ p = .append) ∧
      ∀ s, L.carries t l s → s < L.count l
  -- 6. 拿的时候就要拿齐（规则 b 的后半）：W 要拿到所有的份，R 要拿到一整列，ADD 要拿到一整行；每一份要么是这个 take 拿到的，要么这次持有
  -- 之前的 take 已经拿到。APPEND 不用，它到访问的时候才要拿齐（规则 1）。
  | .whole => ∀ w p m l t s s', L.Take es w p l t → p ≠ .append → p.permits m → L.carries t l s → s' < L.count l →
      L.Mate l s s' m → ∃ q t', L.Take es w q l t' ∧ L.carries t' l s' ∧ (t' = t ∨ R l t' t)
  -- 【一个 give 和它喂的 take】
  -- 7. 从 link 拿（规则 b 的前半）：要么是 init give 声明的，要么同一个 handoff 有一个 give 交出了这一份，HB 这个 take。
  | .fedLink => ∀ w p l t h owns s, L.Take es w p l t → t.op = .take h owns → es.launchHandoff h = false →
      L.carries t l s →
      (L.src t l s = .fresh ∧ es.InitGive h l) ∨
      (L.src t l s = .link h ∧ ∃ w' g, L.Give es w' h l g ∧ L.carries g l s ∧ R l g t)
  -- 8. 从 launch 拿（规则 c）：要么没人拿过，要么是某次持有 `w'` 还回来的，而且 take 的线程自己就是还的线程之一。
  | .fedLaunch => ∀ w p l t h owns s, L.Take es w p l t → t.op = .take h owns → es.launchHandoff h = true →
      L.carries t l s →
      L.src t l s = .fresh ∨
      ∃ w' h' g, L.src t l s = .back w'.1 w'.2 ∧ L.Give es w' h' l g ∧ L.carries g l s ∧
        es.launchHandoff h' = true ∧ g.thread = t.thread ∧ R l g t
  -- 9. 不分叉（守恒）：同一个来处的同一份，只有一次持有拿；一次持有的同一份只有一个来处。
  | .noFork => ∀ w w' p p' l t t' s, L.Take es w p l t → L.Take es w' p' l t' → L.carries t l s → L.carries t' l s →
      (L.src t l s = L.src t' l s ↔ w = w')
  -- 10. 收尾了下家才拿：`w` 交出的一份，每个收尾都 HB 拿到这一份的每个 take。
  | .close => ∀ w w' p l t s c, L.Take es w' p l t → L.carries t l s → L.Passes es w l s (L.src t l s) →
      L.close w l s c → R l c t
  -- 11. 上家收尾了我才收尾：`w` 从 `v` 拿到一份，又交了出去，那么 `v` 的每个收尾都赶上 `w` 的收尾。
  | .relay => ∀ v w p l u s d c, L.Take es w p l u → L.carries u l s → L.Passes es v l s (L.src u l s) →
      L.Passes es w l s d → L.close v l s c → L.Closed R w l s c
  -- 【proxy fence：只认访问的两个实例自己做的】
  -- 12. 交出的一方：访问算在哪一份头上，交出那一份的话，就要在访问之后、那一份的 give 之前自己做 fence（也赶上收尾），否则这个
  -- 去处记成欠 fence。
  | .fenceOut => ∀ w m l a s d κ, L.Access es w m l a → L.On m l a s → L.Passes es w l s d → es.kind a l = some κ →
      (∃ f ∈ es.events, f.inst = some w.1 ∧ FenceFor es f κ l ∧ R l a f ∧ L.BeforeGive es R w l s f ∧ L.Closed R w l s f) ∨
        L.dirty d l κ
  -- 13. 欠的 fence 跟着这一份走：拿来时欠，交出去时还欠（中间的实例做的 fence 不算数）。
  | .fenceOn => ∀ w p l t s κ d, L.Take es w p l t → L.carries t l s → L.dirty (L.src t l s) l κ →
      L.Passes es w l s d → L.dirty d l κ
  -- 14. 拿到的一方：拿来时欠 fence，自己的访问又需要它，就要在 take 之后、访问之前自己做。
  | .fenceIn => ∀ w m l b κ p t s, L.Access es w m l b → es.needsFence κ b l → L.Take es w p l t →
      L.carries t l s → L.dirty (L.src t l s) l κ → ∃ q u, L.Take es w q l u ∧ L.carries u l s ∧
      ∃ f ∈ es.events, f.inst = some w.1 ∧ FenceFor es f κ l ∧ R l u f ∧ BeforeR es R l f b
  -- 【交接以外】
  -- 15. 实例内无竞争：同一实例（以及 task 之外）不同线程的冲突事件排好序，需要的 proxy fence 在同一组里执行。
  | .instRaceFree => ∀ a ∈ es.events, ∀ b ∈ es.events, a.inst = b.inst → a.thread ≠ b.thread →
      ∀ l, ConflictAt es a b l → OrderedInR es R l a b ∨ OrderedInR es R l b a
  -- 16. 普通访问不碰已声明的同步字。
  | .wordsApart => ∀ a ∈ es.events, ∀ m locs, a.op = .access m locs → ∀ l ∈ locs, wordAt es.words l = none
  -- 17. 几个实例可以同时做原子操作的字节（不止一行），实例里对它的原子操作都是 gpu scope、在同一个 proxy 里、作用在同样的字节上（于是
  -- 任意两个都道义上强）。
  | .atomics => ∀ w l a, L.Access es w .atomic l a → L.adders l = 1 ∨
      (a.op.wordScope = some .gpu ∧ L.atom l = (es.async a, a.op.wordLocs))
  -- 18. 已声明的同步字上的原子操作都是 gpu scope，恰好作用在整个字上（于是任意两个都道义上强）。
  | .wordsGpu => ∀ a ∈ es.events, ∀ l ∈ a.op.wordLocs, ∀ p, wordAt es.words l = some p →
      a.op.wordScope = some .gpu ∧ a.op.wordLocs = List.range' p.1 p.2
  -- 19. task 之外碰到某个 take 命名的字节：要么两边都只读；要么是 TMEM 的释放，它相当于最后一次 take：这一份最后由持有 `w'`
  -- 交出，没有人再拿，`w'` 的收尾都 HB 它。
  | .residual => ∀ a ∈ es.events, a.inst = none → ∀ l, (l ∈ a.op.reads ∨ l ∈ a.op.writes) →
      ∀ w p t, L.Take es w p l t → (l ∉ a.op.writes ∧ p = .read) ∨
        (es.region l = .tmem ∧ a.op.isAccess = true ∧ ∀ s, L.carries t l s →
          ∃ w' d, L.Passes es w' l s d ∧ (∀ v q u, L.Take es v q l u → L.carries u l s → L.src u l s ≠ d) ∧
            ∀ c, L.close w' l s c → R l c a)

/-- 账本 `L` 对得上所有规则。 -/
def OneHopWith (es : Execution) (R : Order) (L : Ledger) : Prop := ∀ r : Rule, r.Holds es R L

/-- 纪律 D：有一本账对得上所有规则。D，加上协议（`ProtocolOK`）、`GenOrderC`、`CounterFixed`，任何时序下都没有错误（`correct_of_oneHop`）。 -/
def OneHop (es : Execution) : Prop := ∃ L, OneHopWith es (XHB es) L

end MkSpec
