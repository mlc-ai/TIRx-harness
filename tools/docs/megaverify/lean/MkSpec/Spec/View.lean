import MkSpec.Spec.Correct

/-!
The shape every rule set has. The point of permissions is that no rule compares the accesses of two
instances. So a rule sees the launch's takes, gives and proxy fences, and either its own instance's events or the
events outside every instance, and HB only among what it sees. The one thing it learns about another instance's
accesses is the tag of a give (`tagOf`), fixed here: one bit per byte the give hands over and access kind. The
happens-before a rule sees has only the edges every timing of the program has, and between clusters only a Counter
handoff's own (`XHB`).
-/

namespace MkSpec

def Op.givesLoc : Op → Loc → Bool
  | .give _ owns, l => owns.any (·.2 == l)
  | _, _ => false

/-- A give's tag, fixed here so that no rule chooses what it carries: whether the giver made, before the give, an
access of kind `k` to byte `l` (which the give hands over) that no proxy fence covers between the access and the
give. -/
def tagOf (es : Execution) (g : Event) (l : Loc) (k : Kind) : Prop :=
  g.op.givesLoc l = true ∧ g.inst ≠ none ∧
    ∃ a ∈ es.events, a.inst = g.inst ∧ es.kind a l = some k ∧ XHB es l a g ∧
      ¬ ∃ f ∈ es.events, FenceFor es f k l ∧ XHB es l a f ∧ XHB es l f g

structure LinkView where
  /-- The declared synchronization words. -/
  words : List (Loc × Nat)
  /-- The agents whose accesses are in the async proxy. -/
  asyncAgents : List Thread
  /-- Where threads and bytes are. -/
  ctaOf : Thread → Nat
  clusterOf : Thread → Nat
  region : Loc → Region
  ctaCluster : Nat → Nat
  links : List Event
  /-- `XHB` for each byte. -/
  hb : Loc → Event → Event → Prop
  /-- The gives' tags. -/
  tag : Event → Loc → Kind → Prop

structure InstView where
  inst : Inst
  own : List Event
  hb : Loc → Event → Event → Prop

def linkView (es : Execution) : LinkView :=
  let links := es.events.filter (·.op.isLink)
  { words := es.words, asyncAgents := es.asyncAgents, ctaOf := es.ctaOf,
    clusterOf := es.clusterOf, region := es.region, ctaCluster := es.ctaCluster, links := links,
    hb := fun l a b => a ∈ links ∧ b ∈ links ∧ XHB es l a b, tag := tagOf es }

def instView (es : Execution) (i : Inst) : InstView :=
  let own := es.events.filter (·.inst == some i)
  let seen := own ++ (linkView es).links
  { inst := i, own := own, hb := fun l a b => a ∈ seen ∧ b ∈ seen ∧ XHB es l a b }

/-- The events outside every instance (Residual), and `XHB` among them and the links. -/
structure ResidualView where
  events : List Event
  hb : Loc → Event → Event → Prop

def residualView (es : Execution) : ResidualView :=
  let ev := es.events.filter (·.inst == none)
  let seen := ev ++ (linkView es).links
  { events := ev, hb := fun l a b => a ∈ seen ∧ b ∈ seen ∧ XHB es l a b }

/-- A rule set: a launch, an instance and a residual judgment, and a protocol judgment, which sees every
synchronization event but no data access (`protocolView`). -/
structure Rules where
  launch : LinkView → Prop
  inst : LinkView → InstView → Prop
  residual : LinkView → ResidualView → Prop
  protocol : Execution → Prop

def Clean (R : Rules) (es : Execution) : Prop :=
  R.launch (linkView es) ∧ (∀ i, R.inst (linkView es) (instView es i)) ∧
    R.residual (linkView es) (residualView es) ∧ R.protocol (protocolView es)

/-- A link view without its tags. -/
def LinkView.untagged (lv : LinkView) : LinkView := { lv with tag := fun _ _ _ => False }

/-- The execution without the accesses `keep` rejects. -/
def dropAccesses (es : Execution) (keep : Event → Bool) : Execution :=
  { es with events := es.events.filter fun e => !e.op.isAccess || keep e }

/-- Each view, tags aside, is unchanged when every access outside its scope is removed: a rule learns nothing
about those accesses, not even through `XHB`. -/
def ViewsLocal : Prop :=
  ∀ es : Execution,
    (linkView (dropAccesses es fun _ => false)).untagged = (linkView es).untagged ∧
    (∀ i, instView (dropAccesses es (·.inst == some i)) i = instView es i) ∧
    residualView (dropAccesses es (·.inst == none)) = residualView es ∧
    protocolView (dropAccesses es fun _ => false) = protocolView es

/-- A give's tag does not depend on another instance's accesses: it is unchanged when every access outside the
giver's instance is removed. (It does depend on proxy fences anywhere, which are link events.) -/
def TagsLocal : Prop :=
  ∀ es g l k i, g.inst = some i → (tagOf (dropAccesses es (·.inst == some i)) g l k ↔ tagOf es g l k)

/-- What a rule set accepts has no error in any timing of its program in which the lanes of each warp stay together,
and none in any timing at all when its generations are fixed without that (`GenOrder`; otherwise W-converge). -/
def Sound (R : Rules) : Prop :=
  ∀ es, IsExecution es → Consistent es → Clean R es → CorrectLockstep es ∧ (GenOrder es → CorrectAll es)

end MkSpec
