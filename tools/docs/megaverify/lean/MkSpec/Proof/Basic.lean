import MkSpec.Spec.Execution

/-! Small facts about the frozen definitions, shared by the proofs. -/

namespace MkSpec

theorem RelPoint.mem {es : Execution} {l : Loc} {x a : Event} {rel : Bool} {sa sx : Scope}
    (h : RelPoint es l x a rel sa sx) (ha : a ∈ es.events) : x ∈ es.events := by
  rcases h with ⟨rfl, -⟩ | ⟨hx, -⟩
  · exact ha
  · exact hx

theorem AcqPoint.mem {es : Execution} {l : Loc} {b y : Event} {acq : Bool} {sb sy : Scope}
    (h : AcqPoint es l b y acq sb sy) (hb : b ∈ es.events) : y ∈ es.events := by
  rcases h with ⟨rfl, -⟩ | ⟨hy, -⟩
  · exact hb
  · exact hy

end MkSpec
