import MkSpec.Spec.RaceFree
import MkSpec.Spec.GenOrder

/-!
Every timing of one program (owner, 2026-11-26: the checker sees one execution and answers for every timing of the
same instructions and addresses; an instruction whose execution or operands depend on what a strong operation
returned is a warning, `ValueWarning`).

What timing decides: which generation each arrive and `expect_tx` joins and each wait observes, the coherence order
of each word and which write each strong load reads, when asynchronous operations complete, and whether a wait never
returns. The program decides the rest (`Retimed`).

The engine's execution is one linearization (docs/effect-contract.md §5): synchronization operations take effect in
one order (`Timed`), each barrier operation on its object's state at that moment, each operation on a Counter word on
the word's value at that moment. Data accesses have no place in that order; HB orders them.
-/

namespace MkSpec

/-- No error: race-free, the boundary protocols kept (no deadlock, no protocol misuse, no asynchronous work but a
bulk group running at exit), and no data access on a synchronization word. -/
def Correct (es : Execution) : Prop := RaceFree es ∧ ProtocolOK es ∧ WordsUntouched es

/-- `τ` is the order in which the synchronization operations took effect. -/
structure Timed (es : Execution) (τ : Event → Nat) : Prop where
  inj : ∀ a ∈ es.events, ∀ b ∈ es.events, a.op.isAccess = false → b.op.isAccess = false → τ a = τ b → a = b
  phys : ∀ a b, PhysEdge es a b → τ a < τ b
  /-- A contribution joins the current generation: every earlier one closed before it, and the contributions to its
  own that came before it do not close it. -/
  current : ∀ o g, ∀ c ∈ es.contribs o g, (∀ g' < g, es.ClosedBefore τ o g' (τ c)) ∧
    ¬ es.Closes o g ((es.contribs o g).filter fun c' => decide (τ c' < τ c))
  /-- A generation needs at least one arrival. -/
  countPos : ∀ o g, 0 < es.count o g
  /-- A parity wait observes the generation that was the last to close when it returned (`initWait`: none had). -/
  parity : ∀ w ∈ es.events, es.ownPhase w = false →
    (∀ o g acq s, w.op = .wait o g acq s → es.ClosedBefore τ o g (τ w) ∧ ¬ es.ClosedBefore τ o (g + 1) (τ w)) ∧
    (∀ o acq s, w.op = .initWait o acq s → ¬ es.ClosedBefore τ o 0 (τ w))
  /-- Any other wait observes, once it closed, the generation its thread's latest arrive on the object joined. -/
  own : ∀ w ∈ es.events, es.ownPhase w = true → ∀ o g acq s, w.op = .wait o g acq s →
    es.ClosedBefore τ o g (τ w) ∧ ∃ a ∈ es.events, a.thread = w.thread ∧ a.idx < w.idx ∧
      (∃ rel s', a.op = .arrive o g rel s') ∧
      ∀ a' ∈ es.events, a'.thread = w.thread → a.idx < a'.idx → a'.idx < w.idx → ∀ g' rel' s'', a'.op ≠ .arrive o g' rel' s''
  /-- An observation returns after the completion it observes. -/
  observed : ∀ b ∈ es.events, ∀ t r, b.op = .observe t r →
    ∃ d ∈ es.events, d.thread = t ∧ (r = false ∧ d.op = .done ∨ r = true ∧ d.op = .doneRead)
  /-- A Counter word's writes take positions in the order they take effect, and a load reads the last write before
  it (gpu-scope operations on one global word take effect at one place). -/
  coherent : ∀ w, es.CounterWord w →
    (∀ e ∈ es.writesOf w, ∀ c rel rmw s, e.op.wordWrite = some (w, c, rel, rmw, s) →
      c = ((es.writesOf w).filter fun e' => decide (τ e' < τ e)).length + 1) ∧
    ∀ e ∈ es.events, ∀ r acq s n, e.op = .wordLoad w r acq s n →
      r = ((es.writesOf w).filter fun e' => decide (τ e' < τ e)).length
  /-- Happens-before between operations on one Counter word is the order they take effect in (PTX coherence). -/
  hbTime : ∀ w, es.CounterWord w → ∀ a b, a.op.target = some (false, w) → b.op.target = some (false, w) →
    HB es w a b → τ a < τ b
  /-- A give's read-modify-write leaves what it read plus what it adds. -/
  adds : ∀ e w T c, es.CounterGive e w T c → es.value e = es.valueAt w (c - 1) + es.addend e
  /-- A Counter take's load returns once the word reached the target (impl-contracts §2: `value ≥ target`). -/
  poll : ∀ e w T r, es.CounterRead e w T r → T ≤ es.valueAt w r


/-! ### Another timing of the same program -/

/-- Two operations are one instruction, up to what timing decides. A parity wait keeps its parity (`initWait` has
the parity of the phase before generation 0). -/
def Op.Retime (own : Bool) : Op → Op → Prop
  | .arrive o _ rel s, .arrive o' _ rel' s' => o = o' ∧ rel = rel' ∧ s = s'
  | .expectTx o _, .expectTx o' _ => o = o'
  | .wait o g acq s, .wait o' g' acq' s' => o = o' ∧ acq = acq' ∧ s = s' ∧ (own = false → g % 2 = g' % 2)
  | .wait o g acq s, .initWait o' acq' s' => o = o' ∧ acq = acq' ∧ s = s' ∧ own = false ∧ g % 2 = 1
  | .initWait o acq s, .wait o' g' acq' s' => o = o' ∧ acq = acq' ∧ s = s' ∧ own = false ∧ g' % 2 = 1
  | .wordStore w _ rel s n, .wordStore w' _ rel' s' n' => w = w' ∧ rel = rel' ∧ s = s' ∧ n = n'
  | .wordRmw w _ rel acq s n ret, .wordRmw w' _ rel' acq' s' n' ret' =>
      w = w' ∧ rel = rel' ∧ acq = acq' ∧ s = s' ∧ n = n' ∧ ret = ret'
  | .wordLoad w _ acq s n, .wordLoad w' _ acq' s' n' => w = w' ∧ acq = acq' ∧ s = s' ∧ n = n'
  | a, b => a = b

/-- `e'` of `es'` runs the instruction `e` of `es` ran, with the same operands, up to what timing decides. -/
def Execution.SameInstr (es es' : Execution) (e e' : Event) : Prop :=
  e'.thread = e.thread ∧ e'.idx = e.idx ∧ e'.inst = e.inst ∧ Op.Retime (es.ownPhase e) e.op e'.op ∧
    es'.call e' = es.call e ∧ es'.arrivals e' = es.arrivals e ∧ es'.txBytes e' = es.txBytes e ∧ es'.addend e' = es.addend e ∧
    es'.ownPhase e' = es.ownPhase e ∧ es'.valueDependent e' = es.valueDependent e ∧
    ∀ w c rel s, e.op.wordWrite = some (w, c, rel, false, s) → es'.value e' = es.value e

/-- The instruction `e` of `es` ran in `es'`. -/
def Execution.Ran (es es' : Execution) (e : Event) : Prop := ∃ e' ∈ es'.events, es.SameInstr es' e e'

/-- Generation `c` of `o` is current when `es` ends: every earlier one closed, it did not. -/
def Execution.CurrentAtEnd (es : Execution) (o : Obj) (c : Nat) : Prop := (∀ g < c, es.Closed o g) ∧ ¬ es.Closed o c

/-- In `es'`, instruction `b` of `es`, which returns only once something happened, never returns. -/
def Blocked (es es' : Execution) (b : Event) : Prop :=
  (∀ o g acq s, b.op = .wait o g acq s → es.ownPhase b = false → ∃ c, es'.CurrentAtEnd o c ∧ c % 2 = g % 2) ∧
  (∀ o acq s, b.op = .initWait o acq s → ∃ c, es'.CurrentAtEnd o c ∧ c % 2 = 1) ∧
  (∀ o g acq s, b.op = .wait o g acq s → es.ownPhase b = true →
    ∃ a ∈ es'.events, a.thread = b.thread ∧ a.idx < b.idx ∧ (∃ g' rel s', a.op = .arrive o g' rel s' ∧ ¬ es'.Closed o g') ∧
      ∀ a' ∈ es'.events, a'.thread = b.thread → a.idx < a'.idx → a'.idx < b.idx → ∀ g'' rel' s'', a'.op ≠ .arrive o g'' rel' s'') ∧
  (∀ t r, b.op = .observe t r → ¬ ∃ d ∈ es'.events, d.thread = t ∧ (r = false ∧ d.op = .done ∨ r = true ∧ d.op = .doneRead)) ∧
  (∀ w T r, es.CounterRead b w T r → es'.valueAt w (es'.writesOf w).length < T)

/-- `es'` runs the program `es` ran, with another timing: the same launch, and each thread runs the same
instructions with the same operands, up to an instruction it never returns from. -/
structure Retimed (es es' : Execution) : Prop where
  launch : es'.words = es.words ∧ es'.asyncAgents = es.asyncAgents ∧ es'.via = es.via ∧ es'.txAgents = es.txAgents ∧
    es'.bulkAgents = es.bulkAgents ∧ es'.launchValue = es.launchValue ∧ es'.declared = es.declared ∧
    es'.count = es.count ∧ es'.ctaOf = es.ctaOf ∧ es'.clusterOf = es.clusterOf ∧ es'.region = es.region ∧
    es'.ctaCluster = es.ctaCluster ∧ es'.execOnly = es.execOnly ∧ es'.senseWord = es.senseWord ∧
    es'.pubWord = es.pubWord
  same : ∀ e' ∈ es'.events, ∃ e ∈ es.events, es.SameInstr es' e e'
  /-- A thread runs a prefix of its instructions, and an asynchronous operation runs only once issued. -/
  pre : ∀ e ∈ es.events, ∀ f ∈ es.events, e.thread = f.thread → e.idx < f.idx → es.Ran es' f → es.Ran es' e
  issued : ∀ i ∈ es.events, ∀ e ∈ es.events, i.op = .issue e.thread → es.Ran es' e → es.Ran es' i
  /-- A thread that stopped early never returns from the instruction where it stopped. -/
  stuck : ∀ t ∈ es'.stuck, ∃ b ∈ es.events, b.thread = t ∧ ¬ es.Ran es' b ∧ es.Blocking b ∧ Blocked es es' b ∧
    ∀ e ∈ es.events, e.thread = t → e.idx < b.idx → es.Ran es' e
  /-- Any other thread runs every instruction; an asynchronous operation, once issued. -/
  finished : ∀ e ∈ es.events, e.thread ∉ es'.stuck → (∀ i ∈ es.events, i.op = .issue e.thread → es.Ran es' i) →
    es.Ran es' e

/-- In timing `τ'` of `es'`, the lanes of each warp stayed together as in `es`: a lane reaches a step only after
the blocking operations of its warp at earlier steps returned. -/
def Lockstep (es es' : Execution) (τ' : Event → Nat) : Prop :=
  ∀ a b, es.ConvEdge a b → ∀ b' ∈ es'.events, es.SameInstr es' b b' →
    ∃ a' ∈ es'.events, es.SameInstr es' a a' ∧ τ' a' < τ' b'

/-- The execution is one the hardware can produce, with the lanes of each warp together as the engine runs them
(the engine runs a warp's steps in order). -/
def Consistent (es : Execution) : Prop := ∃ τ, Timed es τ ∧ Lockstep es es τ

/-- No error in the execution, nor in any timing of its program that `A` admits. -/
def CorrectUnder (A : Execution → (Event → Nat) → Prop) (es : Execution) : Prop :=
  Correct es ∧ ∀ es' τ', IsExecution es' → Timed es' τ' → A es' τ' → Retimed es es' → Correct es'

/-- No error in any timing of the program. -/
def CorrectAll (es : Execution) : Prop := CorrectUnder (fun _ _ => True) es

/-- No error in any timing of the program in which the lanes of each warp stay together. -/
def CorrectLockstep (es : Execution) : Prop := CorrectUnder (Lockstep es) es

end MkSpec
