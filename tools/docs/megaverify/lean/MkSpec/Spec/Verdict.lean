import MkSpec.Spec.View

/-!
The checker's verdict, for every timing of the program it ran: errors are races and protocol misuse (`ProtocolOK`),
warnings come from owner decisions.
-/

namespace MkSpec

/-- W-scope (owner, 2026-11-21): an arrive by a thread and a wait of one barrier generation in different CTAs, one
of them with cta scope. The barrier edge still counts. An asynchronous completion's arrive is not a thread's: a
cta-scope wait in the barrier's CTA observes it (checker-rules S4). -/
def ScopeWarning (es : Execution) (a b : Event) : Prop :=
  a ∈ es.events ∧ b ∈ es.events ∧ es.ctaOf a.thread ≠ es.ctaOf b.thread ∧
    (¬ ∃ i ∈ es.events, i.op = .issue a.thread) ∧
    ∃ o g rel acq sa sb, a.op = .arrive o g rel sa ∧ b.op = .wait o g acq sb ∧ (sa = .cta ∨ sb = .cta)

/-- `f` stands for `tcgen05.fence::before_thread_sync` after `a`'s operation, issued by `ia`: that fence on the
issuing thread after the issue (it orders the thread's earlier tcgen05 operations, PTX 9.7.16.6.4), or the
observation of the operation by a `tcgen05.commit` (an agent), which implies it. -/
def BeforeSync (es : Execution) (l : Loc) (ia a f : Event) : Prop :=
  f ∈ es.events ∧
    ((f.op = .tcgenFence true ∧ f.thread = ia.thread ∧ ia.idx < f.idx) ∨
      (f.op = .observe a.thread ∧ HB es l a f ∧ ∃ ic ∈ es.events, ic.op = .issue f.thread))

/-- W-tcgen (owner, 2026-11-21): two conflicting Tensor Memory accesses of operations issued by different threads,
the first before the second (`Before`), with no before-sync after the first (`BeforeSync`) ordered before a
`tcgen05.fence::after_thread_sync` of the second's issuing thread ahead of its issue. -/
def TcgenWarning (es : Execution) (a b : Event) : Prop :=
  a ∈ es.events ∧ b ∈ es.events ∧ ∃ l, es.region l = .tmem ∧ ConflictAt es a b l ∧ Before es l a b ∧
    ∃ ia ∈ es.events, ∃ ib ∈ es.events, ia.op = .issue a.thread ∧ ib.op = .issue b.thread ∧
      ia.thread ≠ ib.thread ∧
      ¬ ∃ f1 f2, BeforeSync es l ia a f1 ∧ f2 ∈ es.events ∧ f2.op = .tcgenFence false ∧ f2.thread = ib.thread ∧
        f2.idx < ib.idx ∧ HB es l f1 f2

/-- W-tcgen at a deallocation (checker-rules W-tcgen, 释放): a Tensor Memory access, by an operation another thread
issued, before a deallocation, with no before-sync after the access happening before the deallocation. A
deallocation is the thread's own synchronous write, so it needs no `after_thread_sync`. -/
def DeallocWarning (es : Execution) (a b : Event) : Prop :=
  a ∈ es.events ∧ b ∈ es.events ∧ ∃ l, es.region l = .tmem ∧ ConflictAt es a b l ∧ Before es l a b ∧
    (¬ ∃ i ∈ es.events, i.op = .issue b.thread) ∧
    ∃ ia ∈ es.events, ia.op = .issue a.thread ∧ ia.thread ≠ b.thread ∧ ¬ ∃ f, BeforeSync es l ia a f ∧ HB es l f b

/-- W-ld (#123, owner 2026-12-04): a `tcgen05.ld`'s read `a` of byte `l` and an event `x` that writes or gives `l`, with
the read before `x` (spec §1.1: its issuing thread observes the read right after the issue) and the load's completion
(`done`, which its `wait::ld` observes) not before `x`: only the issuing thread's program order orders the read before
`x`. Through the `wait::ld` the completion also reaches the agents the thread issues after it (`HB.carry`), which the
`wait::ld` itself, an observation, does not. -/
def LdWarning (es : Execution) (a x : Event) : Prop :=
  a ∈ es.events ∧ x ∈ es.events ∧ a.thread ∈ es.ldAgents ∧ ∃ l ∈ a.op.reads,
    (l ∈ x.op.writes ∨ ∃ h owns, x.op = .give h owns ∧ l ∈ owns.map Prod.snd) ∧ Before es l a x ∧
    ¬ ∃ d ∈ es.events, d.thread = a.thread ∧ d.op = .done ∧ Before es l d x

/-- X5: a bulk group the kernel never waited on (its completion is assumed at exit). -/
def BulkUnwaited (es : Execution) : Prop :=
  ∃ i ∈ es.events, ∃ t, i.op = .issue t ∧ t ∈ es.bulkAgents ∧
    ¬ ∃ o ∈ es.events, o.op = .observe t false ∨ o.op = .observe t true

/-- W-value (owner, 2026-11-26): an instruction whose execution or operands depend on a value timing decides (a strong
operation's return value, a cluster launch control response), other than a poll's exit test. Another timing may run
other instructions, which the verdict does not cover. -/
def ValueWarning (es : Execution) : Prop := ∃ e ∈ es.events, es.valueDependent e = true

/-- W-converge (owner, 2026-11-26): `GenOrder` fails, so the barrier generations are fixed only if the lanes of a warp
stay together (for an execution the rules accept, `GenOrderC` holds), e.g. every lane waits but one lane, chosen once,
arrives on the next generation. PTX's independent thread scheduling lets a lagging lane miss two phases; the verdict
assumes it does not. -/
def ConvergeWarning (es : Execution) : Prop := ¬ GenOrder es

/-- The warnings an execution deserves. -/
def Warned (es : Execution) : Prop :=
  (∃ a b, ScopeWarning es a b) ∨ (∃ a b, TcgenWarning es a b) ∨ (∃ a b, DeallocWarning es a b) ∨ BulkUnwaited es ∨
    ValueWarning es ∨ ConvergeWarning es ∨ ∃ a x, LdWarning es a x

/-- The checker rejects an execution when its rules fail. -/
def Rejects (R : Rules) (es : Execution) : Prop := ¬ Clean R es

/-- When the checker does not reject the execution it saw, no timing of the program in which the lanes of each warp
stay together has an error, and without W-converge no timing at all. -/
def SoundVerdict (R : Rules) : Prop := ∀ es, IsExecution es → Consistent es → ¬ Rejects R es →
  CorrectLockstep es ∧ (¬ ConvergeWarning es → CorrectAll es)

end MkSpec
