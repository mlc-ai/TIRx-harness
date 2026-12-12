# Lean proof behind the share ledger

This is a self-contained Lean 4 project. It defines what a correct execution is, states the 19 one-hop rules that a
checker of give/take handoffs enforces, proves that the rules imply correctness, and models MegaVerify's share ledger
(`inter.rs` and `intra/` under `tools/src/tirx_harness/megaverify/check/native/interp-rs/mkcheck/src/`) to prove that
what the ledger accepts meets the rules, given six conditions the ledger does not check.

- `MkSpec/Spec/`: the definitions: executions, races, protocols, orders, and the rules (`Spec/OneHop.lean`).
- `MkSpec/Proof/`: the lemmas.
- `MkSpec/Design/ShareLedger.lean`: the model of the ledger.
- `MkSpec.lean`: the headline theorems.

Many comments in the Lean files are in Chinese. They are left as written.

## What is proven

The three theorems below use only Lean's standard axioms (`propext`, `Classical.choice`, `Quot.sound`). There is no
`sorry`.

- `MkSpec.correct_of_oneHop`: if a ledger satisfies the 19 one-hop rules (`OneHopWith`), the execution has no error
  (no race, no protocol violation, no data access to a synchronization word) in any timing of the same program in
  which the lanes of each warp stay together. If the generation order below also lies inside `SB`, there is no error in
  any timing at all. The premises:
  - the execution is well formed and one the hardware can produce (`IsExecution`, `Consistent`);
  - the order the rules use is transitive and inside `PHB` (happens-before through edges that every timing has);
  - the protocols hold (`ProtocolOK`: no deadlock, no protocol misuse, no asynchronous work left running at exit
    except a bulk group);
  - the program fixes the Counter positions (`CounterFixedWith`, over an order inside `PHB`);
  - the program fixes the barrier generations (`GenOrderWith`, over a synchronization order inside `SBc`).
- `MkSpec.Shares.Accepts.oneHop`: if the ledger model accepts a run (`Accepts`) and the six conditions it does not
  check hold (`Unchecked`, below), then the ledger built from the run satisfies the 19 rules, for any transitive order.
  `Accepts` also assumes what the Rust checks elsewhere: races inside an instance and the use of synchronization words
  (rules 15, 16 and 18). It also assumes that no take is ADD, and that atomics in a task touch only declared
  synchronization words.
- `MkSpec.correct_of_shares`: the two combined. If the ledger accepts a run, `Unchecked` holds, and the premises above
  hold, then there is no error.

## What is not proven

- The Rust code is not proven to implement the Lean model. That link rests on tests.
- The model describes PR77's ledger as of commit `597310eb`, the original PR. It has not been updated for the commits
  after it.
- ADD and APPEND are not covered by `Accepts.oneHop`. `Accepts` rules out ADD takes, and the model has no shared
  APPEND: an APPEND take must collect every share, as a W take does. The model also leaves out a take that names the
  same byte twice.
- The premises about protocols, Counter positions and barrier generations are checked by other parts of the Rust,
  which are not modeled here.

## What the ledger does not check (`Shares.Unchecked`)

Each field is a condition that PR77's ledger, as of `597310eb`, did not check or checked more loosely than the rule.
The table shows whether the Rust on this branch (`d153e5a9`) now checks it. "Checked" means the Rust has a check for
the condition and a test exercises it. It does not mean the check is proven to match the field.

| Field | Rule | What it requires | Rust at `d153e5a9` | Evidence |
|---|---|---|---|---|
| `released` | 11 | For a share taken from the launch, the take by one of the threads that got it is ordered before the share is given on. PR77 only asked whether the giving thread took the share itself, so a give at an asynchronous operation's completion was not checked. | Partly. Since `098730a1`, a give at a target completion must happen after the accesses that threads made before returning the bytes to the launch. This catches the known race: a write released only by a later asynchronous completion. Whether every case of the rule is caught has not been established. | `intra/give.rs` (the check before "a target completion releases the asynchronous operation's accesses only"); `asynchronous/test_target_give_after_launcher_return.py::test_a_write_beside_the_copy_is_not_released_by_its_completion` |
| `given` | 7 | A share taken from a link was given there, or comes from an init give. | Not checked. A link take of R on bytes that were never written still succeeds once any instance has taken them from the launch, even if no one gave on that handoff. This is not a race, because the bytes were never written. | `inter.rs`, `occurrence_take`: `run.root == Some(kind)` admits the take. No commit after `597310eb` changes this. |
| `after` | 3 | A thread that gives a share is ordered after the take of that share. | Partly. The known racy cases are checked. A joint launch take that took back a return answers for that return (`098730a1`), also when that take arrives after a link give (`9ee9b0f6`). A second take of bytes the instance already holds in part joins the share (`d153e5a9`). Still accepted: a joint give in which one giving thread is not ordered after the take while another giving thread is. In the known example this is not a race, because the handoff completes only after both threads have given. | `intra/take.rs` `retook`; `rules/test_delivery_order.py::test_a_return_through_a_joint_take_is_not_its_other_lanes_in_every_order`, `::test_a_link_give_of_a_share_another_lane_retakes_in_every_order`, `::test_a_link_give_of_bytes_another_lane_takes_too_in_every_order` |
| `own` | 6 | When an instance takes W and counts shares it already holds, it took each of those shares before the W take. | Checked since `098730a1`. The W take's lanes must be ordered after the instance's takes of the shares it holds, and a share it already gave to another link does not count. | `intra/take.rs` `collects`, `intra/give.rs` `check_collected`; `permissions/test_w_take_counts_held_shares.py::test_a_share_another_lane_took_unordered_with_the_w_take_is_missing`, `::test_a_share_another_lane_gave_to_a_link_is_missing` |
| `fenced` | 14 | A proxy fence that a share owes is made by the instance that receives the share, after its take. | Not checked. The Rust accepts a fence anywhere on the handoff path. Rule 14 is stricter than that by choice. | No commit after `597310eb` changes fence handling. |
| `outside` | 19 | Accesses outside every task (the Residual) and takes of the same bytes are all reads. Freeing Tensor Memory requires every share to be given back, with every give before the free. | Partly. Since `098730a1`, a link take of bytes the Residual read or wrote is an error, as a launch take already was. Freeing Tensor Memory whose shares were not given back is still accepted. The Rust only requires that the operations using that memory have finished. | `inter.rs` `residual_conflict`, called in `occurrence_take`; `rules/test_domains.py::test_a_residual_read_of_bytes_a_link_takes_to_write_is_rejected` |

Known races that the Rust on this branch still reports as clean, all with ADD and so outside `Accepts.oneHop`: two
CTAs adding to the same bytes with `.cta` scope; two adds of different widths; `red` and a TMA reduce on the same bytes.
The last one cannot be shown to be a race under this spec's `RaceFree` either, because the spec has no proxy condition
for two atomics.

Two more races are reported clean in some delivery orders, as in the original PR. First, a second R take inside one
task after a CTA barrier: one thread takes R and gives it to link `h`, another takes R again and reads, and a third
takes W from `h` and writes (6 of 43 delivery orders, the default one included, report clean). Second, in one warp,
lane 0 takes R and gives it to a link, then lanes 0 and 1 take R again and lane 1 reads, while another warp takes W
from the link and writes (about a third of the orders when the link completes late). The fixes tried so far reject
correct mega_moe runs, so they are not in this branch, and there is no test for them yet. They have not been traced
to a field of `Unchecked` or to a gap between the model and the Rust.

## Build

```sh
cd tools/docs/megaverify/lean
lake build
```

[elan](https://github.com/leanprover/elan) installs the toolchain named in `lean-toolchain`
(`leanprover/lean4:v4.36.0`). There are no other dependencies (no Mathlib). A build from scratch takes about 20
seconds on a many-core machine. It prints about 30 linter warnings, such as unused names and unused `simp` arguments,
and no errors.

To check the axioms, build a file containing:

```lean
import MkSpec
#print axioms MkSpec.correct_of_shares
#print axioms MkSpec.correct_of_oneHop
#print axioms MkSpec.Shares.Accepts.oneHop
```

with `lake env lean <file>`.
