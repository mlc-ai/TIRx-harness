# Lowering: TIRx -> `Program`

Turns a concrete `tvm_tirx` 0.1.0 `Function` into a `Module` of `Program`s
(the Rust contract in `megaverify/check/native/interp-rs/numsim-core/src/program/`).

## Invariants

- **Fail closed.** A form the lowering cannot represent records a reason
  (`raise _Unsupported(node, reason)` inside a handler) and emits an
  `Unsupported` instruction; it never approximates. Unknown statement kinds,
  builtins and PTX forms outside the TVM table all land there.
- **Guarded ops run inside their guard.** A predicated PTX op is wrapped whole
  in `If(pred)` (`lower_ptx`): operands, addresses and write-backs are not
  evaluated by predicated-off lanes. `if_then_else` with impure arms lowers
  to `If`/`Else`, never `Select`.
- **One logical buffer per pointer operand.** `site(..., operands=)` fills
  `SiteInfo.buffers` in PTX operand order with the root buffer of each view
  chain; the view's own name goes to the site text.
- **Offsets count `dtype.elem`.** Load/Store offsets are in scalar elements of
  the buffer's element type, not vector elements.
- **Pools are their allocation.** A view never grows its pool; a zero-extent
  pool is sized by its views.

## Adding an op

1. A pure helper's `builtins.HELPERS` entry is implemented in the core's
   semantics.
2. Emit existing `Instr` variants. A new engine-visible effect needs a new
   variant in `program/instr.rs` (bump `FORMAT_VERSION` on both sides) and its
   `SCHEMA` entry in `program_builder.py`.
3. Lint with `ruff check megaverify/check/interp` and `ruff format megaverify/check/interp`.
