# interp: the warp interpreter

## Handler contract

Besides the rules in `mod.rs`:

- Start with `active_or_next!(ctx)`.
- A provable kernel bug is an error kind (`OutOfBounds`, `Divergence`, `Protocol`, `Op(Invalid)`, ...); an unmodelled
  case is `support::unsupported`, which the run reports as `incomplete`. Never approximate.
- Memory goes through `support::{resolve, resolve_data, mem_write}`, never raw indices, and every access is reported
  through `support::emit_accesses` with its pointer-operand index (`Access.operand`; 240 and up are reserved).
- Sync state changes only through `support::step` / `step_all` followed by `support::protocol`, so observers see every
  command.
- A global read-modify-write inside an arena shard is a serial point: set `ctx.aux.serial_request` and return
  `Yield(pc)`; the scheduler re-runs it on the main arena (a shard's merge is last-writer-wins).
- Nothing a handler does may depend on whether anyone observes.

## Adding an instruction

1. Add the `Instr` variant (or a `Ptx` op resolved by `semantics`) in `program/instr.rs`, with its `validate.rs`
   rules, and bump `FORMAT_VERSION` in `program/mod.rs` and in `megaverify/check/interp/lowering/program_builder.py`.
2. Write the handler under `handlers/` and its dispatch arm in `handlers.rs`.
3. Lower it in `megaverify/check/interp/lowering` (its `SCHEMA` entry in `program_builder.py`).
4. Add a `ProgramBuilder` scenario in `testutil/scenarios.rs`, list it in `all()` (the worker- and
   observer-independence tests run every scenario), and a behaviour test in `tests/interp_scenarios.rs`.
