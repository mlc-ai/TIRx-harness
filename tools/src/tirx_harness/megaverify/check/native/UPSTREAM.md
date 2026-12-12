# Native checker provenance

| component | source | pinned revision/version |
|---|---|---|
| compiler IR/runtime | `apache/tvm-tirx` | `apache-tvm-tirx==0.1.0` |
| FFI | `apache/tvm-ffi` | `0.1.16` |
| interpreter | TIRx-harness PR #1 (`refactor/clean-core`) | `27755bb0` |

## Interpreter

The interpreter's sources come from TIRx-harness PR #1 (`refactor/clean-core` at `27755bb0`), which is not on
this repository's main (NumSim here uses `numsim/engine-rs` instead):

| here | PR path (under `tirx_harness/src/tirx_harness/numsim/`) | changes when vendored |
|---|---|---|
| `interp-rs/numsim-types`, `numsim-oplib` | `core-rs/numsim-types`, `core-rs/numsim-oplib` | benches dropped |
| `interp-rs/numsim-core` | `core-rs/numsim-core` | `racecheck/`, `synccheck/` and their tests and benches dropped; `FenceKind::ReleaseSharedCta`; `FORMAT_VERSION` 4 |
| `interp-rs/mkcheck-py` | `core-rs/numsim-py` | racecheck/synccheck modes dropped; module `mkcheck_native` |
| `megaverify/check/interp/lowering` | `v2/lowering` | ported to `tvm_tirx` 0.1.0; tile forms, owner transport, TMEM views, `tvm_access_ptr` and `cuda.func_call` helpers dropped |
| `megaverify/check/interp/bind.py` | `v2/run.py` (input binding) | takes the module document |

`interp-rs/mkcheck` is MegaVerify's checker, which reads the interpreter's
effects.

Upstream also keeps an executable spec of the synchronization protocols
(`numsim-sync-ref`) and a differential test of `numsim-core/src/sync` against
it. Neither is vendored: check a change to a protocol's semantics against them.
