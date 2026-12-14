# interp-rs: the mkcheck interpreter

`megaverify/check/interp/lowering` lowers a TIRx kernel to a `Program` (bytecode);
these crates execute it and report every memory access and synchronization
event to an observer.

| crate | role |
|---|---|
| `numsim-types` | leaf vocabulary (`Dtype`, `Ty`, `WarpValue`, `WarpMask`) |
| `numsim-oplib` | numerics and addressing kernels (cvt, fp8/fp4, MMA, TMA, warp lane math) |
| `numsim-core` | `program` (the contract), `interp`, `sched`, `arena`, `sync`, `semantics` (each instruction's numerics), `observe`; `testutil` (feature `testutil`, the integration tests' scenarios) |
| `mkcheck` | the MK checker: it reads the interpreter's effects (tools/docs/megaverify/effect-contract.md) and checks them (modules: tools/docs/megaverify/checker-design.md §7) |
| `mkcheck-py` | the Python extension `mkcheck_native` (`megaverify/check/interp/native.py` builds it) |

The numsim crates are vendored from TIRx-harness PR #1 (see `megaverify/check/native/UPSTREAM.md`); `mkcheck` is this
repository's.

```bash
cargo test --release            # every crate
cargo build --release -p mkcheck-py --features extension-module
```

The program format (what lowering must produce) is specified in `numsim-core/src/program/`, and what an
observer may rely on in `numsim-core/src/observe.rs`.
