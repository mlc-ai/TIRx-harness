# MegaVerify tests

```bash
python -m pytest tools/tests/analysis_tools/megaverify/tcgen -q   # one checker topic while changing the checker
python -m pytest tools/tests/analysis_tools/megaverify -q         # every checker test
```

`mk` in these tests is `tirx_harness.megaverify` (`from tirx_harness import megaverify as mk`).

Class 1 (the verdict independent of the effect delivery order) is tested by `rules/test_delivery_order.py` and
`rules/test_random_programs.py` only: in another order an erroneous kernel may report another of its errors first, so
the rest of the suite asserts its messages in the default order.

The checker's extension (`tools/src/tirx_harness/megaverify/check/native/interp-rs`) is built by cargo on first use
and rebuilt only when its sources change; `MK_CHECK_NATIVE` names a prebuilt library instead.

The tests that run the example kernels live with the examples, under `tests/megaverify` of TIRx-kernels: each example
against its original on the GPU, the link-contract controls of `tools/docs/megaverify/impl-contracts.md`, the
interpreter on whole examples, and the acceptance tools.

## Layout

| Directory | Contents |
|---|---|
| `rules/` | The documented rules: `test_rules.py` (`tools/docs/megaverify/checker-design.md` §6 counterexamples), access resolution, domains and scope, numerical contracts, M-gen; class 1 (a verdict independent of the effect delivery order): `test_delivery_order.py` (scenarios, each in twelve orders) and `test_random_programs.py` (random programs whose verdict must be one in every order) |
| `api/` | The `mk` surface (`task`, `link`, `give`, `take`, `init`), contract lowering, runner mechanics, CUDA lowering of the markers |
| `barrier/` | Mbarrier and NamedBarrier handoffs: arrival counts, arms, remote arrivals, generations, drains |
| `counter/` | Counter publication, weights, resets |
| `scope/` | Cross-CTA scope and word publication |
| `permissions/` | Read shares, partial returns, fragments, lane permissions |
| `asynchronous/` | Completion of bulk, TMA and cp.async work; proxy fences |
| `tcgen/` | TCGEN completion, Tensor Memory, tcgen05 fences across handoffs |
| `metadata/` | Marker-only metadata, descriptors, tensor maps, ordered launches, NVSHMEM |
| `numerical/` | The numerical check (`mk.task(..., ref=...)`): references per Task, block-scaled decoders |
| `pdl/` | Programmatic dependent launch: what a thread may read before `griddepcontrol.wait` |
| `interp/` | The interpreter on cooperative launches |
| `fixtures/` | Kernel fragments taken from real kernels (mega_moe, alphamoe, cuDNN GDN backward, KDA backward) that several tests share |

## Conventions

- A test that expects an error names the error: `error(report, pattern)` asserts the verdict and a pattern of the
  message, so a test cannot pass because the kernel fails for an unrelated reason.
- A negative test has a positive control that differs only in the broken point. Tests of the same kernel and
  inputs share that positive control.
- Keep behavioral contracts and demonstrated regressions. Do not retain deleted-API inventories, source-spelling
  checks, frozen implementation copies, or duplicate launches. Generated IR comparisons must protect an actual
  lowering contract.
- Kernels use the current tirx-lite and `mk` API only: barriers are initialized by the kernel in Residual code
  (`init_barriers`), the launch's pre-completed phases are `give(..., completion="init")`, and the contracts are
  `mk.contracts.Mbarrier`, `Counter` and `NamedBarrier`. A tcgen05 commit names its CTA group on the link
  (`cta_group=`).
- A pattern the API cannot express is not a test.
- A test that fails for a known checker gap stays unchanged and is marked `pytest.mark.xfail(strict=True, reason=...)`
  naming the gap: it reports XPASS, and fails, once the gap is closed.
