# MegaVerify

Import the decomposition API as `from tirx_harness import megaverify as mk`, its
permissions from `tirx_harness.megaverify.permission`, and the check from
`tirx_harness.megaverify.check`. The check executes one launch of a decomposed
kernel on the CPU. See the [runnable example](../components/tools.md#megaverify).

## Tasks

```{eval-rst}
.. autoapifunction:: tirx_harness.megaverify.task
```

Use it as a context manager, `with mk.task(name, item):`, around the code of one
piece of work; tasks do not nest. `item` names the piece, such as a tile index
or a tuple. `ref(item, taken, scalars)` is the task's reference function: it
receives the values the task took, by buffer, and returns the values it gives,
`{buffer: [values per give]}`; `tol` is its `(rtol, atol)` tolerance.
`scope="cluster"` runs the task on the threads of a cluster instead of a CTA.

## Links

```{eval-rst}
.. autoapifunction:: tirx_harness.megaverify.link
```

Returns a {py:class}`~tirx_harness.megaverify.Link`.

`contract` is a class of `mk.contracts`; the remaining arguments go to it, as in
`mk.link(mk.contracts.Mbarrier, full_bar)`. Each contract lowers a give and a
take to the instructions of its synchronization:

| Contract | Give lowering | Take lowering |
| --- | --- | --- |
| `Mbarrier(bar)` | an arrive (see `completion`) | an mbarrier wait |
| `NamedBarrier(count=n)` | `bar.arrive id, n` | `bar.sync id, n` |
| `WarpSync` | nothing | `__syncwarp` |
| `Counter(words)` | an atomic add on a global word | a poll until a count |
| `BulkGroup` | `cp.async.bulk.commit_group` | `cp.async.bulk.wait_group[.read] n` |
| `CpAsyncGroup` | `cp.async.commit_group` | `cp.async.wait_group n` |
| `Lamport(scope=, width=, element=, sentinel=, report=)` | a store of a record | a poll until no element is the sentinel |

`Mbarrier` also covers cluster-scope barriers (`scope="cluster"`), arrivals on
another CTA's barrier (`remote=`), and 2-CTA tcgen05 commits (`cta_group=2`).

`mk.link()` without a contract is the launch: a task takes from it the data no
other task hands over, such as its inputs and outputs, and gives the data back
at its end. It emits no instruction.

The following class is a return type; obtain it from `link` above.

```{eval-rst}
.. autoapiclass:: tirx_harness.megaverify.Link
```

## Give and take

```{eval-rst}
.. autoapifunction:: tirx_harness.megaverify.take
```

```{eval-rst}
.. autoapifunction:: tirx_harness.megaverify.give
```

Pass the link as `b`. `id` names the handoff: a give and a take with the same
`id` are its two ends. `owns` is a permission or a tuple of permissions, `()`
for none. `at` is the position the source's synchronization uses, such as
`(stage, phase)` on an mbarrier; without it, the contract derives the position
from `id`.

On an `Mbarrier` link, `completion` selects the instruction the give lowers to:
`"thread"` (the default) an `mbarrier.arrive`, `"target"` an
`mbarrier.arrive.expect_tx` for `tx` bytes before a TMA copy, `"tcgen05"` a
`tcgen05.commit`, and `"cp_async"` a `cp.async.mbarrier.arrive`.
`completion="init"` emits nothing: it declares the state at launch, such as an
empty ring slot or a zeroed counter. On a `Counter` link, `weight` is the
increment of the give's atomic add. `pred` restricts the give to the lanes
where it holds, as the source's predicated arrive does.

On a `Lamport` link, a record of `width` bytes (default 16) carries its own
readiness: a give stores `width // 4` uint32 words as they are with
`at=(ptr, words)`, and no word may hold the sentinel (default 0x80000000 in
every 4-byte element). `mk.init(link, at=ptr)` stores the sentinel before a
record is reused, and no permission travels (`owns=()`). A take loads one
record with `at=(ptr, w)`; with `report=True` it copies `nbytes` of records
into shared memory with `at=(src, dst, nbytes, bar, phase)` through a
validity-reporting bulk copy on the `layout::v1` mbarrier `bar`, flipping the
caller's phase bit `phase`.

## Permissions

Import `W`, `R`, `ADD`, and `APPEND` from `tirx_harness.megaverify.permission`.
Each covers a region, a slice of a buffer such as `W(buf[0:64])`, in global
memory, shared memory, or Tensor Memory. `W` allows reads and writes by one
holder; `R` allows reads by several holders; `ADD` allows atomic adds and
`APPEND` writes of different bytes, both by several holders.

## Entry point

```{eval-rst}
.. autoapifunction:: tirx_harness.megaverify.check.check
```

Pass a specialized TIRx function as `kernel`; for a TIRx-lite kernel, use
`kernel.func`. Bind all runtime parameters by name in `inputs`, as for
[Synccheck and Racecheck](checkers.md#entry-points). `num_sm` is the number of
SMs the launch runs on: each CTA occupies one SM, and the remaining clusters
start as others finish. `None` runs every CTA at once. `max_workers` is the
number of CPU threads, and `native_loop_iteration_budget` bounds the iterations
of one loop. `execution_context` gives an NVSHMEM kernel its `nvshmem_rank` and
`nvshmem_npes`.

Returns a {py:class}`~tirx_harness.megaverify.check.MkCheckReport`.

## Reports

Inspect `report.verdict` and `report.findings`, save `report.to_dict()`, or call
`report.print()`. `report.require_clean()` raises `CheckError` unless the
verdict is `clean` and there is no finding.

| Verdict | Meaning |
| --- | --- |
| `clean` | Every task and every link passed. |
| `incomplete` | The kernel uses a construct MegaVerify does not support yet; the finding names it. |
| `error` | The check detected a violation. |

Findings have the fields of the [other checkers' findings](checkers.md#reports).
Warnings are accepted deviations and not findings. When tasks declare reference
functions, `report.numerical["status"]` is `checked`, `incomplete`, or `error`.

The following class is a return type; obtain it from the entry point above.

```{eval-rst}
.. autoapiclass:: tirx_harness.megaverify.check.MkCheckReport
   :members: verdict, findings, warnings, numerical, to_dict, format, print, require_clean
   :undoc-members:
```
