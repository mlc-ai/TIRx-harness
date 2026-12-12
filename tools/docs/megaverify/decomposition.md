# Decomposing a kernel into Tiles

This document fixes what a Tile is and where its boundaries lie. [checker-design.md](checker-design.md) describes what the
checker proves about a decomposition; this document describes how to choose one. The order of work of a port is
in `tests/megaverify/docs/development/porting.md` of [TIRx-kernels](https://github.com/mlc-ai/TIRx-kernels/tree/main/tests/megaverify); worked examples live under
`tests/megaverify/examples/`.

## 1. The two criteria

A decomposition is a partition of the kernel's dynamic execution into Tile occurrences, connected by handoffs. A
Tile is accepted only when it satisfies both criteria below. Everything else about the split follows from them.

### 1.1 A Tile is a unit the kernel already has

A Tile names a unit of responsibility that the kernel's author would recognise, at one of three granularities:

| Kernel shape | The Tile |
|---|---|
| a megakernel or persistent scheduler | one work item of the schedule: one output tile, one row, one expert block, one token |
| a warp-specialized kernel | one role's item: what the loader, the MMA warp or the consumer does for one pipeline count |
| a kernel with phases | one stage of the body whose data responsibility differs from the stage before: loading, computing, reducing, storing |

The test is the name. A Tile is called by its role and its item, never by its position in the text. If the only
honest name is positional, the cut is in the wrong place.

A role's Tile is one item of that role. Which item comes next is decided before the Tile begins: the scheduler
that picks it, whatever its mechanism, is Residual code between two occurrences, never part of one. A role is
never one Tile over all its items.

The unit must come from the source. A Tile is never introduced to satisfy a checker rule, to separate a give from
a take, or to make a verdict clean. When the source has one phase, the program has one Tile, and only then.
Conversely, a change of role, of pipeline stage or of data responsibility inside one lexical block is a Tile
boundary even when the source keeps it in one function.

### 1.2 A Tile boundary is a data handoff

A Tile begins by acquiring the memory it will work on and ends by releasing the memory it produced:

```text
take(b, id, owns=…)  →  body  →  give(b, id, owns=…)
```

- The take is the source's wait: an mbarrier wait, an acquire poll of a global counter, or the launch itself
  for memory nobody wrote before this kernel. Every take pairs with a give of the same handoff, whether or not
  it carries memory.
- The give is the source's release: an mbarrier arrive in one of its completion forms, a release-add on a
  counter, or the launch itself for memory nobody takes next. A Tile ends holding nothing.
- Memory a role keeps for itself across its items is returned to the launch at the end of each item and taken
  from it again at the start of the next. The launch is a boundary without an instruction: the take must
  happen-after the give, by program order or by a synchronization the source already has, and across clusters
  memory changes hands only through a device boundary.
- `owns=` names exactly the memory whose ownership changes at that synchronization. A boundary that hands over
  nothing (`owns=()`) is only for a synchronization that genuinely orders no data; it still pairs.
- A ring's empty barrier starts complete: its first cycle has no producer, and the launch is the giver. The
  program declares this where the barrier is initialized, outside every Tile, one give per first-cycle id:
  `give(empty, s - depth, owns=stage[s], completion="init")`. The first cycle's takes are then ordinary takes.

A synchronization that does not change who may touch memory is not a boundary and stays as native code inside
the Tile: barriers between the threads of one role, a bulk-group wait before the same threads reuse their own
buffer, a wait for the warp's own asynchronous loads. The rule is "same participants, same responsibility on
both sides: internal; a different party may now touch the memory: boundary".

A give follows every access of the occurrence to the memory it gives. Threads may give the same memory each on its
own when a barrier's count joins their releases, as consumers arriving on an empty barrier do. A give to the launch
has no count: it comes after the Tile's own synchronization when several threads used the memory, or from the one
thread that used it last.

Inside a Tile, every mbarrier operation and every `wait_until` belongs to a boundary's give or take; the checker
rejects a raw one. Outside every Tile, in Residual code, they are allowed and the original's code is kept
verbatim: the scheduler that claims work items, the setup, a drain before deallocation. A bulk-group wait in
Residual code retires the groups that Tiles issued and is no handoff evidence. Residual memory has only the
conservative launch-wide race check, so a Tile never reads or writes it.

Each boundary is one logical handoff on one physical synchronization resource that the kernel already allocates.
It is bound once, `b = mk.link(Contract, resource, ...)`, with the closed vocabulary of `tools/src/tirx_harness/megaverify/contracts.py`:
`Mbarrier` for every mbarrier protocol, `Counter` for every global-memory counter,
and `NamedBarrier` for a split CTA `bar.arrive` / `bar.sync` handoff. A new
implementation needs a reusable protocol proof and controls; a kernel-local
object cannot extend this vocabulary.

### 1.3 Checks that follow from the criteria

Before writing code, every candidate split answers these in `plan.md`:

- Each Tile has a role name and an item. Its item is a counter the source already keeps, so a take and a give of
  the same handoff use the same integer sequence on both sides.
- Each boundary row names the source synchronization, the memory, the giving Tile and the taking Tile. A give
  and its take belong to different Tile occurrences.
- Each Tile ends holding nothing: what it does not give through a boundary, it returns to the launch.
- Each give follows the Tile's accesses to what it gives; a give to the launch follows all of them.
- Inside a collective Tile, independently named Launcher read loans retain
  separate shares and per-participant access histories. Use each source
  reader's actual item ID consistently for its take and return. Reusing the
  same ID for equal bytes forms a collective loan, whose return must follow
  all its readers; distinct IDs never excuse a missing return before W reuse.
- Memory that changes hands crosses a boundary on every reuse.
- Merging two adjacent Tiles would lose a handoff; splitting one would add a handoff the source does not have.
  If either is false, the cut is wrong.
- The program declares the memory it really uses. Empty `owns`, whole-launch loans, constant ids and an
  oversized Tile pass the checker by giving it nothing to check; they are wrong even when the CUDA is identical.

## 2. Classifying the source

`plan.md` lists every synchronization construct of the original, top to bottom, and classifies it as one of:

| Class | What it is |
|---|---|
| a `Mbarrier` boundary | an mbarrier protocol between two Tiles; the give names the completion form |
| a `Counter` boundary | a global-memory counter between Tiles, released by atomics and acquired by polling; use the result of `give(...)` when the source elects the last arriver |
| a `NamedBarrier` boundary | a cross-role CTA `bar.arrive` / `bar.sync` handoff with the source's actual name, count and observed generation |
| a launcher take or give | memory nobody wrote before the launch, or nobody takes after the Tile |
| the launch's init give | an mbarrier's initial complete phase, the first cycle of a ring: declared at the barrier's init, outside every Tile |
| Tile-internal synchronization | ordering between the same participants with the same responsibility |
| Residual code | the scheduler, the setup, the teardown: raw synchronization kept verbatim outside every Tile |
| control code | ids, loops, counters |

The gate: each construct maps to one of these. A construct the vocabulary cannot express is a model gap. The
source code stays, the checker reports it, and the gap is recorded under Known gaps. The checker is not relaxed
and the program is not bent to hide it.
