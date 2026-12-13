# Flash-Next TP4 all-reduce sum port plan

## Pinned original

```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels.git"
commit = "14c672dbbf038dcaee001e1777ae888cf7b78277"
source = "tirx_kernels/flash_next/_flash_next_tp4/ar_kernel.py"
sha256 = "978046e62f0025862ce683ed6f8b5f3c0ac634f9d6bdcd986d5ff91ca32fbe45"
```

`ar_sum_bf16` sums one bf16 row block over four ranks. Each thread owns four elements `e .. e + 3` of token `t`.
It writes its fp32 partials as one record into every rank's buffer, at float index `slot + rank * cap + e`. It
then polls the four records of its own buffer, one per source rank, until no element is -0.0. It sums them in rank
order, stores the bf16 result and writes -0.0 back into the four records. `slot` alternates between 0 and
`WORLD * cap` from launch to launch (`solution.py`, `_next_slot`). The host fills each buffer with -0.0 once.

## Scope

The checker runs one rank, `rank` of the frontier. `peers` holds four distinct buffers: the rank's own, and one
per other rank. A helper launch, `peers`, stands for the three other ranks. It is the same thread layout with the
same link. It gives their records into the own buffer, and takes and restores this rank's records in their
buffers. The frontier is the launch sequence

```text
fill, peers(give 0), ar(0), peers(give 1, take 0), ar(1), peers(give 0, take 1), ar(0)
```

`fill` is the host's -0.0 fill (an init of every record). A peer's work of launch n runs in one launch between
this rank's launches n - 1 and n, or n and n + 1: one interleaving of the ranks, stream ordered. The concurrent
exchange of four ranks is not checked.

The GPU test needs four GPUs with symmetric memory. By the user's decision (Dec 13) this port is checked on the
CPU only: every frontier is `gpu_skip`.

## Classification of the source's synchronization

| Construct | Class |
|---|---|
| `griddepcontrol.wait`, `launch_dependents` (`pdl_prologue`) | kept, before every Task |
| `ld.global.b64` of `peers[p]` | Residual read of a launch input |
| `add.rn.f32 v, v, 0.0` of the partials | moves into the give (the contract canonicalizes) |
| `st.volatile.global.v4.b32` into `peers[p]` | `Lamport` give, id `rank * cap + e` |
| `ld.volatile.global.v4.b32` loop until no -0.0 | `Lamport` take, id `q * cap + e` |
| the timeout `printf` and `trap` | removed (the contract has none) |
| `st.global.v4.b32` of four -0.0 | `Lamport` init |

The handoff id names the source rank and the element, not the slot: a record's id is the same in both slots.

## Tasks

| Task | Item | Takes | Gives |
|---|---|---|---|
| `send` | thread `cta * 128 + tid` | `R(part[e : e + 4])` from the launch | four Lamport gives (one per rank's buffer); the part back to the launch |
| `reduce` | the same | `W(out[e : e + 4])` from the launch; four Lamport takes (one per source rank) | the output to the launch; four inits |

Helper `peers` (frontier.py), the same item: `peer_send` gives the other ranks' records into the own buffer; `peer_receive`
takes this rank's record from each other rank's buffer and restores it.

## Differences from the original

1. The give is `st.relaxed.sys.global.b128` (one 128-bit store) instead of `st.volatile.global.v4.b32`
   (relaxed.sys, four 32-bit elements). The load take checks every element, so both are correct here. The contract
   has one give for both takes.
2. The canonicalization `add.rn.f32 v, 0.0` is the give's.
3. The poll has no timeout: no `clock64`, `printf` or `trap`.

## Frontiers

| Situation | Frontier(s) |
|---|---|
| L1 one token, every CTA (five) | `r0-t1`, `r2-t1` |
| L2 two tokens; rank in the middle of the four | `r2-t2` |
| L3 slot reuse: launch 3 reuses slot 0 after launch 1's restore | every frontier (slots 0, 1, 0) |
| L4 a larger grid (40 CTAs) | large `r1-t8` |
| L5 the capacity: `AR_MAX_T = 64` tokens, 320 CTAs | pressure `r1-t64` |

## Faults

| Control | Change | Expected |
|---|---|---|
| `no_restore` | no inits | error (L-once: slot 0 reused unreset) |
| `restore_before_take` | the inits before the takes | error (deadlock: the take waits for the sentinel's give, which came before the restore) |
| `take_own_record` | every take reads the own rank's record | error (L-id) |
| `raw_give` | the gives as the original's `st.volatile.global.v4.b32` outside the contract | error (a write in the Task that no permission covers) |
