# FlashInfer selective-state-update MTP horizontal migration plan

## Pinned original

`original.py` is a byte-for-byte copy of the source below; `selective_state_update_mtp_simple.py` and
`selective_state_update_mtp_vertical.py` are the sibling modules it imports, copied from the same commit.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/mamba/selective_state_update_mtp_horizontal.py"
sha256 = "e7fca7d0a72cfc6320b0dfe27edd2b73a4f8defede01f56f3be137cb759c6c26"
```

## Kernel

A CTA per (sequence, head): four update warps and a load warp. On some sm_110 shapes `get_kernel` returns the MTP
simple kernel instead; the program returns the MTP simple port's. Every thread first reads the sequence's state
slot. The head's state tile streams through a 2-stage ring in `dim / 32` stages of 32 rows. Every participant
arrives and waiters poll the parity (`_mbarrier_arrive_wait_parity`, with `nanosleep 0` on some sm_110 shapes):

- The load lane 0 TMA-loads B, C and x; for each stage the 32 load lanes meet on `empty`, and lane 0 TMA-loads the
  rows (unless the slot is padding) and arrives on `full` (`arrive.expect_tx`; the first stage also counts B, C, x).
- The update threads arrive on `empty` once per stage at the start; the threads below `NTOKENS` store the tokens'
  dt to `s_dt`; for each stage they meet on `full`, update their rows for every token (the member-0 lanes store the
  output sums to `s_out`; the threads store the intermediate states and, at the last token, the new state to
  global memory) and arrive on `empty`. They then meet on `out_ready`, and each warp stores some tokens' outputs.

## Decomposition

| Task | Item | Takes from the launch | Links |
|---|---|---|---|
| `route` | the CTA (all threads) | the sequence's state index | none |
| `update` | the CTA's update warps | the ring; the head's A, D, dt bias and its token's dt; the seed and cache index; `s_dt`, `s_out`; then the cache slot's intermediate states | returns each stage to `empty` at the start and after it; stage `tl`: gives `s_dt` (first stage) and takes from `full` the stage, its state rows (W when updated) and with the first stage `s_dt`, B, C and x; gives `s_out` to `out_ready` |
| `output` | the CTA's update warps, after `out_ready` | the head's z and outputs of every token | takes `s_out` from `out_ready` |
| `load` | the CTA's load warp | lane 0: shared B, C and x, the TMA boxes of B, C and x, the state rows | stage `tl`: takes the stage from `empty`, gives the stage and its rows (and with the first stage B, C, x) to `full` (target); a padding slot keeps the stages |

All three barriers keep the source's spelling (`mk.contracts.Mbarrier(spelling="parity")`, `"parity_yield"` on the
yielding shapes). The state rows travel with `full`: the update threads' stores of the new state follow the TMA load.

## Differences from the original

- dim 128 (four stages through the 2-stage ring): the update threads read a stage with generic loads, arrive on
  `empty`, and the TMA reloads the stage through the async proxy with no proxy fence between them. PTX 9.3 §8.6: "A
  proxy fence is required to synchronize memory operations across different proxies." Upstream Racecheck reports
  the race on the original. The program adds `fence.proxy.async.shared::cta` on the load lane before it reloads a
  reused stage.
- Philox: the original passes the raw Philox words to `cvt.rs.f16x2` as `rbits`; PTX 9.3 §9.7.10.24 requires the
  3 MSBs of each 16-bit half to be 0. The program masks each word with `0x1FFF1FFF`, as the MTP simple port does.
- The ring barriers count only their givers: `empty` the update threads' arrivals (128 instead of 160), `full` the
  load lane's (1 instead of 129). In the original every waiter also arrived on the barrier it then waited on (the
  load warp's lanes on `empty`, each update thread on `full`), an arrival and its wait in one Tile occurrence; the
  program drops those arrivals. The update threads' first `full` arrival also ordered the dt stores of the threads
  below NTOKENS before the other warps' reads; the program adds a `bar.sync 1, 128` of the update threads after
  the stores (control `no_dt_exchange`).

## Frontiers

Each CTA does one (sequence, head) and ends; its `dim / 32` state stages (2 or 4) run through a 2-stage ring, so
reuse is within the CTA. CTAs share no synchronization: their output and state rows are disjoint, and B, C (shared
by a head group) and the official sweep's shared slot are only read (the launch takes check it). The synchronization
is the `empty`, `full` and `out_ready` barriers (parity rendezvous), the TMA loads' completion on `full`, the proxy
fence before a reused stage's reload (the port's), the CTA barrier after the barriers' initialization, warp shuffles
and the launch's takes. dim (stage reuse), padding (no state loads: `full` carries B, C and x only), intermediate
states, the update flag and the token count (output warps) change the synchronization; the state and weight types,
dstate, z, D, dt bias, softplus, the pool stride and the group ratio change values or sizes only. The GPU runs each
frontier's checker slots (`state_indices`): `padded` pads the first of its two sequences.

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 each ring stage used twice (dim 128: four stages through two) | `dim128_s128` | small | `no_empty_wait`, `source_no_proxy_fence` (repair) |
| S1 a third use | none: dim is at most 128 (four stages) | unreachable | |
| S2 padding slot (no state loads; `full`'s first phase carries B, C and x only, the second none), no update (no state store) | `padded`, `no_update`, `intermediate` | small | `padding_no_full_arrive` |
| S3 6 tokens on 4 output warps; dstate 96 (B, C and the stage rows padded to 128 bytes, TMA boxes past dstate) | `six_tokens`; `dstate96_grouped` | small | `output_past_tokens` |
| S4 cross-CTA | none: CTAs share no synchronization | unreachable | |
| S5 the ring filled exactly (dim 64) / reused (dim 128) | `bf16_two_tokens` / `dim128_s128` | small | `no_full_wait`, `no_ready_wait`, `no_barrier_after_init` |
| S5 intermediate states without update; two heads per B/C group | `intermediate`; `dstate96_grouped` | small | |
| S5 Philox (the repair) | `philox10` | small | `source_unmasked_rbits` (repair) |
| S5 varlen, int16 state | none: the original rejects them (`REJECTION_CONFIGS`) | unreachable | |
| S6 schedule-dependent distribution | none: the grid is (sequences, heads) | unreachable | |
| S7 benchmark per-CTA work: dim 128 (four stages), 4 tokens, at 64 heads | `large_b2_h64_d128_s128_t4` (128 CTAs; est. 2 s: the base shape's 24 s over 4096 CTAs, twice the stages) | large | |
| pressure | `pressure_b64_h64_d128_s128_t4_r8` (the heaviest per-CTA work; est. 50 s), `pressure_b64_h64_d64_s128_t6_r8_statef32_official` (the official sweep: 6 tokens, a shared read-only slot; est. 40 s), 4096 CTAs each | pressure | |
| launch takes | every frontier | small | `no_launch_take` |
| PDL | none: the kernel has no `griddepcontrol` | | |

- Removed `f32_dim64_s128` (the float32 state and z change sizes and values; `gpu_only` and the official rows take
  them on the GPU).
- Changed the large frontier from the base benchmark shape (`large_b64_h64_d64_s128_t4`, 4096 CTAs, 24 s) to the
  heaviest per-CTA work on 128 CTAs; the real grid is pressure. The official sweep's larger batches have the same
  per-CTA work and are left to the GPU.
- Warp shuffles are warp-internal and have no control.
- `gpu_only`: the original's `CONFIGS` that, with the frontiers and the benchmark rows, take every value of every
  parameter and every pair of values of `state_dtype`, `weight_dtype`, `index_dtype`, `has_dst_indices`,
  `has_intermediate_states`, `update_state` at least once (`covering`), 9 configurations (was none: the GPU cases
  were the frontiers).
- Controls 2 -> 9: added `source_no_proxy_fence` and `source_unmasked_rbits` (the repairs; the defects name them),
  `no_empty_wait` (S1), `padding_no_full_arrive` (S2, deadlock), `output_past_tokens` (S3), `no_barrier_after_init`,
  `no_launch_take`.
