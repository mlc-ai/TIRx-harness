# FlashInfer GDN prefill SM100a migration plan

## Source and acceptance contract

`original.py` is a byte-for-byte copy of the source below.

```toml
[provenance]
repository = "https://github.com/apache/tirx-kernels"
commit = "5a2ea35c9db896c1b532da7ed7b1d323b8e2bc51"
source = "tirx_kernels/ported/flashinfer/gdn_prefill/gdn_prefill_sm100.py"
sha256 = "56503610fc77437cb30e01a36a7b87fd331a52e31f9c63998d7ea5583c809a9f"
```

The public specialization is `make_kernel(HQ, HV)` and the runtime grid is
`min(num_sequences * HV, num_sms)` with 12 warps per CTA.

Acceptance requires all of the following, rather than IR construction alone:

- source/erased-port comparison for representative rank-3 and rank-4
  specializations, with every intentional source repair enumerated;
- full MK checking of small boundary cases, persistent multi-CTA cases, ring
  wraparound, one-token sequences, and the benchmark's per-CTA work;
- source and marker-erased Racecheck/Synccheck evidence;
- omission faults for each material ownership family;
- floor, full-MK, and count-only measurements on at least two scaling axes.
  Any superlinear full-MK result must be localized to kernel/event growth or
  checker bookkeeping before the port is accepted.

## Execution structure

The kernel processes 64-token chunks and pads each sequence to an even number
of chunks. Query/key heads can be shared by several value heads. The role map
is fixed by the source:

| Role | Warps | Responsibility |
|---|---:|---|
| cg0 | 0--3 | decay transfer, paired inverse, masked QK |
| cg1 | 4--7 | recurrent state, V-KS, NV, output, final state |
| mma0 | 8 | KK and QK TCGEN chains |
| tma | 9 | mutable-descriptor Q/K/V TMA loads |
| mma1 | 10 | KS, QS, NV, QKV, recurrent update |
| aux | 11 | gate scan, beta cp.async, output TMA store |

Shared pipeline depths are K=4, Q=2, V=3, inverse=3, QK=2, output=2,
gate=5, and beta=5. Tensor memory uses STATE 0:128, QSTATE 128:192,
SINPUT 192:256, CG0 256:384, CG1 384:448, VKS/NV 448:480, and decayed-V
480:512. Descriptor workspace is CTA-private with four 128-byte slots.

## Ownership decomposition

The legacy accepted port is used only as a decomposition reference; all APIs,
contracts, and checker obligations are revalidated against the current tree.
Tasks correspond to existing source responsibilities:

- cg0: `decay_transfer_pair`, `inverse_pair`, `masked_qk`;
- cg1: `load_initial_state`, `join_initial_state` (the state rendezvous's take: a give and its take belong to
  different Tiles), `prepare_state`, `prepare_vks`, `scale_qs`,
  `prepare_nv`, `prepare_output`, `store_final_state`, `copy_empty_state`;
- mma0: `kk`, `qk`;
- tma: `seed_descriptor`, `prepare_descriptors`, `load_k`, `load_q`, `load_v`;
- mma1: `ks`, `qs`, `nv`, `qkv`, `update_state`;
- aux: `load_gate`, `load_beta`, `store_output`.

Pipeline full/empty barriers form links for K, Q, V, gate, beta, CG0,
inverse, QK, STATE, SINPUT, CG1, QS, and output. The one-way VKS, NV, and
decay mbarriers are separate links. K/Q/V/gate/beta/output permissions name
real shared/global rectangles; STATE/SINPUT/CG0/CG1/QS/VKS/NV/decay name
real tensor-memory rectangles. Mutable TensorMap slots and their source
payloads are owned by descriptor and TMA tasks, not by scheduler metadata.

Tensor-memory links are `Mbarrier` links; the program writes `fence::after_thread_sync` after their takes. A
take must be ordered after the source barrier wait by
`tcgen05.fence::after_thread_sync`; a thread-completed give must be preceded by
the matching TCGEN load/store wait and
`tcgen05.fence::before_thread_sync`. These obligations are audited at the
actual source boundaries; they are never disabled merely to make the checker
pass.

## Known source repairs carried by the port

The legacy port already established several synchronization corrections. They
remain explicit differences from the pinned current source and will be
rechecked under the current checker:

- each CG0 tensor-memory reader waits for its loads before publishing empty;
- completed CG1 tensor-memory input leases are retired at their real reuse
  points.

Repaired in this port:

- each CG1 lane issues `fence.proxy.async.shared::cta` after its `ldmatrix`
  reads of a V stage, because the next TMA load writes that stage through the
  async proxy (PTX 9.3 §9.7.9.26.2, §8.9.5).

Kept as in the original:

- the TMA warp rewrites the K/Q/V descriptors for the next sequence before
  the previous sequence's TMA loads are observed complete
  (`cp.async.bulk.wait_group.read` does not track mbarrier-completed loads).
  PTX 9.3 §9.7.9.26.1 calls this undefined behavior; MK reports it as a
  warning (checker-design §4);
- lane 0 hands the rewritten descriptors to the warp before its
  `fence.proxy.tensormap::generic.release`, then acquires and issues the TMA
  itself: program order of that thread;
- output stores wait only with `cp.async.bulk.wait_group.read`; their global
  writes run until the launch ends, and the output rows stay with
  `store_output`.

No runtime input dimension is allowed to unroll the Python/TIR body. IR size
and cold compilation time will be sampled separately from runtime checker
cost so that specialization expansion, native compile time, simulation floor,
event count, and permission-ledger overhead are not conflated.

## Frontiers

Each frontier is an entry configuration: a head pair of `HEAD_PAIRS`, non-empty sequence lengths, and the SM count
the launch reads (`num_sms`; the grid is `min(sequences x HV, num_sms)`, a persistent static order `work += grid`).
An item is a (sequence, head) of `2 x ceil(len / 128)` chunks. Rings: K 4, Q 2, V 3, inverse 3, QK 2, output 2,
gate 5, beta 5 stages; one-stage TMEM rings and the one-way VKS, NV and decay signals. `all_rings_wrap` gives one CTA
128 chunks (every ring at least 2 x stages + 1).

| Situation | Frontier(s) | Tier | Control(s) |
|---|---|---|---|
| S1 every ring and TMEM handoff reused across chunks and items (16 items of 8 chunks, one CTA) | `all_rings_wrap` | small | repairs `no_v_proxy_fence`, `no_vks_wait_ld`, `no_vks_release_fence`, `cg1_take_no_fence`; `no_take_k_empty` (commit-freed stage), `no_take_v_empty` (thread-freed stage), `no_take_k_full` (TMA), `no_take_gate_full` (thread-filled stage), `no_take_cg1_full` (commit into TMEM), `no_take_sinp_full` (TMEM handed to the MMA), `no_take_nv` (one-way signal), `no_give_tma_arm` (arrive.expect_tx), `no_give_k_empty` (commits), `no_give_v_empty` (arrivals), `no_give_beta_full` (cp.async arrive), `no_output_read_wait` (bulk `wait_group.read`), `no_inverse_barrier` (named barrier) |
| S1 items of two chunks (each item starts at the other half of the K and QK rings) | `rank3_tail65` | small | `no_cg0_wait_ld` (repair) |
| S2 one-token sequences: a chunk and an all-padding chunk | `rank4_ratio4_tail`, `rank4_ratio3_persistent` | small | `output_tail_short` |
| S2 empty sequences (`copy_empty_state`) | none: the entry rejects them (`seq_lens must be non-empty and positive`) | unreachable | |
| S3 tails (1 token past 64 or 384), the clipped output rows of a sequence's last chunk | `rank3_tail65`, `all_rings_wrap` | small | `output_tail_short` |
| S4 cross-CTA | none: each CTA has its own descriptor slots and items; CTAs share no synchronization | unreachable | |
| S5 the per-sequence descriptors (rewritten at each item, tensormap release and acquire), rank 3 (`hq == hv`) and rank 4 (GQA 3 and 4) | `rank3_tail65`, `rank4_two_cta_persistent`, `rank4_ratio3_persistent` | small | `no_descriptor_release`, `no_descriptor_acquire` |
| S6 schedule | none: the static order `work += grid`; `all_rings_wrap` puts every item on one CTA | | |
| S7 the benchmark's heaviest per-CTA work (`hq32_hv32_s8192x8`: two items of 128 chunks a CTA) | `large_hq16_hv16_s8192_8cta` (8 CTAs; est. 37 s: the earlier 148-CTA `hq32_hv32_s1024x8`, 73 s for 4096 chunks, x 0.5) | large | |
| pressure | `pressure_hq32_hv32_s8192x8` (148 CTAs, 256 items of 128 chunks; est. 590 s: 73 s x 8) | pressure | |
| PDL | none: no `griddepcontrol` | | |

- Removed `large_complete_16cta` (16 CTAs of two 4-chunk items: the situations of `rank4_two_cta_persistent`) and
  `large_hq32_hv32_s1024x8` (a benchmark row, 32 chunks a CTA: the pressure row is the same grid with 8 times the
  work); added `large_hq16_hv16_s8192_8cta` (S7: no frontier had the benchmark's per-CTA work).
- Added `pressure` (was none).
- `gpu_only`: the original's `CONFIGS` (8 head pairs x 15 sequence-length cases, 120) that, with the frontiers,
  pressure and benchmark rows, take every head pair and every sequence-length case (`covering`; the seed is not a
  parameter): 11 (was none).
- Controls 6 -> 21: one per (situation, mechanism) of the original's synchronization (above) and of the repairs: added
  `no_vks_wait_ld` (the CG1 `wait::ld` repair; its defect names it), `no_vks_release_fence` and `cg1_take_no_fence`
  (the TMEM fences the port adds before thread releases and after waits), and the 14 controls of the original's own
  waits, arrives, commits, TMA arming, cp.async arrive, bulk wait and named barrier. Removed
  `no_output_descriptor_release` (`no_descriptor_release`: the same release of a rewritten descriptor). The controls
  are `faults` of `Fault`s (the default mutant and witness) instead of the example's own `fault_kernel`.
- Cost: total chunks at one CTA (8, 32, 128 chunks) and CTAs at fixed per-CTA work (4, 16, 64). Timed: the original's
  `hq32_hv32_s1024x8`, `hq32_hv32_s2048x4`, `hq32_hv32_s8192x8`.
