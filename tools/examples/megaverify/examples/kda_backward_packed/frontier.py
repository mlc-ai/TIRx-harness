# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for the packed KDA backward: the range guard, the native and extended fused chain kernels,
and the native, item-only retry and extended megakernels, each checked as its own launch (`kernel`)."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import warned, Defect, Example, Fault, covering
from examples.support import aligned_copy, aligned_zeros

from . import program
from tirx_kernels.kda import kda_backward_packed as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
BF16 = ml_dtypes.bfloat16
D, C = original.D, original.CHUNK


# ---- cases ------------------------------------------------------------------------------------------------------
def guard(label, *, hv, lengths, gate="mild", amplitude=None):
    """The range guard as ``setup`` builds it: ``_range_parts`` partitions per (sequence, value head) chain."""
    return {"label": label, "kernel": "guard", "hv": hv, "lengths": tuple(lengths),
            "parts": original._range_parts(len(lengths) * hv), "gate": gate, "amplitude": amplitude}


_SMALL_CASES = (
    guard("guard_mild_tail", hv=4, lengths=(129, 79)),
    guard("guard_strong_safe", hv=4, lengths=(129, 79), gate="strong"),
    guard("guard_strong_token", hv=2, lengths=(1, 65), gate="strong", amplitude="token"),
    guard("guard_strong_state", hv=1, lengths=(65,), gate="strong", amplitude="state"),
    guard("guard_groups", hv=1, lengths=(1089,), gate="strong"),
)

def fused(label, *, h, lengths, ctas, native=True, gate="mild"):
    return {"label": label, "kernel": "native_fused" if native else "fused", "hv": h, "hq": h,
            "lengths": tuple(lengths), "ctas": ctas, "gate": gate}


_SMALL_CASES += (
    fused("nfused_h8_s64_2cta", h=8, lengths=(64,), ctas=2),
    # One chain of one chunk per CTA: pass 1 uses one stage of each depth-2 ring.
    fused("nfused_h8_s64_8cta", h=8, lengths=(64,), ctas=8),
    # Chains of 1-3 chunks, two CTAs with an extra pass-2 chain whose pass 1 other CTAs run.
    fused("nfused_h8_s192_64_3cta", h=8, lengths=(192, 64), ctas=3),
)

def fused_x(label, **kw):
    return fused(label, native=False, gate="strong", **kw)


def mega(label, *, hq, hv, lengths, ctas, kind="native_mega", gate="mild"):
    return {"label": label, "kernel": kind, "hq": hq, "hv": hv, "lengths": tuple(lengths), "ctas": ctas,
            "gate": gate}


_SMALL_CASES += (
    fused_x("xfused_h8_s64_2cta", h=8, lengths=(64,), ctas=2),
    fused_x("xfused_h8_s192_64_3cta", h=8, lengths=(192, 64), ctas=3),
    {**fused_x("xfused_mixed_h8_s192_64_3cta", h=8, lengths=(192, 64), ctas=3), "gate": "mixed"},
    {**fused_x("xfused_mixed_norange_h8_s64_2cta", h=8, lengths=(64,), ctas=2), "gate": "mixed",
     "range_allowed": 0},
    mega("nmega_hq2_hv4_s129_79", hq=2, hv=4, lengths=(129, 79), ctas=4),
    mega("nmega_hq2_hv8_tails", hq=2, hv=8, lengths=(1, 63, 64, 65, 127, 128, 129), ctas=6),
    # One unit per CTA: a CTA's last unit is a recurrence stream.
    mega("nmega_hq1_hv1_s128_3cta", hq=1, hv=1, lengths=(128,), ctas=3),
    # One CTA runs all 16 streams and 10 items: more work units than the work ring has slots (its slot-free repair).
    mega("nmega_hq2_hv4_s129_79_1cta", hq=2, hv=4, lengths=(129, 79), ctas=1),
    mega("retry_hq2_hv4_s129_79", hq=2, hv=4, lengths=(129, 79), ctas=4, kind="retry_mega"),
    mega("retry_mixed_hq2_hv4_s129_79", hq=2, hv=4, lengths=(129, 79), ctas=4, kind="retry_mega", gate="mixed"),
    mega("xmega_hq2_hv4_s129_79", hq=2, hv=4, lengths=(129, 79), ctas=4, kind="mega", gate="strong"),
    # One CTA runs all 8 streams and 6 items (strong): the work ring wraps in the items.
    mega("xmega_hq2_hv4_s129_1cta", hq=2, hv=4, lengths=(129,), ctas=1, kind="mega", gate="strong"),
    mega("xmega_hq2_hv8_tails", hq=2, hv=8, lengths=(1, 63, 64, 65, 127, 128, 129), ctas=6, kind="mega",
         gate="strong"),
    mega("xmega_mixed_hq2_hv4_s129_79", hq=2, hv=4, lengths=(129, 79), ctas=4, kind="mega", gate="mixed"),
    mega("xmega_mixed_hq2_hv2_g1", hq=2, hv=2, lengths=(129, 79), ctas=3, kind="mega", gate="mixed"),
    {**mega("xmega_mild_no_range_hq2_hv4", hq=2, hv=4, lengths=(129, 79), ctas=4, kind="mega"),
     "range_allowed": 0, "gate_bits": 1},
)
# The original's own range-guard configurations (CONFIGS) on setup's grids: init_mega_t4097 (138 CTAs for the
# megakernels: min(148, 8 streams + 130 items)), and init_fused_t4096's per-CTA pattern (one 8-head chain per CTA,
# min(SMs, 8 chains)) at 2048 tokens (32 chunks per chain), within the checker's 300 s (4096 tokens: 396 s). Its benchmark shapes (8192-32768 tokens on 148 CTAs) are timed on the GPU; on the checker one of them
# (packed_1024x8_h96, native fused) ran more than two hours and 470 GB without finishing.
_LARGE_CASES = (
    fused("large_nfused_t2048", h=8, lengths=(2048,), ctas=8),
    mega("large_nmega_t4097", hq=2, hv=4, lengths=(4097,), ctas=138),
)
# init_fused_t4096's shape itself (64 chunks per chain, one chain per CTA on 8 CTAs; 396 s recorded, a CTA's work over
# 300 s). The benchmark shapes stay GPU rows (packed_1024x8_h96 ran over two hours on the checker).
# The real-budget backstop: a benchmark row at its real shape on 148 SMs (setup's grid there: min(148, 88 streams +
# 582 items) = 148 CTAs, about 4.5 units a CTA): p04_hq2_hv4_t18432, the megakernel row with the fewest units and
# the shortest streams (31 chunks).
_PRESSURE_CASES = (
    fused("pressure_nfused_t4096", h=8, lengths=(4096,), ctas=8),
    mega("pressure_nmega_p04_hq2_hv4_t18432", hq=2, hv=4, lengths=(1648,) * 10 + (1952,), ctas=148),
)


# ---- inputs -----------------------------------------------------------------------------------------------------
# Per-channel steps of the "mixed" gates, by quarter of the channels (a warp's 32 lanes): quarter 0 mixes channels
# needing the stable path (-3: chunk end -192), the +80 range shift (-2: -128), strong state (-0.5) and mild ones;
# quarter 1 is mild; quarter 2 strong state with the shift; quarter 3 all stable (a warp's serial path). Head 1 is
# mild throughout.
_MIXED_QUARTERS = ((-3.0, -0.03, -0.5, -2.0), (-0.03,), (-0.5, -2.0, -6.0), (-3.0,))


def _gate_values(lengths, hv, profile):
    """Chunk-local cumulative base-2 log gates [T, hv, D]: mild (never below -4 at a chunk end), strong (-32 at a
    chunk end), or mixed per channel."""
    steps = np.full((hv, D), -0.03 if profile == "mild" else -0.5, np.float32)
    if profile == "mixed":
        for h in range(hv):
            for ch in range(D):
                quarter = _MIXED_QUARTERS[ch // 32]
                steps[h, ch] = -0.03 if h == 1 else quarter[ch % len(quarter)]
    rows = []
    for length in lengths:
        token = (np.arange(length) % C + 1).astype(np.float32)
        rows.append(token[:, None, None] * steps[None, :, :])
    return np.concatenate(rows).astype(np.float32)


def _guard_inputs(c):
    hv, lengths, parts = c["hv"], c["lengths"], c["parts"]
    tokens, chains = sum(lengths), len(lengths) * hv
    rng = np.random.default_rng(7)
    v = (rng.standard_normal((tokens, hv, D)) * 0.5).astype(BF16)
    do = (rng.standard_normal((tokens, hv, D)) * 0.25).astype(BF16)
    h0 = (rng.standard_normal((chains, D, D)) * 0.01).astype(np.float32)
    dht = (rng.standard_normal((chains, D, D)) * 0.01).astype(np.float32)
    if c["amplitude"] == "token":
        v[0, 0, 0] = 8
        do[-1, -1, -1] = -8
    elif c["amplitude"] == "state":
        h0[0, 0, 0] = 2
        dht[-1, -1, -1] = -2
    return {
        "v": v.reshape(-1), "do": do.reshape(-1), "h0": h0.reshape(-1), "dht": dht.reshape(-1),
        "g": _gate_values(lengths, hv, c["gate"]).reshape(-1),
        "cu": np.array([0, *np.cumsum(lengths)], np.int64),
        "flags": np.full(chains * parts, -1, np.int32),
        "num_entries": np.int32(chains * parts),
    }


def _token_map(array, tokens, heads, inner, box_inner, *, swizzle="128B"):
    from tirx_harness.numsim.cases import TensorMap  # checker inputs only

    element = array.dtype.itemsize
    return TensorMap(base=array, dtype="float32" if element == 4 else "bfloat16",
                     global_shape=(inner, tokens, heads), global_strides=(element * inner * heads, element * inner),
                     box_shape=(box_inner, C, 1), element_strides=(1, 1, 1), swizzle=swizzle,
                     fill_mode="none").numpy()


def _state_map(array, states):
    from tirx_harness.numsim.cases import TensorMap

    return TensorMap(base=array, dtype="bfloat16", global_shape=(D, D, states), global_strides=(2 * D, 2 * D * D),
                     box_shape=(64, D, 1), element_strides=(1, 1, 1), swizzle="128B", fill_mode="none").numpy()


def _common_inputs(c, rng):
    """The tensors every chain kernel reads, at the launch's shapes (setup's), with the case's gates."""
    hq, hv, lengths = c["hq"], c["hv"], c["lengths"]
    tokens, seqs = sum(lengths), len(lengths)
    state_capacity = (tokens + C - 1) // C + seqs

    def bf16(shape, scale, shift=0.0):
        return aligned_copy((rng.standard_normal(shape) * scale + shift).astype(BF16))

    arrays = {
        "q": bf16((tokens, hq, D), 0.06), "k": bf16((tokens, hq, D), 0.06), "v": bf16((tokens, hv, D), 0.5),
        "beta": aligned_copy(np.full((tokens, hv), 0.5, BF16)),
        "aqk": bf16((tokens, hv, C), 0.01), "akk": bf16((tokens, hv, C), 0.01),
        "g": aligned_copy(_gate_values(lengths, hv, c["gate"])),
        "egcache": aligned_zeros((tokens, hv, D), BF16),
        "do": bf16((tokens, hv, D), 0.25),
        "dht": aligned_copy((rng.standard_normal((seqs, hv, D, D)) * 0.01).astype(np.float32)),
        "h0": aligned_copy((rng.standard_normal((seqs, hv, D, D)) * 0.01).astype(np.float32)),
        "hsnap": aligned_zeros((state_capacity, hv, D, D), BF16),
        "dq": aligned_zeros((tokens, hq, D), np.float32), "dk": aligned_zeros((tokens, hq, D), np.float32),
        "dv": aligned_zeros((tokens, hv, D), BF16), "db": aligned_zeros((tokens, hv), np.float32),
        "dg": aligned_zeros((tokens, hv, D), np.float32), "dh0": aligned_zeros((seqs, hv, D, D), np.float32),
    }
    x = {name: value.reshape(-1) for name, value in arrays.items()}
    for name, heads in (("q", hq), ("k", hq), ("v", hv), ("g", hv), ("do", hv), ("aqk", hv), ("akk", hv)):
        x[name + "_map"] = _token_map(arrays[name], tokens, heads, arrays[name].shape[2], 32 if name == "g" else 64)
    x["eg_map"] = _token_map(arrays["egcache"], tokens, hv, D, 64)
    x["h_map"] = _state_map(arrays["hsnap"], state_capacity * hv)
    x["cu_seqlens"] = np.array([0, *np.cumsum(lengths)], np.int64)
    x.update(scale=np.float32(D ** -0.5), num_seqs=np.int32(seqs), epoch=np.int32(1))
    entries = seqs * hv * original._range_parts(seqs * hv)
    return x, arrays, entries, state_capacity


def _range_flags(c, entries, extra=0):
    """The guard's dispatch words: bit 0 strong gates (the extended kernels run), else the native ones run."""
    flags = aligned_zeros((entries + extra,), np.int32)
    if c["gate"] != "mild" or c.get("gate_bits"):
        flags[:entries] = 1
    return flags


def _fused_inputs(c):
    rng = np.random.default_rng(11)
    x, arrays, entries, _ = _common_inputs(c, rng)
    h, lengths, ctas = c["hv"], c["lengths"], c["ctas"]
    chains = len(lengths) * h
    schedule, _, _ = original.build_schedule_tensor(chains, ctas, "legacy", "cpu")
    x.update(sched=schedule.numpy(), flags=aligned_zeros((chains,), np.int32), num_ctas=np.int32(ctas),
             range_flags=_range_flags(c, entries), range_entries=np.int32(entries))
    beta = arrays["beta"].reshape(sum(lengths), h // 8, 8)
    x["beta_map"] = _token_map(beta, sum(lengths), h // 8, 8, 8, swizzle="none")
    if c["kernel"] == "fused":
        x["range_allowed"] = np.int32(c.get("range_allowed", 1))
    return x


def _mega_inputs(c):
    rng = np.random.default_rng(13)
    hq, hv, lengths, ctas = c["hq"], c["hv"], c["lengths"], c["ctas"]
    x, _, entries, state_capacity = _common_inputs(c, rng)
    chunks = sum((length + C - 1) // C for length in lengths)
    chains = len(lengths) * hv
    stream, item, seq = original.build_mega_tables(list(lengths), hq, hv, ctas)
    dhsnap = aligned_zeros((state_capacity, hv, D, D), BF16)
    retry = c["kernel"] == "retry_mega"
    flags = _range_flags(c, entries, 1 + chunks * hq)
    ready = aligned_zeros((2 * chains,), np.int64)
    if retry:
        # The native launch queued every item (bit 2 and the queue words) and published every chain's snapshots
        # (epoch 1 and its chunk count): the retry launch's inputs.
        flags[0] |= 4
        flags[entries] = chunks * hq
        flags[entries + 1:] = np.arange(chunks * hq)
        for s_, length in enumerate(lengths):
            progress = (1 << 32) + (length + C - 1) // C
            ready[s_ * hv:(s_ + 1) * hv] = progress
            ready[chains + s_ * hv:chains + (s_ + 1) * hv] = progress
        x["egcache"][:] = BF16(0.5) if c["gate"] == "mild" else np.exp2(x["g"]).astype(BF16)
    x.update(stream_counter=aligned_zeros((4,), np.int32), flags=ready, stream_tab=stream.numpy(),
             item_tab=item.numpy(), seq_tab=seq.numpy(), dhsnap=dhsnap.reshape(-1),
             dh_map=_state_map(dhsnap, state_capacity * hv), num_items=np.int32(chunks * hq),
             num_ctas=np.int32(ctas), range_flags=flags, range_entries=np.int32(entries))
    if c["kernel"] != "native_mega":
        x["range_allowed"] = np.int32(c.get("range_allowed", 1))
    return x


def _fused_shape(c):
    chains = len(c["lengths"]) * c["hv"]
    p2, p1 = original.build_schedule(chains, c["ctas"], "legacy")
    return c["hv"], max(1, max(map(len, p2))), max(1, max(map(len, p1)))


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}

# Cost series along a sequence's chunk count (the benchmark's 1024-token sequences have 16): the native kernels,
# which the timed cases run.
_COST_CASES = tuple(
    {**fused(f"cost_nfused_chunks{m}", h=8, lengths=(64 * m,), ctas=8), "series": "nfused_chunks", "size": m}
    for m in (2, 4, 8)
) + tuple(
    {**mega(f"cost_nmega_chunks{m}", hq=2, hv=4, lengths=(64 * m,), ctas=4), "series": "nmega_chunks", "size": m}
    for m in (2, 4, 8)
)
_ERROR = "error"

# Each control puts back a synchronization the port relies on and that the frontier executes: a repair of the
# original (its code restored), or a source fence or wait at a handoff.
_FAULTS = {
    # The guard holds its flag word as W: read-only, its store is unauthorized.
    "guard_flag_read_only": Fault(
        "                    W(flags[guard_entry : guard_entry + 1]),\n",
        "                    R(flags[guard_entry : guard_entry + 1]),\n",
        {"guard_mild_tail": _ERROR}),
    "restore_diag_copy_race": Fault(
        '                            txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))\n'
        '                            mphase("m-X")\n',
        '                            mphase("m-X")\n',
        {"nfused_h8_s64_2cta": _ERROR}),
    "restore_h_free_without_fence": warned(Fault(
        "                            txl.ptx[TC_FENCE_BEFORE]()\n                            mk.give(l_h_free, 0, at=(0,),\n"
        "                                    owns=(tt(S_H, S_H + 4, R), tmem(S3, 512),",
        "                            mk.give(l_h_free, 0, at=(0,),\n"
        "                                    owns=(tt(S_H, S_H + 4, R), tmem(S3, 512),",
        {"nfused_h8_s64_2cta": _ERROR}), 'W-tcgen'),
    "restore_dealloc_without_fence": warned(Fault(
        "                    txl.ptx[TC_FENCE_BEFORE]()\n                    obase = (",
        "                    obase = (",
        {"nfused_h8_s64_8cta": _ERROR}, count=None), 'W-tcgen'),
    "no_kv_proxy_fence": Fault(
        "                        txl.ptx[FENCE_ASYNC]()\n                        mk.give(l_kv_empty, st_kv.stage,",
        "                        mk.give(l_kv_empty, st_kv.stage,",
        {"nfused_h8_s192_64_3cta": _ERROR}, count=None),
    "no_snapshot_read_wait": Fault(
        "                        txl.ptx[BULK_WAIT_READ](0)\n                        mk.give(l_hs_empty,",
        "                        mk.give(l_hs_empty,",
        {"nfused_h8_s192_64_3cta": _ERROR}, count=None),
    "no_publication_wait": Fault(
        "                    txl.ptx[BULK_WAIT](0)\n                    txl.ptx[\"fence.proxy.async.global\"]()\n"
        "                    mk.give(l_ready,",
        "                    txl.ptx[\"fence.proxy.async.global\"]()\n                    mk.give(l_ready,",
        {"nfused_h8_s192_64_3cta": _ERROR}, count=None),
    "no_identity_proxy_fence": Fault(
        "                txl.ptx[FENCE_ASYNC]()\n                mk.give(l_ident, 0,",
        "                mk.give(l_ident, 0,",
        {"nfused_h8_s64_2cta": _ERROR}, count=None),
    # Native megakernel: its four repairs restored.
    "restore_tiles_slot_deadlock": Fault(
        "                        full_stage = st_te.stage ^ txl.min(m, txl.int32(1))\n",
        "                        full_stage = sset\n",
        {"nmega_hq2_hv4_s129_79": "error"}, count=None),
    "restore_retry_diag_race": Fault(
        '                            txl.ptx[FENCE_ASYNC]()\n'
        '                            txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))\n'
        '                            retry_mask = txl.local_scalar("uint32")\n',
        '                            retry_mask = txl.local_scalar("uint32")\n',
        {"nmega_hq2_hv4_s129_79": _ERROR}),
    "restore_mega_h_free_without_fence": warned(Fault(
        "                            txl.ptx[TC_FENCE_BEFORE]()\n                            mk.give(l_h_free, 0, at=(0,),\n"
        "                                    owns=(tt(S_H, S_H + 4, R), tmem(S3, TMEM_COLS),",
        "                            mk.give(l_h_free, 0, at=(0,),\n"
        "                                    owns=(tt(S_H, S_H + 4, R), tmem(S3, TMEM_COLS),",
        {"nmega_hq2_hv4_s129_79": _ERROR}), 'W-tcgen'),
    "restore_mega_dealloc_without_fence": warned(Fault(
        "fence::before_thread_sync).\n            txl.ptx[TC_FENCE_BEFORE]()\n\n        with auxg:",
        "fence::before_thread_sync).\n\n        with auxg:",
        {"nmega_hq1_hv1_s128_3cta": _ERROR}, count=None), 'W-tcgen'),
    # Retry: the last arriver resets the retry count without taking the CTAs' read shares from the done counter.
    "no_retry_count_take": Fault(
        "                    mk.take(l_done, 0, at=(1, num_ctas), owns=W(retry_word))\n",
        "",
        {"retry_hq2_hv4_s129_79": _ERROR}),
    # Extended megakernel: its h_free fence (the native repair, in the extended epilogue) restored.
    "restore_xmega_h_free_without_fence": warned(Fault(
        "                        txl.ptx[TC_FENCE_BEFORE]()\n"
        "                        # The H stage (written by the residual or stable pass: W), the S3-S6 columns, T1-DVB.\n",
        "                        # The H stage (written by the residual or stable pass: W), the S3-S6 columns, T1-DVB.\n",
        {"xmega_hq2_hv4_s129_79": _ERROR, "retry_hq2_hv4_s129_79": _ERROR}), 'W-tcgen'),
    # Both megakernels: the source's work ring (no slot-free arrivals, no wait before the loader's store).
    "restore_work_ring_without_free": Fault(
        "            txl.ptx[\"bar.warp.sync\"](txl.uint32(0xFFFFFFFF))\n"
        "            with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():\n"
        "                b_work_free.arrive(slot)\n\n"
        "        def work_free_wait(j):\n"
        "            \"\"\"Repair (records/kda_backward_packed/plan.md): the loader waits until the slot's previous word was read.\"\"\"\n"
        "            b_work_free.wait(j % txl.int32(ITEM_RING), ((j // txl.int32(ITEM_RING)) & txl.int32(1)) ^ txl.int32(1))\n",
        "            pass\n\n"
        "        def work_free_wait(j):\n"
        "            pass\n",
        {f: {"verdict": "error", "pattern": "unordered (read/write|write/read) on shared"}
         for f in ("nmega_hq2_hv4_s129_79_1cta", "xmega_hq2_hv4_s129_1cta")}, count=2),
    "no_w_transpose_wait_ld": Fault(
        "                        txl.ptx[TC_LD32](*(acc[i] for i in range(32)), tmem_at(TM_W + wg * 32))\n"
        "                        txl.ptx[WAIT_LD]()\n",
        "                        txl.ptx[TC_LD32](*(acc[i] for i in range(32)), tmem_at(TM_W + wg * 32))\n",
        {"nfused_h8_s64_2cta": _ERROR}, count=None),
}


def _no_take(link, frontiers):
    """Every take of ``link`` (in every kernel) removed: its wait (and its permission) gone."""
    return Fault(f"mk.take({link}, ", f"(lambda *_, **__: None)({link}, ", {f: _ERROR for f in frontiers}, None)


def _no_give(link, frontiers):
    """Every give of ``link`` (in every kernel) removed: its arrive, arming or commit gone."""
    return Fault(f"mk.give({link}, ", f"(lambda *_, **__: None)({link}, ", {f: _ERROR for f in frontiers}, None)


# The links: one take and one give per (situation, mechanism), on the native fused kernel's deep frontier (a CTA runs
# 16 pass-1 chunks: every depth-2 ring wraps; pass 2 waits chains other CTAs ran). Takes: a TMA-filled stage
# (`p_g.full`), a stage threads free (`p_g.empty`) or a commit frees (`p_tiles.empty`, with the state columns), a
# stage threads fill (`p_tiles.full`), TMEM a commit fills (`p_w.full`), TMEM threads hand to the MMA warp
# (`b_kv_read`), the cross-CTA ready flag (`flags`, S4), barrier 1 (the gate-gradient partials into the next chunk).
# Gives: the TMA arming (`p_g.full`), thread arrivals (`p_tiles.full`), a commit (`p_w.full`).
_DEEP = ("nfused_h8_s192_64_3cta",)
for _link in ("l_g_full", "l_g_empty", "l_tiles_empty", "l_tiles_full", "l_w_full", "l_kv_read", "l_ready", "l_bar1"):
    _FAULTS["no_take_" + _link[2:]] = _no_take(_link, _DEEP)
for _link in ("l_g_full", "l_tiles_full", "l_w_full"):
    _FAULTS["no_give_" + _link[2:]] = _no_give(_link, _DEEP)
# The extended fused kernel's pass 2 (the strong-channel paths), on its deep frontiers with strong and mixed gates.
_XDEEP = ("xfused_h8_s192_64_3cta", "xfused_mixed_h8_s192_64_3cta")
for _link in ("l_bar1", "l_dg0", "l_stable_full", "l_mid_free"):
    _FAULTS["x_no_take_" + _link[2:]] = _no_take(_link, _XDEEP)
# Declarations only, on the mixed frontier (with every channel strong, other holds cover these bytes): the strong
# channels' T3 cells not taken back through barrier 1, and the cache readers taking only their own warpgroup's cells.
_FAULTS["x_bar1_without_t3_cells"] = Fault(
    "                                + t3_cells(lambda ch: both(later, prev_strong_of(ch))))",
    "                                )",
    {"xfused_mixed_h8_s192_64_3cta": _ERROR})
_FAULTS["x_readers_own_half_only"] = Fault(
    "owns=carried_to_readers(strong, strong_mask))", "owns=carried(strong, strong_mask))",
    {"xfused_mixed_h8_s192_64_3cta": _ERROR})
# The repair: the strong warps' intra_ready wait before their cache writes gone (the source's ordering through the
# MMA's commit only).
_FAULTS["x_restore_cache_without_intra_ready"] = Fault(
    "                            mk.take(LMB[\"intra_ready\"], 0, at=(0, cyc & txl.int32(1)), owns=own_mid(strong))\n",
    "",
    {"xfused_mixed_norange_h8_s64_2cta": _ERROR})
# The epilogue's dkt_done wait (before its S3/S6 loads) gone.
_FAULTS["x_no_dkt_done_wait"] = Fault(
    "                                twait(\"dkt_done\", (tmem(S3, S3 + 64), tmem(S6, S6 + 64)) + own(T1, txl.Not(strong)))",
    "                                pass",
    {f: _ERROR for f in _XDEEP})
# Barrier 5 between the passes and the identity operand's CTA barrier (S3: the pass boundary, the first use).
_FAULTS["no_take_phase"] = _no_take("l_phase", ("nfused_h8_s64_2cta",))
_FAULTS["no_take_ident"] = _no_take("l_ident", ("nfused_h8_s64_2cta",))
# Native megakernel: the items' wait on the streams' published snapshots, across CTAs (S4).
_FAULTS["no_take_flags"] = _no_take("l_flags", ("nmega_hq2_hv4_s129_79",))
# Both megakernels: the compute warps do not keep the MMA's snapshot read share from p_vn.full, so their next W take
# on p_hs.empty misses it.
# Both megakernels: the loader's dO-slot wait back on dh_done two generations behind (the original's), which the dh
# MMA's next commit can pass before the wait returns.
_FAULTS["restore_do_wait_on_dh_done"] = Fault(
    "                                        mk.take(l_do_free, par,",
    '                                        mk.take(LTCS["dh_done"], 0, at=(0, par), owns=())\n'
    "                                        mk.take(l_do_free, par,",
    {"nmega_hq2_hv4_s129_79_1cta": {"verdict": "error", "pattern": r"\(M-gen\)"},
     "xmega_hq2_hv4_s129_1cta": {"verdict": "error", "pattern": r"\(M-gen\)"}}, count=2)
_FAULTS["mega_vn_without_snapshot_share"] = Fault(
    "mk.take(l_vn_full, 0, at=(0, st_vn.phase), owns=u_set + (tt(F_HS, F_HS + 4, R),))",
    "mk.take(l_vn_full, 0, at=(0, st_vn.phase), owns=u_set)",
    {"nmega_hq2_hv4_s129_79": {"verdict": "error", "pattern": "needs every share"},
     "xmega_hq2_hv4_s129_79": {"verdict": "error", "pattern": "needs every share"}}, count=2)
# Extended megakernel: Y_done brings only the MMA's read share of the H stage (no W), and the residual pass's
# barrier 1 gone (its writes race the other warps' H reads; the residual pass runs with mixed gates).
_FAULTS["xmega_y_done_read_only"] = Fault(
    '                        twait("Y_done", (tmem(S2, S2 + 64), tt(T5 + 1, T5 + 2), tt(S_H, S_H + 4),',
    '                        twait("Y_done", (tmem(S2, S2 + 64), tt(T5 + 1, T5 + 2), tt(S_H, S_H + 4, R),',
    # Without the residual pass (xmega_mild_no_range) the cycle only reads the H stage: its read shares travel to
    # c_epilogue, whose W take collects them, so the read-only take is correct there.
    {"xmega_hq2_hv4_s129_79": _ERROR})
_FAULTS["xmega_no_residual_barrier"] = Fault(
    "                            # Y_done joins prior H tensor reads; join all scalar H readers too.\n"
    "                            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(256))\n",
    "",
    {f: {"verdict": "error", "pattern": "unordered read/write"}
     for f in ("xmega_mixed_hq2_hv4_s129_79", "retry_mixed_hq2_hv4_s129_79")})


def _original_config(case):
    """The original's configuration of a frontier (or a timed case)."""
    if "seq_lens" in case:
        return {k: case[k] for k in ("label", "num_qk_heads", "num_v_heads", "seq_lens", "seed") if k in case} | (
            {"gate_profile": case["gate_profile"]} if "gate_profile" in case else {})
    return {"label": case["label"], "num_qk_heads": case.get("hq", case["hv"]), "num_v_heads": case["hv"],
            "seq_lens": tuple(case["lengths"]), "seed": 23,
            "gate_profile": {"mild": "mild", "strong": "strong", "mixed": "mixed"}[case.get("gate", "mild")]}


def _gpu_params(case):
    """A case's configuration of the original (``setup``'s arguments) and its kernel family."""
    c = _original_config(case)
    hq, hv, lens = c["num_qk_heads"], c["num_v_heads"], tuple(c["seq_lens"])
    fused = hq == hv and hv % 8 == 0 and all(length % C == 0 for length in lens)
    return {"num_qk_heads": hq, "num_v_heads": hv, "seq_lens": lens, "gate_profile": c.get("gate_profile", "mild"),
            "family": "fused" if fused else "mega"}


class KdaBackwardPacked(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = frozenset({"kernel", "hv", "hq", "lengths", "parts", "gate", "amplitude", "ctas", "range_allowed",
                      "gate_bits"})
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    bench = tuple(original.BENCH_CONFIGS)
    # The original's CONFIGS (on setup's grids) that, with the frontiers, pressure and benchmark rows, take every
    # value of every parameter and every pair of gate profile and kernel family (example.covering).
    gpu_only = covering(original.CONFIGS, pairs=("gate_profile", "family"), covered=small + large + pressure + bench,
                        view=_gpu_params)
    cost = _COST_CASES
    faults = _FAULTS
    defects = (
        Defect("MMA lanes' diagonal copy published only by the elected lane's commit", kind="sync", ptx="9.7.14.2",
               control="restore_diag_copy_race", upstream="racecheck"),
        Defect("tcgen05.ld waited but not fenced before the h_free arrive", kind="tcgen05", ptx="9.7.17.6.4.4",
               control="restore_h_free_without_fence"),
        Defect("last tcgen05.ld not fenced before the barrier and dealloc", kind="lifetime", ptx="9.7.17.6.4.4",
               control="restore_dealloc_without_fence"),
        Defect("native mega: tiles-full arrive on m & 1, the MMA waits its running stage: deadlock after an odd "
               "forward stream", kind="phase", ptx="", control="restore_tiles_slot_deadlock",
               upstream="racecheck"),
        Defect("native mega: retry diagonal read by every MMA lane, released by the elected lane's commit",
               kind="sync", ptx="9.7.14.2", control="restore_retry_diag_race"),
        Defect("native mega: tcgen05.ld waited but not fenced before the h_free arrive", kind="tcgen05",
               ptx="9.7.17.6.4.4", control="restore_mega_h_free_without_fence"),
        Defect("native mega: last tcgen05.ld not fenced before the barrier and dealloc", kind="lifetime",
               ptx="9.7.17.6.4.4", control="restore_mega_dealloc_without_fence"),
        Defect("both megakernels: the work ring's slot rewritten with no order after the MMA warp's and warps 10-11's "
               "reads of its previous word (only tcgen05.commit arrivals in between)", kind="sync", ptx="8.7.1",
               control="restore_work_ring_without_free"),
        Defect("both megakernels: the loader waits dh_done two generations back for a dO slot; the dh MMA's next "
               "commit can pass it first, and the wait then holds for a phase that needs the loader's next dO",
               kind="phase", ptx="", control="restore_do_wait_on_dh_done"),
    )

    def _build(self, module, c):
        if c["kernel"] == "guard":
            return module.make_range_guard(c["hv"], c["parts"], backend_config=_OFFLINE_BACKEND).func
        if c["kernel"] == "native_fused":
            return module.make_native_fused_kernel(*_fused_shape(c), backend_config=_OFFLINE_BACKEND).func
        if c["kernel"] == "fused":
            return module.make_fused_kernel(*_fused_shape(c), backend_config=_OFFLINE_BACKEND).func
        if c["kernel"] in ("native_mega", "mega", "retry_mega"):
            build = {"native_mega": module.make_native_mega_kernel, "mega": module.make_mega_kernel,
                     "retry_mega": module.make_retry_mega_kernel}[c["kernel"]]
            return build(c["hq"], c["hv"], backend_config=_OFFLINE_BACKEND).func
        raise ValueError(c["kernel"])

    def get_kernel(self, module, case):
        return self._build(module, case)

    def checker_inputs(self, case):
        if case["kernel"] == "guard":
            return _guard_inputs(case)
        if case["kernel"] in ("native_fused", "fused"):
            return _fused_inputs(case)
        if case["kernel"] in ("native_mega", "mega", "retry_mega"):
            return _mega_inputs(case)
        raise ValueError(case["kernel"])

    # ---- GPU: every frontier's configuration runs the original's whole launch sequence ----------------------------
    def _config(self, case):
        """The original's configuration of a frontier (or a timed case)."""
        return _original_config(case)

    def checker_options(self, case):
        return {"num_sm": case["ctas"]} if "ctas" in case else {}


EXAMPLE = KdaBackwardPacked()
