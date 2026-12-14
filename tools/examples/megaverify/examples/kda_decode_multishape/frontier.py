# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for the multishape KDA decode: the five device programs behind the original's shape dispatch
(base, deferred publication, dynamic tickets, split tail, CLC unit ring), each reached through the dispatch."""

from __future__ import annotations

from inspect import getclosurevars

import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault
from examples.support import aligned_copy, aligned_zeros

from . import program
from tirx_kernels.kda import kda_decode_multishape as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
BF16 = ml_dtypes.bfloat16
D, H = original.HEAD_DIM, original.NUM_QK_HEADS
FAMILIES = ("base", "defer", "dyn", "split", "clc")


# ---- the original's dispatch and setup sizing, for a device of `sms` SMs and a pool of `slots` slots -------------
def _closure(module, family):
    return getclosurevars(getattr(module, f"_{family.upper()}_SETUP")).nonlocals


def family_of(module, n, t, hv, slots, sms):
    """``_candidate_setup``'s choice (``_items_per_cta`` with the device's SM count)."""
    if t == 1 and n in (8, 32, 64, 128):
        return "clc"
    if (t, n) in module.SPLIT_ROWS:
        return "split"
    cpt = 32 if n * hv <= 16 else 64
    split = 128 // cpt
    units = n * hv * split
    copies = max(slots - n * t, 0) * hv * split if t > 1 else 0
    num_main = min(units + copies, 3 * sms)
    if t in module.DYN_RULE and (units + copies) / max(1, num_main) >= module.DYN_RULE[t]:
        return "dyn"
    return "defer" if t == 6 else "base"


def build_parameters(module, family, n, t, hv, gate, slots, sms, ctas_per_sm=None):
    """The family's ``setup``: its ``build_kernel`` arguments (``ctas_per_sm``: the setup's own ``OVERRIDE`` knob of
    the resident CTAs per SM)."""
    env = _closure(module, family)
    override = dict(env["OVERRIDE"])
    if ctas_per_sm is not None:
        override["ctas_per_sm"] = ctas_per_sm
    cpt = int(override.get("cpt", env["_pick_cpt"](n, t, hv)))
    split = D // cpt
    units = n * hv * split
    nw = int(override.get("nw", 4))
    per_sm = int(override.get("ctas_per_sm", env["_ctas_per_sm"](cpt, t, gate, nw)))
    copies = max(slots - n * t, 0) * hv * split if t > 1 else 0
    num_main = min(units + copies, per_sm * sms)
    per_sm = min(per_sm, max(1, -(-num_main // sms)))
    names = ("allreduce", "vec_split", "warp_auto") if family == "defer" else (
        "allreduce", "bar_arrive", "warp_auto", "vec_split")
    extra = {key: bool(override[key]) for key in names if key in override}
    extra.setdefault("warp_auto", units + copies <= 6 * num_main)
    extra.setdefault("vec_split", extra["warp_auto"] or (t == 6 and units + copies <= 10 * num_main))
    if family == "defer" and "ntiles" in override:
        extra["ntiles"] = int(override["ntiles"])
    extra["nw"] = nw
    if family in ("dyn", "split"):
        extra["l2pf"] = False
    else:
        extra["l2pf"] = bool(override["l2pf"]) if "l2pf" in override else (t == 2 and units >= 8 * num_main)
    return dict(T=t, H=H, HV=hv, gate_lb=gate, cpt=cpt, num_units=units, num_main=num_main, per_sm=per_sm,
                copy_est=copies, **extra)


def build(module, family, params, backend):
    compiler = _closure(module, family)["_compile"]
    builder = getclosurevars(compiler).nonlocals["build_kernel"]
    return builder(**params, backend_config=backend).func


# ---- cases --------------------------------------------------------------------------------------------------------
def case(label, *, n, t, hv=16, gate=False, extra=0, sms=1, **more):
    """A frontier: ``n`` sequences of ``t`` tokens, ``hv`` value heads, the lower-bound gate, a pool of ``n * t +
    extra`` slots (``n`` for t = 1), the dispatch and the setup sizing of a ``sms``-SM device."""
    return {"label": label, "n": n, "t": t, "hv": hv, "gate": gate, "extra": extra, "sms": sms, **more}


def _slots(c):
    return c["n"] if c["t"] == 1 else c["n"] * c["t"] + c["extra"]


def _resolve(module, c):
    slots = _slots(c)
    family = c.get("family") or family_of(module, c["n"], c["t"], c["hv"], slots, c["sms"])
    return family, build_parameters(module, family, c["n"], c["t"], c["hv"], c["gate"], slots, c["sms"],
                                    c.get("ctas_per_sm"))


# Small frontiers: every program and each of its modes, with one to three CTA rounds of units and copies on a few
# CTAs (`sms`: the SM count the dispatch and setup size for; the GPU runs the same build).
_SMALL_CASES = (
    # base: standard decode (cpt 32 and 64), per-CTA and per-warp checkpoint stores.
    case("base_t1_n1", n=1, t=1),
    case("base_t1_n2_warp", n=2, t=1, sms=6),
    # base: speculative decode, lower-bound gate, copies on the fast and the rescanning path, per-warp stores.
    case("base_t3_gate_copy", n=1, t=3, gate=True, extra=1),
    case("base_t3_gate_rescan", n=1, t=3, gate=True, extra=2),
    # Speculative rows touching every slot: no copies, the copy phase skipped (S2).
    case("base_t3_gate_nocopy", n=1, t=3, gate=True),
    case("base_t3_gate_warp", n=1, t=3, gate=True, extra=1, sms=5),
    # base: T = 2 with the L2 prefetch of the state two units ahead; T = 5.
    case("base_t2_l2pf", n=4, t=2, extra=1, sms=5),
    case("base_t5_n2", n=2, t=5, extra=1),
    # deferred publication (T = 6): per-CTA stores, vector split alone, per-warp stores, rescanning copies.
    case("defer_t6", n=1, t=6, extra=1),
    case("defer_t6_vsplit", n=1, t=6, extra=1, sms=4),
    case("defer_t6_warp_gate", n=1, t=6, gate=True, extra=1, sms=6),
    case("defer_t6_rescan", n=1, t=6, extra=2),
    # dynamic tickets: T = 2 and 4, per-CTA and per-warp stores, a CTA whose first item is a copy.
    case("dyn_t2", n=1, t=2, extra=1),
    case("dyn_t4", n=1, t=4, extra=1, sms=2),
    case("dyn_t4_warp_copyfirst", n=1, t=4, extra=4, sms=13),
    # dyn: copies past the cached slot table (rank >= 64: 65 untouched slots, 2080 copies on 3 CTAs) rescan the flags.
    case("dyn_t2_rescan", n=2, t=2, extra=65),
    # dyn on one CTA (the setup's OVERRIDE of one CTA per SM): every ticket, unit and copy on it (S6).
    case("dyn_t2_1cta", n=1, t=2, extra=1, ctas_per_sm=1),
    # split tail: full units then half units (the switch), half units only, per-CTA and per-warp stores.
    case("split_t3_n2_switch", n=2, t=3, gate=True, extra=1),
    case("split_t3_n2_warp_switch", n=2, t=3, gate=True, extra=1, sms=6),
    case("split_t3_n2_halves", n=2, t=3, gate=True, extra=1, sms=22),
    case("split_t6_n8_warp", n=8, t=6, extra=1, sms=20),
    # CLC unit ring: per-CTA stores, per-warp stores (the stage repair), the lower-bound gate.
    case("clc_t1_n8", n=8, t=1),
    case("clc_t1_n8_warp", n=8, t=1, sms=11),
    case("clc_t1_n8_gate", n=8, t=1, gate=True, sms=2),
    # CLC with one resident CTA: it cancels every other CTA and runs all 256 units (S6).
    case("clc_t1_n8_1cta", n=8, t=1, ctas_per_sm=1),
)
# Large frontiers: the benchmark matrix's per-CTA schedules on fewer CTAs (value heads 16): t5_b128 (base, 18.7
# units per CTA), t6_b128 (defer), t4_b128 (dyn, 21 items per CTA), t6_b8 (split: one full unit per CTA, 0.31 half
# units and 0.86 copies per CTA, as on 148 SMs), t1_b128 (CLC, 12.8 units per resident CTA).
_LARGE_CASES = (
    case("large_base_t5", n=7, t=5, extra=1, sms=4),
    case("large_defer_t6", n=7, t=6, extra=1, sms=4),
    case("large_dyn_t4", n=7, t=4, extra=1, sms=4),
    case("large_split_t6_n8", n=8, t=6, extra=6, sms=74),
    case("large_clc_t1_n8", n=8, t=1, sms=5),
    # dyn on 148 SMs (444 CTAs), 31 sequences of 4 tokens, 82 untouched slots (2624 copies, 576 past the cached
    # table), the ticket counter starting past the cached copies (`first_ticket`): every CTA's first copy, right
    # after its first unit, rescans. On the GPU a CTA gets there only by falling behind the others, which the
    # checker's schedule never does; the tickets before it are skipped (units and copies the run leaves undone).
    case("large_dyn_t4_first_rescan", n=31, t=4, extra=82, sms=148, first_ticket="past_cached_copies"),
)
# The benchmark at its real shape (148 SMs, the timed data's pool of N * T + 6 slots): the heaviest per-CTA work
# (base, T = 5), the dynamic tickets (T = 4) and the largest grid (CLC, 8192 CTAs, 592 resident), 128 sequences.
_PRESSURE_CASES = tuple(
    case("pressure_" + c["label"], n=c["num_seqs"], t=c["num_tokens"], hv=c["num_v_heads"], gate=c["lower_bound_gate"],
         extra=6, sms=148)
    for c in original.CONFIGS
    if c["label"] in ("t5_b128_hv32_spec", "t4_b128_hv32_spec", "t1_b128_hv32_standard")
)
# Cost: the benchmark's sequence-count axis (base T = 5, deferred T = 6), 3 CTAs.
_COST_CASES = tuple(
    {**case(f"cost_base_t5_n{m}", n=m, t=5, hv=32, extra=1), "series": "base_t5_sequences", "size": m}
    for m in (1, 2, 4)
) + tuple(
    {**case(f"cost_defer_t6_n{m}", n=m, t=6, hv=32, extra=1), "series": "defer_t6_sequences", "size": m}
    for m in (1, 2, 4)
)
_ERROR = "error"
_B1 = ("                    txl.ptx.fence.proxy.async_.shared__cta()\n                    txl.cuda.cta_sync()\n"
       "                    _rng_end(tk)\n                    with txl.if_((lane == 0) & has_next")
_B2 = ("                    txl.ptx.fence.proxy.async_.shared__cta()\n                    txl.cuda.cta_sync()\n"
       "                    _rng_end(tk)\n                    with txl.if_(tid == 0), txl.then_():\n"
       "                        with txl.if_(has_next):")
_STORE_SYNC = ("                    def store_done_sync():\n                        if warp_auto:\n"
               "                            txl.cuda.warp_sync()\n                        else:\n"
               "                            txl.cuda.cta_sync()")
_FLAGS_SYNC = ("                                tiles.ptr_to([tile_elems + 2 * pz]), txl.uint32(0)\n"
               "                            )\n                    txl.cuda.cta_sync()")
_COPY_READ = ("                                txl.ptx.cp.async_.bulk.wait_group.read(0)\n\n"
              "                            txl.cuda.cta_sync()\n                            mk.give(launch, kb,")
# Each control removes a synchronization of the original that its frontiers execute, restores the original's code at
# a repair, or drops what a link of the port carries (the permission it relays).
_FAULTS = {
    # The vector and state TMA waits (the takes are the source's mbarrier waits).
    "no_vector_wait": Fault("mk.take(l_vec, vcount, at=(0, vcount & 1), owns=(PW(raw[0:raw_elems]),))", "pass",
                            {"base_t1_n1": _ERROR, "defer_t6": _ERROR, "dyn_t2": _ERROR,
                             "split_t3_n2_switch": _ERROR, "dyn_t2_1cta": _ERROR}, count=None),
    # The CLC state ring's TMA wait (3 stages): one resident CTA reuses each stage every third unit.
    "no_clc_state_wait": Fault("mk.take(l_state, scount, at=(state_stage, (scount // 3) & 1), owns=(stage_rows,))",
                               "pass", {"clc_t1_n8": _ERROR, "clc_t1_n8_1cta": _ERROR}),
    # The CTA barrier after the preprocessing (tables published, raw vectors free) and its proxy fence.
    "no_preprocess_barrier": Fault(_B1, _B1.replace("                    txl.cuda.cta_sync()\n", ""),
                                   {"base_t1_n1": _ERROR, "defer_t6": _ERROR, "split_t3_n2_switch": _ERROR},
                                   count=None),
    # The CTA barrier after the state loads (tile A free for the next TMA) and its proxy fence.
    "no_state_barrier": Fault(_B2, _B2.replace("                    txl.cuda.cta_sync()\n", ""),
                              {"base_t1_n1": _ERROR, "defer_t6": _ERROR, "split_t3_n2_switch": _ERROR}, count=None),
    "no_state_fence": Fault(_B2, _B2.replace("                    txl.ptx.fence.proxy.async_.shared__cta()\n", ""),
                            {"base_t1_n1": _ERROR, "defer_t6": _ERROR}, count=None),
    # The staging writes' proxy fence before the bulk store.
    "no_staging_fence": Fault("                    txl.ptx.fence.proxy.async_.shared__cta()\n\n                def store_barrier():",
                              "\n                def store_barrier():",
                              {"base_t1_n1": _ERROR, "dyn_t2": _ERROR, "clc_t1_n8": _ERROR}, count=None),
    # The barrier (CTA or warp) between the staging writes and the bulk store.
    "no_store_barrier": Fault(_STORE_SYNC, _STORE_SYNC.replace("txl.cuda.warp_sync()", "pass").replace(
                                  "txl.cuda.cta_sync()", "pass"),
                              {"base_t1_n1": _ERROR, "base_t1_n2_warp": _ERROR, "split_t3_n2_switch": _ERROR,
                               "clc_t1_n8_warp": _ERROR}, count=None),
    # The staging tile's read wait two checkpoints back, weakened to leave that group pending.
    "staging_wait_too_weak": Fault('mk.take(l_store, warp, at=(1, "read")', 'mk.take(l_store, warp, at=(2, "read")',
                                   {"base_t3_gate_copy": _ERROR, "defer_t6": _ERROR, "dyn_t4": _ERROR,
                                    "split_t3_n2_switch": _ERROR, "dyn_t2_1cta": _ERROR}, count=None),
    # The end-of-unit CTA barrier (the tables are rewritten by the next unit). With per-CTA stores the barrier
    # before the store already orders every table read; with per-warp stores only this one does.
    "no_unit_end_barrier": Fault("                    txl.cuda.cta_sync()\n                    mk.give(launch, u, owns=scratch)",
                                 "                    mk.give(launch, u, owns=scratch)",
                                 {"base_t1_n2_warp": _ERROR, "defer_t6_warp_gate": _ERROR, "clc_t1_n8_warp": _ERROR},
                                 count=None),
    # A copy batch's read wait before the next batch reloads its tiles.
    "no_copy_read_wait": Fault(_COPY_READ, _COPY_READ.replace(
                                   "                                txl.ptx.cp.async_.bulk.wait_group.read(0)\n", ""),
                               {"base_t3_gate_copy": _ERROR, "defer_t6": _ERROR, "split_t3_n2_switch": _ERROR},
                               count=None),
    # The touched-slot flags: the barrier between their zeroing and their setting.
    "no_flags_barrier": Fault(_FLAGS_SYNC, _FLAGS_SYNC.replace("                    txl.cuda.cta_sync()", ""),
                              {"base_t3_gate_copy": _ERROR, "dyn_t2": _ERROR, "dyn_t2_rescan": _ERROR,
                               "split_t3_n2_switch": _ERROR, "base_t3_gate_nocopy": _ERROR}, count=None),
    # The repair: per-warp CLC stores reloaded two units later without their read wait (the original).
    "restore_clc_stage_reuse": Fault("                    if warp_auto:\n                        # Repair (records/kda_decode_multishape/plan.md)",
                                     "                    if False:\n                        # Repair (records/kda_decode_multishape/plan.md)",
                                     {"clc_t1_n8_warp": _ERROR}),
    # The port's strong ticket resets back to the original's plain stores.
    "weak_ticket_reset": Fault("txl.ptx.st.relaxed.gpu.global_.s32(sched.ptr_to(", "txl.ptx.st.global_.s32(sched.ptr_to(",
                               {"dyn_t2": "incomplete"}, count=2),
    # The relaying CTA barriers of the port carry nothing.
    "copy_table_not_published": Fault(
        "mk.give(l_slots, 0, at=(0,), owns=(PW(cpslots[0 : txl.if_then_else(tid == 0, MAXC + 1, 0)]),))",
        "mk.give(l_slots, 0, at=(0,), owns=())", {"base_t3_gate_copy": _ERROR, "defer_t6": _ERROR}, count=None),
    "switch_staging_not_relayed": Fault("mk.give(l_switch, 0, at=(0,), owns=pending)", "mk.give(l_switch, 0, at=(0,), owns=())",
                                        {"split_t3_n2_switch": _ERROR}),
    "unit_tables_not_relayed": Fault("mk.give(l_end, 0, at=(0,), owns=scratch)", "mk.give(l_end, 0, at=(0,), owns=())",
                                     {"dyn_t2": _ERROR}),
    # The repair: a rescan right after the CTA's units writes flags into tile B while thread 0's checkpoint stores
    # read it (the original).
    "restore_rescan_over_staging": Fault(
        """                                        with txl.if_(tid == 0), txl.then_():
                                            with txl.if_(first_copy):
                                                with txl.then_():
                                                    # The stores' read share is the stage's only one: thread 0
                                                    # takes W, and the CTA barrier orders the rows' writes after it.
                                                    mk.take(l_store, warp, at=(0, "read"),
                                                            owns=staging(1, True, PW) + staging(2, ck >= 2, PW))
                                                with txl.else_():
                                                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                                        txl.ptx.bar.sync(txl.cast(0, "uint32"), txl.uint32(NT))
""", "", {"large_dyn_t4_first_rescan": _ERROR}),
    "copy_end_not_relayed": Fault("mk.take(l_cend, 0, at=(0,), owns=relayed)", "mk.take(l_cend, 0, at=(0,), owns=())",
                                  {"dyn_t2_rescan": _ERROR}),
    "clc_stage_not_relayed": Fault("mk.give(l_b1, 0, at=(0,), owns=staging(vcount % 3, freed, PR) + scratch",
                                   "mk.give(l_b1, 0, at=(0,), owns=scratch", {"clc_t1_n8_warp": _ERROR}),
}


# ---- inputs -------------------------------------------------------------------------------------------------------
def _arrays(c):
    """The contract inputs of a frontier (the draws of ``prepare_data``: uniform q/k/v, a sigmoid'd beta, a
    log-sigmoid gate or a raw gate with A_log/dt_bias, a state pool scaled by 0.01), as numpy arrays."""
    n, t, hv, gate = c["n"], c["t"], c["hv"], c["gate"]
    rng = np.random.default_rng(int(c.get("seed", 42)))
    tokens = n * t
    slots = _slots(c)

    def bf16(x):
        return aligned_copy(np.asarray(x, np.float32).astype(BF16).reshape(-1))

    x = {
        "q": bf16(rng.random((tokens, H, D))),
        "k": bf16(rng.random((tokens, H, D))),
        "v": bf16(rng.random((tokens, hv, D))),
        "beta": bf16(1.0 / (1.0 + np.exp(-rng.standard_normal((tokens, hv))))),
    }
    if gate:
        x["g"] = bf16(rng.standard_normal((tokens, hv, D)))
        x["a_log"] = aligned_copy(np.log(rng.random(H) + 1.0).astype(np.float32))
        x["dt_bias"] = aligned_copy(rng.standard_normal(H * D).astype(np.float32))
    else:
        x["g"] = bf16(-np.log1p(np.exp(-rng.standard_normal((tokens, hv, D)))))
        x["a_log"] = aligned_zeros((4,), np.float32)
        x["dt_bias"] = aligned_zeros((4,), np.float32)
    state = bf16(rng.standard_normal((slots, hv, D, D)) * 0.01)
    x["state_in"] = state
    x["state_out"] = aligned_copy(state)
    x["output"] = aligned_zeros((tokens * hv * D,), BF16)
    if t > 1:
        x["ssm_idx"] = aligned_copy(np.arange(1, tokens + 1, dtype=np.int32) % slots)
        x["num_accepted"] = aligned_copy(np.asarray(c.get("accepted", np.ones(n)), np.int32))
    else:
        x["ssm_idx"] = aligned_zeros((1,), np.int32)
        x["num_accepted"] = aligned_zeros((1,), np.int32)
    return x


def _scalars(c):
    return {"scale": np.float32(D ** -0.5), "lower_bound": np.float32(original.LOWER_BOUND if c["gate"] else 0.0),
            "num_slots": np.int32(_slots(c)), "num_seqs": np.int32(c["n"])}


# ---- GPU ----------------------------------------------------------------------------------------------------------
# program.py's MAXR: dyn's cached table of untouched-slot ranks.
_CACHED_RANKS = 64


def _first_ticket(c, params):
    """The ticket counter's start (`sched[0]`): 0, or past the cached copies. A ticket t is item t + num_main (each
    CTA's first item is its own index); copy item i is rank (i - num_units) // (num_units // n)."""
    if c.get("first_ticket") != "past_cached_copies":
        return 0
    return params["num_units"] + _CACHED_RANKS * (params["num_units"] // c["n"]) - params["num_main"]


def _frontier_of(c):
    """A timed case (an original CONFIG) as a frontier of this device's SM count."""
    if "num_tokens" not in c:
        return c
    from tirx_kernels.runner import hardware_num_sms

    return case(c["label"], n=c["num_seqs"], t=c["num_tokens"], hv=c["num_v_heads"], gate=c["lower_bound_gate"],
                extra=6, sms=hardware_num_sms())


class KdaDecodeMultishape(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = frozenset({"n", "t", "hv", "gate", "extra", "sms", "ctas_per_sm", "family", "seed", "accepted", "num_tokens", "first_ticket",
                      "num_seqs", "num_qk_heads", "num_v_heads", "lower_bound_gate"})
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    cost = _COST_CASES
    bench = tuple(original.CONFIGS)
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/kda_decode_multishape/plan.md).
    defects = (
        Defect("clc per-warp stores: thread 0's TMA reloads a state stage warps 1-3's bulk stores still read",
               kind="async", ptx="9.7.9.26.1", control="restore_clc_stage_reuse"),
        Defect("dyn rescan right after the units: flags written into tile B while thread 0's bulk stores read it",
               kind="async", ptx="9.7.9.26.1", control="restore_rescan_over_staging", upstream="racecheck"),
    )

    def get_kernel(self, module, c):
        c = _frontier_of(c)
        family, params = _resolve(module, c)
        return build(module, family, params, self.backend)

    def checker_inputs(self, c):
        family, params = _resolve(self.original, c)
        x = {**_arrays(c), **_scalars(c)}
        if family == "dyn":
            x["sched"] = aligned_zeros((4,), np.int32)
            x["sched"][0] = _first_ticket(c, params)
        return x

    def checker_options(self, c):
        # The GPU keeps every CTA of the persistent grid resident (per_sm * sms >= num_main): so does the checker;
        # a CLC grid runs num_main CTAs at a time and cancels the rest.
        return {"num_sm": _resolve(self.original, c)[1]["num_main"]}


EXAMPLE = KdaDecodeMultishape()
