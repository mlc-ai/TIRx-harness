# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""moe_fp8 frontiers: no local expert, one m-tile's 44 records on one cluster and on two, two full m-tiles (hot
routing) on one cluster, the benchmark shapes."""

from __future__ import annotations

import ml_dtypes
import numpy as np

from examples.example import META, Defect, Example, Fault, covering, warned
from . import original, program


def case(label, tokens, num_ctas, seed=0, routing=None):
    """The original's own case keys (``prepare_data`` and ``get_kernel`` read them), and the CTA count.
    ``routing="hot"``: the logits (``_logits``) send every token to local experts 0 and 1."""
    result = {"label": label, "seq_len": tokens, "seed": seed, "num_ctas": num_ctas}
    if routing is not None:
        result["routing"] = routing
    return result


# Marker erasure is not the source: the accepted port repairs the cluster-scope
# task-record, scale and accumulator handoffs and the grid-barrier details
# listed in records/moe_fp8/plan.md.

# The port releases with mk's ``fence.release.sync_restrict::shared::cta.cluster`` helper, which upstream NumSim
# does not parse (its PTX table has no such row): the marker-erased program is incomplete upstream.
_ERASED_INCOMPLETE = {"racecheck-port": "incomplete", "synccheck-port": "incomplete"}


def _checked(*cases):
    return tuple({**c, "expected_verdicts": _ERASED_INCOMPLETE} for c in cases)


# A GEMM m-tile is 44 records (16 GEMM-1 n-tiles of 28 K-block pairs, 28 GEMM-2 n-tiles of 8), claimed by the
# leader producers' global ticket.
_CHECKER_CASES = _checked(
    # Seed 0: the token selects no local expert; no GEMM record, only the end records (S2).
    case("t1_ctas2", 1, 2),
    # Seed 1: one local route, one half m-tile; its 44 records on one cluster (the record slots, A/B sub-stages,
    # scale stages and the accumulator all turn; S1, S6).
    case("t1_seed1_ctas2", 1, 2, seed=1),
    # The same m-tile on two clusters: tickets, the done counter, the grid and exit counters across clusters (S4).
    case("t1_seed1_ctas4", 1, 4, seed=1),
    # Hot routing: experts 0 and 1 take all 129 tokens, two full m-tiles (129 > 128 rows: the 128-row boxes and
    # scale copies), 88 records on one cluster: the benchmark's per-cluster work (t32768: about 95 records a
    # cluster on 74 clusters) (S5, S7).
    case("hot_t129_ctas2", 129, 2, routing="hot"),
)
# The benchmark at its real shape on the full grid (B200, 148 SMs): t901 (half m-tiles, 19 records a cluster),
# t14107 (full m-tiles).
_PRESSURE_CASES = _checked(
    case("pressure_t901_ctas148", 901, 148),
    case("pressure_t14107_ctas148", 14107, 148),
)
_COST_CASES = tuple({**case(f"cost_t{t}_ctas148", t, 148), "series": "tokens", "size": t} for t in (16, 80, 901))

_GPU_BENCH_CASES = tuple(
    config for config in original.BENCH_CONFIGS
    if config["label"] not in {item["label"] for item in original.CONFIGS})


def _logits(config):
    """A frontier's routing logits: N(0, 1) with the case's seed (numpy), and with ``routing="hot"`` experts 0 and 1
    (local) at +8, the other local experts at -8, so every token selects experts 0 and 1 and no other local one."""
    tokens, experts = config["seq_len"], original.NUM_EXPERTS
    logits = np.random.default_rng(config["seed"]).standard_normal(tokens * experts).astype(np.float32)
    if config.get("routing") == "hot":
        hot = logits.reshape(tokens, experts)
        hot[:, :2] = 8.0
        hot[:, 2:original.NUM_LOCAL] = -8.0
    return logits




def _config(case):
    return {key: value for key, value in case.items() if key not in META and key != "routing"}


# The original's CONFIGS that, with the frontiers, pressure and benchmark rows, take every value of every parameter.
_GPU_ONLY = covering(original.CONFIGS, covered=_CHECKER_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES, view=_config)

_NONE = "t1_ctas2"
_ONE = "t1_seed1_ctas2"
_TWO = "t1_seed1_ctas4"
_HOT = "hot_t129_ctas2"


def _without(old, frontiers, new="", pattern=None):
    expect = {"verdict": "error", **({"pattern": pattern} if pattern else {})}
    return Fault(old, new, {f: dict(expect) for f in frontiers})


_FAULTS = {
    # ---- the repairs undone (records/moe_fp8/plan.md, "Where the split differs", change 5: first-use global proxy fences) ----
    # record_peer at the original's CTA scope on both sides (the original's arrive is .release.cluster; W-scope).
    "record_peer_cta_scope": Fault(
        'record_peer = mk.link(mk.contracts.Mbarrier, task_full, remote=1, scope="cluster")',
        'record_peer = mk.link(mk.contracts.Mbarrier, task_full, remote=1, scope="cta")', {_ONE: {"verdict": "warning", "pattern": "accepted: W-scope"}}),
    "no_first_use_proxy_fence": _without(
        "                            with txl.if_(j == 0), txl.then_():\n"
        "                                txl.ptx.fence.proxy.async_.global_()\n"
        "                            kind = i32(\n", (_ONE,),
        new="                            kind = i32(\n"),
    # Change 3 (exit election): the elected last CTA resets the counters without the acquire (S4).
    "no_exit_acquire": _without(
        "                mk.take(exit_b, 0, at=(3, num_ctas), owns=W(task_ctr[2:3]))\n", (_TWO,)),
    # ---- the original's synchronization, one per (situation, mechanism) ----
    # S4: grid round 1 (sense-reversing counter), the done counter (GEMM-2 after its m-tile's GEMM-1 tiles), the
    # route's cluster barrier.
    "no_grid_round1_wait": _without(
        "                mk.take(grid, 1, at=grid_at(1), owns=(*carried, *gemm_input_ready))\n", (_TWO,),
        new="                pass\n"),
    "no_done_wait": _without("                mk.take(done_b, word, at=(word, PAIR * NT1), owns=owns)\n", (_ONE, _TWO),
                             new="                pass\n"),
    "no_route_cluster_barrier": _without(
        "            txl.ptx.barrier.cluster.arrive.release.aligned()\n"
        "            txl.ptx.barrier.cluster.wait.acquire.aligned()\n\n"
        "            wcnt = i32(txl.int32(0))\n", (_ONE,),
        new="            wcnt = i32(txl.int32(0))\n"),
    # S1: each ring's reuse (record slots, A/B sub-stages, scale stages, the accumulator).
    "no_record_free_wait": _without(
        "                            mk.take(record_free, j - TASK_RING, at=(tstate.stage, tstate.phase ^ 1),\n"
        "                                        owns=W(slot_here, ctas=BOTH))\n", (_ONE,)),
    "no_stage_free_wait": _without(
        "                    mk.take(stage_free, n - STAGES * KPACK, at=(slot, sstate.phase ^ 1), owns=stage)\n", (_ONE,)),
    "no_scales_free_wait": _without(
        "                mk.take(scales_free, k - STAGES, at=(sstate.stage, sstate.phase ^ 1),\n"
        "                            owns=W(sfb_tile[sstate.stage]))\n", (_ONE,)),
    "no_acc_free_wait": _without(
        "                                mk.take(acc_free, accn - 1, at=(0, astate.phase ^ 1), owns=acc_pair)\n", (_ONE,)),
    # Completion: the pair's TMA (S5: full m-tiles' 128-row boxes), the MMA's commit.
    "no_stage_full_wait": _without(
        "                                        mk.take(stage_full, n, at=(slot, sstate.phase),\n"
        "                                                    owns=stage_tiles(sstate.stage, sub, ctas=BOTH))\n",
        (_ONE, _HOT)),
    "no_acc_full_wait": _without(
        "                mk.take(acc_full, accn, at=(0, astate.phase), owns=acc_here)\n", (_ONE,)),
    # The accumulator release: the source's wait::ld and tcgen05 fence before the elected arrive.
    "no_before_fence_at_acc_free": warned(_without(
        "                txl.ptx.tcgen05.wait__ld.sync.aligned()\n"
        "                txl.ptx.tcgen05.fence__before_thread_sync()\n"
        "                txl.cuda.warp_sync()\n"
        "                with txl.if_(lane == 0), txl.then_():\n"
        "                    mk.give(acc_free, accn, at=(0, astate.phase), owns=acc_here)\n",
        (_ONE,),
        new="                txl.ptx.tcgen05.wait__ld.sync.aligned()\n"
            "                txl.cuda.warp_sync()\n"
            "                with txl.if_(lane == 0), txl.then_():\n"
            "                    mk.give(acc_free, accn, at=(0, astate.phase), owns=acc_here)\n",
        pattern="tcgen"), 'W-tcgen'),
    "no_acc_load_wait": _without(
        "                txl.ptx.tcgen05.wait__ld.sync.aligned()\n"
        "                txl.ptx.tcgen05.fence__before_thread_sync()\n"
        "                txl.cuda.warp_sync()\n"
        "                with txl.if_(lane == 0), txl.then_():\n"
        "                    mk.give(acc_free, accn, at=(0, astate.phase), owns=acc_here)\n",
        (_ONE,),
        new="                txl.ptx.tcgen05.fence__before_thread_sync()\n"
            "                txl.cuda.warp_sync()\n"
            "                with txl.if_(lane == 0), txl.then_():\n"
            "                    mk.give(acc_free, accn, at=(0, astate.phase), owns=acc_here)\n"),
    # The GEMM-1 epilogue's named barrier (the eight warps' row maxima).
    "no_amax_barrier": _without(
        "                txl.ptx.st.shared.f32(s_amax.ptr_to([amax_slot]), amax)\n"
        "                txl.ptx.bar.sync(txl.uint32(1), txl.uint32((NWARPS - MATH_WARP0) * 32))\n", (_ONE,),
        new="                txl.ptx.st.shared.f32(s_amax.ptr_to([amax_slot]), amax)\n"),
    # The packed weight scales (generic stores) before the MMA's tcgen05.cp reads them (shared proxy fence).
    "no_sfb_proxy_fence": _without(
        "                txl.cuda.warp_sync()\n"
        "                txl.ptx.fence.proxy.async_.shared__cta()\n"
        "                with txl.if_(lane == 0), txl.then_():\n"
        "                    mk.give(scales_ready, k,", (_ONE,),
        new="                txl.cuda.warp_sync()\n"
            "                with txl.if_(lane == 0), txl.then_():\n"
            "                    mk.give(scales_ready, k,"),
}


class MoeFp8(Example):
    original, program = original, program
    meta = frozenset({"routing"})
    small = _CHECKER_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/moe_fp8/plan.md).
    defects = (
        Defect('record_peer cross-CTA mbarrier wait at CTA scope', kind='scope', ptx='8.8', control='record_peer_cta_scope'),
        Defect('record_free remote arrive on leader task_empty at CTA scope', kind='scope', ptx='8.8', control=None),
        Defect("scales_ready cross-CTA arrive on CTA 0's sf_bar at CTA scope", kind='scope', ptx='8.8', control=None),
    )

    def checker_inputs(self, config):
        """The frontier's routing logits (``_logits``) and the original's zero bias; the
        operand values do not steer the kernel."""
        from tirx_harness.numsim.cases import TensorMap

        c = original
        tokens, num_ctas = config["seq_len"], config["num_ctas"]
        # The original's workspace (_allocate_kernel_state): every local expert's rows padded to BMP.
        padded_rows = ((tokens * c.TOPK + c.NUM_LOCAL * (c.BMP - 1) + c.BMP - 1) // c.BMP) * c.BMP
        max_m_tiles = (tokens + c.BMP - 1) // c.BMP + 1

        def aligned_zeros(size, dtype):
            dtype = np.dtype(dtype)
            storage = np.zeros(size * dtype.itemsize + 128, dtype=np.uint8)
            offset = (-storage.ctypes.data) % 128
            return storage[offset : offset + size * dtype.itemsize].view(dtype)

        def tensor_map(base, shape, stride_bytes, box):
            return TensorMap(base=base, global_shape=shape, global_strides=(stride_bytes,), box_shape=box,
                             element_strides=(1, 1), dtype="float8_e4m3fn", swizzle="128B").numpy()

        bias = np.zeros(c.NUM_EXPERTS, dtype=ml_dtypes.bfloat16)
        logits = _logits(config)
        ap = aligned_zeros(padded_rows * c.HIDDEN, np.uint8)
        act = aligned_zeros(padded_rows * c.INTER, np.uint8)
        w1 = aligned_zeros(c.NUM_LOCAL * 2 * c.INTER * c.HIDDEN, np.uint8)
        w2 = aligned_zeros(c.NUM_LOCAL * c.HIDDEN * c.INTER, np.uint8)
        return {
            "logits": logits,
            "bias": bias,
            "hs_scale": np.ones((c.HIDDEN // c.BK) * tokens, dtype=np.float32),
            "w1s": np.ones(c.NUM_LOCAL * (2 * c.INTER // c.BK) * c.KB1, dtype=np.float32),
            "w2s": np.ones(c.NUM_LOCAL * (c.HIDDEN // c.BK) * c.KB2, dtype=np.float32),
            "out": np.zeros(tokens * c.HIDDEN, dtype=ml_dtypes.bfloat16),
            "route_id": np.zeros(tokens * c.TOPK, dtype=np.int32),
            "route_w": np.zeros(tokens * c.TOPK, dtype=np.float32),
            "tok_cnt": np.zeros(tokens, dtype=np.int32),
            "cnt_cta": np.zeros(num_ctas * c.NUM_LOCAL, dtype=np.int32),
            "cnt_warp": np.zeros(num_ctas * c.NWARPS * c.NUM_LOCAL, dtype=np.int32),
            "sorted_token": np.zeros(padded_rows, dtype=np.int32),
            "pos_of": np.zeros(tokens * c.TOPK, dtype=np.int32),
            "sorted_w": np.zeros(padded_rows, dtype=np.float32),
            "a1p": np.zeros(padded_rows * c.A1_PACKS, dtype=np.uint32),
            "a1h": np.zeros(2 * padded_rows * c.A1_PACKS, dtype=np.uint32),
            "a2p": np.zeros(padded_rows * c.A2_PACKS * 4, dtype=np.uint8),
            "a2h": np.zeros(2 * padded_rows * c.A2_PACKS * 4, dtype=np.uint8),
            "act": act,
            "hidden": np.zeros(tokens * c.HIDDEN, dtype=np.uint8),
            "ap": ap,
            "partial": np.zeros(padded_rows * c.HIDDEN, dtype=np.uint8),
            "task_ctr": np.zeros(4, dtype=np.uint32),
            "done": np.zeros(c.NUM_LOCAL * max_m_tiles, dtype=np.uint32),
            "sync_ctr": np.zeros(4, dtype=np.uint32),
            "fin_list": np.zeros(tokens, dtype=np.int32),
            "tm_ap": tensor_map(ap, (c.HIDDEN, padded_rows), c.HIDDEN, (c.BK, c.BM)),
            "tm_w1": tensor_map(w1, (c.HIDDEN, c.NUM_LOCAL * 2 * c.INTER), c.HIDDEN, (c.BK, 128)),
            "tm_w2": tensor_map(w2, (c.INTER, c.NUM_LOCAL * c.HIDDEN), c.INTER, (c.BK, c.BNH)),
            "tm_act": tensor_map(act, (c.INTER, padded_rows), c.INTER, (c.BK, c.BM)),
            "tm_ap64": tensor_map(ap, (c.HIDDEN, padded_rows), c.HIDDEN, (c.BK, c.BM // 2)),
            "tm_act64": tensor_map(act, (c.INTER, padded_rows), c.INTER, (c.BK, c.BM // 2)),
            "tm_w1h": tensor_map(w1, (c.HIDDEN, c.NUM_LOCAL * 2 * c.INTER), c.HIDDEN, (c.BK, 64)),
            "T": tokens,
            "P": padded_rows,
            "MAXMT": max_m_tiles,
            "offset": 0,
            "rsf": 2.5,
        }

    def checker_options(self, config):
        return {}





EXAMPLE = MoeFp8()
