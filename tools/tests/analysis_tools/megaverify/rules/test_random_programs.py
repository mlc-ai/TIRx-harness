"""Class 1 on random programs: each is correct by a protocol, then optionally broken by one mutation; its verdict
must be the same in every delivery order of test_delivery_order. `PROGRAMS[name](seed)` returns (func, inputs, check
options). `test_counterexamples` keeps the programs whose verdict once depended on the order (each names the fault it
caught); `test_random_programs` checks 16 seeds per family. They are regression tests: since the class-1 changes of
Nov 27 they catch nothing the scenarios do not, and the order dependences found since were in constructs the
families do not generate (a target give after its completion, CTA pairs, joint gives); the corpus in several
orders is the check of class 1 on real kernels.

- links: slots handed between Task instances (single warps or joint) phase by phase, through Launcher round trips
  or Mbarrier, Counter or NamedBarrier links, by 1-4 lanes per warp.
- ring: a ring of shared stages between producers (bulk load, or stores and a proxy fence) and readers, one of
  which bulk-stores each item and waits for its source read.
- cluster: a global ring between the two CTAs of a cluster, on remote Mbarrier links.
- tmem_pair: lane-quarter pairs of warps through joint Launcher round trips of a TMEM block.
- async_inside: one instance holding everything; raw barriers order asynchronous writes (cp.async, bulk, tcgen05.cp)
  and their readers.
"""

import random

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.rules.test_delivery_order import ORDERS
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    check,
    cluster_rank,
    cuda_kernel,
    init_barriers,
)
from tirx_harness import megaverify as mk


def _spin(cycles):
    if cycles:
        spin = txl.local_scalar("int32", init=0)
        with txl.serial(cycles, unroll=False):
            txl.assign(spin, spin + 1)


def _member(warp, warps):
    cond = warp == warps[0]
    for w in warps[1:]:
        cond = cond | (warp == w)
    return cond


def _delays(rng, keys, p=0.25):
    return {k: rng.choice([64, 256, 1024]) for k in keys if rng.random() < p}


def links(seed):
    rng = random.Random(seed)
    warps, slots, nphases = rng.randint(2, 4), rng.randint(1, 3), rng.randint(2, 4)
    lanes, own = rng.choice([1, 1, 2, 4]), rng.random() < 0.5
    phases = []
    for _ in range(nphases):
        order = list(range(warps))
        rng.shuffle(order)
        instances, i = [], 0
        while i < warps:
            k = rng.choice([1, 1, 2]) if warps - i >= 2 else 1
            instances.append(tuple(sorted(order[i : i + k])))
            i += k
        phases.append({"instances": instances, "slots": {}})
    for s in range(slots):
        for ph in phases:
            kind = rng.choice(["W", "R", "R"])
            owners = rng.sample(
                range(len(ph["instances"])),
                1 if kind == "W" else rng.randint(1, len(ph["instances"])),
            )
            ph["slots"][s] = {"kind": kind, "owners": owners}
    for s in range(slots):
        for p, ph in enumerate(phases):
            plan = ph["slots"][s]
            plan.setdefault("source", "root")
            if p + 1 < nphases:
                nxt = phases[p + 1]["slots"][s]
                mine = [set(ph["instances"][o]) for o in plan["owners"]]
                after = set().union(*(phases[p + 1]["instances"][o] for o in nxt["owners"]))
                # Same-thread reuse: an R retake needs a return of each of its threads; W needs every return.
                allowed = (
                    after <= set.intersection(*mine)
                    if nxt["kind"] == "W"
                    else after <= set().union(*mine)
                )
                plan["sink"] = "launcher" if allowed and rng.random() < 0.6 else "link"
                nxt["source"] = plan["sink"]
            else:
                plan["sink"] = rng.choice(["launcher", "none"])
            inst = ph["instances"][plan["owners"][0]]
            plan["access"] = (
                {rng.choice(inst): "w"}
                if plan["kind"] == "W"
                else {
                    w: "r" for o in plan["owners"] for w in ph["instances"][o] if rng.random() < 0.8
                }
            )
    delays = _delays(
        rng,
        [(p, w, when) for p in range(nphases) for w in range(warps) for when in ("take", "give")],
    )
    mutation = None
    if rng.random() < 0.35:
        p, s = rng.randrange(nphases), rng.randrange(slots)
        plan = phases[p]["slots"][s]
        w = rng.choice(phases[p]["instances"][plan["owners"][0]])
        mutation = rng.choice(
            [
                ("drop_take", p, s, w),
                ("drop_sync", p, plan["owners"][0]),
                ("write", p, s, w),
                ("access_after_give", p, s, w),
            ]
        )
    # Each link's kind: NamedBarrier only between disjoint warps, for whole-slot pieces.
    kinds, named = {}, {}
    for p, ph in enumerate(phases[:-1]):
        for s, plan in ph["slots"].items():
            if plan["sink"] != "link":
                continue
            givers = {w for o in plan["owners"] for w in ph["instances"][o]}
            takers = {
                w
                for o in phases[p + 1]["slots"][s]["owners"]
                for w in phases[p + 1]["instances"][o]
            }
            if not (givers & takers or own or len(named) >= 8) and rng.random() < 0.5:
                named[(p, s)] = (8 + len(named), len(givers) + len(takers))
                kinds[(p, s)] = "named"
            else:
                kinds[(p, s)] = rng.choice(["mbar", "counter"])
            plan["givers"] = len(givers) * lanes
    keys = sorted(kinds)

    @cuda_kernel(warps=warps, grid=1)
    def kernel(words: txl.Tensor((max(len(keys), 1),), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((slots * lanes,), txl.i32)
        bars = {key: txl.MBarrier(pool, 1) for key in keys if kinds[key] == "mbar"}
        pool.commit()
        if bars:
            init_barriers(*((bars[key], phases[key[0]]["slots"][key[1]]["givers"]) for key in bars))
        launch = mk.link()
        counter = mk.link(mk.contracts.Counter, words)
        for i, key in enumerate(keys):
            if kinds[key] == "counter":
                mk.give(counter, -1 - i, at=(i, 0), owns=(), completion="init")
        mbar = {key: mk.link(mk.contracts.Mbarrier, bars[key]) for key in bars}
        nb = {
            key: mk.link(mk.contracts.NamedBarrier, count=32 * n) for key, (_, n) in named.items()
        }
        joint_ids = {}
        for p, ph in enumerate(phases):
            for i, inst in enumerate(ph["instances"]):
                if len(inst) > 1:
                    joint_ids[(p, i)] = 1 + len(joint_ids) % 7

        def piece(s, kind, whole=False):
            span = (
                data[s * lanes : (s + 1) * lanes]
                if whole or not own
                else data[s * lanes + lane : s * lanes + lane + 1]
            )
            return (W if kind == "W" else R)(span)

        def delay(p, inst, when):
            for w in inst:
                if (p, w, when) in delays:
                    with txl.if_((warp == w) & (lane == 0)), txl.then_():
                        _spin(delays[(p, w, when)])

        for p, ph in enumerate(phases):
            for i, inst in enumerate(ph["instances"]):
                owned = [s for s, plan in ph["slots"].items() if i in plan["owners"]]
                if not owned:
                    continue
                with txl.if_(_member(warp, inst)), txl.then_(), mk.task(f"p{p}", i):
                    delay(p, inst, "take")
                    for s in owned:  # NamedBarrier takes: every lane's bar.sync
                        plan, key = ph["slots"][s], (p - 1, s)
                        if plan["source"] == "link" and kinds[key] == "named":
                            mk.take(
                                nb[key],
                                0,
                                at=(named[key][0],),
                                owns=piece(s, plan["kind"], whole=True),
                            )
                    with txl.if_(lane < lanes), txl.then_():
                        for s in owned:
                            plan, key = ph["slots"][s], (p - 1, s)
                            dropped = [
                                m[3] for m in [mutation] if m and m[:3] == ("drop_take", p, s)
                            ]
                            takers = [w for w in inst if w not in dropped]
                            if not takers:
                                continue
                            with txl.if_(_member(warp, takers)), txl.then_():
                                if plan["source"] in ("root", "launcher"):
                                    mk.take(launch, 2 * p, owns=piece(s, plan["kind"]))
                                elif kinds[key] == "counter":
                                    mk.take(
                                        counter,
                                        keys.index(key),
                                        at=(keys.index(key), phases[p - 1]["slots"][s]["givers"]),
                                        owns=piece(s, plan["kind"]),
                                    )
                                elif kinds[key] == "mbar":
                                    mk.take(mbar[key], 0, at=(0, 0), owns=piece(s, plan["kind"]))
                        for s in owned:
                            plan = ph["slots"][s]
                            for w in inst:
                                how = (
                                    "w" if mutation == ("write", p, s, w) else plan["access"].get(w)
                                )
                                if how:
                                    with txl.if_(warp == w), txl.then_():
                                        if how == "w":
                                            txl.ptx.st.shared.s32(
                                                data.ptr_to([s * lanes + lane]), txl.int32(p + 1)
                                            )
                                        else:
                                            value = txl.local_scalar(txl.i32)
                                            txl.ptx.ld.shared.s32(
                                                value, data.ptr_to([s * lanes + lane])
                                            )
                    if mutation != ("drop_sync", p, i):
                        if len(inst) > 1:
                            txl.ptx.barrier.sync(
                                txl.uint32(joint_ids[(p, i)]), txl.uint32(32 * len(inst))
                            )
                        elif not own and lanes > 1:
                            txl.cuda.warp_sync()  # one share for the warp's lanes (C4)
                    delay(p, inst, "give")
                    with txl.if_(lane < lanes), txl.then_():
                        for s in owned:
                            plan, key = ph["slots"][s], (p, s)
                            if plan["sink"] == "launcher":
                                mk.give(launch, 2 * p + 1, owns=piece(s, plan["kind"]))
                            elif plan["sink"] == "link" and kinds[key] == "counter":
                                mk.give(
                                    counter,
                                    keys.index(key),
                                    at=(keys.index(key), plan["givers"]),
                                    owns=piece(s, plan["kind"]),
                                )
                            elif plan["sink"] == "link" and kinds[key] == "mbar":
                                mk.give(mbar[key], 0, at=(0,), owns=piece(s, plan["kind"]))
                            for w in inst:
                                if mutation == ("access_after_give", p, s, w):
                                    with txl.if_(warp == w), txl.then_():
                                        txl.ptx.st.shared.s32(
                                            data.ptr_to([s * lanes + lane]), txl.int32(9)
                                        )
                    for s in owned:  # NamedBarrier gives: every lane's bar.arrive
                        plan, key = ph["slots"][s], (p, s)
                        if plan["sink"] == "link" and kinds[key] == "named":
                            mk.give(
                                nb[key],
                                0,
                                at=(named[key][0],),
                                owns=piece(s, plan["kind"], whole=True),
                            )

    return kernel.func, {"words": np.zeros(max(len(keys), 1), np.uint32)}, {}


def ring(seed):
    rng = random.Random(seed)
    P, C, N = rng.randint(1, 2), rng.randint(1, 3), rng.randint(2, 6)
    S = P * rng.randint(
        1, 3 // P + 1
    )  # one producer per stage: it waits the stage's generations in turn
    bulk, joint, drain = rng.random() < 0.5, rng.random() < 0.4, rng.random() < 0.8
    storer = [rng.randrange(C) if rng.random() < 0.6 else None for _ in range(N)]
    delays = _delays(rng, [(w, e) for w in range(P + C) for e in range(N)], 0.3)
    mutation = None
    if rng.random() < 0.35:
        e = rng.randrange(N)
        mutation = rng.choice(
            [
                ("no_full_wait", e, rng.randrange(C)),
                ("no_read_wait", e),
                ("no_empty_wait", e),
                ("no_proxy_fence", e),
                ("read_after_give", e, rng.randrange(C)),
            ]
        )
    words = 8

    @cuda_kernel(warps=P + C, grid=1, arch="sm_100a")
    def kernel(src: txl.Tensor((N * words,), txl.i32), out: txl.Tensor((N * words,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((S, words), txl.i32, align=128)
        full, empty = txl.MBarrier(pool, S), txl.MBarrier(pool, S)
        pool.commit()
        init_barriers((full, 1), (empty, C))
        launch = mk.link()
        full_l, empty_l = (
            mk.link(mk.contracts.Mbarrier, full),
            mk.link(mk.contracts.Mbarrier, empty),
        )
        stored = mk.link(mk.contracts.BulkGroup)

        def stage(s):
            return data[s : s + 1, :]

        def source(e):
            return src[e * words : (e + 1) * words]

        for p in range(P):
            with txl.if_((warp == p) & (lane == 0)), txl.then_():
                for e in range(p, N, P):
                    s, ph = e % S, (e // S) % 2
                    _spin(delays.get((p, e)))
                    with mk.task("load", e):
                        if e < S or mutation == ("no_empty_wait", e):
                            mk.take(launch, 10 + e, owns=W(stage(s)))
                        else:
                            mk.take(empty_l, e - S, at=(s, (e // S - 1) % 2), owns=W(stage(s)))
                            if bulk and mutation != ("no_proxy_fence", e):
                                txl.ptx.fence.proxy.async_.shared__cta()  # the readers' generic reads first
                        mk.take(launch, 100 + e, owns=R(source(e)))
                        if bulk:
                            txl.ptx[
                                "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
                            ](
                                data.ptr_to([s, 0]),
                                src.ptr_to([e * words]),
                                txl.uint32(4 * words),
                                full.ptr_to([s]),
                            )
                            mk.give(
                                full_l,
                                e,
                                at=(s, ph),
                                owns=(W(stage(s)), R(source(e))),
                                completion="target",
                                tx=4 * words,
                            )
                        else:
                            for j in range(words):
                                txl.ptx.st.shared.s32(data.ptr_to([s, j]), txl.int32(e))
                            if mutation != ("no_proxy_fence", e):
                                txl.ptx.fence.proxy.async_.shared__cta()
                            mk.give(launch, 200 + e, owns=R(source(e)))
                            mk.give(full_l, e, at=(s, ph), owns=W(stage(s)))
        for c in range(C):
            with txl.if_((warp == P + c) & (lane == 0)), txl.then_():
                for e in range(N):
                    s, ph = e % S, (e // S) % 2
                    _spin(delays.get((P + c, e)))
                    with mk.task("use", e if joint else (e, c)):
                        if mutation != ("no_full_wait", e, c):
                            mk.take(full_l, e, at=(s, ph), owns=R(stage(s)))
                        value = txl.local_scalar(txl.i32)
                        txl.ptx.ld.shared.s32(value, data.ptr_to([s, 0]))
                        if storer[e] == c:
                            mk.take(launch, 300 + e, owns=W(out[e * words : (e + 1) * words]))
                            txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                                out.ptr_to([e * words]), data.ptr_to([s, 0]), txl.uint32(4 * words)
                            )
                            mk.give(
                                stored, 0, owns=(R(stage(s)), W(out[e * words : (e + 1) * words]))
                            )
                            if mutation != ("no_read_wait", e):
                                mk.take(stored, 0, at=(0, "read"), owns=R(stage(s)))
                        mk.give(empty_l, e, at=(s, ph), owns=R(stage(s)))
                        if mutation == ("read_after_give", e, c):
                            txl.ptx.ld.shared.s32(value, data.ptr_to([s, 1]))
                mine = [e for e in range(N) if storer[e] == c]
                if drain and mine:
                    with mk.task("drain", c):
                        outs = tuple(W(out[e * words : (e + 1) * words]) for e in mine)
                        mk.take(stored, 0, at=(0,), owns=outs)
                        mk.give(launch, 999, owns=outs)

    return (
        kernel.func,
        {"src": np.arange(N * words, dtype=np.int32), "out": np.zeros(N * words, np.int32)},
        {},
    )


def cluster(seed):
    rng = random.Random(seed)
    P, C, N = rng.randint(1, 2), rng.randint(1, 3), rng.randint(2, 6)
    S, joint = P * rng.randint(1, 3 // P + 1), rng.random() < 0.4
    delays = _delays(
        rng, [(c, w, e) for c in range(2) for w in range(max(P, C)) for e in range(N)], 0.3
    )
    mutation = None
    if rng.random() < 0.4:
        e = rng.randrange(N)
        mutation = rng.choice(
            [
                ("no_full_wait", e, rng.randrange(C)),
                ("no_empty_wait", e),
                ("read_after_give", e, rng.randrange(C)),
                ("cta_scope",),
                ("no_final_barrier",),
                ("no_init_fence",),
            ]
        )
    scope = "cta" if mutation == ("cta_scope",) else "cluster"
    words = 8

    def kernel(ring: txl.Tensor((S * words,), txl.i32)):
        cbx, _ = cluster_rank([2, 1])
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        full, empty = txl.MBarrier(pool, S), txl.MBarrier(pool, S)
        pool.commit()
        full.init(1)
        empty.init(C)
        with txl.if_(txl.cuda.thread_rank() == 0), txl.then_():
            if mutation != ("no_init_fence",):
                txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx["barrier.cluster.arrive.relaxed.aligned"]()
        txl.ptx["barrier.cluster.wait.acquire.aligned"]()
        launch = mk.link()
        full_l = mk.link(mk.contracts.Mbarrier, full, remote=1, scope=scope)
        empty_l = mk.link(mk.contracts.Mbarrier, empty, remote=0, scope=scope)

        def stage(s):
            return ring[s * words : (s + 1) * words]

        with txl.if_(cbx == 0), txl.then_():
            for p in range(P):
                with txl.if_((warp == p) & (lane == 0)), txl.then_():
                    for e in range(p, N, P):
                        s, ph = e % S, (e // S) % 2
                        _spin(delays.get((0, p, e)))
                        with mk.task("load", e):
                            if e < S or mutation == ("no_empty_wait", e):
                                mk.take(launch, 10 + e, owns=W(stage(s)))
                            else:
                                mk.take(empty_l, e - S, at=(s, (e // S - 1) % 2), owns=W(stage(s)))
                            for j in range(words):
                                txl.ptx.st.global_.s32(ring.ptr_to([s * words + j]), txl.int32(e))
                            mk.give(full_l, e, at=(s, ph), owns=W(stage(s)))
        with txl.if_(cbx == 1), txl.then_():
            for c in range(C):
                with txl.if_((warp == c) & (lane == 0)), txl.then_():
                    for e in range(N):
                        s, ph = e % S, (e // S) % 2
                        _spin(delays.get((1, c, e)))
                        with mk.task("use", e if joint else (e, c)):
                            if mutation != ("no_full_wait", e, c):
                                mk.take(full_l, e, at=(s, ph), owns=R(stage(s)))
                            value = txl.local_scalar(txl.i32)
                            txl.ptx.ld.global_.s32(value, ring.ptr_to([s * words]))
                            mk.give(empty_l, e, at=(s, ph), owns=R(stage(s)))
                            if mutation == ("read_after_give", e, c):
                                txl.ptx.ld.global_.s32(value, ring.ptr_to([s * words + 1]))
        if mutation != ("no_final_barrier",):
            txl.ptx["barrier.cluster.arrive.release.aligned"]()
            txl.ptx["barrier.cluster.wait.acquire.aligned"]()

    func = cuda_kernel(
        warps=max(P, C),
        arch="sm_100a",
        grid=2,
        check_ir=False,
        cluster=[2, 1],
        preferred_cluster=[2, 1],
    )(kernel).func
    return func, {"ring": np.zeros(S * words, np.int32)}, {}


def tmem_pair(seed):
    rng = random.Random(seed)
    Q, rounds = rng.choice([1, 2]), rng.randint(1, 4)
    storer = [[rng.choice([0, 1]) for _ in range(rounds)] for _ in range(Q)]
    loader = [[rng.choice([0, 1]) for _ in range(rounds)] for _ in range(Q)]
    half = [[rng.random() < 0.08 for _ in range(rounds)] for _ in range(Q)]
    one_instance = rng.random() < 0.5
    delays = _delays(
        rng,
        [
            (w, r, when)
            for w in range(8)
            for r in range(rounds)
            for when in ("take", "give", "retake")
        ],
        0.2,
    )
    mutation = None
    if rng.random() < 0.4:
        mutation = (
            rng.choice(["no_wait_st", "no_wait_ld", "no_fence_before", "no_fence_after"]),
            rng.randrange(Q),
            rng.randrange(rounds),
        )

    @cuda_kernel(warps=4 + Q, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        address = pool.alloc((1,), txl.u32)
        pool.commit()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        txl.ptx.tcgen05.fence__after_thread_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        launcher = mk.link()

        def delay(pair, r, when):
            for w in pair:
                if (w, r, when) in delays:
                    with txl.if_((warp == w) & (lane == 0)), txl.then_():
                        _spin(delays[(w, r, when)])

        for q in range(Q):
            pair, block = (q, 4 + q), W((address, 32 * q, 32 * q + 32, 0, 32))
            tm = base + txl.uint32(32 * q * 65536)

            def pair_sync(r):
                if mutation != ("no_fence_before", q, r):
                    txl.ptx.tcgen05.fence__before_thread_sync()
                txl.ptx.barrier.sync(txl.uint32(1 + q), txl.uint32(64))
                if mutation != ("no_fence_after", q, r):
                    txl.ptx.tcgen05.fence__after_thread_sync()

            with txl.if_(_member(warp, pair)), txl.then_():
                for r in range(rounds):
                    with mk.task("pair", q) if one_instance else mk.task("pair", (q, r)):
                        delay(pair, r, "take")
                        mk.take(launcher, 4 * r, owns=block)
                        st = pair[storer[q][r]]
                        with txl.if_(warp == st), txl.then_():
                            txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                                tm, *(txl.uint32(r) for _ in range(32))
                            )
                            if mutation != ("no_wait_st", q, r):
                                txl.ptx["tcgen05.wait::st.sync.aligned"]()
                        pair_sync(r)
                        delay(pair, r, "give")
                        if half[q][r]:  # the other warp names only the first 16 columns
                            other = pair[1 - storer[q][r]]
                            mk.give(
                                launcher,
                                4 * r + 1,
                                owns=W(
                                    (
                                        address,
                                        32 * q,
                                        32 * q + 32,
                                        0,
                                        txl.Select(warp == other, 16, 32),
                                    )
                                ),
                            )
                        else:
                            mk.give(launcher, 4 * r + 1, owns=block)
                        delay(pair, r, "retake")
                        mk.take(launcher, 4 * r + 2, owns=block)
                        ld = pair[loader[q][r]]
                        with txl.if_(warp == ld), txl.then_():
                            values = txl.alloc_local((32,), txl.u32)
                            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                                *(values[i] for i in range(32)), tm
                            )
                            if mutation != ("no_wait_ld", q, r):
                                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                            if ld == st:
                                txl.ptx["tcgen05.wait::st.sync.aligned"]()
                        pair_sync(r)
                        mk.give(launcher, 4 * r + 3, owns=block)
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx.tcgen05.fence__after_thread_sync()
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func, {}, {}


def async_inside(seed):
    rng = random.Random(seed)
    kind, S, N, C = (
        rng.choice(["cpasync", "bulk", "tcgen"]),
        rng.randint(1, 3),
        rng.randint(2, 5),
        rng.randint(1, 2),
    )
    delays = _delays(
        rng, [(w, e, when) for w in range(3) for e in range(N) for when in ("a", "b")], 0.2
    )
    mutation = None
    if rng.random() < 0.5:
        e = rng.randrange(N)
        mutation = rng.choice(
            [
                ("read_next", e, rng.randrange(C)),
                ("read_next", e, 0),
                ("no_full_wait", e, rng.randrange(C)),
                ("no_empty_wait", e),
            ]
        )
    tcgen, words = kind == "tcgen", 4

    @cuda_kernel(warps=1 + C, grid=1, arch="sm_100a")
    def kernel(src: txl.Tensor((N * words,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        source = pool.alloc((1024,), txl.u32, align=1024)
        stage = pool.alloc((S * words,), txl.u32, align=16)
        address = pool.alloc((1,), txl.u32)
        full = txl.TCGen05Bar(pool, S) if tcgen else txl.MBarrier(pool, S)
        empty = txl.MBarrier(pool, S)
        pool.commit()
        init_barriers((full, 1), (empty, C))
        if tcgen:
            with txl.if_(warp == 0), txl.then_():
                txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                    address.ptr_to([0]), txl.uint32(32)
                )
            txl.ptx.tcgen05.fence__before_thread_sync()
            txl.cuda.cta_sync()
            txl.ptx.tcgen05.fence__after_thread_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        launch = mk.link()
        held = (W((address, 0, 128, 0, 32)), R(source[:])) if tcgen else (W(stage[:]), R(src[:]))

        def delay(w, e, when):
            if (w, e, when) in delays:
                with txl.if_(lane == 0), txl.then_():
                    _spin(delays[(w, e, when)])

        def read(s, w):
            if tcgen:
                values = txl.alloc_local((8,), txl.u32)
                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x8.b32"](
                    *(values[i] for i in range(8)), base + txl.uint32(32 * (w % 4) * 65536 + 8 * s)
                )
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
            else:
                with txl.if_(lane == 0), txl.then_():
                    value = txl.local_scalar(txl.u32)
                    txl.ptx.ld.shared.u32(value, stage.ptr_to([s * words]))

        with mk.task("all"):
            with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                mk.take(launch, 0, owns=held)
            txl.cuda.cta_sync()  # every warp after the take (C1)
            with txl.if_(warp == 0), txl.then_():
                if tcgen:
                    descriptor = txl.SmemDescriptor()
                    descriptor.init(source.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                with txl.if_(lane == 0), txl.then_():
                    for e in range(N):
                        s = e % S
                        delay(0, e, "a")
                        if e >= S and mutation != ("no_empty_wait", e):
                            empty.wait(s, (e // S - 1) % 2)
                            if tcgen:
                                txl.ptx.tcgen05.fence__after_thread_sync()
                            if kind == "bulk":
                                txl.ptx.fence.proxy.async_.shared__cta()  # the readers' generic reads first
                        if kind == "cpasync":
                            txl.ptx["cp.async.cg.shared.global"](
                                stage.ptr_to([s * words]), src.ptr_to([e * words]), 16, 16
                            )
                            txl.ptx["cp.async.mbarrier.arrive.noinc.shared::cta.b64"](
                                full.ptr_to([s])
                            )
                        elif kind == "bulk":
                            txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                                full.ptr_to([s]), txl.uint32(4 * words)
                            )
                            txl.ptx[
                                "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
                            ](
                                stage.ptr_to([s * words]),
                                src.ptr_to([e * words]),
                                txl.uint32(4 * words),
                                full.ptr_to([s]),
                            )
                        else:
                            txl.ptx["tcgen05.cp.cta_group::1.128x256b"](
                                base + txl.uint32(8 * s), descriptor.desc
                            )
                            full.arrive(s)
                        delay(0, e, "b")
            for c in range(C):
                with txl.if_(warp == 1 + c), txl.then_():
                    for e in range(N):
                        s, ph = e % S, (e // S) % 2
                        delay(1 + c, e, "a")
                        if mutation != ("no_full_wait", e, c):
                            full.wait(s, ph)
                        if tcgen:
                            txl.ptx.tcgen05.fence__after_thread_sync()
                        read(s, 1 + c)
                        if mutation == ("read_next", e, c):
                            read((s + 1) % S, 1 + c)
                        if tcgen:
                            txl.ptx.tcgen05.fence__before_thread_sync()
                        delay(1 + c, e, "b")
                        with txl.if_(lane == 0), txl.then_():
                            empty.arrive(s)
            if tcgen:
                txl.ptx.tcgen05.fence__before_thread_sync()
            txl.cuda.cta_sync()
            if tcgen:
                txl.ptx.tcgen05.fence__after_thread_sync()
            with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                if kind == "cpasync":
                    txl.ptx.cp.async_.wait_all()
                mk.give(launch, 1, owns=held)
        if tcgen:
            txl.ptx.tcgen05.fence__before_thread_sync()
            txl.cuda.cta_sync()
            with txl.if_(warp == 0), txl.then_():
                txl.ptx.tcgen05.fence__after_thread_sync()
                txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
                txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func, {"src": np.arange(N * words, dtype=np.uint32)}, {}


PROGRAMS = {
    "links": links,
    "ring": ring,
    "cluster": cluster,
    "tmem_pair": tmem_pair,
    "async_inside": async_inside,
}


# (family, seed, orders beyond ORDERS that exposed it, what the order-dependent verdict was).
COUNTEREXAMPLES = [
    ("links", 14, (), "a later participant's own returns were not absorbed; main too"),
    (
        "links",
        40,
        (),
        "a later participant's own returns were not absorbed (first_supplied skipped it)",
    ),
    ("links", 21, (), "main, before the class-1 changes"),
    ("ring", 4, (), "main, before the class-1 changes"),
    ("ring", 20, (), "main, before the class-1 changes"),
    ("cluster", 6, ("random:10",), "main, before the class-1 changes"),
    (
        "tmem_pair",
        5,
        (),
        "a later participant's W retake checked against returns of part of its bytes",
    ),
    (
        "tmem_pair",
        9,
        (),
        "a later participant's W retake checked against returns of part of its bytes",
    ),
    (
        "async_inside",
        21,
        (),
        "a completion published later work an earlier-delivered completion completed (I1)",
    ),
    (
        "async_inside",
        34,
        (),
        "a completion published later work an earlier-delivered completion completed (I1)",
    ),
]


def _assert_one_verdict(family, seed, monkeypatch, orders=ORDERS):
    func, inputs, options = PROGRAMS[family](seed)
    verdicts = {}
    for order in orders:
        monkeypatch.setenv("MK_EFFECT_PERMUTE", order)
        report = check(func, inputs, **options).to_dict()
        verdicts[order] = (
            "warning" if report["verdict"] == "clean" and report["warnings"] else report["verdict"]
        )
    assert len(set(verdicts.values())) == 1, verdicts


@pytest.mark.parametrize(
    "family, seed, extra",
    [(f, s, e) for f, s, e, _ in COUNTEREXAMPLES],
    ids=[f"{f}-{s}" for f, s, _, _ in COUNTEREXAMPLES],
)
def test_counterexamples(family, seed, extra, monkeypatch):
    _assert_one_verdict(family, seed, monkeypatch, ORDERS + extra)


@pytest.mark.parametrize("seed", range(16))
@pytest.mark.parametrize("family", sorted(PROGRAMS))
def test_random_programs(family, seed, monkeypatch):
    _assert_one_verdict(family, seed, monkeypatch)
