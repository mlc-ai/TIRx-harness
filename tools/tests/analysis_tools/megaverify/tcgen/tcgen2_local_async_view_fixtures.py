import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import cluster_rank, cuda_kernel, init_barriers
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import W


def _without_first_wait(func):
    import tvm_ffi

    from tvm_tirx import ir

    before = func.script()
    removed = []

    def delete_wait(node):
        if not removed and "try_wait" in str(node.body):
            removed.append(str(node))
            return ir.Evaluate(0)
        return node

    changed = func.with_body(tvm_ffi.structural_map(func.body, (ir.While, delete_wait)))
    assert len(removed) == 1

    def marks(f):
        found = []

        def visit(node):
            if node.op.name.startswith("tirx.mk."):
                found.append((node.op.name, str(node.attrs["mk.payload"])))
            return node

        tvm_ffi.structural_map(f.body, (ir.RegionStmt, visit))
        return found

    assert marks(func) == marks(changed)
    return changed, dict(
        before_ir=before, removed_physical_waits=removed, all_mk_markers_identical=True
    )


def group2_shared_mma(case):
    strong = True
    producer_fence = case not in ("missing_proxy", "consumer_only_proxy")

    @cuda_kernel(warps=2, grid=2, arch="sm_100a", cluster=[2, 1], preferred_cluster=[2, 1])
    def kernel():
        rank, _ = cluster_rank([2, 1])
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        a = pool.alloc((1024,), "uint32", align=1024)
        b = pool.alloc((128,), "uint32", align=1024)
        address = pool.alloc((1,), "uint32")
        ready = txl.MBarrier(pool, 1)
        completed = txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((ready, 2), (completed, 1))
        launch = mk.link()
        produced = mk.link(
            mk.contracts.Mbarrier, ready, remote=0, scope="cluster" if strong else "cta"
        )
        done = mk.link(mk.contracts.Mbarrier, completed, cta_group=2, cta_mask=3)
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        with txl.if_((rank == 0) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("mma", 0, scope="cluster"):
                mk.take(launch, 0, owns=W((address, 0, 128, 0, 32), ctas=(0, 2)))
        txl.cuda.cluster_sync()
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("producer", rank):
                mk.take(launch, 0, owns=(W(a[:]), W(b[:])))
                with txl.serial(1024) as i:
                    txl.ptx.st.shared.u32(a.ptr_to([i]), txl.uint32(0x3F803F80))
                with txl.serial(128) as i:
                    txl.ptx.st.shared.u32(b.ptr_to([i]), txl.uint32(0x3F803F80))
                if producer_fence:
                    txl.ptx["fence.proxy.async.shared::cta"]()
                mk.give(produced, 0, at=(0, 0), owns=(W(a[:]), W(b[:])))
        base = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        with txl.if_((rank == 0) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("mma", 0, scope="cluster"):
                mk.take(produced, 0, at=(0, 0), owns=(W(a[:], ctas=(0, 2)), W(b[:], ctas=(0, 2))))
                if case == "consumer_only_proxy":
                    txl.ptx["fence.proxy.async.shared::cta"]()
                if case == "ordinary_peer_read":
                    peer = txl.local_scalar("uint32")
                    value = txl.local_scalar("uint32")
                    txl.ptx["mapa.shared::cluster.u32"](
                        peer, txl.cuda.cvta_generic_to_shared(b.ptr_to([0])), txl.uint32(1)
                    )
                    txl.ptx["ld.shared::cluster.u32"](value, peer)
                txl.ptx["tcgen05.fence::after_thread_sync"]()
                da, db = txl.SmemDescriptor(), txl.SmemDescriptor()
                da.init(a.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                db.init(b.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx["tcgen05.mma.cta_group::2.kind::f16"](
                    base,
                    da.desc,
                    db.desc,
                    txl.uint32(0x10080490),
                    *(txl.uint32(0) for _ in range(8)),
                    txl.ptx.pred(False),
                )
                mk.give(done, 0, at=(0, 0), owns=(), completion="tcgen05")
            with mk.task("mma_done", 0, scope="cluster"):
                mk.take(done, 0, at=(0, 0), owns=())
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cluster_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::2.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func


def group2_extended(case):
    mapped = case in ("mapped_narrow", "mapped_cluster", "mapped_declared_cta")
    strong = case != "mapped_narrow"
    all_lanes = case in ("producer_all_lanes", "leader_join", "leader_no_join")
    leader = case in ("leader_join", "leader_no_join")
    producer_fence = case not in ("missing_proxy", "consumer_only_proxy")

    @cuda_kernel(warps=2, grid=2, arch="sm_100a", cluster=[2, 1], preferred_cluster=[2, 1])
    def kernel():
        rank, _ = cluster_rank([2, 1])
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        a = pool.alloc((1024,), "uint32", align=1024)
        b = pool.alloc((128,), "uint32", align=1024)
        address = pool.alloc((1,), "uint32")
        ready = txl.MBarrier(pool, 1)
        completed = txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((ready, 64 if all_lanes and not leader else 2), (completed, 1))
        launch = mk.link()
        produced = mk.link(
            mk.contracts.Mbarrier, ready, remote=0, scope="cluster" if strong else "cta"
        )
        done = mk.link(mk.contracts.Mbarrier, completed, cta_group=2, cta_mask=3)
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        with txl.if_((rank == 0) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("mma", 0, scope="cluster"):
                mk.take(launch, 0, owns=W((address, 0, 128, 0, 32), ctas=(0, 2)))
        txl.cuda.cluster_sync()
        with txl.if_((warp == 0) & (txl.bool(all_lanes) | (lane == 0))), txl.then_():
            with mk.task("producer", rank):
                mk.take(
                    launch,
                    0,
                    owns=(W(a[:]), W(b[:], ctas=(1 - rank, 2 - rank)) if mapped else W(b[:])),
                )
                with txl.serial(32 if all_lanes else 1024) as i:
                    txl.ptx.st.shared.u32(
                        a.ptr_to([i * 32 + lane if all_lanes else i]), txl.uint32(0x3F803F80)
                    )
                if mapped:
                    pointer = txl.local_scalar("uint32")
                    txl.ptx["mapa.shared::cluster.u32"](
                        pointer,
                        txl.cuda.cvta_generic_to_shared(b.ptr_to([0])),
                        txl.uint32(1 - rank),
                    )
                    with txl.serial(128) as i:
                        txl.ptx[
                            "st.shared::cta.u32"
                            if case == "mapped_declared_cta"
                            else "st.shared::cluster.u32"
                        ](pointer + txl.uint32(i * 4), txl.uint32(0x3F803F80))
                    txl.ptx["fence.proxy.async.shared::cluster"]()
                else:
                    with txl.serial(4 if all_lanes else 128) as i:
                        txl.ptx.st.shared.u32(
                            b.ptr_to([i * 32 + lane if all_lanes else i]), txl.uint32(0x3F803F80)
                        )
                if case == "peer_unfenced":
                    with txl.if_(rank == 0), txl.then_():
                        txl.ptx["fence.proxy.async.shared::cta"]()
                elif case == "wrong_domain":
                    with txl.if_(rank == 0), txl.then_():
                        txl.ptx["fence.proxy.async.shared::cta"]()
                    with txl.if_(rank == 1), txl.then_():
                        txl.ptx["fence.proxy.async.global"]()
                elif producer_fence:
                    txl.ptx["fence.proxy.async.shared::cta"]()
                if case == "late_write":
                    with txl.if_(rank == 1), txl.then_():
                        txl.ptx.st.shared.u32(b.ptr_to([0]), txl.uint32(0x40004000))
                if leader:
                    if case == "leader_join":
                        txl.cuda.warp_sync()
                    with txl.if_(lane == 0), txl.then_():
                        mk.give(
                            produced,
                            0,
                            at=(0, 0),
                            owns=(
                                W(a[:]),
                                W(b[:], ctas=(1 - rank, 2 - rank)) if mapped else W(b[:]),
                            ),
                        )
                else:
                    mk.give(
                        produced,
                        0,
                        at=(0, 0),
                        owns=(W(a[:]), W(b[:], ctas=(1 - rank, 2 - rank)) if mapped else W(b[:])),
                    )
        base = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        with txl.if_((rank == 0) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("mma", 0, scope="cluster"):
                mk.take(produced, 0, at=(0, 0), owns=(W(a[:], ctas=(0, 2)), W(b[:], ctas=(0, 2))))
                if case == "consumer_only_proxy":
                    txl.ptx["fence.proxy.async.shared::cta"]()
                if case == "ordinary_peer_read":
                    peer = txl.local_scalar("uint32")
                    value = txl.local_scalar("uint32")
                    txl.ptx["mapa.shared::cluster.u32"](
                        peer, txl.cuda.cvta_generic_to_shared(b.ptr_to([0])), txl.uint32(1)
                    )
                    txl.ptx["ld.shared::cluster.u32"](value, peer)
                txl.ptx["tcgen05.fence::after_thread_sync"]()
                da, db = txl.SmemDescriptor(), txl.SmemDescriptor()
                da.init(a.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                db.init(b.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx["tcgen05.mma.cta_group::2.kind::f16"](
                    base,
                    da.desc,
                    db.desc,
                    txl.uint32(0x10080490),
                    *(txl.uint32(0) for _ in range(8)),
                    txl.ptx.pred(False),
                )
                mk.give(done, 0, at=(0, 0), owns=(), completion="tcgen05")
            with mk.task("mma_done", 0, scope="cluster"):
                mk.take(done, 0, at=(0, 0), owns=())
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cluster_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::2.sync.aligned.b32"](base, txl.uint32(32))

    func = kernel.func
    mutation = None
    if case == "missing_wait":
        func, mutation = _without_first_wait(func)
    return func, mutation


def group2_lifecycle(case):
    group1 = case == "mapped_group1"
    mapped = case in ("mapped_narrow", "mapped_cluster", "mapped_declared_cta", "mapped_group1")
    strong = case != "mapped_narrow"
    all_lanes = case in ("producer_all_lanes", "leader_join", "leader_no_join")
    leader = case in ("leader_join", "leader_no_join")
    producer_fence = case not in ("missing_proxy", "consumer_only_proxy", "postarrival_fence")

    @cuda_kernel(warps=2, grid=2, arch="sm_100a", cluster=[2, 1], preferred_cluster=[2, 1])
    def kernel():
        rank, _ = cluster_rank([2, 1])
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        a = pool.alloc((1024,), "uint32", align=1024)
        b = pool.alloc((128,), "uint32", align=1024)
        address = pool.alloc((1,), "uint32")
        ready = txl.MBarrier(pool, 1)
        completed = txl.TCGen05Bar(pool, 1)
        late = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((ready, 64 if all_lanes and not leader else 2), (completed, 1), (late, 2))
        launch = mk.link()
        produced = mk.link(
            mk.contracts.Mbarrier, ready, remote=0, scope="cluster" if strong else "cta"
        )
        done = mk.link(
            mk.contracts.Mbarrier,
            completed,
            cta_group=1 if group1 else 2,
            cta_mask=1 if group1 else 3,
        )
        late_ready = mk.link(mk.contracts.Mbarrier, late, remote=0)
        with txl.if_(warp == 0), txl.then_():
            txl.ptx[
                "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"
                if group1
                else "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32"
            ](address.ptr_to([0]), txl.uint32(32))
        with txl.if_((rank == 0) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("mma", 0, scope="cluster"):
                mk.take(launch, 0, owns=W((address, 0, 128, 0, 32), ctas=(0, 2)))
        txl.cuda.cluster_sync()
        with txl.if_((warp == 0) & (txl.bool(all_lanes) | (lane == 0))), txl.then_():
            with mk.task("producer", rank):
                mk.take(
                    launch,
                    0,
                    owns=(W(a[:]), W(b[:], ctas=(1 - rank, 2 - rank)) if mapped else W(b[:])),
                )
                with txl.serial(32 if all_lanes else 1024) as i:
                    txl.ptx.st.shared.u32(
                        a.ptr_to([i * 32 + lane if all_lanes else i]), txl.uint32(0x3F803F80)
                    )
                if mapped:
                    pointer = txl.local_scalar("uint32")
                    txl.ptx["mapa.shared::cluster.u32"](
                        pointer,
                        txl.cuda.cvta_generic_to_shared(b.ptr_to([0])),
                        txl.uint32(1 - rank),
                    )
                    with txl.serial(128) as i:
                        txl.ptx[
                            "st.shared::cta.u32"
                            if case == "mapped_declared_cta"
                            else "st.shared::cluster.u32"
                        ](pointer + txl.uint32(i * 4), txl.uint32(0x3F803F80))
                    txl.ptx["fence.proxy.async.shared::cluster"]()
                else:
                    with txl.serial(4 if all_lanes else 128) as i:
                        txl.ptx.st.shared.u32(
                            b.ptr_to([i * 32 + lane if all_lanes else i]), txl.uint32(0x3F803F80)
                        )
                if case == "peer_unfenced":
                    with txl.if_(rank == 0), txl.then_():
                        txl.ptx["fence.proxy.async.shared::cta"]()
                elif case == "wrong_domain":
                    with txl.if_(rank == 0), txl.then_():
                        txl.ptx["fence.proxy.async.shared::cta"]()
                    with txl.if_(rank == 1), txl.then_():
                        txl.ptx["fence.proxy.async.global"]()
                elif producer_fence:
                    txl.ptx["fence.proxy.async.shared::cta"]()
                if case == "late_write":
                    with txl.if_(rank == 1), txl.then_():
                        txl.ptx.st.shared.u32(b.ptr_to([0]), txl.uint32(0x40004000))
                if leader:
                    if case == "leader_join":
                        txl.cuda.warp_sync()
                    with txl.if_(lane == 0), txl.then_():
                        mk.give(
                            produced,
                            0,
                            at=(0, 0),
                            owns=(
                                W(a[:]),
                                W(b[:], ctas=(1 - rank, 2 - rank)) if mapped else W(b[:]),
                            ),
                        )
                else:
                    mk.give(
                        produced,
                        0,
                        at=(0, 0),
                        owns=(W(a[:]), W(b[:], ctas=(1 - rank, 2 - rank)) if mapped else W(b[:])),
                    )
                if case == "postarrival_fence":
                    txl.ptx["fence.proxy.async.shared::cta"]()
                    mk.give(late_ready, 0, at=(0, 0), owns=())
        base = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        with txl.if_((rank == 0) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("mma", 0, scope="cluster"):
                if case == "postarrival_fence":
                    mk.take(late_ready, 0, at=(0, 0), owns=())
                mk.take(produced, 0, at=(0, 0), owns=(W(a[:], ctas=(0, 2)), W(b[:], ctas=(0, 2))))
                if case == "consumer_only_proxy":
                    txl.ptx["fence.proxy.async.shared::cta"]()
                if case == "ordinary_peer_read":
                    peer = txl.local_scalar("uint32")
                    value = txl.local_scalar("uint32")
                    txl.ptx["mapa.shared::cluster.u32"](
                        peer, txl.cuda.cvta_generic_to_shared(b.ptr_to([0])), txl.uint32(1)
                    )
                    txl.ptx["ld.shared::cluster.u32"](value, peer)
                txl.ptx["tcgen05.fence::after_thread_sync"]()
                da, db = txl.SmemDescriptor(), txl.SmemDescriptor()
                da.init(a.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                db.init(b.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx[
                    "tcgen05.mma.cta_group::1.kind::f16"
                    if group1
                    else "tcgen05.mma.cta_group::2.kind::f16"
                ](
                    base,
                    da.desc,
                    db.desc,
                    txl.uint32(0x08040490 if group1 else 0x10080490),
                    *(txl.uint32(0) for _ in range(4 if group1 else 8)),
                    txl.ptx.pred(False),
                )
                mk.give(done, 0, at=(0, 0), owns=(), completion="tcgen05")
            with mk.task("mma_done", 0, scope="cluster"):
                mk.take(done, 0, at=(0, 0), owns=())
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cluster_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx[
                "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"
                if group1
                else "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned"
            ]()
            txl.ptx[
                "tcgen05.dealloc.cta_group::1.sync.aligned.b32"
                if group1
                else "tcgen05.dealloc.cta_group::2.sync.aligned.b32"
            ](base, txl.uint32(32))

    func = kernel.func
    mutation = None
    if case == "missing_wait":
        func, mutation = _without_first_wait(func)
    return func, mutation


def group2_generation(case):
    mapped = case in ("mapped_narrow", "mapped_cluster", "mapped_declared_cta")
    strong = case != "mapped_narrow"
    all_lanes = case in ("producer_all_lanes", "leader_join", "leader_no_join")
    leader = case in ("leader_join", "leader_no_join")
    producer_fence = case not in ("missing_proxy", "consumer_only_proxy")

    @cuda_kernel(warps=2, grid=2, arch="sm_100a", cluster=[2, 1], preferred_cluster=[2, 1])
    def kernel():
        rank, _ = cluster_rank([2, 1])
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        a = pool.alloc((1024,), "uint32", align=1024)
        b = pool.alloc((128,), "uint32", align=1024)
        address = pool.alloc((1,), "uint32")
        ready = txl.MBarrier(pool, 1)
        completed = txl.TCGen05Bar(pool, 1)
        freed = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((ready, 64 if all_lanes and not leader else 2), (completed, 1), (freed, 1))
        launch = mk.link()
        produced = mk.link(
            mk.contracts.Mbarrier, ready, remote=0, scope="cluster" if strong else "cta"
        )
        done = mk.link(mk.contracts.Mbarrier, completed, cta_group=2, cta_mask=3)
        returned = mk.link(mk.contracts.Mbarrier, freed, remote=1, scope="cluster")
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        with txl.if_((rank == 0) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("mma", 0, scope="cluster"):
                mk.take(launch, 0, owns=W((address, 0, 128, 0, 32), ctas=(0, 2)))
        txl.cuda.cluster_sync()
        # The cluster join ends this generation before new writes; it cannot
        # publish the new writer epochs introduced afterward.
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("prior_generation_producer", rank):
                mk.take(launch, 0, owns=(W(a[:]), W(b[:])))
                with txl.serial(1024) as j:
                    txl.ptx.st.shared.u32(a.ptr_to([j]), txl.uint32(0x3F803F80))
                with txl.serial(128) as j:
                    txl.ptx.st.shared.u32(b.ptr_to([j]), txl.uint32(0x3F803F80))
                txl.ptx["fence.proxy.async.shared::cta"]()
                mk.give(produced, 0, at=(0, 0), owns=(W(a[:]), W(b[:])))
        with txl.if_((rank == 0) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("mma", 0, scope="cluster"):
                mk.take(produced, 0, at=(0, 0), owns=(W(a[:], ctas=(0, 2)), W(b[:], ctas=(0, 2))))
                mk.give(launch, 0, owns=(W(a[:]), W(b[:])))
                mk.give(returned, 0, at=(0, 0), owns=(W(a[:], ctas=(1, 2)), W(b[:], ctas=(1, 2))))
        txl.cuda.cluster_sync()
        with txl.if_((warp == 0) & (txl.bool(all_lanes) | (lane == 0))), txl.then_():
            with mk.task("producer", rank):
                with txl.if_(rank == 0), txl.then_():
                    mk.take(launch, 0, owns=(W(a[:]), W(b[:])))
                with txl.if_(rank == 1), txl.then_():
                    mk.take(returned, 0, at=(0, 0), owns=(W(a[:]), W(b[:])))
                with txl.serial(32 if all_lanes else 1024) as i:
                    txl.ptx.st.shared.u32(
                        a.ptr_to([i * 32 + lane if all_lanes else i]), txl.uint32(0x3F803F80)
                    )
                if mapped:
                    pointer = txl.local_scalar("uint32")
                    txl.ptx["mapa.shared::cluster.u32"](
                        pointer,
                        txl.cuda.cvta_generic_to_shared(b.ptr_to([0])),
                        txl.uint32(1 - rank),
                    )
                    with txl.serial(128) as i:
                        txl.ptx[
                            "st.shared::cta.u32"
                            if case == "mapped_declared_cta"
                            else "st.shared::cluster.u32"
                        ](pointer + txl.uint32(i * 4), txl.uint32(0x3F803F80))
                    txl.ptx["fence.proxy.async.shared::cluster"]()
                else:
                    with txl.serial(4 if all_lanes else 128) as i:
                        txl.ptx.st.shared.u32(
                            b.ptr_to([i * 32 + lane if all_lanes else i]), txl.uint32(0x3F803F80)
                        )
                if case in ("peer_unfenced", "stale_generation"):
                    with txl.if_(rank == 0), txl.then_():
                        txl.ptx["fence.proxy.async.shared::cta"]()
                elif case == "wrong_domain":
                    with txl.if_(rank == 0), txl.then_():
                        txl.ptx["fence.proxy.async.shared::cta"]()
                    with txl.if_(rank == 1), txl.then_():
                        txl.ptx["fence.proxy.async.global"]()
                elif producer_fence:
                    txl.ptx["fence.proxy.async.shared::cta"]()
                if case == "late_write":
                    with txl.if_(rank == 1), txl.then_():
                        txl.ptx.st.shared.u32(b.ptr_to([0]), txl.uint32(0x40004000))
                if leader:
                    if case == "leader_join":
                        txl.cuda.warp_sync()
                    with txl.if_(lane == 0), txl.then_():
                        mk.give(
                            produced,
                            0,
                            at=(0, 1),
                            owns=(
                                W(a[:]),
                                W(b[:], ctas=(1 - rank, 2 - rank)) if mapped else W(b[:]),
                            ),
                        )
                else:
                    mk.give(
                        produced,
                        0,
                        at=(0, 1),
                        owns=(W(a[:]), W(b[:], ctas=(1 - rank, 2 - rank)) if mapped else W(b[:])),
                    )
        base = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        with txl.if_((rank == 0) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("mma", 0, scope="cluster"):
                mk.take(produced, 0, at=(0, 1), owns=(W(a[:], ctas=(0, 2)), W(b[:], ctas=(0, 2))))
                if case == "consumer_only_proxy":
                    txl.ptx["fence.proxy.async.shared::cta"]()
                if case == "ordinary_peer_read":
                    peer = txl.local_scalar("uint32")
                    value = txl.local_scalar("uint32")
                    txl.ptx["mapa.shared::cluster.u32"](
                        peer, txl.cuda.cvta_generic_to_shared(b.ptr_to([0])), txl.uint32(1)
                    )
                    txl.ptx["ld.shared::cluster.u32"](value, peer)
                txl.ptx["tcgen05.fence::after_thread_sync"]()
                da, db = txl.SmemDescriptor(), txl.SmemDescriptor()
                da.init(a.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                db.init(b.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx["tcgen05.mma.cta_group::2.kind::f16"](
                    base,
                    da.desc,
                    db.desc,
                    txl.uint32(0x10080490),
                    *(txl.uint32(0) for _ in range(8)),
                    txl.ptx.pred(False),
                )
                mk.give(done, 0, at=(0, 0), owns=(), completion="tcgen05")
            with mk.task("mma_done", 0, scope="cluster"):
                mk.take(done, 0, at=(0, 0), owns=())
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cluster_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::2.sync.aligned.b32"](base, txl.uint32(32))

    func = kernel.func
    mutation = None
    if case == "missing_wait":
        func, mutation = _without_first_wait(func)
    return func, mutation


def group2_receiver(case):
    joined = case == "receiver_join"

    @cuda_kernel(warps=2, grid=2, arch="sm_100a", cluster=[2, 1], preferred_cluster=[2, 1])
    def kernel():
        rank, _ = cluster_rank([2, 1])
        warp, lane = (txl.warp_id(), txl.lane_id())
        pool = txl.smem_pool()
        a = pool.alloc((1024,), "uint32", align=1024)
        b = pool.alloc((128,), "uint32", align=1024)
        address = pool.alloc((1,), "uint32")
        ready = txl.MBarrier(pool, 1)
        completed = txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((ready, 1), (completed, 1))
        launch = mk.link()
        produced = mk.link(mk.contracts.Mbarrier, ready, remote=0, scope="cluster")
        done = mk.link(mk.contracts.Mbarrier, completed, cta_group=2, cta_mask=3)
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        with txl.if_((rank == 0) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("mma", 0, scope="cluster"):
                mk.take(
                    launch, 0, owns=(W(a[:]), W(b[:]), W((address, 0, 128, 0, 32), ctas=(0, 2)))
                )
                with txl.serial(1024) as i:
                    txl.ptx.st.shared.u32(a.ptr_to([i]), txl.uint32(1065369472))
                with txl.serial(128) as i:
                    txl.ptx.st.shared.u32(b.ptr_to([i]), txl.uint32(1065369472))
                txl.ptx["fence.proxy.async.shared::cta"]()
        txl.cuda.cluster_sync()
        with txl.if_((rank == 1) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("producer", rank):
                mk.take(launch, 0, owns=(W(a[:]), W(b[:])))
                with txl.serial(1024) as i:
                    txl.ptx.st.shared.u32(a.ptr_to([i]), txl.uint32(1065369472))
                with txl.serial(128) as i:
                    txl.ptx.st.shared.u32(b.ptr_to([i]), txl.uint32(1065369472))
                txl.ptx["fence.proxy.async.shared::cta"]()
                mk.give(produced, 0, at=(0, 0), owns=(W(a[:]), W(b[:])))
        base = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        with txl.if_((rank == 0) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("mma", 0, scope="cluster"):
                mk.take(produced, 0, at=(0, 0), owns=(W(a[:], ctas=(1, 2)), W(b[:], ctas=(1, 2))))
        if joined:
            with txl.if_((rank == 0) & (warp == 0)), txl.then_():
                with mk.task("mma", 0, scope="cluster"):
                    txl.cuda.warp_sync()
        with txl.if_((rank == 0) & (warp == 0) & (lane == 1)), txl.then_():
            with mk.task("mma", 0, scope="cluster"):
                txl.ptx["tcgen05.fence::after_thread_sync"]()
                da, db = (txl.SmemDescriptor(), txl.SmemDescriptor())
                da.init(a.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                db.init(b.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx["tcgen05.mma.cta_group::2.kind::f16"](
                    base,
                    da.desc,
                    db.desc,
                    txl.uint32(0x10080490),
                    *(txl.uint32(0) for _ in range(8)),
                    txl.ptx.pred(False),
                )
                mk.give(done, 0, at=(0, 0), owns=(), completion="tcgen05")
            with mk.task("mma_done", 0, scope="cluster"):
                mk.take(done, 0, at=(0, 0), owns=())
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cluster_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::2.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func
