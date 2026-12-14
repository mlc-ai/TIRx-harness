import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
import tvm_tirx
from tests.analysis_tools.megaverify.support import (
    W,
    check,
    clean,
    cluster_rank,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.lowering import lower


def group2_cooperative_output(*, omit_correction_wait=False):
    @cuda_kernel(warps=2, grid=2, arch="sm_100a", cluster=[2, 1], preferred_cluster=[2, 1])
    def kernel():
        rank, _ = cluster_rank([2, 1])
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        source = pool.alloc((1024,), "uint32", align=1024)
        address = pool.alloc((1,), "uint32")
        copied = txl.TCGen05Bar(pool, 1)
        initialized = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((copied, 1), (initialized, 2))
        launch = mk.link()
        # A cross-CTA handoff needs cluster scope (M-scope).
        source_ready = mk.link(mk.contracts.Mbarrier, initialized, remote=0, scope="cluster")
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        with txl.if_((rank == 0) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("single-query-output", 0, scope="cluster"):
                mk.take(launch, 0, owns=W((address, 0, 128, 0, 8), ctas=(0, 2)))
        txl.cuda.cluster_sync()
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("initialize-group2-source", rank):
                mk.take(launch, 0, owns=W(source[:]))
                with txl.serial(1024) as i:
                    txl.ptx.st.shared.u32(source.ptr_to([i]), txl.uint32(0x3F800000))
                txl.ptx["fence.proxy.async.shared::cta"]()
                mk.give(source_ready, 0, at=(0, 0), owns=W(source[:]))
        base = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        done = mk.link(mk.contracts.Mbarrier, copied, cta_group=2, cta_mask=3)
        output = W((address, 0, 128, 0, 8), ctas=(0, 2))
        with txl.if_((rank == 0) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("single-query-output", 0, scope="cluster"):
                mk.take(source_ready, 0, at=(0, 0), owns=W(source[:], ctas=(0, 2)))
                txl.ptx["tcgen05.fence::after_thread_sync"]()
                descriptor = txl.SmemDescriptor()
                descriptor.init(source.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx["tcgen05.cp.cta_group::2.128x256b"](base, descriptor.desc)
                mk.give(done, 0, at=(0, 0), owns=output, completion="tcgen05")
        with txl.if_((rank == 1) & (warp == 1)), txl.then_():
            with mk.task("single-query-correction", 0, scope="cluster"):
                if not omit_correction_wait:
                    mk.take(done, 0, at=(0, 0), owns=output)
                txl.ptx["tcgen05.fence::after_thread_sync"]()
                values = txl.alloc_local((8,), "float32")
                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x8.b32"](
                    *(values[i] for i in range(8)), base + txl.uint32(32 << 16)
                )
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                for i in range(8):
                    txl.assign(values[i], values[i] * txl.float32(2.0))
                txl.ptx["tcgen05.st.sync.aligned.32x32b.x8.b32"](
                    base + txl.uint32(32 << 16), *(values[i] for i in range(8))
                )
                txl.ptx["tcgen05.wait::st.sync.aligned"]()
                # The correction's stores are fenced before the deallocating warp syncs with it (M-life).
                txl.ptx["tcgen05.fence::before_thread_sync"]()
        txl.cuda.cluster_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::2.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func


def group2(scope, monkeypatch, *, missing_wait=False):
    original = mk.task

    def select(name, item=None, **kwargs):
        if name.startswith("single-query-"):
            kwargs["scope"] = scope
        return original(name, item, **kwargs)

    monkeypatch.setattr(mk, "task", select)
    return group2_cooperative_output(omit_correction_wait=missing_wait)


@pytest.mark.parametrize("workers", [1, 2])
def test_cluster_output_has_one_owner_after_actual_group2_completion(monkeypatch, workers):
    clean(check(group2("cluster", monkeypatch), workers=workers, num_sm=2))


def test_cluster_owner_does_not_replace_actual_completion(monkeypatch):
    # The fixture grants W before the initial cluster rendezvous, so
    # deleting this wait reaches the conflicting physical accesses.
    error(
        check(group2("cluster", monkeypatch, missing_wait=True), workers=2, num_sm=2),
        r"(?i)(unordered|before take|unproved|race|permission)",
    )


def _peer_writes_the_owners_output(scope):
    """CTA 0 takes `out` in Task "shared-output" item 0; after a cluster barrier CTA 1, in the same Task and item,
    writes it. One instance at cluster scope; at CTA scope CTA 1's instance holds nothing."""

    @cuda_kernel(warps=1, grid=2, arch="sm_100a", cluster=[2])
    def kernel(out: txl.Tensor((1,), txl.i32)):
        rank = cluster_rank([2])
        launch = mk.link()
        with mk.task("shared-output", 0, scope=scope):
            with txl.if_((rank == 0) & (txl.lane_id() == 0)), txl.then_():
                mk.take(launch, 0, owns=W(out[:]))
            txl.cuda.cluster_sync()
            with txl.if_((rank == 1) & (txl.lane_id() == 0)), txl.then_():
                txl.ptx.st.global_.s32(out.ptr_to([0]), txl.int32(1))

    return kernel.func, dict(out=np.zeros(1, np.int32))


def test_a_cluster_owner_includes_the_peer():
    clean(check(*_peer_writes_the_owners_output("cluster"), workers=2, num_sm=2))


def test_default_cta_owner_does_not_implicitly_include_peer():
    error(
        check(*_peer_writes_the_owners_output("cta"), workers=2, num_sm=2),
        r"(?i)(permission|held|before take)",
    )


def test_cluster_scope_changes_no_executable_ir(monkeypatch):
    original = mk.task
    local = group2("cta", monkeypatch)
    monkeypatch.setattr(mk, "task", original)
    shared = group2("cluster", monkeypatch)
    tvm_tirx.ir.assert_structural_equal(lower(local), lower(shared), map_free_vars=True)


def test_shared_owner_does_not_serialize_writers():
    @cuda_kernel(warps=1, grid=2, arch="sm_100a", cluster=[2])
    def kernel(out: txl.Tensor((1,), txl.i32)):
        rank = cluster_rank([2])
        launch = mk.link()
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with mk.task("cooperative-racing-writes", 0, scope="cluster"):
                mk.take(launch, 0, owns=W(out[:]))
                txl.ptx.st.global_.s32(out.ptr_to([0]), rank)

    error(
        check(kernel.func, dict(out=np.zeros(1, np.int32)), workers=2, num_sm=2),
        r"(?i)(unordered|race|before take)",
    )


@pytest.mark.parametrize("scope", ["grid", None, 1])
def test_tile_scope_is_explicit_and_bounded(scope):
    with pytest.raises(ValueError, match="scope"):
        with mk.task("invalid", scope=scope):
            pass
