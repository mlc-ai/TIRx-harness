"""A single leader barrier completes the issued group-two work on both CTAs."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    W,
    clean,
    cluster_rank,
    cuda_kernel,
    init_barriers,
)
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check


def kernel_case(*, group=2, mask=None, commit_group=None, skip_wait=False, wrong_phase=False):
    @cuda_kernel(warps=2, grid=2, arch="sm_100a", cluster=[2], preferred_cluster=[2])
    def kernel(out: txl.Tensor((1,), txl.u32)):
        rank = cluster_rank([2])
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1024,), txl.u32, align=1024)
        base = pool.alloc((1,), txl.u32)
        bar = txl.TCGen05Bar(pool, 1)
        ready = txl.MBarrier(pool, 1)
        finished_bar = txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((bar, 1), (ready, 2), (finished_bar, 1))
        launch = mk.link()
        initialized = mk.link(mk.contracts.Mbarrier, ready, remote=0, scope="cluster")
        with txl.if_(warp == 0), txl.then_():
            txl.ptx[f"tcgen05.alloc.cta_group::{group}.sync.aligned.shared::cta.b32"](
                base.ptr_to([0]), txl.uint32(32)
            )
            txl.ptx[f"tcgen05.relinquish_alloc_permit.cta_group::{group}.sync.aligned"]()
        txl.cuda.cluster_sync()
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("initialize", rank):
                mk.take(launch, 0, owns=W(data[:]))
                with txl.serial(1024) as i:
                    txl.ptx.st.shared.u32(data.ptr_to([i]), txl.uint32(i))
                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(initialized, 0, at=(0, 0), owns=W(data[:]))
        txl.cuda.cluster_sync()
        address = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(address, base.ptr_to([0]))
        completed = mk.link(mk.contracts.Mbarrier, bar, remote=0, cta_group=group, cta_mask=mask)
        finished = mk.link(mk.contracts.Mbarrier, finished_bar, remote=0, cta_group=group)
        source = W(data[:], ctas=(0, group))
        copied = tuple(W((base, r, r + 32, 0, 8), ctas=(0, group)) for r in range(0, 128, 32))
        with txl.if_((rank == 0) & (warp == 0) & (lane == 0)), txl.then_():
            with mk.task("group2_copy", 0):
                mk.take(initialized, 0, at=(0, 0), owns=source)
                mk.take(launch, 0, owns=copied)
                txl.ptx.tcgen05.fence__after_thread_sync()
                descriptor = txl.SmemDescriptor()
                descriptor.init(data.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx[f"tcgen05.cp.cta_group::{group}.128x256b"](address, descriptor.desc)
                mk.give(completed, 0, at=(0, 0), owns=(source, *copied), completion="tcgen05")
        with txl.if_((rank == 0) & (warp == 1) & (lane == 0)), txl.then_():
            with mk.task("leader_reuse", 0):
                if not skip_wait:
                    mk.take(completed, 0, at=(0, 1 if wrong_phase else 0), owns=(source, *copied))
                txl.ptx.tcgen05.fence__after_thread_sync()
                descriptor = txl.SmemDescriptor()
                descriptor.init(data.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
                txl.ptx[f"tcgen05.cp.cta_group::{group}.128x256b"](address, descriptor.desc)
                mk.give(finished, 0, at=(0, 0), owns=(source, *copied), completion="tcgen05")
            with mk.task("leader_finish", 0):
                mk.take(finished, 0, at=(0, 0), owns=(source, *copied))
                mk.take(launch, 1, owns=W(out[:]))
                txl.ptx.st.global_.u32(out.ptr_to([0]), txl.uint32(1))
                mk.give(launch, 1, owns=(source, W(out[:]), *copied))
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cluster_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx[f"tcgen05.dealloc.cta_group::{group}.sync.aligned.b32"](address, txl.uint32(32))

    func = kernel.func
    if commit_group is not None:
        # Corrupt the concrete instruction after tracing: inference must not hide
        # an incorrect physical completion from the checker.
        from tvm_ffi import structural_map

        from tvm_tirx.ir import Call, StringImm

        def wrong_commit(call):
            if not getattr(call.op, "name", "").startswith("tirx.ptx.tcgen05_commit"):
                return call
            args = [
                StringImm(f"cta_group::{commit_group}")
                if isinstance(arg, StringImm) and arg.value.startswith("cta_group::")
                else arg
                for arg in call.args
            ]
            return Call(
                call.op, args, attrs=call.attrs, ty_args=call.ty_args, loc=call.loc, ty=call.ty
            )

        func = structural_map(func, (Call, wrong_commit))
    return func, dict(out=np.zeros(1, np.uint32))


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("group,mask", [(1, None), (1, 3), (2, None), (2, 3)])
def test_commit_group_is_independent_of_destination_mask(workers, group, mask):
    clean(check(*kernel_case(group=group, mask=mask), max_workers=workers, num_sm=2))


@pytest.mark.parametrize("change", ["commit_group", "skip_wait", "wrong_phase"])
def test_group_two_completion_keeps_real_group_wait_and_phase(change):
    options = {change: 1 if change == "commit_group" else True}
    result = check(*kernel_case(**options), max_workers=2, num_sm=2).to_dict()
    assert result["verdict"] != "clean", result
    assert any(
        word in " ".join(result["errors"] + result["incomplete"]).lower()
        for word in ("tcgen", "permission", "wait", "phase", "give", "held")
    ), result
