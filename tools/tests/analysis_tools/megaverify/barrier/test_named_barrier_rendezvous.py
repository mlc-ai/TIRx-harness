from contextlib import nullcontext

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel
from tirx_harness import megaverify as mk


def rendezvous(*, rounds=3, marked=True, fault=None):
    @cuda_kernel(warps=2, grid=1)
    def kernel(out: txl.Tensor((rounds * 64,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        tid = warp * 32 + lane
        peer = (1 - warp) * 32 + lane
        pool = txl.smem_pool()
        data = pool.alloc((64,), txl.i32)
        pool.commit()
        launch = mk.link()
        exchange = mk.link(mk.contracts.NamedBarrier, count=64, rendezvous=True)
        for iteration in range(rounds):
            with mk.task("publish_cell", (iteration, tid)) if marked else nullcontext():
                if marked:
                    mk.take(launch, 0, owns=W(data[tid : tid + 1]))
                txl.ptx.st.shared.s32(data.ptr_to([tid]), iteration * 64 + tid + 1)
                if marked and fault != "missing_give":
                    mk.give(exchange, 0, at=(1,), owns=W(data[tid : tid + 1]))
                if fault == "write_after_give":
                    txl.ptx.st.shared.s32(data.ptr_to([tid]), -1)
            with mk.task("consume_peer", (iteration, tid)) if marked else nullcontext():
                if marked:
                    mk.take(
                        exchange,
                        0,
                        at=(2 if fault == "wrong_name" else 1,),
                        owns=W(data[peer : peer + 1]),
                    )
                else:
                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
                value = txl.local_scalar(txl.i32)
                txl.ptx.ld.shared.s32(value, data.ptr_to([peer]))
                if marked:
                    mk.take(launch, 0, owns=W(out[iteration * 64 + tid : iteration * 64 + tid + 1]))
                txl.ptx.st.global_.s32(out.ptr_to([iteration * 64 + tid]), value)
                if marked:
                    mk.give(launch, 0, owns=W(out[iteration * 64 + tid : iteration * 64 + tid + 1]))
                    mk.give(exchange, 0, at=(1,), owns=W(data[peer : peer + 1]))
            with mk.task("reclaim_own_cell", (iteration, tid)) if marked else nullcontext():
                if marked:
                    mk.take(exchange, 0, at=(1,), owns=W(data[tid : tid + 1]))
                    mk.give(launch, 0, owns=W(data[tid : tid + 1]))
                else:
                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))

    return kernel.func, {"out": np.zeros(rounds * 64, np.int32)}


@pytest.mark.parametrize("rounds", [1, 3])
def test_rendezvous_real_sync_crosses_tile_and_generations(rounds):
    clean(check(*rendezvous(rounds=rounds)))


@pytest.mark.parametrize("fault", ["missing_give", "wrong_name", "write_after_give"])
def test_rendezvous_rejects_missing_or_mismatched_publication(fault):
    report = check(*rendezvous(rounds=1, fault=fault))
    assert report.verdict == "error", report.to_dict()


@pytest.mark.parametrize("fault", ["skip_sync", "wrong_count", "extra_arrive"])
def test_rendezvous_validates_actual_lowering(monkeypatch, fault):
    if fault == "extra_arrive":

        def give(self, id, *, at=None, completion, tx=None):
            txl.ptx.bar.arrive(txl.uint32(at[0]), txl.uint32(self.count))

        monkeypatch.setattr(mk.contracts.NamedBarrier, "_give", give)
    else:

        def take(self, id, *, at=None):
            if fault != "skip_sync":
                txl.ptx.bar.sync(txl.uint32(at[0]), txl.uint32(32))

        monkeypatch.setattr(mk.contracts.NamedBarrier, "_take", take)
    report = check(*rendezvous(rounds=1))
    assert report.verdict == "error", report.to_dict()


def test_rendezvous_preserves_source_two_joint_syncs():
    from tests.analysis_tools.megaverify.api.test_cuda_marker_erasure import _cuda_source

    assert _cuda_source(rendezvous()[0]) == _cuda_source(rendezvous(marked=False)[0])


@pytest.mark.parametrize("value", [1, None, "yes"])
def test_rendezvous_is_explicit_static_bool(value):
    with pytest.raises(ValueError, match="rendezvous"):
        mk.contracts.NamedBarrier(count=64, rendezvous=value)


def test_rendezvous_does_not_borrow_inactive_givers(monkeypatch):
    def incomplete_take(self, id, *, at=None):
        with txl.if_(txl.lane_id() == 0), txl.then_():
            txl.ptx.bar.sync(txl.uint32(at[0]), txl.uint32(self.count))

    monkeypatch.setattr(mk.contracts.NamedBarrier, "_take", incomplete_take)
    report = check(*rendezvous(rounds=1))
    assert report.verdict == "error", report.to_dict()
    assert any("lanes" in e for e in report.errors), report.to_dict()
