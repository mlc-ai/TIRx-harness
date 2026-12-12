from contextlib import nullcontext

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def named_handoff(
    *,
    marked=True,
    rounds=3,
    slot_ids=False,
    consumer_name=1,
    omit_publication=False,
    write_after_publication=False,
    extra_take=False,
):
    @cuda_kernel(warps=2, grid=1)
    def kernel(out: txl.Tensor((rounds * 32,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        pool.commit()
        launch = mk.link()
        full = mk.link(mk.contracts.NamedBarrier, count=64)
        empty = mk.link(mk.contracts.NamedBarrier, count=64)
        with txl.if_(warp == 0), txl.then_():
            for iteration in range(rounds):
                publication = 1 if slot_ids else iteration
                with mk.task("write_row", (iteration, lane)) if marked else nullcontext():
                    cell = W(data[lane : lane + 1])
                    if iteration == 0:
                        if marked:
                            mk.take(launch, iteration, owns=cell)
                    else:
                        if marked:
                            mk.take(empty, 2 if slot_ids else iteration - 1, at=(2,), owns=cell)
                        else:
                            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(64))
                    if not write_after_publication:
                        txl.ptx.st.shared.s32(data.ptr_to([lane]), iteration * 32 + lane + 1)
                    if not omit_publication:
                        if marked:
                            mk.give(full, publication, at=(1,), owns=cell)
                        else:
                            txl.ptx.bar.arrive(txl.uint32(1), txl.uint32(64))
                    else:
                        if marked:
                            mk.give(launch, iteration, owns=cell)
                    if write_after_publication:
                        txl.ptx.st.shared.s32(data.ptr_to([lane]), iteration * 32 + lane + 1)
        with txl.if_(warp == 1), txl.then_():
            for iteration in range(rounds):
                publication = 1 if slot_ids else iteration
                with mk.task("read_row", (iteration, lane)) if marked else nullcontext():
                    cell = W(data[lane : lane + 1])
                    if marked:
                        mk.take(full, publication, at=(consumer_name,), owns=cell)
                    else:
                        txl.ptx.bar.sync(txl.uint32(consumer_name), txl.uint32(64))
                    if extra_take:
                        mk.take(full, iteration, at=(consumer_name,), owns=())
                    output = W(out[iteration * 32 + lane : iteration * 32 + lane + 1])
                    if marked:
                        mk.take(launch, iteration, owns=output)
                    value = txl.local_scalar(txl.i32)
                    txl.ptx.ld.shared.s32(value, data.ptr_to([lane]))
                    txl.ptx.st.global_.s32(out.ptr_to([iteration * 32 + lane]), value)
                    if marked:
                        mk.give(launch, iteration, owns=output)
                    if iteration + 1 < rounds:
                        if marked:
                            mk.give(empty, 2 if slot_ids else iteration, at=(2,), owns=cell)
                        else:
                            txl.ptx.bar.arrive(txl.uint32(2), txl.uint32(64))
                    else:
                        if marked:
                            mk.give(launch, iteration, owns=cell)

    return kernel.func, {"out": np.zeros(rounds * 32, np.int32)}


@pytest.mark.parametrize("rounds", [1, 3])
def test_named_barrier_orders_actual_writers_and_ring_reuse(rounds):
    clean(check(*named_handoff(rounds=rounds)))


def test_named_barrier_reuse_uses_actual_generation_with_source_slot_ids():
    clean(check(*named_handoff(rounds=3, slot_ids=True)))


@pytest.mark.parametrize(
    "fault",
    [
        {"consumer_name": 3},
        {"omit_publication": True},
        {"write_after_publication": True},
        {"extra_take": True},
    ],
)
def test_named_barrier_rejects_unpublished_or_wrong_generation(fault):
    report = check(*named_handoff(rounds=1, **fault))
    assert report.verdict != "clean", report.to_dict()
    assert report.errors or report.incomplete, report.to_dict()


@pytest.mark.parametrize("count", [0, 16, 33, 1056, True, 64.0])
def test_named_barrier_count_matches_hardware_participant_unit(count):
    with pytest.raises(ValueError, match="count"):
        mk.contracts.NamedBarrier(count=count)


def test_named_barrier_preserves_raw_source_cuda():
    from tests.analysis_tools.megaverify.api.test_cuda_marker_erasure import _cuda_source

    assert _cuda_source(named_handoff()[0]) == _cuda_source(named_handoff(marked=False)[0])


@pytest.mark.parametrize("fault", ["wrong_name", "wrong_count", "skip_sync"])
def test_named_barrier_checks_actual_take_lowering(monkeypatch, fault):
    def incorrect_take(self, id, *, at=None):
        if fault != "skip_sync":
            txl.ptx.bar.sync(
                txl.uint32(7 if fault == "wrong_name" else at[0]),
                txl.uint32(32 if fault == "wrong_count" else self.count),
            )

    monkeypatch.setattr(mk.contracts.NamedBarrier, "_take", incorrect_take)
    report = check(*named_handoff(rounds=1))
    assert report.verdict != "clean", report.to_dict()
    assert report.errors or report.incomplete, report.to_dict()


def test_named_barrier_checks_actual_give_count(monkeypatch):
    def incorrect_give(self, id, *, at=None, completion, tx=None):
        txl.ptx.bar.arrive(txl.uint32(at[0]), txl.uint32(32))

    monkeypatch.setattr(mk.contracts.NamedBarrier, "_give", incorrect_give)
    report = check(*named_handoff(rounds=1))
    assert report.verdict != "clean", report.to_dict()
    assert report.errors or report.incomplete, report.to_dict()


def count_forms(form):
    """Two warps meet at barrier 0: warp 0 names the count, warp 1 names it too ("named"), omits it ("mixed"), or
    both omit it ("omitted")."""

    @cuda_kernel(warps=2, grid=1)
    def kernel():
        warp = txl.warp_id()
        with txl.if_(warp == 0), txl.then_():
            if form == "omitted":
                txl.cuda.cta_sync()
            else:
                txl.ptx.bar.sync(txl.uint32(0), txl.uint32(64))
        with txl.if_(warp == 1), txl.then_():
            if form == "named":
                txl.ptx.bar.sync(txl.uint32(0), txl.uint32(64))
            else:
                txl.cuda.cta_sync()

    return kernel.func


@pytest.mark.parametrize("form", ["named", "omitted"])
def test_named_barrier_generation_with_one_count_form_is_clean(form):
    clean(check(count_forms(form)))


def test_named_barrier_generation_mixing_named_and_omitted_counts_is_rejected():
    """B200 traps on the mix (illegal instruction) although 64 is the CTA's thread count (bsa forward blk64)."""
    error(
        check(count_forms("mixed")),
        r"warp 1 omits the thread count at a named barrier generation whose other warps name it",
    )
