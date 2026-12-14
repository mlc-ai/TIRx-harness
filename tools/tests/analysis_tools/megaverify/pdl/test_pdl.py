"""Programmatic dependent launch (tools/docs/megaverify/checker-design.md §3.17): before its own griddepcontrol.wait, a thread of an overlapping
launch may only read bytes declared launch-available (P1); declared bytes are never written (P2)."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    check,
    clean,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megaverify as mk

P1 = r"before its griddepcontrol\.wait .*\(PDL P1\)"
P2 = r"declared launch-available .*\(PDL P2\)"


def _inputs():
    return dict(src=np.arange(32, dtype=np.int32), dst=np.zeros(32, dtype=np.int32))


def _plain(
    *,
    pdl,
    declare=False,
    read_early=False,
    write_early=False,
    wait=True,
    write_src=False,
    dependents=False,
):
    @cuda_kernel(warps=1, pdl=pdl, check_ir=False)
    def kernel(src: txl.Tensor((32,), txl.i32), dst: txl.Tensor((32,), txl.i32)):
        lane = txl.lane_id()
        value = txl.local_scalar("int32", init=0)
        if declare:
            mk.launch_available(R(src[:]))
        if dependents:
            txl.ptx.griddepcontrol.launch_dependents()
        if read_early:
            txl.ptx.ld.global_.s32(value, src.ptr_to([lane]))
        if write_early:
            txl.ptx.st.global_.s32(dst.ptr_to([lane]), value)
        if wait:
            txl.ptx.griddepcontrol.wait()
        txl.ptx.ld.global_.s32(value, src.ptr_to([lane]))
        txl.ptx.st.global_.s32(dst.ptr_to([lane]), value + 1)
        if write_src:
            txl.ptx.st.global_.s32(src.ptr_to([lane]), value)

    return kernel.func, _inputs()


def test_reads_and_writes_after_the_wait_are_clean():
    report = check(*_plain(pdl=True))
    clean(report)
    assert any(
        "programmatic dependent launch is checked for this kernel alone" in w
        for w in report.warnings
    )


def test_a_serialized_launch_has_no_pdl_warning():
    report = check(*_plain(pdl=False))
    clean(report)
    assert not any("programmatic dependent launch" in w for w in report.warnings)


def test_a_read_before_the_wait_of_undeclared_bytes_is_an_error():
    error(check(*_plain(pdl=True, read_early=True)), P1)


def test_a_read_before_the_wait_of_declared_bytes_is_clean():
    clean(check(*_plain(pdl=True, declare=True, read_early=True)))


def test_a_write_before_the_wait_is_an_error():
    error(check(*_plain(pdl=True, write_early=True)), P1)


def test_no_wait_at_all_is_an_error():
    error(check(*_plain(pdl=True, wait=False)), P1)


def test_writing_declared_bytes_is_an_error():
    error(check(*_plain(pdl=True, declare=True, write_src=True)), P2)


def test_launch_dependents_adds_no_obligation():
    clean(check(*_plain(pdl=True, declare=True, read_early=True, dependents=True)))


@pytest.mark.parametrize(
    "variant", [dict(read_early=True), dict(write_early=True), dict(wait=False)]
)
def test_a_serialized_launch_has_no_wait_obligation(variant):
    clean(check(*_plain(pdl=False, **variant)))


def test_a_serialized_launch_still_never_writes_declared_bytes():
    error(check(*_plain(pdl=False, declare=True, write_src=True)), P2)


def _relayed():
    @cuda_kernel(warps=2, pdl=True, check_ir=False)
    def kernel(src: txl.Tensor((32,), txl.i32), dst: txl.Tensor((32,), txl.i32)):
        lane = txl.lane_id()
        value = txl.local_scalar("int32", init=0)
        with txl.if_(txl.warp_id() == 0), txl.then_():
            txl.ptx.griddepcontrol.wait()
        txl.cuda.cta_sync()
        with txl.if_(txl.warp_id() == 1), txl.then_():
            txl.ptx.ld.global_.s32(value, src.ptr_to([lane]))
            txl.ptx.st.global_.s32(dst.ptr_to([lane]), value)

    return kernel.func, _inputs()


def test_a_wait_relayed_by_a_barrier_does_not_count():
    # Stricter than PTX (the prerequisite's completion reaches others through happens-before): tools/docs/megaverify/checker-design.md §3.17.
    error(check(*_relayed()), P1)


def _bulk(*, early):
    @cuda_kernel(warps=1, pdl=True, check_ir=False)
    def kernel(src: txl.Tensor((32,), txl.i32), dst: txl.Tensor((32,), txl.i32)):
        pool = txl.smem_pool()
        stage = pool.alloc((32,), txl.i32, align=16)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        with txl.if_(txl.lane_id() == 0), txl.then_():
            if not early:
                txl.ptx.griddepcontrol.wait()
            txl.ptx.mbarrier.arrive.expect_tx.shared.b64(bar.ptr_to([0]), txl.uint32(128))
            txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                stage.ptr_to([0]), src.ptr_to([0]), txl.uint32(128), bar.ptr_to([0])
            )
            if early:
                txl.ptx.griddepcontrol.wait()
        bar.wait(0, 0)
        txl.ptx.griddepcontrol.wait()
        value = txl.local_scalar("int32")
        txl.ptx.ld.shared.s32(value, stage.ptr_to([txl.lane_id()]))
        txl.ptx.st.global_.s32(dst.ptr_to([txl.lane_id()]), value)

    return kernel.func, _inputs()


def test_a_bulk_copy_issued_before_the_wait_is_an_error():
    error(check(*_bulk(early=True)), P1)


def test_a_bulk_copy_issued_after_the_wait_is_clean():
    clean(check(*_bulk(early=False)))
