import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check_sequence

RECORDS = 4


@cuda_kernel(warps=1, grid=1, arch="sm_107a")
def reset(rec: txl.Tensor((RECORDS * 4,), txl.f32)):
    lam = mk.link(mk.contracts.Lamport, scope="gpu")
    with txl.if_(txl.lane_id() < RECORDS), txl.then_():
        with mk.task("reset", txl.lane_id()):
            mk.init(lam, at=rec.ptr_to([txl.lane_id() * 4]))


def _exchange(*, givers=RECORDS, reader_tile=False, unfenced_give=False):
    """CTA 0's lanes give one record each; CTA 1's warp copies all of them into shared memory with a
    validity-reporting copy, then stores them. ``givers < RECORDS``: a record nobody gives in this launch;
    ``unfenced_give``: the gives through a load-take link, whose gives have no proxy fence."""

    @cuda_kernel(warps=1, grid=2, arch="sm_107a")
    def kernel(rec: txl.Tensor((RECORDS * 4,), txl.f32), out: txl.Tensor((RECORDS * 4,), txl.f32)):
        cta = txl.cta_id()
        lane = txl.lane_id()
        pool = txl.smem_pool()
        buf = pool.alloc((RECORDS * 4,), txl.f32, align=128)
        bar = pool.alloc((1,), "uint64", align=8)
        pool.commit()
        with txl.if_(lane == 0), txl.then_():
            txl.ptx["mbarrier.init.layout::v1.shared.b64"](bar.ptr_to([0]), txl.uint32(1))
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()
        launch = mk.link()
        lam = mk.link(mk.contracts.Lamport, scope="gpu", report=True)
        phase = txl.local_scalar("uint32", init=txl.uint32(0))
        giving = mk.link(mk.contracts.Lamport, scope="gpu") if unfenced_give else lam
        with txl.if_((cta == 0) & (lane < givers)), txl.then_():
            with mk.task("send", lane):
                values = tuple(
                    txl.reinterpret(txl.cast(lane * 4 + k, "float32"), ty="uint32")
                    for k in range(4)
                )
                mk.give(giving, 0, at=(rec.ptr_to([lane * 4]), values), owns=())
        with txl.if_(cta == 1), txl.then_():
            with mk.task("receive", 0):
                mk.take(launch, 0, owns=W(buf[:]))
                mk.take(
                    lam,
                    0,
                    at=(rec.ptr_to([0]), buf.ptr_to([0]), RECORDS * 16, bar.ptr_to([0]), phase),
                    owns=(),
                )
                mk.take(launch, 0, owns=W(out[:]))
                with txl.if_(lane < RECORDS * 4), txl.then_():
                    v = txl.local_scalar("float32")
                    txl.ptx.ld.shared.f32(v, buf.ptr_to([lane]))
                    txl.ptx.st.global_.f32(out.ptr_to([lane]), v)
                txl.cuda.warp_sync()
                mk.give(launch, 0, owns=(W(buf[:]), W(out[:])))
        if reader_tile:
            with txl.if_((cta == 1) & (lane == 0)), txl.then_():
                with mk.task("peek", 0):
                    mk.take(launch, 1, owns=R(rec[0:4]))
                    v = txl.local_scalar("float32")
                    txl.ptx.ld.global_.f32(v, rec.ptr_to([0]))

    return kernel.func


def _run(*kernels, workers=1):
    rec, out = np.zeros(RECORDS * 4, np.float32), np.zeros(RECORDS * 4, np.float32)
    launches = [(reset.func, dict(rec=rec))] + [(k, dict(rec=rec, out=out)) for k in kernels]
    return check_sequence(
        launches, capture=(f"k{len(launches) - 1}:out",), max_workers=workers, num_sm=2
    ).to_dict()


@pytest.mark.parametrize("workers", [1, 8])
def test_report_take(workers):
    report = _run(_exchange(), workers=workers)
    assert report["verdict"] == "clean", report
    v = report["outputs"]["k1:out"]
    assert np.frombuffer(bytes.fromhex(v["data_hex"]), np.float32).tolist() == list(
        range(RECORDS * 4)
    )


def test_second_launch_without_reset():
    report = _run(_exchange(), _exchange())
    assert report["verdict"] == "error", report
    assert any("(L-once)" in e for e in report["errors"]), report["errors"]


def test_tile_reads_a_record():
    report = _run(_exchange(reader_tile=True))
    assert report["verdict"] == "error", report
    assert any("(L-excl)" in e for e in report["errors"]), report["errors"]


def test_record_nobody_gives():
    # The take never finishes. The engine does not park a warp polling by copies, so the loop runs out of its
    # budget: incomplete, not a deadlock as with the load take.
    rec, out = np.zeros(RECORDS * 4, np.float32), np.zeros(RECORDS * 4, np.float32)
    launches = [
        (reset.func, dict(rec=rec)),
        (_exchange(givers=RECORDS - 1), dict(rec=rec, out=out)),
    ]
    report = check_sequence(
        launches, max_workers=1, num_sm=2, native_loop_iteration_budget=1000
    ).to_dict()
    assert report["verdict"] == "incomplete", report
    assert any("iteration budget" in e for e in report["incomplete"]), report["incomplete"]


def cuda_source(func, arch):
    """The generated CUDA; NVRTC is not run (it may not know ``arch``)."""
    import types
    from unittest import mock

    import tvm_tirx
    import tvm_tirx.backend.cuda.compiler as compiler

    sources = []

    def capture(code, config, target=None):
        sources.append(code)
        return types.SimpleNamespace(binary=b"", target_format="ptx")

    with mock.patch.object(compiler, "compile_source", capture):
        target = tvm_tirx.target.Target({"kind": "cuda", "arch": arch})
        tvm_tirx.compile(tvm_tirx.IRModule({"main": func}), target=target, pipeline="tirx")
    (source,) = sources
    return source


def test_lowering():
    source = cuda_source(_exchange(), "sm_107a")
    assert "st.relaxed.gpu.global.b128" in source
    assert "report::validity::per_16bytes::80000000.b128" in source
    assert "phase_type::primary" in source
    assert source.count("fence.proxy.async.global") >= 1


def test_unfenced_give():
    report = _run(_exchange(unfenced_give=True))
    assert report["verdict"] == "error", report
    assert any("(cross-proxy RAW)" in e for e in report["errors"]), report["errors"]
