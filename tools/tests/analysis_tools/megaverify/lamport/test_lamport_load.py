import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check_sequence

RECORDS = 2
NARROW = dict(width=8, element=2, sentinel=0x8000)


def _reset(**record):
    @cuda_kernel(warps=1, grid=1)
    def kernel(rec: txl.Tensor((RECORDS * 4,), txl.f32)):
        # The host's fill with the sentinel, as a launch.
        lam = mk.link(mk.contracts.Lamport, scope="gpu", **record)
        with txl.if_(txl.lane_id() < RECORDS), txl.then_():
            with mk.task("reset", txl.lane_id()):
                mk.init(lam, at=rec.ptr_to([txl.lane_id() * 4]))

    return kernel


reset = _reset()


def _exchange(
    *,
    restore="after",
    take_id=0,
    second_give=False,
    resetter=1,
    residual_read=False,
    sentinel_word=False,
    narrow=False,
):
    """CTA 0 gives record 0 (``narrow``: an 8-byte record of 16-bit elements); CTA 1 takes it, stores the values and restores the sentinel (``restore``: "after"
    the take, "before" it, or None); ``resetter``: the CTA whose thread restores."""

    @cuda_kernel(warps=1, grid=3)
    def kernel(rec: txl.Tensor((RECORDS * 4,), txl.f32), out: txl.Tensor((4,), txl.f32)):
        cta = txl.cta_id()
        lane = txl.lane_id()
        launch = mk.link()
        lam = (
            mk.link(mk.contracts.Lamport, scope="gpu", **NARROW)
            if narrow
            else mk.link(mk.contracts.Lamport, scope="gpu")
        )
        words = 2 if narrow else 4
        with txl.if_((cta == 0) & (lane == 0)), txl.then_():
            with mk.task("send", 0):
                values = tuple(
                    txl.reinterpret(txl.float32(k - 1.5), ty="uint32") for k in range(words)
                )
                if sentinel_word:
                    values = (txl.uint32(0x80000000), *values[1:])
                mk.give(lam, 0, at=(rec.ptr_to([0]), values), owns=())
                if second_give:
                    mk.give(lam, 0, at=(rec.ptr_to([0]), values), owns=())
        with txl.if_((cta == 1) & (lane == 0)), txl.then_():
            with mk.task("receive", 0):
                if restore == "before":
                    mk.init(lam, at=rec.ptr_to([0]))
                w = txl.alloc_local((words,), "uint32")
                mk.take(lam, take_id, at=(rec.ptr_to([0]), [w[k] for k in range(words)]), owns=())
                mk.take(launch, 0, owns=W(out[:]))
                for k in range(words):
                    txl.ptx.st.global_.b32(out.ptr_to([k]), w[k])
                mk.give(launch, 0, owns=W(out[:]))
                if restore == "after" and resetter == 1:
                    mk.init(lam, at=rec.ptr_to([0]))
        if restore == "after" and resetter != 1:
            with txl.if_((cta == resetter) & (lane == 0)), txl.then_():
                with mk.task("restore", 0):
                    mk.init(lam, at=rec.ptr_to([0]))
        if residual_read:
            with txl.if_((cta == 1) & (lane == 0)), txl.then_():
                v = txl.local_scalar("uint32")
                txl.ptx.ld.relaxed.gpu.global_.u32(v, rec.ptr_to([0]))

    return kernel.func


def _run(*kernels, reset_first=True, first=reset):
    # One record buffer for the whole sequence.
    rec, out = np.zeros(RECORDS * 4, np.float32), np.zeros(4, np.float32)
    launches = [(first.func, dict(rec=rec))] if reset_first else []
    launches += [(k, dict(rec=rec, out=out)) for k in kernels]
    return check_sequence(
        launches, capture=(f"k{len(launches) - 1}:out",), max_workers=1, num_sm=3
    ).to_dict()


def _errors(report, pattern):
    assert report["verdict"] == "error", report
    assert any(pattern in e for e in report["errors"]), report["errors"]


def test_give_take_restore():
    report = _run(_exchange(), _exchange())
    assert report["verdict"] == "clean", report
    v = report["outputs"]["k2:out"]
    assert np.frombuffer(bytes.fromhex(v["data_hex"]), np.float32).tolist() == [
        -1.5,
        -0.5,
        0.5,
        1.5,
    ]


def test_narrow_record():
    # -1.5 and -0.5 have no 16-bit element 0x8000: the record is ready.
    report = _run(_exchange(narrow=True), _exchange(narrow=True), first=_reset(**NARROW))
    assert report["verdict"] == "clean", report
    v = report["outputs"]["k2:out"]
    assert np.frombuffer(bytes.fromhex(v["data_hex"]), np.float32).tolist()[:2] == [-1.5, -0.5]


def test_give_of_the_sentinel():
    _errors(_run(_exchange(sentinel_word=True)), "(L-value)")


def test_no_restore_writes_over_an_earlier_give():
    _errors(_run(_exchange(restore=None), _exchange(restore=None)), "(L-once)")


def test_unknown_start():
    _errors(_run(_exchange(), reset_first=False), "(L-launch)")


def test_take_id():
    _errors(_run(_exchange(take_id=1)), "(L-id)")


def test_second_give():
    _errors(_run(_exchange(second_give=True)), "(L-once)")


def test_restore_before_take():
    _errors(_run(_exchange(restore="before")), "(L-order)")


def test_restore_by_another_thread():
    # Unordered with the take in every schedule (CTA 2 synchronizes with nobody).
    _errors(_run(_exchange(resetter=2)), "(L-order)")


def test_residual_access():
    _errors(_run(_exchange(residual_read=True)), "(L-excl)")


@pytest.mark.parametrize("what", ["give", "take"])
def test_owns_must_be_empty(what):
    with pytest.raises(ValueError, match="owns=()"):

        @cuda_kernel(warps=1, grid=1)
        def kernel(rec: txl.Tensor((4,), txl.f32)):
            lam = mk.link(mk.contracts.Lamport, scope="gpu")
            with mk.task("t", 0):
                if what == "give":
                    values = tuple(txl.uint32(1) for _ in range(4))
                    mk.give(lam, 0, at=(rec.ptr_to([0]), values), owns=W(rec[:]))
                else:
                    w = txl.alloc_local((4,), "uint32")
                    mk.take(lam, 0, at=(rec.ptr_to([0]), w), owns=W(rec[:]))


@pytest.mark.parametrize("workers", [1, 2, 8])
@pytest.mark.parametrize(
    "build,verdict",
    [
        (lambda: (_exchange(), _exchange()), "clean"),
        (lambda: (_exchange(resetter=2),), "error"),
        (lambda: (_exchange(restore="before"),), "error"),
        (lambda: (_exchange(restore=None), _exchange(restore=None)), "error"),
    ],
)
def test_verdict_is_independent_of_processing_order(build, verdict, workers):
    for _ in range(20):
        rec, out = np.zeros(RECORDS * 4, np.float32), np.zeros(4, np.float32)
        launches = [(reset.func, dict(rec=rec))] + [(k, dict(rec=rec, out=out)) for k in build()]
        report = check_sequence(launches, max_workers=workers, num_sm=3).to_dict()
        assert report["verdict"] == verdict, report["errors"]


def test_lowering():
    from tests.analysis_tools.megaverify.lamport.test_lamport_report import cuda_source

    source = cuda_source(_exchange(), "sm_100a")
    assert "st.relaxed.gpu.global.v4.b32" in source
    assert "ld.relaxed.gpu.global.v4.b32" in source
    assert "fence.proxy.async" not in source  # the load take reads through the generic proxy
    assert "add.rn.f32" not in source  # the give stores the words as they are
