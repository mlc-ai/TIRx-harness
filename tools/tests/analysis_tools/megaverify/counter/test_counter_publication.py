import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def _publication(
    *,
    mode="ge",
    bits=64,
    stale=False,
    second_writer=False,
    descending=False,
    skip_first=False,
    reverse_consumer=False,
):
    dtype = txl.i64 if bits == 64 else txl.i32
    epoch = (3 << 32) if bits == 64 else 17
    count = 3 if mode == "ge" else 1

    @cuda_kernel(warps=1, grid=2, arch="sm_100a")
    def kernel(
        data: txl.Tensor((3,), txl.i32),
        out: txl.Tensor((3,), txl.i32),
        flag: txl.Tensor((1,), dtype),
    ):
        cta = txl.cta_id()
        lane = txl.lane_id()
        launch = mk.link()
        ready = mk.link(mk.contracts.Counter, flag, publication=mode)
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(cta == 0), txl.then_():
                for item in range(count):
                    value = epoch + (count - item if descending else item + 1)
                    with mk.task("publish_snapshot", item):
                        mk.take(launch, item, owns=(W(data[item : item + 1]),))
                        txl.ptx.st.global_.s32(data.ptr_to([item]), txl.int32(item + 1))
                        mk.give(ready, item, at=(0, value), owns=(W(data[item : item + 1]),))
            with txl.if_(cta != 0), txl.then_():
                if second_writer:
                    with mk.task("foreign_publisher", 3):
                        # Establish the publisher before the foreign write, so
                        # this control specifically tests uniqueness.
                        mk.take(ready, 0, at=(0, epoch + 1), owns=())
                        mk.give(ready, 3, at=(0, epoch + count + 1), owns=())
                for item in (
                    reversed(range(count))
                    if reverse_consumer
                    else range(1 if skip_first else 0, count)
                ):
                    value = epoch + (count - item if descending else item + 1)
                    with mk.task("consume_snapshot", item):
                        mk.take(ready, item, at=(0, value), owns=(R(data[item : item + 1]),))
                        mk.take(launch, item, owns=(W(out[item : item + 1]),))
                        result = txl.local_scalar("int32")
                        txl.ptx.ld.global_.s32(result, data.ptr_to([item]))
                        txl.ptx.st.global_.s32(out.ptr_to([item]), result)
                        mk.give(
                            launch, item, owns=(R(data[item : item + 1]), W(out[item : item + 1]))
                        )

    initial = epoch + count if stale else epoch - 1
    inputs = dict(
        data=np.zeros(3, np.int32),
        out=np.zeros(3, np.int32),
        flag=np.array([initial], np.int64 if bits == 64 else np.int32),
    )
    return kernel.func, inputs


@pytest.mark.parametrize("mode,bits", [("ge", 64), ("ge", 32), ("eq", 32), ("eq", 64)])
def test_single_writer_publication(mode, bits):
    func, inputs = _publication(mode=mode, bits=bits)
    clean(check(func, inputs, workers=2, num_sm=2))


def test_progress_consumer_may_start_from_later_snapshot():
    # There is no counting-round requirement: this item only needs chunk 1/2.
    func, inputs = _publication(skip_first=True)
    clean(check(func, inputs, workers=2, num_sm=2))


@pytest.mark.parametrize("mode", ["ge", "eq"])
def test_publication_rejects_stale_launch_value(mode):
    func, inputs = _publication(mode=mode, stale=True)
    error(
        check(func, inputs, workers=2, num_sm=2),
        r"(?i)publication.*(launch|stale)|launch.*publication",
    )


def test_publication_rejects_another_writer():
    func, inputs = _publication(second_writer=True)
    error(
        check(func, inputs, workers=2, num_sm=2),
        r"P-writer: a publication word has more than one writer",
    )


def test_progress_rejects_decreasing_publication():
    func, inputs = _publication(descending=True)
    error(check(func, inputs, workers=2, num_sm=2), r"(?i)(increas|monoton|decreas)")


def test_progress_can_reuse_an_already_acquired_later_publication():
    func, inputs = _publication(reverse_consumer=True)
    clean(check(func, inputs, workers=2, num_sm=2))


@pytest.mark.parametrize("mutation", ["value", "scope", "duplicate"])
def test_publication_checks_actual_store(monkeypatch, mutation):
    from tirx_harness.megaverify.contracts import Counter

    original = Counter._give

    def bad_give(self, id, *, at=None, completion, tx=None):
        word, target = at
        if mutation == "value":
            txl.ptx.st.release.gpu.global_.s64(self.words.ptr_to([word]), txl.int64(target + 1))
        elif mutation == "scope":
            txl.ptx.st.release.cta.global_.s64(self.words.ptr_to([word]), txl.int64(target))
        else:
            original(self, id, at=at, completion=completion)
            original(self, id, at=at, completion=completion)

    monkeypatch.setattr(Counter, "_give", bad_give)
    func, inputs = _publication()
    error(
        check(func, inputs, workers=2, num_sm=2),
        r"publication.*(declared value|GPU-scope|one single-writer)|P-value: a publication repeats a handoff",
    )


@pytest.mark.parametrize("threshold", ["zero", "previous"])
def test_publication_checks_actual_wait_predicate(monkeypatch, threshold):
    from tirx_harness.megaverify.contracts import Counter

    def weak_take(self, id, *, at=None):
        word, target = at
        value = txl.local_scalar("int64")
        bound = 0 if threshold == "zero" else target - 1
        txl.cuda.wait_until(
            value, self.words.ptr_to([word]), value >= txl.int64(bound), scope="gpu"
        )

    monkeypatch.setattr(Counter, "_take", weak_take)
    func, inputs = _publication()
    error(
        check(func, inputs, workers=2, num_sm=2),
        r"publication.*(stale launch|predicate|previously acquired)",
    )


def test_publication_rejects_narrow_acquire_scope(monkeypatch):
    from tirx_harness.megaverify.contracts import Counter

    def narrow_take(self, id, *, at=None):
        word, target = at
        value = txl.local_scalar("int64")
        txl.cuda.wait_until(
            value, self.words.ptr_to([word]), value >= txl.int64(target), scope="cta"
        )

    monkeypatch.setattr(Counter, "_take", narrow_take)
    func, inputs = _publication()
    error(check(func, inputs, workers=2, num_sm=2), r"publication.*GPU-scope acquire")
