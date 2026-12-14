from types import SimpleNamespace

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.contracts import WarpSync


def row_publication(*, epoch=1, stale=False, writer_join=True, reader_join=True, rows=2, repeats=2):
    @cuda_kernel(warps=5, grid=2, arch="sm_100a")
    def kernel(
        payload: txl.Tensor((rows * 512,), txl.u32),
        flags: txl.Tensor((rows,), txl.u32),
        observed: txl.Tensor((2 * rows * 512,), txl.u32),
    ):
        cta, warp, lane = txl.cta_id(), txl.warp_id(), txl.lane_id()
        launch = mk.link()
        ready = mk.link(mk.contracts.Counter, flags, publication="eq")
        written = mk.link(WarpSync)
        relayed = mk.link(mk.contracts.NamedBarrier, count=128, rendezvous=True)
        with txl.if_(warp == 0):
            with txl.then_():
                for r in range(rows // 2):
                    row = cta + 2 * r
                    with mk.task("produce_row_fragment", (row, lane)):
                        fragment = W(payload[row * 512 + lane * 16 : row * 512 + lane * 16 + 16])
                        mk.take(launch, 0, owns=fragment)
                        for i in range(4):
                            txl.ptx.st.global_.v4.b32(
                                payload.ptr_to([row * 512 + lane * 16 + 4 * i]),
                                txl.cast(lane + 1, "uint32"),
                                txl.cast(lane + 2, "uint32"),
                                txl.cast(lane + 3, "uint32"),
                                txl.cast(lane + 4, "uint32"),
                            )
                        mk.give(written, r, owns=fragment)
                    if writer_join:
                        txl.cuda.warp_sync()
                    with txl.if_(lane == 0), txl.then_():
                        with mk.task("publish_complete_row", row):
                            whole = W(payload[row * 512 : (row + 1) * 512])
                            mk.take(written, r, owns=whole)
                            mk.give(ready, row, at=(row, txl.uint32(epoch)), owns=whole)
            with txl.else_():
                tq = (warp - 1) * 32 + lane
                with txl.serial(0, repeats) as repeat:
                    with mk.task("acquire_complete_row", (repeat, tq)):
                        for row in range(rows):
                            with txl.if_(tq == row), txl.then_():
                                mk.take(
                                    ready,
                                    row,
                                    at=(row, txl.uint32(epoch)),
                                    owns=R(payload[row * 512 : (row + 1) * 512]),
                                )
                        start = txl.Select(tq < rows, tq * 512, 0)
                        held = R(payload[start : start + txl.Select(tq < rows, 512, 0)])
                        if reader_join:
                            mk.give(relayed, 0, at=(2,), owns=held)
                        else:
                            mk.give(launch, 0, owns=held)
                    with mk.task("consume_row_fragments", (repeat, tq)):
                        sources = tuple(
                            R(payload[row * 512 + tq * 4 : row * 512 + tq * 4 + 4])
                            for row in range(rows)
                        )
                        targets = tuple(
                            W(
                                observed[
                                    (cta * rows + row) * 512 + tq * 4 : (cta * rows + row) * 512
                                    + tq * 4
                                    + 4
                                ]
                            )
                            for row in range(rows)
                        )
                        if reader_join:
                            mk.take(relayed, 0, at=(2,), owns=sources)
                        else:
                            mk.take(launch, 0, owns=sources)
                        mk.take(launch, 0, owns=targets)
                        for row in range(rows):
                            values = txl.alloc_local((4,), txl.u32)
                            txl.ptx.ld.global_.nc.v4.b32(
                                values[0],
                                values[1],
                                values[2],
                                values[3],
                                payload.ptr_to([row * 512 + tq * 4]),
                            )
                            txl.ptx.st.global_.v4.b32(
                                observed.ptr_to([(cta * rows + row) * 512 + tq * 4]),
                                values[0],
                                values[1],
                                values[2],
                                values[3],
                            )
                        mk.give(launch, 0, owns=sources + targets)
                    if reader_join:
                        txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))

    initial = epoch if stale else (epoch - 1) & 0xFFFFFFFF
    return kernel.func, dict(
        payload=np.zeros(rows * 512, np.uint32),
        flags=np.full(rows, initial, np.uint32),
        observed=np.zeros(2 * rows * 512, np.uint32),
    )


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("epoch", [1, 0x80000000, 0xFFFFFFFF])
def test_unsigned_epoch_publishes_real_cross_cta_row_ownership(workers, epoch):
    clean(check(*row_publication(epoch=epoch), workers=workers, num_sm=2))


@pytest.mark.parametrize("epoch", [1, 0x80000000, 0xFFFFFFFF])
def test_unsigned_equality_rejects_stale_launch_epoch(epoch):
    error(
        check(*row_publication(epoch=epoch, stale=True), workers=2, num_sm=2),
        r"(?i)stale|launch.*publication|publication.*launch",
    )


@pytest.mark.parametrize("missing", ["writer", "reader"])
@pytest.mark.parametrize("workers", [1, 2])
def test_unsigned_publication_requires_actual_writer_and_reader_joins(missing, workers):
    error(
        check(
            *row_publication(writer_join=missing != "writer", reader_join=missing != "reader"),
            workers=workers,
            num_sm=2,
        ),
        r"(?i)ordered|happening|permission|acquire|give|take",
    )


def test_unsigned_progress_publication_is_not_enabled():
    with pytest.raises(ValueError, match="uint32 with publication='eq'"):
        mk.contracts.Counter(SimpleNamespace(dtype="uint32"), publication="ge")


def test_unsigned64_publication_is_not_enabled():
    with pytest.raises(ValueError, match="uint32 with publication='eq'"):
        mk.contracts.Counter(SimpleNamespace(dtype="uint64"), publication="eq")


@pytest.mark.parametrize("mutation", ["relaxed", "cta", "wrong_value"])
def test_unsigned_publication_validates_actual_release_store(monkeypatch, mutation):
    original = mk.contracts.Counter._give

    def bad_give(self, id, *, at=None, completion, tx=None, weight=None):
        if self.publication != "eq" or self._publication_dtype != "uint32":
            return original(self, id, at=at, completion=completion, tx=tx, weight=weight)
        word, epoch = at
        value = epoch + txl.uint32(1) if mutation == "wrong_value" else epoch
        order = "relaxed" if mutation == "relaxed" else "release"
        scope = "cta" if mutation == "cta" else "gpu"
        txl.ptx[f"st.{order}.{scope}.global.u32"](self.words.ptr_to([word]), value)

    monkeypatch.setattr(mk.contracts.Counter, "_give", bad_give)
    error(
        check(*row_publication(), workers=2, num_sm=2),
        r"(?i)publication.*(release|GPU.scope|declared value|wrote)",
    )


@pytest.mark.parametrize("workers", [1, 2])
def test_unsigned_publication_rejects_a_second_actual_writer(workers):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a")
    def kernel(flag: txl.Tensor((1,), txl.u32)):
        cta, lane = txl.cta_id(), txl.lane_id()
        ready = mk.link(mk.contracts.Counter, flag, publication="eq")
        with txl.if_(lane == 0), txl.then_():
            with txl.if_(cta == 0):
                with txl.then_():
                    with mk.task("first_publisher", 0):
                        mk.give(ready, 0, at=(0, txl.uint32(0x80000000)), owns=())
                with txl.else_():
                    with mk.task("foreign_publisher", 1):
                        mk.take(ready, 0, at=(0, txl.uint32(0x80000000)), owns=())
                        mk.give(ready, 1, at=(0, txl.uint32(0x80000001)), owns=())

    error(
        check(kernel.func, dict(flag=np.array([0x7FFFFFFF], np.uint32)), workers=workers, num_sm=2),
        r"P-writer: a publication word has more than one writer",
    )


@pytest.mark.parametrize("mutation", ["cta", "relaxed", "weak_predicate"])
def test_unsigned_publication_validates_actual_acquire(monkeypatch, mutation):
    original = mk.contracts.Counter._take

    def bad_take(self, id, *, at=None):
        if self.publication != "eq" or self._publication_dtype != "uint32":
            return original(self, id, at=at)
        word, epoch = at
        value = txl.local_scalar("uint32")
        if mutation == "relaxed":
            txl.ptx.ld.relaxed.gpu.global_.u32(value, self.words.ptr_to([word]))
        else:
            predicate = value >= epoch if mutation == "weak_predicate" else value == epoch
            txl.cuda.wait_until(
                value,
                self.words.ptr_to([word]),
                predicate,
                scope="cta" if mutation == "cta" else "gpu",
                ptx_type="b32",
            )

    monkeypatch.setattr(mk.contracts.Counter, "_take", bad_take)
    error(
        check(*row_publication(), workers=2, num_sm=2),
        r"(?i)publication.*(acquire|predicate|wait|launch|scope)|Counter take did not wait on its counter word"
        r"|read inside a Counter ContractEnter is not part of its protocol",
    )
