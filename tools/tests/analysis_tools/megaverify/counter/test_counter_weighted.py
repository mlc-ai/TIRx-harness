import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.fixtures import mega_moe_weighted_dispatch_frontier as weighted
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


@pytest.mark.parametrize("corrupt_unit_delta", [False, True])
def test_unit_and_weighted_gives_share_one_counter(monkeypatch, corrupt_unit_delta):
    if corrupt_unit_delta:
        original = mk.contracts.Counter._give

        def bad_give(self, id, *, at=None, completion, tx=None, weight=None):
            return original(
                self,
                id,
                at=at,
                completion=completion,
                tx=tx,
                weight=2 if completion != "init" and weight is None else weight,
            )

        monkeypatch.setattr(mk.contracts.Counter, "_give", bad_give)

    @cuda_kernel(warps=1, grid=2, arch="sm_100a")
    def kernel(counter: txl.Tensor((1,), txl.u32)):
        cta, lane = txl.cta_id(), txl.lane_id()
        ready = mk.link(mk.contracts.Counter, counter)
        mk.give(ready, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_((cta == 0) & (lane == 0)), txl.then_():
            with mk.task("unit-arrivals", 0):
                mk.give(ready, 0, at=(0, 16), owns=())
        with txl.if_((cta == 1) & (lane == 0)), txl.then_():
            # The arrival and the wait in occurrences of their own (a give and its take belong to different Tile
            # occurrences).
            with mk.task("weighted-arrival", 0):
                mk.give(ready, 0, at=(0, 16), owns=(), weight=15)
            with mk.task("wait", 0):
                mk.take(ready, 0, at=(0, 16), owns=())

    report = check(kernel.func, dict(counter=np.zeros(1, np.uint32)), num_sm=2)
    if corrupt_unit_delta:
        error(report, r"(?i)(delta|weight)")
    else:
        clean(report)


@pytest.mark.parametrize("workers", [1, 2])
def test_dispatch_weighted_target(workers):
    clean(check(weighted.build_marked().func, weighted.inputs(), workers=workers, num_sm=3))


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("repeats", [2, 3])
def test_repeated_wait_reuses_only_its_actual_acquired_publication(workers, repeats):
    inputs = dict(
        counter=np.zeros(1, np.uint32),
        payload=np.zeros(64, np.uint32),
        observed=np.zeros(64, np.uint32),
    )
    clean(check(weighted.build_repeated(repeats=repeats).func, inputs, workers=workers, num_sm=3))


def test_padding_weight_does_not_publish_missing_payload():
    error(
        check(
            weighted.build_marked(unpublished_payload=True).func,
            weighted.inputs(),
            workers=2,
            num_sm=3,
        ),
        r"(?i)(permission|handoff|released|give|shares)",
    )


@pytest.mark.parametrize("mutation", ["weight", "relaxed", "cta", "predicate"])
def test_weighted_contract_checks_actual_operations(monkeypatch, mutation):
    original_give = mk.contracts.Counter._give
    if mutation == "predicate":

        def bad_take(self, id, *, at=None):
            value = txl.local_scalar("uint32")
            txl.cuda.wait_until(
                value, self.words.ptr_to([at[0]]), value == at[1], scope="gpu", ptx_type="b32"
            )

        monkeypatch.setattr(mk.contracts.Counter, "_take", bad_take)
    else:

        def bad_give(self, id, *, at=None, completion, tx=None, weight=None):
            if completion == "init":
                return original_give(self, id, at=at, completion=completion)
            value = txl.local_scalar("uint32")
            delta = weight + txl.uint32(1) if mutation == "weight" else weight
            order = "relaxed" if mutation == "relaxed" else "release"
            scope = "cta" if mutation == "cta" else "gpu"
            ptr = self.words.ptr_to([at[0]])
            txl.ptx[f"atom.{order}.{scope}.global.add.u32"](value, ptr, delta)

        monkeypatch.setattr(mk.contracts.Counter, "_give", bad_give)
    inputs = weighted.inputs()
    error(
        check(weighted.build_marked().func, inputs, workers=2, num_sm=3),
        r"(?i)(Counter|aligned word|outside|out.of.bounds|binding)",
    )


def test_weighted_contract_checks_actual_word(monkeypatch):
    original = mk.contracts.Counter._give

    def wrong_word(self, id, *, at=None, completion, tx=None, weight=None):
        if completion == "init":
            return original(self, id, at=at, completion=completion)
        value = txl.local_scalar("uint32")
        txl.ptx.atom.release.gpu.global_.add.u32(value, self.words.ptr_to([1]), weight)

    monkeypatch.setattr(mk.contracts.Counter, "_give", wrong_word)

    @cuda_kernel(warps=1, arch="sm_100a")
    def kernel(words: txl.Tensor((2,), txl.u32)):
        ready = mk.link(mk.contracts.Counter, words)
        mk.give(ready, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with mk.task("wrong-physical-counter-word", 0):
                mk.give(ready, 0, at=(0, 16), owns=(), weight=16)

    error(
        check(kernel.func, dict(words=np.zeros(2, np.uint32))), r"(?i)(Counter.*word|word.*Counter)"
    )


def serial_reducers(*, initial=True, wrong_initial_target=False, advanced=False):
    @cuda_kernel(warps=1, grid=3, arch="sm_100a")
    def kernel(words: txl.Tensor((1,), txl.i32), value: txl.Tensor((1,), txl.i32)):
        cta, lane = txl.cta_id(), txl.lane_id()
        ordered = mk.link(mk.contracts.Counter, words)
        if initial:
            with txl.if_((cta == 0) & (lane == 0)), txl.then_():
                mk.give(
                    ordered,
                    -1,
                    at=(0, 1 if wrong_initial_target else 0),
                    owns=W(value[:]),
                    completion="init",
                )
        if advanced:
            with txl.if_((cta == 0) & (lane == 0)), txl.then_():
                with mk.task("advance-before-initial-acquire", 0):
                    mk.give(ordered, 0, at=(0, 1), owns=())
        with txl.if_(lane == 0), txl.then_():
            with mk.task("serial-reducer", cta):
                mk.take(ordered, cta - 1, at=(0, cta), owns=W(value[:]))
                old = txl.local_scalar("int32")
                txl.ptx.ld.global_.s32(old, value.ptr_to([0]))
                txl.ptx.st.global_.s32(value.ptr_to([0]), old + 1)
                mk.give(ordered, cta, at=(0, cta + 1), owns=W(value[:]))

    return kernel.func


@pytest.mark.parametrize("workers", [1, 2])
def test_initial_acquire_observes_host_zero(workers):
    clean(
        check(
            serial_reducers(),
            dict(words=np.zeros(1, np.int32), value=np.zeros(1, np.int32)),
            workers=workers,
            num_sm=3,
        )
    )


def test_initial_zero_requires_explicit_payload_root():
    error(
        check(
            serial_reducers(initial=False),
            dict(words=np.zeros(1, np.int32), value=np.zeros(1, np.int32)),
            workers=2,
            num_sm=3,
        ),
        r"(?i)(give|initial)",
    )


def test_initial_zero_does_not_accept_nonzero_launch():
    error(
        check(
            serial_reducers(),
            dict(words=np.ones(1, np.int32), value=np.zeros(1, np.int32)),
            workers=2,
            num_sm=3,
        ),
        r"(?i)(initial|zero|launch|Counter)",
    )


def test_initial_zero_does_not_accept_an_advanced_counter():
    error(
        check(
            serial_reducers(advanced=True),
            dict(words=np.zeros(1, np.int32), value=np.zeros(1, np.int32)),
            # Either side of the early give: CTA 1's take succeeds while CTA 0's reducer still holds W.
            num_sm=3,
        ),
        r"a give binds generation .* of Counter link \d+ handoff \d+ after that handoff released|W needs every share",
    )


def test_initial_target_is_the_actual_launch_value():
    error(
        check(
            serial_reducers(wrong_initial_target=True),
            dict(words=np.zeros(1, np.int32), value=np.zeros(1, np.int32)),
            workers=2,
            num_sm=3,
        ),
        r"the word's launch value is 0, but the protocol declares 1 \(C-launch\)",
    )


def test_counter_requires_the_actual_wait(monkeypatch):
    monkeypatch.setattr(mk.contracts.Counter, "_take", lambda self, id, *, at=None: None)
    error(
        check(
            serial_reducers(),
            dict(words=np.zeros(1, np.int32), value=np.zeros(1, np.int32)),
            workers=2,
            num_sm=3,
        ),
        r"(?i)(wait|acquire|take.*Impl)",
    )


@pytest.mark.parametrize("join", [False, True])
def test_initial_zero_acquire_does_not_order_peer_lanes(join):
    @cuda_kernel(warps=1, arch="sm_100a")
    def kernel(words: txl.Tensor((1,), txl.i32), value: txl.Tensor((1,), txl.i32)):
        lane = txl.lane_id()
        ordered = mk.link(mk.contracts.Counter, words)
        with txl.if_(lane == 0), txl.then_():
            mk.give(ordered, -1, at=(0, 0), owns=W(value[:]), completion="init")
        with mk.task("initial-counter-peer-lane", 0):
            with txl.if_(lane == 0), txl.then_():
                mk.take(ordered, -1, at=(0, 0), owns=W(value[:]))
            if join:
                txl.cuda.warp_sync()
            with txl.if_(lane == 1), txl.then_():
                txl.ptx.st.global_.s32(value.ptr_to([0]), txl.int32(7))

    report = check(kernel.func, dict(words=np.zeros(1, np.int32), value=np.zeros(1, np.int32)))
    if join:
        clean(report)
    else:
        error(report, r"(?i)(access before take|unordered|permission)")
