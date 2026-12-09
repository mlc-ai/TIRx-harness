import re

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megacheck.support import check, clean, cuda_kernel, error
from tirx_harness import megacheck as mk
from tirx_harness.megacheck.permission import R, W


def _counter_case(
    *,
    words=1,
    vector_reset=False,
    missing_join=False,
    bad_reset=None,
    initial_reset=False,
    reset_lane_base=0,
    reset_otherwarp=False,
):
    """The giver and the takers hold R on the counter words; the join hands those shares to CTA 2, whose reset
    holds W of a later epoch, so every give and take of the word happens before the reset (C-reset-order).
    With ``initial_reset`` CTA 0 first resets each word under W from the launch; CTA 1 cannot take a share of the
    word from the launch beside that W, so the giver hands its share to CTA 1 with the payload."""

    @cuda_kernel(warps=2, grid=3, arch="sm_100a")
    def kernel(
        counter: txl.Tensor((words,), txl.u32),
        payload: txl.Tensor((words, 32), txl.u32),
        output: txl.Tensor((words, 32), txl.u32),
        terminal: txl.Tensor((1,), txl.u32),
    ):
        cta, warp, lane = txl.cta_id(), txl.warp_id(), txl.lane_id()
        launch = mk.link()
        ready = mk.link(mk.contracts.Counter, counter)
        joined = mk.link(mk.contracts.Counter, terminal)
        mk.give(joined, -1, at=(0, 0), owns=(), completion="init")
        if bad_reset is not None:

            def corrupt_init(*, at=None):
                if bad_reset == "missing_store":
                    return
                index = 1 - at if bad_reset == "wrong_word" else at
                value = 1 if bad_reset == "nonzero" else 0
                if bad_reset == "partial":
                    with txl.if_(lane == 0), txl.then_():
                        txl.ptx.st.release.gpu.global_.u32(counter.ptr_to([index]), txl.uint32(0))
                elif bad_reset == "nonzero_last":
                    txl.ptx.st.release.gpu.global_.u32(
                        counter.ptr_to([index]), txl.cast(lane == words - 1, "uint32")
                    )
                elif bad_reset == "relaxed":
                    txl.ptx.st.relaxed.gpu.global_.u32(counter.ptr_to([index]), txl.uint32(0))
                elif bad_reset == "weak":
                    txl.ptx.st.global_.u32(counter.ptr_to([index]), txl.uint32(0))
                elif bad_reset == "cta_scope":
                    txl.ptx.st.release.cta.global_.u32(counter.ptr_to([index]), txl.uint32(0))
                else:
                    txl.ptx.st.release.gpu.global_.u32(counter.ptr_to([index]), txl.uint32(value))
                    if bad_reset == "duplicate":
                        txl.ptx.st.release.gpu.global_.u32(
                            counter.ptr_to([index]), txl.uint32(value)
                        )

            ready.contract.init = corrupt_init
        with txl.if_((cta == 0) & (warp == 0)), txl.then_():
            if initial_reset:
                with txl.if_(lane == 0), txl.then_():
                    for word in range(words):
                        with mk.task("initial_word_reset", word):
                            mk.take(launch, word, owns=W(counter[word : word + 1]))
                            mk.init(ready, at=word)
                            mk.give(launch, word, owns=W(counter[word : word + 1]))
            for word in range(words):
                with mk.task("source_word", word):
                    with txl.if_(lane == 0), txl.then_():
                        mk.take(launch, word, owns=R(counter[word : word + 1]))
                    mk.take(launch, word, owns=W(payload[word, lane : lane + 1]))
                    txl.ptx.st.global_.u32(
                        payload.ptr_to([word, lane]),
                        txl.uint32(word * 32) + txl.cast(lane + 1, "uint32"),
                    )
                    txl.cuda.warp_sync()
                    with txl.if_(lane == 0), txl.then_():
                        if initial_reset:
                            mk.give(
                                ready,
                                word,
                                at=(word, 32),
                                owns=(W(payload[word, :]), R(counter[word : word + 1])),
                                weight=32,
                            )
                        else:
                            mk.give(ready, word, at=(word, 32), owns=W(payload[word, :]), weight=32)
                            mk.give(launch, word, owns=R(counter[word : word + 1]))
        with txl.if_((cta == 1) & (warp == 0)), txl.then_():
            for word in range(words):
                with mk.task("consume_word", word):
                    if initial_reset:
                        mk.take(
                            ready,
                            word,
                            at=(word, 32),
                            owns=(
                                R(payload[word, lane : lane + 1]),
                                R(counter[word : word + txl.Select(lane == 0, 1, 0)]),
                            ),
                        )
                    else:
                        with txl.if_(lane == 0), txl.then_():
                            mk.take(launch, word, owns=R(counter[word : word + 1]))
                        txl.cuda.warp_sync()
                        mk.take(ready, word, at=(word, 32), owns=R(payload[word, lane : lane + 1]))
                    mk.take(launch, word, owns=W(output[word, lane : lane + 1]))
                    value = txl.local_scalar("uint32")
                    txl.ptx.ld.global_.u32(value, payload.ptr_to([word, lane]))
                    txl.ptx.st.global_.u32(output.ptr_to([word, lane]), value)
                    # Every lane's take and store precede the Tile's gives to the launch.
                    txl.cuda.warp_sync()
                    mk.give(
                        launch,
                        word,
                        owns=(R(payload[word, lane : lane + 1]), W(output[word, lane : lane + 1])),
                    )
                    with txl.if_(lane == 0), txl.then_():
                        mk.give(launch, word, owns=R(counter[word : word + 1]))
        if not missing_join:
            with txl.if_((cta < 2) & (warp == 0) & (lane == 0)), txl.then_():
                with mk.task("terminal_join", cta):
                    mk.take(launch, 0, owns=R(counter[:]))
                    mk.give(joined, 0, at=(0, 2), owns=R(counter[:]))
        with txl.if_(cta == 2 if reset_otherwarp else ((cta == 2) & (warp == 0))), txl.then_():
            with mk.task("terminal_word_reset", 0):
                if not missing_join:
                    with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                        mk.take(joined, 0, at=(0, 2), owns=W(counter[:]))
                    if reset_otherwarp:
                        txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
                    else:
                        txl.cuda.warp_sync()
                if reset_otherwarp:
                    with txl.if_(lane == warp), txl.then_():
                        mk.init(ready, at=0)
                elif vector_reset:
                    with (
                        txl.if_((lane >= reset_lane_base) & (lane < reset_lane_base + words)),
                        txl.then_(),
                    ):
                        mk.init(ready, at=lane - reset_lane_base)
                else:
                    with txl.if_(lane == 0), txl.then_():
                        for word in range(words):
                            mk.init(ready, at=word)

    return kernel.func, dict(
        counter=np.zeros(words, np.uint32),
        payload=np.zeros((words, 32), np.uint32),
        output=np.zeros((words, 32), np.uint32),
        terminal=np.zeros(1, np.uint32),
    )


def _window_case(*, late_give=False, wrong_resource=False):
    @cuda_kernel(warps=2, grid=1, arch="sm_100a")
    def kernel(counter: txl.Tensor((32,), txl.u32), other: txl.Tensor((32,), txl.u32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        ready = mk.link(mk.contracts.Counter, counter)

        def delayed_init(*, at=None):
            target = other if wrong_resource else counter
            txl.ptx.st.release.gpu.global_.u32(target.ptr_to([at]), txl.uint32(0))
            # The two joins hold the Impl open around the peer's word-0 give.
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(64))

        ready.contract.init = delayed_init
        launch = mk.link()
        # Barrier 0 hands the giver's share of word 0 to the resetting warp (C-reset-order).
        joined = mk.link(mk.contracts.NamedBarrier, count=64, rendezvous=True)
        with txl.if_(warp == 1), txl.then_():
            with mk.task("before-reset", 0):
                with txl.if_(lane == 0), txl.then_():
                    mk.take(launch, 0, owns=R(counter[0:1]))
                    mk.give(ready, 0, at=(0, 1), owns=())
                    if not late_give:
                        mk.give(ready, 1, at=(0, 2), owns=())
                mk.give(joined, 0, at=(0,), owns=R(counter[0 : txl.Select(lane == 0, 1, 0)]))
            # The join's take in an occurrence of its own (a give and its take belong to different Tile occurrences).
            with mk.task("before-reset_join", 0):
                mk.take(joined, 0, at=(0,), owns=())
        with txl.if_(warp == 0), txl.then_():
            # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
            # belong to different Tile occurrences).
            with mk.task("actual-reset_arrive", 0):
                mk.give(joined, 0, at=(0,), owns=())
            with mk.task("actual-reset", 0):
                mk.take(joined, 0, at=(0,), owns=W(counter[0:1]))
                mk.take(launch, 0, owns=W(counter[1:32]))
                mk.init(ready, at=lane)
        with txl.if_(warp == 1), txl.then_():
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(64))
            if late_give:
                with txl.if_(lane == 0), txl.then_():
                    with mk.task("after-store-before-close", 1):
                        mk.give(ready, 1, at=(0, 2), owns=())
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(64))

    return kernel.func, dict(counter=np.zeros(32, np.uint32), other=np.zeros(32, np.uint32))


COUNTER_CASES = [
    ("four_words_vector", dict(words=4, vector_reset=True), None),
    ("nonzero_lane_start", dict(words=2, vector_reset=True, reset_lane_base=30), None),
    ("initial_and_terminal", dict(words=2, vector_reset=True, initial_reset=True), None),
    ("different_warp_participants", dict(reset_otherwarp=True), None),
    (
        "vector_wrong_word",
        dict(words=2, vector_reset=True, bad_reset="wrong_word"),
        "does not address the link's declared Counter word",
    ),
    (
        "vector_partial",
        dict(words=2, vector_reset=True, bad_reset="partial"),
        "the launch does not end with its reset",
    ),
    (
        "vector_one_nonzero",
        dict(words=2, vector_reset=True, bad_reset="nonzero_last"),
        "the Counter reset stores 1, not 0",
    ),
    ("duplicate_store", dict(bad_reset="duplicate"), "exactly one zero store per declared lane"),
    ("relaxed_store", dict(bad_reset="relaxed"), None),
    ("cta_scope", dict(bad_reset="cta_scope"), "requires a GPU-scope strong zero store"),
    ("weak_store", dict(bad_reset="weak"), "requires a GPU-scope strong zero store"),
]
WINDOW_CASES = [
    ("give_before_store", {}, None),
    # The give follows the reset only through the Impl's raw barrier, which orders no Tiles: C-reset-order reports
    # it before launch end would.
    ("give_between_store_and_close", dict(late_give=True), "C-reset-order: the give"),
    (
        "wrong_resource",
        dict(wrong_resource=True),
        "does not address the link's declared Counter word",
    ),
]


def _assert_result(report, diagnostic):
    if diagnostic is None:
        clean(report)
    else:
        error(report, re.escape(diagnostic))


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(
    "label,options,diagnostic", COUNTER_CASES, ids=[x[0] for x in COUNTER_CASES]
)
def test_counter_init_actual_words(workers, label, options, diagnostic):
    func, inputs = _counter_case(**options)
    _assert_result(check(func, inputs, num_sm=3, workers=workers), diagnostic)


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("label,options,diagnostic", WINDOW_CASES, ids=[x[0] for x in WINDOW_CASES])
def test_counter_reset_closure_does_not_hide_a_later_give(workers, label, options, diagnostic):
    func, inputs = _window_case(**options)
    _assert_result(check(func, inputs, num_sm=3, workers=workers), diagnostic)


@pytest.mark.parametrize(
    "fault", [None, "missing_reset", "missing_initial_give", "stale_host_word"]
)
def test_host_initialization_is_declared_per_word(fault):
    @cuda_kernel(warps=1, arch="sm_100a")
    def kernel(counter: txl.Tensor((2,), txl.u32)):
        ready = mk.link(mk.contracts.Counter, counter)
        if fault != "missing_initial_give":
            mk.give(ready, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with mk.task("two-counter-lifecycles", 0):
                mk.give(ready, 0, at=(0, 1), owns=())
                mk.give(ready, 0, at=(1, 1), owns=())
            if fault != "missing_reset":
                # The reset follows the lane's own take of the word's last write (C-reset-order), in an occurrence
                # of its own (a give and its take belong to different Tile occurrences).
                with mk.task("two-counter-reset", 0):
                    mk.take(ready, 0, at=(1, 1), owns=())
                    mk.init(ready, at=1)

    report = check(
        kernel.func, dict(counter=np.array([1 if fault == "stale_host_word" else 0, 0], np.uint32))
    )
    if fault == "stale_host_word":
        error(
            report, r"C-count: a Counter give added 2 to its word \(0 -> 2\), but declares weight 1"
        )
    elif fault == "missing_reset":
        error(
            report,
            r"word allocation#\d+:\[4, 8\) counted from its launch value but the launch does not end with its reset",
        )
    elif fault == "missing_initial_give":
        error(
            report,
            r"word allocation#\d+:\[0, 4\) counted from its launch value but the launch does not end with its reset",
        )
    else:
        clean(report)


@pytest.mark.parametrize("fault", [None, "missing_init_give", "stale_host_word"])
def test_init_give_declared_after_the_take(fault):
    """The init give emits no instruction: it is the launch's, whichever thread declares it and whenever."""

    @cuda_kernel(warps=1, grid=2, arch="sm_100a")
    def kernel(counter: txl.Tensor((1,), txl.u32), started: txl.Tensor((1,), txl.u32)):
        cta, lane = txl.cta_id(), txl.lane_id()
        ready = mk.link(mk.contracts.Counter, counter)
        taken = mk.link(mk.contracts.Counter, started)
        mk.give(taken, -1, at=(0, 0), owns=(), completion="init")
        with txl.if_((cta == 1) & (lane == 0)), txl.then_():
            with mk.task("take", 0):
                mk.take(ready, 0, at=(0, 0), owns=())
                mk.give(taken, 0, at=(0, 1), owns=())
        with txl.if_((cta == 0) & (lane == 0)), txl.then_():
            with mk.task("declare", 0):
                mk.take(taken, 0, at=(0, 1), owns=())
            if fault != "missing_init_give":
                mk.give(ready, 0, at=(0, 0), owns=(), completion="init")

    report = check(
        kernel.func,
        dict(
            counter=np.array([3 if fault == "stale_host_word" else 0], np.uint32),
            started=np.zeros(1, np.uint32),
        ),
    )
    if fault == "missing_init_give":
        error(report, r"no give of this handoff reached the take \(C-count\)")
    elif fault == "stale_host_word":
        error(report, r"the word's launch value is 3, but the protocol declares 0 \(C-launch\)")
    else:
        clean(report)
