"""Sense-reversing Counter rounds: impl-contracts §8."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import R, W

GRID = 4


def _barrier(
    *,
    rounds=2,
    launch=0,
    flippers=1,
    delta=None,
    waiter=False,
    cta_scope=False,
    trailing=False,
    unreturned=False,
):
    @cuda_kernel(warps=1, grid=GRID, arch="sm_100a")
    def kernel(
        word: txl.Tensor((1,), txl.u32),
        slot: txl.Tensor((GRID,), txl.u32),
        total: txl.Tensor((GRID,), txl.u32),
    ):
        cta, lane = txl.cta_id(), txl.lane_id()
        launcher = mk.link()
        grid = mk.link(mk.contracts.Counter, word, sense=True)
        if delta is not None or cta_scope:
            give, take = grid.contract._give, grid.contract._take

            def bad_give(id, *, at=None, completion, tx=None, weight=None, flip=None):
                if delta is None:
                    return give(id, at=at, completion=completion, flip=flip)
                txl.ptx.atom.release.gpu.global_.add.u32(
                    grid.contract._old,
                    word.ptr_to([0]),
                    txl.Select(flip, txl.uint32(0x80000000 - (GRID - 1)), txl.uint32(delta)),
                )

            def bad_take(id, *, at=None):
                if not cta_scope:
                    return take(id, at=at)
                value = txl.local_scalar("uint32")
                txl.cuda.wait_until(
                    value,
                    word.ptr_to([0]),
                    txl.bitwise_and(
                        txl.bitwise_xor(value, grid.contract._old), txl.uint32(0x80000000)
                    )
                    != txl.uint32(0),
                    scope="cta",
                    ptx_type="b32",
                )

            grid.contract._give, grid.contract._take = bad_give, bad_take

        def round_body(r):
            if r % 2 == 0:
                acc = txl.local_scalar("uint32", init=txl.uint32(0))
                value = txl.local_scalar("uint32")
                for c in range(GRID):
                    txl.ptx.ld.global_.u32(value, slot.ptr_to([c]))
                    txl.assign(acc, acc + value)
                txl.ptx.st.global_.u32(total.ptr_to([cta]), acc)
            else:
                txl.ptx.st.global_.u32(slot.ptr_to([cta]), txl.cast(cta + 10 * r, "uint32"))

        with txl.if_(lane == 0), txl.then_():
            mine = W(slot[cta : cta + 1])
            every = R(slot[0:GRID])
            # Each round's give ends a Task and its take opens the next: a give and its take belong to different
            # Tile occurrences. The CTA's total crosses each cut through the launch.
            mine_total = W(total[cta : cta + 1])
            for r in range(rounds):
                with mk.task("work" if r == 0 else "round", cta if r == 0 else (cta, r - 1)):
                    if r == 0:
                        mk.take(launcher, 0, owns=(mine, mine_total))
                        txl.ptx.st.global_.u32(slot.ptr_to([cta]), txl.cast(cta + 1, "uint32"))
                    else:
                        mk.take(grid, r - 1, at=(0, GRID), owns=every if (r - 1) % 2 == 0 else mine)
                        mk.take(launcher, r, owns=mine_total)
                        round_body(r - 1)
                    given = mine if r % 2 == 0 else every
                    if unreturned and r == 0:
                        given = W(slot[cta : cta + txl.Select(cta == 1, 0, 1)])
                    mk.give(grid, r, at=(0, GRID), flip=cta < flippers, owns=given)
                    mk.give(launcher, r + 1, owns=mine_total)
            with mk.task("round", (cta, rounds - 1)):
                mk.take(
                    grid, rounds - 1, at=(0, GRID), owns=every if (rounds - 1) % 2 == 0 else mine
                )
                mk.take(launcher, rounds, owns=mine_total)
                round_body(rounds - 1)
                if trailing:
                    with txl.if_(cta == 0), txl.then_():
                        mk.give(grid, rounds, at=(0, GRID), flip=True, owns=())
                mk.give(launcher, 0, owns=((every if rounds % 2 else mine), mine_total))
        if waiter:
            with txl.if_((cta == 0) & (lane == 1)), txl.then_(), mk.task("waiter", 0):
                mk.take(grid, 0, at=(0, GRID), owns=())

    return kernel.func, {
        "word": np.array([launch], np.uint32),
        "slot": np.zeros(GRID, np.uint32),
        "total": np.zeros(GRID, np.uint32),
    }


@pytest.mark.parametrize("rounds", [1, 2, 3])
@pytest.mark.parametrize("launch", [0, 0x80000000])
@pytest.mark.parametrize("workers", [1, 2])
def test_rounds_hand_over_every_cta_payload(rounds, launch, workers):
    clean(check(*_barrier(rounds=rounds, launch=launch), workers=workers, num_sm=GRID))


def test_launch_value_needs_zero_low_bits():
    error(
        check(*_barrier(launch=5), workers=2, num_sm=GRID),
        r"launch value 0x5 has nonzero low 31 bits",
    )


def test_a_round_has_exactly_one_flipper():
    error(
        check(*_barrier(flippers=2), workers=2, num_sm=GRID), r"round 0 has more than one flipper"
    )


def test_a_round_without_flipper_is_rejected():
    error(
        check(*_barrier(flippers=0), workers=2, num_sm=GRID),
        r"round 0 completed without its flipper",
    )


def test_a_wrong_unit_add_is_rejected():
    error(
        check(*_barrier(delta=2), workers=2, num_sm=GRID),
        r"a sense give added 0x2, neither 1 nor the flip",
    )


def test_a_take_without_a_give_of_its_own_is_rejected():
    # S-take (spec decisions #90): the take compares with what its thread's last sense give read; lane 1 of CTA 0
    # gave nothing.
    error(check(*_barrier(rounds=1, waiter=True), workers=2, num_sm=GRID), r"S-take")


def test_the_wait_needs_gpu_scope():
    error(check(*_barrier(cta_scope=True), workers=2, num_sm=GRID), r"GPU-scope acquire")


def test_the_launch_cannot_end_inside_a_round():
    error(
        check(*_barrier(trailing=True), workers=2, num_sm=GRID),
        r"ends inside round \d+ \(1 of 4 gives\)",
    )


def test_a_round_hands_over_only_what_was_given():
    error(
        check(*_barrier(unreturned=True), workers=2, num_sm=GRID),
        r"live W shares of which 0 are given to it",
    )


def test_sense_needs_uint32_words_and_no_reset():
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="uint32"):
        mk.contracts.Counter(SimpleNamespace(dtype="int32"), sense=True)
    with pytest.raises(ValueError, match="never reset"):
        mk.contracts.Counter(SimpleNamespace(dtype="uint32"), sense=True).init(at=0)
