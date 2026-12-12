import json

import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    check,
    clean,
    cuda_kernel,
    init_barriers,
    lane0,
    read,
    write,
)
from tirx_harness import megaverify as mk


def _case(hint=None, *, wrong_phase=False, missing=False):
    @cuda_kernel(warps=2, grid=1)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((32,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar, wait_hint=hint)
        with lane0(0):
            with mk.task("producer", 0):
                mk.take(launch, 0, owns=W(data[:]))
                write(data, 0, 7)
                if not missing:
                    mk.give(ready, 0, at=(0, 0), owns=W(data[:]))
        with lane0(1):
            with mk.task("consumer", 0):
                mk.take(ready, 0, at=(0, int(wrong_phase)), owns=R(data[:]))
                read(data, 0)
                mk.give(launch, 0, owns=R(data[:]))

    return kernel.func


@pytest.mark.parametrize("hint", [None, "none", 0, 1, 200])
def test_polling_hints_preserve_the_real_handoff(hint):
    clean(check(_case(hint)))


@pytest.mark.parametrize("hint", ["none", 1, 200])
@pytest.mark.parametrize("failure", ["phase", "producer"])
def test_polling_hints_cannot_replace_missing_phase_completion(hint, failure):
    r = check(_case(hint, wrong_phase=failure == "phase", missing=failure == "producer"))
    assert r.verdict != "clean", json.dumps(r.to_dict())
    assert any(
        word in json.dumps(r.to_dict()).lower()
        for word in ("phase", "handoff", "give", "blocked", "deadlock")
    )


@pytest.mark.parametrize("hint", [-1, 2**32, True, 1.5, "spin"])
def test_wait_hint_must_be_a_static_ptx_uint32_or_none(hint):
    with pytest.raises(ValueError, match="static uint32"):
        _case(hint)


def test_dynamic_wait_hint_is_rejected():
    with pytest.raises(ValueError, match="static uint32"):

        @cuda_kernel(warps=1, grid=1)
        def kernel():
            pool = txl.smem_pool()
            bar = txl.MBarrier(pool, 1)
            mk.link(mk.contracts.Mbarrier, bar, wait_hint=txl.lane_id())
