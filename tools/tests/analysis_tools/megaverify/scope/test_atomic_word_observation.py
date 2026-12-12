"""An observed atomic value is data, not a publication of other memory (PTX memory consistency model)."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import check, clean, cuda_kernel, error


def _snapshot(*, read_payload=False, release=False):
    @cuda_kernel(warps=3, arch="sm_100a", grid=1)
    def kernel(
        word: txl.Tensor((1,), txl.u64),
        data: txl.Tensor((2,), txl.u32),
        output: txl.Tensor((1,), txl.u32),
    ):
        cta = txl.warp_id()
        with txl.if_(txl.lane_id() == 0), txl.then_():
            value = txl.local_scalar("uint64")
            with txl.if_(cta < 2):
                with txl.then_():
                    txl.ptx.st.global_.u32(data.ptr_to([cta]), txl.cast(cta + 7, "uint32"))
                    order = "release" if release else "relaxed"
                    txl.ptx[f"atom.{order}.sys.global.add.u64"](
                        value,
                        word.ptr_to([0]),
                        txl.bitwise_or(txl.uint64(1 << 32), txl.cast(cta + 1, "uint64")),
                    )
                with txl.else_():
                    txl.cuda.wait_until(
                        value,
                        word.ptr_to([0]),
                        txl.cast(txl.shift_right(value, 32), "int32") == 2,
                        scope="sys",
                        ptx_type="u64",
                    )
                    if read_payload:
                        unrelated = txl.local_scalar("uint32")
                        txl.ptx.ld.global_.u32(unrelated, data.ptr_to([0]))
                        txl.ptx.st.global_.u32(output.ptr_to([0]), unrelated)
                    else:
                        txl.ptx.st.global_.u32(output.ptr_to([0]), txl.cast(value, "uint32"))

    return kernel.func, dict(
        word=np.zeros(1, np.uint64), data=np.zeros(2, np.uint32), output=np.zeros(1, np.uint32)
    )


@pytest.mark.parametrize("workers", [1, 2])
def test_relaxed_atomic_count_returns_its_same_word_value(workers):
    clean(check(*_snapshot(), workers=workers, num_sm=3))


@pytest.mark.parametrize("workers", [1, 2])
def test_actual_multi_cta_scheduler_count_uses_one_observation(workers):
    from tests.analysis_tools.megaverify.fixtures.mega_moe_protocol_frontier import (
        build_count_snapshot,
    )

    clean(
        check(
            build_count_snapshot().func,
            dict(counter=np.zeros(1, np.uint64), observed=np.zeros(1, np.uint32)),
            workers=workers,
            num_sm=3,
        )
    )


@pytest.mark.parametrize("workers", [1, 2])
def test_relaxed_atomic_count_does_not_publish_separate_payload(workers):
    error(check(*_snapshot(read_payload=True), workers=workers, num_sm=3), "(?i)race|unordered")


def test_explicit_counter_cannot_replace_its_release_with_relaxed_rmw(monkeypatch):
    from tests.analysis_tools.megaverify.counter.test_counter_named_relay import relay
    from tirx_harness.megaverify.contracts import Counter

    def bad_give(self, id, *, at=None, completion, tx=None):
        old = txl.local_scalar("int32")
        txl.ptx.atom.relaxed.gpu.global_.add.s32(old, self.words.ptr_to([at[0]]), txl.int32(1))

    monkeypatch.setattr(Counter, "_give", bad_give)
    error(check(*relay(), workers=2, num_sm=2), "a Counter give must be a GPU-scope release RMW")
