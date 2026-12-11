import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check_sequence
from tirx_harness.megaverify.permission import W


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("workers", [1, 2])
def test_last_arrival_result_across_rounds(weighted, workers):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a")
    def kernel(word: txl.Tensor((2,), txl.u32), winners: txl.Tensor((6,), txl.i32)):
        cta, lane = txl.cta_id(), txl.lane_id()
        launcher = mk.link()
        count = mk.link(mk.contracts.Counter, word)
        mk.give(count, -1, at=(0, 0), owns=(), completion="init")
        mk.give(count, -2, at=(1, 0), owns=(), completion="init")
        with txl.if_(lane == 0), txl.then_():
            with txl.serial(3) as round_id:
                target = (round_id + 1) * (3 if weighted else 2)
                index = round_id * 2 + cta
                with mk.task("contribute", (round_id, cta)):
                    mk.take(launcher, index, owns=W(winners[index : index + 1]))
                    last = mk.give(
                        count,
                        round_id,
                        at=(0, target),
                        owns=(),
                        weight=cta + 1 if weighted else None,
                    )
                    txl.ptx.st.global_.s32(winners.ptr_to([index]), txl.cast(last, "int32"))
                    mk.give(launcher, index, owns=W(winners[index : index + 1]))
                # Each round's take opens the next Task (a give and its take belong to different Tile occurrences).
                with mk.task("second", (round_id, cta)):
                    mk.take(count, round_id, at=(0, target), owns=())
                    mk.give(
                        count,
                        round_id + 3,
                        at=(1, target),
                        owns=(),
                        weight=cta + 1 if weighted else None,
                    )
                with mk.task("done", (round_id, cta)):
                    mk.take(count, round_id + 3, at=(1, target), owns=())

    report = check_sequence(
        [(kernel.func, dict(word=np.zeros(2, np.uint32), winners=np.full(6, -1, np.int32)))],
        capture=("word", "winners"),
        max_workers=workers,
        num_sm=2,
    ).to_dict()
    assert report["verdict"] == "clean", report
    outputs = {
        name: np.frombuffer(bytes.fromhex(value["data_hex"]), dtype=value["dtype"])
        for name, value in report["outputs"].items()
    }
    winners = outputs["winners"].reshape(3, 2)
    assert np.isin(winners, (0, 1)).all(), winners
    np.testing.assert_array_equal(winners.sum(axis=1), [1, 1, 1])
    np.testing.assert_array_equal(outputs["word"], [9 if weighted else 6] * 2)
