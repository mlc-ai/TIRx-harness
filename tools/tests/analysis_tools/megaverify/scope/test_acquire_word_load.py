"""Actual raw acquire loads, including a successful first load, carry only lane-local HB."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.fixtures import alphamoe_row_publication_frontier as rows
from tests.analysis_tools.megaverify.support import check, clean, cluster_rank, cuda_kernel, error


@pytest.mark.parametrize("missing", ["writer", "reader"])
def test_raw_acquire_named_relay_requires_both_real_joins(missing):
    error(
        check(
            rows.build(
                rows=2, repeats=1, writer_join=missing != "writer", reader_join=missing != "reader"
            ).func,
            rows.inputs(rows=2),
            workers=2,
            num_sm=2,
        ),
        r"(?i)(unordered|race)",
    )


def scalar_publication(*, release=True, reader_join=True, wrong_word=False):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a", cluster=[2])
    def kernel(
        flags: txl.Tensor((2,), txl.u32),
        payload: txl.Tensor((32,), txl.u32),
        output: txl.Tensor((32,), txl.u32),
    ):
        lane = txl.lane_id()
        rank = cluster_rank([2])
        with txl.if_(rank == 0):
            with txl.then_():
                txl.ptx.st.global_.u32(payload.ptr_to([lane]), txl.uint32(7))
                txl.cuda.warp_sync()
                with txl.if_(lane == 0), txl.then_():
                    if release:
                        txl.ptx.st.release.gpu.global_.u32(flags.ptr_to([0]), txl.uint32(1))
                    else:
                        txl.ptx.st.relaxed.gpu.global_.u32(flags.ptr_to([0]), txl.uint32(1))
            with txl.else_():
                with txl.if_(lane == 0), txl.then_():
                    flag = txl.local_scalar(txl.u32)
                    txl.ptx.ld.acquire.gpu.global_.b32(flag, flags.ptr_to([1 if wrong_word else 0]))
                    with txl.while_(flag != 1):
                        txl.ptx.ld.acquire.gpu.global_.b32(
                            flag, flags.ptr_to([1 if wrong_word else 0])
                        )
                if reader_join:
                    txl.cuda.warp_sync()
                value = txl.local_scalar(txl.u32)
                txl.ptx.ld.global_.u32(value, payload.ptr_to([lane]))
                txl.ptx.st.global_.u32(output.ptr_to([lane]), value)

    return kernel.func


@pytest.mark.parametrize(
    "variant",
    [
        "peer_without_join",
        "wrong_word",
    ],
)
def test_acquire_load_needs_exact_release_and_reader_lane(variant):
    report = check(
        scalar_publication(
            release=variant != "relaxed",
            reader_join=variant != "peer_without_join",
            wrong_word=variant == "wrong_word",
        ),
        dict(
            flags=np.array([0, 1], np.uint32),
            payload=np.zeros(32, np.uint32),
            output=np.zeros(32, np.uint32),
        ),
        workers=2,
        num_sm=2,
    )
    if variant == "valid":
        clean(report)
    elif variant == "relaxed":
        error(report, r"no release publication was recorded")
    else:
        error(report, r"(?i)(unordered|race)")
