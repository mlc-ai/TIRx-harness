"""Overlapping read pieces of one take hold each byte once; every byte returns exactly once."""

import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    check,
    clean,
    cuda_kernel,
    error,
    read,
    write,
)
from tirx_harness import megaverify as mk


def _partial(*, missing=False, outside=False, coarse_init=False):
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((4,), txl.i32)
        pool.commit()
        launch = mk.link()
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with mk.task("initialize", 0):
                mk.take(launch, 0, owns=W(data[:]))
                for i in range(4):
                    write(data, i, 1)
                if coarse_init:
                    mk.give(launch, 0, owns=W(data[:]))
                else:
                    for i in range(4):
                        mk.give(launch, 0, owns=W(data[i : i + 1]))
            with mk.task("overlapping_read_roles", 0):
                mk.take(launch, 0, owns=(R(data[0:2]), R(data[1:3])))
                read(data, 1)
                read(data, 2)
                if outside:
                    read(data, 3)
                mk.give(launch, 0, owns=R(data[0:2]))
                if not missing:
                    mk.give(launch, 0, owns=R(data[2:3]))
            with mk.task("reclaim", 0):
                mk.take(launch, 0, owns=W(data[:]))
                for i in range(4):
                    write(data, i, 2)
                mk.give(launch, 0, owns=W(data[:]))

    return kernel.func


@pytest.mark.parametrize("coarse_init", [False, True])
def test_partial_overlap_read_rejoins(coarse_init):
    clean(check(_partial(coarse_init=coarse_init)))


@pytest.mark.parametrize("coarse_init", [False, True])
def test_missing_partial_reader_is_rejected(coarse_init):
    error(
        check(_partial(missing=True, coarse_init=coarse_init)),
        r"(live shares|held|Held|returned|unreturned)",
    )


@pytest.mark.parametrize("coarse_init", [False, True])
def test_access_outside_both_readers_is_rejected(coarse_init):
    error(check(_partial(outside=True, coarse_init=coarse_init)), r"(permission|Held|cover)")
