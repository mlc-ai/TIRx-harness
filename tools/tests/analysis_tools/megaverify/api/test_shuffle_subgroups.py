"""PTX shfl.sync permits disjoint member masks at one instruction site."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def _paired_values(item, reads, scalars):
    del item, reads, scalars
    return {"out": np.arange(32, dtype=np.uint32) ^ 1}


def _shuffle(*, defect=None):
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(out: txl.Tensor((32,), txl.u32)):
        lane = txl.lane_id()
        launcher = mk.link()
        with mk.task("subgroup_shuffle", ref=_paired_values, tol=(0, 0)):
            mk.take(launcher, 0, owns=W(out))
            members = txl.alloc_local((1,), "uint32")
            txl.assign(members[0], txl.uint32(3) << txl.cast((lane // 2) * 2, "uint32"))
            if defect == "zero":
                txl.assign(members[0], txl.uint32(0))
            elif defect == "missing_self":
                txl.assign(members[0], txl.uint32(0xFFFFFFFE))
            elif defect == "disagree":
                with txl.if_(lane == 0), txl.then_():
                    txl.assign(members[0], txl.uint32(7))
            value = txl.local_scalar(txl.u32)
            selector = 2 if defect == "other_group" else 1
            if defect == "inactive":
                with txl.if_(lane < 31), txl.then_():
                    txl.ptx.shfl_sync.bfly.b32(
                        value,
                        txl.cast(lane, "uint32"),
                        txl.uint32(selector),
                        txl.uint32(31),
                        members[0],
                    )
                    txl.ptx.st.global_.u32(out.ptr_to([lane]), value)
            else:
                txl.ptx.shfl_sync.bfly.b32(
                    value,
                    txl.cast(lane, "uint32"),
                    txl.uint32(selector),
                    txl.uint32(31),
                    members[0],
                )
                txl.ptx.st.global_.u32(out.ptr_to([lane]), value)

    return kernel.func


def test_disjoint_shuffle_member_masks_execute():
    clean(check(_shuffle(), {"out": np.zeros(32, dtype=np.uint32)}))


def _half_warp_shuffle():
    """A full member mask executed by lanes 0-15 only: every lane reads a lane that executes the shuffle. PTX waits
    only for non-exited member threads."""

    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(out: txl.Tensor((32,), txl.u32)):
        lane = txl.lane_id()
        launcher = mk.link()
        with txl.if_(lane < 16), txl.then_():
            with mk.task("half_warp", lane):
                mk.take(launcher, lane, owns=W(out[lane : lane + 1]))
                value = txl.local_scalar(txl.u32)
                txl.ptx.shfl_sync.bfly.b32(
                    value,
                    txl.cast(lane, "uint32"),
                    txl.uint32(1),
                    txl.uint32(31),
                    txl.uint32(0xFFFFFFFF),
                )
                txl.ptx.st.global_.u32(out.ptr_to([lane]), value)
                mk.give(launcher, lane, owns=W(out[lane : lane + 1]))

    return kernel.func


def test_a_member_mask_may_name_lanes_not_executing_the_shuffle():
    clean(check(_half_warp_shuffle(), {"out": np.zeros(32, dtype=np.uint32)}))


@pytest.mark.parametrize(
    "defect,message",
    [
        ("zero", "participant mask must not be zero"),
        ("missing_self", "executing lane 0 is absent"),
        ("disagree", "participant masks disagree"),
        # Lane 30 reads lane 31, which does not execute the shuffle: undefined (PTX shfl.sync).
        ("inactive", "warp shuffle reads a non-participant lane"),
        ("other_group", "warp shuffle reads a non-participant lane"),
    ],
)
def test_disjoint_shuffle_masks_do_not_relax_invalid_participants(defect, message):
    error(check(_shuffle(defect=defect), {"out": np.zeros(32, dtype=np.uint32)}), message)
