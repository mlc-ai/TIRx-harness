import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def _fixture(*, grant=True, partial=False, before_loop=False):
    @cuda_kernel(warps=1, grid=2, arch="sm_100a")
    def kernel(
        active: txl.Tensor((txl.int64(),), txl.i32), out: txl.Tensor((txl.int64(),), txl.i32)
    ):
        cta = txl.cta_id()
        lane = txl.lane_id()
        launch = mk.link()
        flag = txl.local_scalar("int32")
        txl.ptx.ld.global_.s32(flag, active.ptr_to([cta]))
        cond = txl.And(flag == 0, lane < 16) if partial else flag == 0
        with txl.if_(cond), txl.then_():
            if before_loop:
                with txl.serial(2, unroll=False) as i:
                    with mk.task("zero_before_return", (cta, lane, i)):
                        mk.take(
                            launch,
                            cta * 32 + lane,
                            owns=W(out[cta * 32 + lane : cta * 32 + lane + 1]),
                        )
                        txl.ptx.st.global_.s32(out.ptr_to([cta * 32 + lane]), txl.int32(0))
                        mk.give(
                            launch,
                            cta * 32 + lane,
                            owns=W(out[cta * 32 + lane : cta * 32 + lane + 1]),
                        )
            txl.return_(txl.int32(0))
        shuffled = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.bfly.b32(
            shuffled,
            txl.cast(lane, "uint32"),
            txl.uint32(1),
            txl.uint32(31),
            txl.uint32(0xFFFFFFFF),
        )
        with mk.task("remaining_live_lanes", cta * 32 + lane):
            index = cta * 32 + lane
            mk.take(launch, 0, owns=W(out[index : index + 1]) if grant else ())
            txl.ptx.st.global_.s32(out.ptr_to([index]), txl.int32(7))
            mk.give(launch, 0, owns=W(out[index : index + 1]) if grant else ())

    return kernel.func


def test_returned_warp_does_not_create_later_tiles():
    clean(check(_fixture(), {"active": np.array([0, 1], np.int32), "out": np.zeros(64, np.int32)}))


def test_partial_warp_return_leaves_the_live_lanes():
    # The returned lanes leave the warp: shfl.sync waits only for the
    # non-exited threads of its membermask (PTX ISA, shfl.sync).
    clean(
        check(
            _fixture(partial=True),
            {"active": np.array([0, 1], np.int32), "out": np.zeros(64, np.int32)},
        )
    )


def test_live_lanes_still_need_permission():
    error(
        check(
            _fixture(grant=False),
            {"active": np.array([1, 1], np.int32), "out": np.zeros(64, np.int32)},
        ),
        "permission|covered|owner|own",
    )


def test_return_after_completed_serial_loop():
    clean(
        check(
            _fixture(before_loop=True),
            {"active": np.array([0, 1], np.int32), "out": np.zeros(64, np.int32)},
        )
    )
