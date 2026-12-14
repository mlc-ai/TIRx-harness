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


def _fork(*, missing_return=False, extra_return=False):
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        data = pool.alloc((1,), txl.i32)
        pool.commit()
        launch = mk.link()
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with mk.task("producer", 0):
                mk.take(launch, 0, owns=W(data[:]))
                write(data, 0)
                mk.give(launch, 0, owns=W(data[:]))
            with mk.task("two_read_roles", 0):
                mk.take(launch, 0, owns=(R(data[:]), R(data[:])))
                read(data, 0)
                mk.give(launch, 0, owns=R(data[:]))
                read(data, 0)
                if not missing_return:
                    mk.give(launch, 0, owns=R(data[:]))
                if extra_return:
                    mk.give(launch, 0, owns=R(data[:]))
            with mk.task("reuse", 0):
                mk.take(launch, 0, owns=W(data[:]))
                write(data, 0, 2)
                mk.give(launch, 0, owns=W(data[:]))

    return kernel.func


def test_identical_read_shares_are_returned_one_at_a_time():
    clean(check(_fork()))


def test_writer_must_recover_both_identical_read_shares():
    error(
        check(_fork(missing_return=True)), r"(live shares|permission.*held|not returned|unreturned)"
    )


def test_duplicate_read_share_cannot_be_returned_a_third_time():
    error(
        check(_fork(extra_return=True)),
        r"(Held permissions|no usable covering permission|not.*cover)",
    )
