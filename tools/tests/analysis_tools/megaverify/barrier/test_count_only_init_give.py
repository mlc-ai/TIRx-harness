import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import check, clean, cuda_kernel, error, init_barriers
from tirx_harness import megaverify as mk


def _ring(*, init):
    @cuda_kernel(warps=1, grid=1, arch="sm_100a")
    def kernel():
        lane = txl.lane_id()
        pool = txl.smem_pool()
        free_bar = txl.MBarrier(pool, 1)
        pool.commit()
        free = mk.link(mk.contracts.Mbarrier, free_bar)
        init_barriers((free_bar, 1))
        with txl.if_(lane == 0), txl.then_():
            if init:
                mk.give(free, -1, at=(0, 1), owns=(), completion="init")
            with mk.task("first_cycle"):
                mk.take(free, -1, at=(0, 1), owns=())
                mk.give(free, 0, at=(0, 0), owns=())
            with mk.task("second_cycle"):
                mk.take(free, 0, at=(0, 0), owns=())

    return kernel.func


def test_count_only_init_give_pairs_with_the_first_take():
    clean(check(_ring(init=True)))


def test_first_take_without_init_give_is_rejected():
    error(check(_ring(init=False)), r"no give arrived on the generation its wait completed")
