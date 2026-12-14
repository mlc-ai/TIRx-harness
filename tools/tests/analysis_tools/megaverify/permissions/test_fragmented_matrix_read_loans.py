"""ldmatrix reads every lane's declared row piece."""

import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import R, W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def _matrix_and_scalar(*, fault=None):
    @cuda_kernel(warps=1, grid=1, arch="sm_100a")
    def kernel():
        pool = txl.smem_pool()
        matrix = pool.alloc((128,), txl.u32)
        scalar = pool.alloc((32,), txl.f32)
        pool.commit()
        launch = mk.link()
        lane = txl.lane_id()
        with mk.task("initialize", 0):
            mk.take(launch, 0, owns=(W(matrix[:]), W(scalar[:])))
            for sub in range(4):
                txl.ptx.st.shared.u32(matrix.ptr_to([sub * 32 + lane]), txl.uint32(0))
            txl.ptx.st.shared.f32(scalar.ptr_to([lane]), txl.float32(1))
            txl.cuda.warp_sync()
            mk.give(launch, 0, owns=(W(matrix[:]), W(scalar[:])))
        with mk.task("matrix_and_scalar", 0):
            pieces = tuple(
                R(matrix[row * 4 : (row + 1) * 4])
                for row in range(32)
                if fault != "missing_fragment" or row != 5
            )
            mk.take(launch, 1, owns=pieces)
            words = txl.alloc_local((4,), "uint32")
            txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                words[0], words[1], words[2], words[3], matrix.ptr_to([lane * 4])
            )
            txl.cuda.warp_sync()
            mk.give(launch, 1, owns=pieces)
        with mk.task("reclaim_scalar", lane):
            mk.take(launch, 2, owns=W(scalar[lane : lane + 1]))
            txl.ptx.st.shared.f32(scalar.ptr_to([lane]), txl.float32(2))
            mk.give(launch, 2, owns=W(scalar[lane : lane + 1]))

    return kernel.func


@pytest.mark.parametrize("workers", [1, 2])
def test_matrix_fragments_keep_their_actual_reader_histories(workers):
    clean(check(_matrix_and_scalar(), workers=workers))


def test_fragment_router_cannot_borrow_a_missing_fragment():
    error(
        check(_matrix_and_scalar(fault="missing_fragment"), workers=2), r"no permission covers it"
    )
