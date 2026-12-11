import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.fixtures.kda_helpers import _mk_channel_fragments
from tests.analysis_tools.megaverify.support import check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def case(bad=False):
    @cuda_kernel(warps=4, grid=1)
    def kernel():
        pool = txl.smem_pool()
        _prefix = pool.alloc((16,), txl.i32)
        TT = pool.alloc((4, 64, 64), txl.bf16, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        pool.commit()
        quad = txl.warp_id()
        lane = txl.lane_id()
        launch = mk.link()
        fragments = _mk_channel_fragments(TT, 0, 4, quad * 32 + (lane ^ 1 if bad else lane))
        with mk.task("channel_f32", quad * 32 + lane):
            mk.take(launch, 0, owns=tuple(fragments))
            for stage in range(4):
                for row in range(16):
                    txl.ptx.st.shared.f32(
                        TT[stage].ptr_to(4 * row + quad, 2 * lane), txl.float32(1)
                    )
            mk.give(launch, 0, owns=tuple(fragments))

    return kernel.func


def test_two_parity_views_cover_the_source_channel_writes():
    clean(check(case()))


def test_an_adjacent_channel_cannot_authorize_the_source_writes():
    error(check(case(bad=True)), r"no permission|no declared permission")
