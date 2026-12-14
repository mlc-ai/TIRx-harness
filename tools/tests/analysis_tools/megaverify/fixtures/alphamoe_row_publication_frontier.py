import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import cuda_kernel


def inputs(rows=16):
    return dict(
        payload=np.zeros(rows * 512, np.uint32),
        flags=np.zeros(rows, np.uint32),
        observed=np.zeros(2 * rows * 512, np.uint32),
    )


def build(*, rows=16, repeats=2, writer_join=True, reader_join=True):
    @cuda_kernel(warps=5, arch="sm_100a", grid=2)
    def kernel(
        payload: txl.Tensor((txl.int64(),), txl.u32),
        flags: txl.Tensor((txl.int64(),), txl.u32),
        observed: txl.Tensor((txl.int64(),), txl.u32),
    ):
        cta, warp, lane = txl.cta_id(), txl.warp_id(), txl.lane_id()
        with txl.if_(warp == 0):
            with txl.then_():
                for r in range(rows // 2):
                    row = cta + 2 * r
                    for i in range(4):
                        txl.ptx.st.global_.v4.b32(
                            payload.ptr_to([row * 512 + lane * 16 + 4 * i]),
                            txl.cast(lane + 1, "uint32"),
                            txl.cast(lane + 2, "uint32"),
                            txl.cast(lane + 3, "uint32"),
                            txl.cast(lane + 4, "uint32"),
                        )
                    if writer_join:
                        txl.cuda.warp_sync()
                    with txl.if_(lane == 0), txl.then_():
                        txl.ptx.st.release.gpu.global_.u32(flags.ptr_to([row]), txl.uint32(1))
            with txl.else_():
                tq = (warp - 1) * 32 + lane
                with txl.serial(0, repeats) as _repeat:
                    with txl.if_(tq < rows), txl.then_():
                        fl = txl.local_scalar(txl.u32, init=txl.uint32(0))
                        txl.ptx.ld.acquire.gpu.global_.b32(fl, flags.ptr_to([tq]))
                        with txl.while_(fl != 1):
                            txl.ptx.ld.acquire.gpu.global_.b32(fl, flags.ptr_to([tq]))
                    if reader_join:
                        txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))
                    for row in range(rows):
                        x = txl.alloc_local((4,), txl.u32)
                        txl.ptx.ld.global_.nc.v4.b32(
                            x[0], x[1], x[2], x[3], payload.ptr_to([row * 512 + tq * 4])
                        )
                        txl.ptx.st.global_.v4.b32(
                            observed.ptr_to([(cta * rows + row) * 512 + tq * 4]),
                            x[0],
                            x[1],
                            x[2],
                            x[3],
                        )
                    if reader_join:
                        txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))

    return kernel
