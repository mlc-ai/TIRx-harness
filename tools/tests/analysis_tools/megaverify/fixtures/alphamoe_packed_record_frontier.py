import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import cuda_kernel


def case(mode="packed"):
    assert mode in ("packed", "split_stores", "extra_payload_read")

    @cuda_kernel(warps=1, grid=2, arch="sm_100a")
    def kernel(record: txl.Tensor((1,), txl.u64), observed: txl.Tensor((1,), txl.u32)):
        with txl.if_(txl.lane_id() == 0), txl.then_():
            with txl.if_(txl.cta_id() == 0):
                with txl.then_():
                    payload = txl.uint32(0x3F803F80)
                    tag = txl.uint32(1)
                    packed = txl.local_scalar(txl.u64)
                    txl.ptx.mov.b64(packed, payload, tag)
                    if mode == "split_stores":
                        txl.ptx.st.relaxed.gpu.global_.u32(record.ptr_to([0]), payload)
                        txl.ptx.st.relaxed.gpu.global_.u32(txl.ptx.addr(record.ptr_to([0]), 4), tag)
                    else:
                        txl.ptx.st.relaxed.gpu.global_.u64(record.ptr_to([0]), packed)
                with txl.else_():
                    snapshot = txl.local_scalar(txl.u64, init=txl.uint64(0))
                    pending = txl.local_scalar(txl.u32, init=txl.uint32(1))
                    with txl.while_(pending != txl.uint32(0)):
                        txl.ptx.ld.relaxed.gpu.global_.u64(snapshot, record.ptr_to([0]))
                        stamp = txl.cast(txl.shift_right(snapshot, txl.uint64(32)), "uint32")
                        txl.assign(pending, stamp ^ txl.uint32(1))
                    result = txl.local_scalar(txl.u32)
                    if mode == "extra_payload_read":
                        # This is a new ordinary load; the successful relaxed
                        # tag observation supplies no HB to justify it.
                        txl.ptx.ld.global_.u32(result, record.ptr_to([0]))
                    else:
                        txl.assign(result, txl.cast(snapshot, "uint32"))
                    txl.ptx.st.global_.u32(observed.ptr_to([0]), result)

    return kernel.func, dict(record=np.zeros(1, np.uint64), observed=np.zeros(1, np.uint32))
