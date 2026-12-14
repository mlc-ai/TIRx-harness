import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    aligned_copy,
    check,
    clean,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megaverify as mk
from tvm_tirx.ir import PrimType, PtrType


def case(*, dereference=False, wrong_image_region=False):
    def prelude(params):
        descriptor = txl.stack_alloca("tensormap", 1)
        txl.cu_tensor_map_encode_tiled(
            descriptor,
            "float16",
            2,
            params["placeholder"].data,
            64,
            128,
            128,
            64,
            128,
            1,
            1,
            0,
            3,
            2,
            0,
        )
        return descriptor

    @cuda_kernel(warps=1, grid=1, host_prelude=prelude, check_ir=False)
    def kernel(placeholder: txl.Tensor((4,), txl.u64), output: txl.Tensor((8,), txl.u64), *, host):
        lane = txl.lane_id()
        launch = mk.link()
        image = txl.decl_tensor(
            (128,),
            txl.u8,
            data=txl.reinterpret(txl.address_of(host), ty=PtrType(PrimType("uint8"), "global")),
        )
        if dereference:
            pool = txl.smem_pool()
            staging = pool.alloc((8192,), txl.f16, align=128)
            barrier = txl.MBarrier(pool, 1)
            pool.commit()
            init_barriers((barrier, 1))
            ready = mk.link(mk.contracts.Mbarrier, barrier)
            with txl.if_(lane == 0), txl.then_():
                with mk.task("invalid_template_payload", 0):
                    mk.take(launch, 0, owns=(R(placeholder[:]), W(staging[:])))
                    mk.give(ready, 0, at=(0, 0), owns=(), completion="target", tx=16384)
                    txl.ptx[
                        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                    ](
                        staging.ptr_to([0]),
                        txl.address_of(host),
                        txl.int32(0),
                        txl.int32(0),
                        barrier.ptr_to([0]),
                    )
                    mk.give(ready, 0, at=(0, 0), owns=W(staging[:]), completion="target")
                    mk.give(launch, 0, owns=R(placeholder[:]))
        else:
            with txl.if_(lane == 0), txl.then_():
                with mk.task("read_descriptor_image", 0):
                    regions = (R(image[0 : 32 if wrong_image_region else 64]), W(output[:]))
                    mk.take(launch, 0, owns=regions)
                    for group in range(2):
                        words = txl.alloc_local((4,), txl.u64)
                        txl.ptx.ld.global_.v4.b64(
                            words[0],
                            words[1],
                            words[2],
                            words[3],
                            txl.reinterpret(
                                txl.reinterpret(txl.address_of(host), ty="uint64")
                                + txl.uint64(group * 32),
                                ty="handle",
                            ),
                        )
                        txl.ptx.st.global_.v4.b64(
                            output.ptr_to([group * 4]), words[0], words[1], words[2], words[3]
                        )
                    mk.give(launch, 0, owns=regions)

    return kernel.func, {
        "placeholder": aligned_copy(np.zeros(4, np.uint64)),
        "output": np.zeros(8, np.uint64),
    }


def test_image_header_may_describe_a_larger_unbound_payload():
    clean(check(*case()))


def test_image_read_still_needs_exact_byte_permission():
    error(check(*case(wrong_image_region=True)), r"no permission covers it")


def test_template_cannot_be_used_as_an_undersized_tma_payload():
    report = check(*case(dereference=True))
    assert report.verdict == "error", report.to_dict()
    assert any("requires" in item and "bytes" in item for item in report.errors), report.to_dict()
