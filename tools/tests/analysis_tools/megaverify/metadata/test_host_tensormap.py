import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import check, cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import interp


def _encoded_kernel(*, typed=True, swizzle=3):
    def host_prelude(params):
        descriptor = txl.stack_alloca("tensormap", 1)
        args = (
            descriptor,
            "float16",
            2,
            params["x"].data,
            64,
            128,
            128,
            64,
            128,
            1,
            1,
            0,
            swizzle,
            2,
            0,
        )
        if typed:
            txl.cu_tensor_map_encode_tiled(*args)
        else:
            txl.call_packed("runtime.cuTensorMapEncodeTiled", *args)
        return descriptor

    @cuda_kernel(warps=1, grid=1, host_prelude=host_prelude, check_ir=False)
    def kernel(x: txl.Tensor((128, 64), txl.f16), *, host):
        txl.ptx.prefetch.tensormap(txl.address_of(host))

    return kernel.func


@pytest.mark.parametrize("swizzle", [3, 4])
def test_typed_host_encoder_matches_the_packed_encoder(swizzle):
    packed, typed = (
        interp.load([_encoded_kernel(typed=typed, swizzle=swizzle)]).document
        for typed in (False, True)
    )
    assert packed == typed
    tensor_maps = [
        slot["tensor_map"]
        for slot in typed["kernels"][0]["host_abi"]
        if slot["kind"] == "TensorMap"
    ]
    assert [tensor_map["swizzle"] for tensor_map in tensor_maps] == [swizzle]


@pytest.mark.parametrize("typed", [False, True])
def test_both_host_encoders_reject_unsupported_modes(typed):
    with pytest.raises(ValueError, match="swizzle code 9 is invalid"):
        check(_encoded_kernel(typed=typed, swizzle=9), {"x": np.zeros((128, 64), np.float16)})


def test_host_atom32_descriptor_drives_exact_shared_swizzle():
    from tests.analysis_tools.megaverify.support import R, W, aligned_copy, clean, init_barriers
    from tirx_harness.megaverify.check import check_sequence

    def prelude(params):
        descriptor = txl.stack_alloca("tensormap", 1)
        txl.cu_tensor_map_encode_tiled(
            descriptor, "uint32", 2, params["x"].data, 32, 8, 128, 32, 8, 1, 1, 0, 4, 2, 0
        )
        return descriptor

    @cuda_kernel(warps=2, grid=1, host_prelude=prelude, check_ir=False)
    def kernel(x: txl.Tensor((8, 32), txl.u32), out: txl.Tensor((256,), txl.u32), *, host):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((256,), txl.u32, align=128)
        barrier = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((barrier, 1))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, barrier)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("copy", 0):
                mk.take(launch, 0, owns=(R(x[:]), W(stage[:])))
                mk.give(ready, 0, at=(0, 0), owns=(), completion="target", tx=1024)
                txl.ptx[
                    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                ](
                    stage.ptr_to([0]),
                    txl.address_of(host),
                    txl.int32(0),
                    txl.int32(0),
                    barrier.ptr_to([0]),
                )
                mk.give(ready, 0, at=(0, 0), owns=(W(stage[:]), R(x[:])), completion="target")
        with txl.if_(warp == 1), txl.then_():
            with mk.task("unswizzle", 0):
                mk.take(ready, 0, at=(0, 0), owns=R(stage[:]))
                mk.take(launch, 1, owns=W(out[:]))
                with txl.serial(8) as row:
                    value = txl.local_scalar("uint32")
                    index = ((row * 128 + lane * 4) ^ ((row & 3) * 32)) // 4
                    txl.ptx.ld.shared.u32(value, stage.ptr_to([index]))
                    txl.ptx.st.global_.u32(out.ptr_to([row * 32 + lane]), value)
                txl.cuda.warp_sync()
                mk.give(launch, 1, owns=(R(stage[:]), W(out[:])))

    report = check_sequence(
        [
            (
                kernel.func,
                {
                    "x": aligned_copy(np.arange(256, dtype=np.uint32).reshape(8, 32)),
                    "out": np.zeros(256, dtype=np.uint32),
                },
            )
        ],
        capture=("out",),
    )
    clean(report)
    out = np.frombuffer(bytes.fromhex(report.to_dict()["outputs"]["out"]["data_hex"]), np.uint32)
    np.testing.assert_array_equal(out, np.arange(256, dtype=np.uint32))
