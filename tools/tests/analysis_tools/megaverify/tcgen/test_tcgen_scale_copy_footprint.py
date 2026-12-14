"""PTX ISA 9.7.18.6.2: tcgen05.cp -> tcgen05.mma (scale read) and tcgen05.mma (scale read) -> tcgen05.cp are pipeline
pairs, so cp, MMA reading the copied scales, cp to the same columns needs no wait. The MMA's footprint is found at
issue, before the first copy lands: the Tensor Memory there still holds older bytes (here a UE4M3 scale byte with its
padding bit set, which the MMA itself would reject). The footprint of a dense MMA does not depend on them.
"""

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import (
    R,
    W,
    check,
    clean,
    cuda_kernel,
    error,
    init_barriers,
)
from tirx_harness import megaverify as mk

MMA = "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X"
IDESC = 0x08200480  # M 128, N 128, E2M1 x E2M1 -> F32 (flash_attention4_fp4's QK)


def case(with_mma):
    @cuda_kernel(warps=1, grid=1, arch="sm_103a")
    def kernel():
        lane = txl.lane_id()
        pool = txl.smem_pool()
        source = pool.alloc((1024,), txl.u32, align=1024)
        rhs = pool.alloc((1024,), txl.u32, align=1024)
        address = pool.alloc((1,), txl.u32)
        completed = txl.TCGen05Bar(pool, 1)
        pool.commit()
        init_barriers((completed, 1))
        launcher = mk.link()
        done = mk.link(mk.contracts.Mbarrier, completed)

        txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
            address.ptr_to([0]), txl.uint32(256)
        )
        txl.cuda.cta_sync()
        base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        a_desc, b_desc = txl.SmemDescriptor(), txl.SmemDescriptor()
        a_desc.init(source.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
        b_desc.init(rhs.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
        columns = W((address, 0, 160))

        def copy(column):
            txl.ptx["tcgen05.cp.cta_group::1.32x128b.warpx4"](
                base + txl.uint32(column), a_desc.desc
            )

        with txl.if_(lane == 0), txl.then_(), mk.task("initialize"):
            mk.take(launcher, 0, owns=(W(source[:]), W(rhs[:])))
            with txl.serial(1024) as i:
                txl.ptx.st.shared.u32(source.ptr_to([i]), txl.uint32(0))
                txl.ptx.st.shared.u32(rhs.ptr_to([i]), txl.uint32(0))
            txl.ptx.fence.proxy.async_.shared__cta()
            mk.give(launcher, 0, owns=(W(source[:]), W(rhs[:])))
        with mk.task("stale"):
            mk.take(launcher, 1, owns=columns)
            # Scale columns 128..160 of lanes 0..31: UE4M3 bytes with the padding bit set.
            txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                base + txl.uint32(128), *(txl.uint32(0x80808080) for _ in range(32))
            )
            txl.ptx["tcgen05.wait::st.sync.aligned"]()
            mk.give(launcher, 1, owns=columns)
        with txl.if_(lane == 0), txl.then_():
            with mk.task("work"):
                owns = (columns, R(source[:]), R(rhs[:]))
                mk.take(launcher, 2, owns=owns)
                copy(128)
                copy(132)
                if with_mma:
                    txl.ptx[MMA](
                        base,
                        a_desc.desc,
                        b_desc.desc,
                        txl.uint32(IDESC),
                        base + txl.uint32(128),
                        base + txl.uint32(132),
                        False,
                    )
                copy(128)
                mk.give(done, 0, at=(0, 0), owns=owns, completion="tcgen05")
            with mk.task("finish"):
                mk.take(done, 0, at=(0, 0), owns=owns)
                mk.give(launcher, 2, owns=owns)

        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(256))

    return kernel.func


def test_copy_mma_copy_is_ordered_over_stale_scales():
    clean(check(case(with_mma=True)))


def test_copy_copy_without_the_mma_races():
    error(check(case(with_mma=False)), r"unordered write/write")
