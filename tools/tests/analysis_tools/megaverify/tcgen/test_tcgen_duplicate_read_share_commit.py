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


def _case(*, shares=2):
    @cuda_kernel(warps=3, grid=1, arch="sm_100a")
    def kernel():
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((1024,), txl.u32, align=1024)
        address = pool.alloc((1,), txl.i32)
        loaded_bar, first_bar, second_bar = (
            txl.MBarrier(pool, 1),
            txl.TCGen05Bar(pool, 1),
            txl.TCGen05Bar(pool, 1),
        )
        pool.commit()
        init_barriers((loaded_bar, 1), (first_bar, 1), (second_bar, 1))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                address.ptr_to([0]), txl.uint32(32)
            )
        txl.cuda.cta_sync()
        base = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(base, address.ptr_to([0]))
        launch = mk.link()
        loaded = mk.link(mk.contracts.Mbarrier, loaded_bar)
        first = mk.link(mk.contracts.Mbarrier, first_bar)
        second = mk.link(mk.contracts.Mbarrier, second_bar)
        tm = W((address, 0, 16))
        with txl.if_((warp == 0) & (lane == 0)), txl.then_(), mk.task("initialize"):
            mk.take(launch, 0, owns=W(data[:]))
            with txl.serial(1024) as i:
                txl.ptx.st.shared.u32(data.ptr_to([i]), txl.uint32(0))
            txl.ptx.fence.proxy.async_.shared__cta()
            mk.give(loaded, 0, at=(0, 0), owns=W(data[:]))
        with txl.if_((warp == 1) & (lane == 0)), txl.then_(), mk.task("copy"):
            mk.take(loaded, 0, at=(0, 0), owns=(R(data[:]),) * shares)
            mk.take(launch, 0, owns=tm)
            descriptor = txl.SmemDescriptor()
            descriptor.init(data.ptr_to([0]), ldo=1, sdo=8, swizzle=0)
            txl.ptx["tcgen05.cp.cta_group::1.128x256b"](base, descriptor.desc)
            mk.give(first, 0, at=(0, 0), owns=R(data[:]), completion="tcgen05")
            txl.ptx["tcgen05.cp.cta_group::1.128x256b"](base + txl.uint32(8), descriptor.desc)
            mk.give(
                second,
                0,
                at=(0, 0),
                owns=(tm, R(data[:])) if shares == 2 else tm,
                completion="tcgen05",
            )
        with txl.if_((warp == 2) & (lane == 0)), txl.then_(), mk.task("read"):
            mk.take(first, 0, at=(0, 0), owns=R(data[:]))
            value = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(value, data.ptr_to([0]))
            mk.take(second, 0, at=(0, 0), owns=(tm, R(data[:])) if shares == 2 else tm)
            mk.give(launch, 0, owns=(tm, R(data[:])))
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(32))

    return kernel.func


def test_later_work_through_the_kept_share_is_released_by_its_own_commit():
    clean(check(_case()))


def test_later_work_after_giving_the_only_share_is_rejected():
    error(check(_case(shares=1)), r"(access after give|not hold|no usable covering permission)")
