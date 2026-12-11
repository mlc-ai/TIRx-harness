import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, check, clean, cuda_kernel, error
from tirx_harness import megaverify as mk


def _independent_items(*, duplicate_give=False, overlap=False, uniform_id=False):
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(out: txl.Tensor((32,), txl.i32)):
        lane = txl.lane_id()
        launcher = mk.link()
        owns = W(out[0:32]) if overlap else W(out[lane : lane + 1])
        with mk.task("lane_item", lane):
            mk.take(launcher, 0 if uniform_id else lane, owns=owns)
            txl.ptx.st.global_.s32(out.ptr_to([0 if overlap else lane]), lane)
            mk.give(launcher, 0 if uniform_id else lane, owns=owns)
            if duplicate_give:
                mk.give(launcher, lane, owns=owns)

    return kernel.func


def test_launcher_supports_independent_lane_items():
    clean(check(_independent_items(), {"out": np.zeros(32, dtype=np.int32)}))


def test_launcher_fragment_lanes_are_preserved_with_a_uniform_id():
    clean(check(_independent_items(uniform_id=True), {"out": np.zeros(32, dtype=np.int32)}))


def test_lane_item_cannot_give_the_same_permission_twice():
    error(
        check(_independent_items(duplicate_give=True), {"out": np.zeros(32, dtype=np.int32)}),
        "the Tile does not hold it",
    )


def test_lane_items_do_not_hide_a_shared_output_race():
    error(
        check(_independent_items(overlap=True), {"out": np.zeros(32, dtype=np.int32)}),
        "live shares|unordered write/write",
    )


def _shared_reads(*, write_before_peer_release=False, warps=1, ctas=1):
    from tests.analysis_tools.megaverify.support import R

    @cuda_kernel(warps=warps, grid=ctas, check_ir=False)
    def kernel(source: txl.Tensor((1,), txl.i32), out: txl.Tensor((32 * warps * ctas,), txl.i32)):
        lane = txl.cta_id() * (32 * warps) + txl.thread_id()
        launcher = mk.link()
        with mk.task("independent_reader", lane):
            owns = (R(source[0:1]), W(out[lane : lane + 1]))
            mk.take(launcher, lane, owns=owns)
            value = txl.local_scalar(txl.i32)
            txl.ptx.ld.global_.s32(value, source.ptr_to([0]))
            txl.ptx.st.global_.s32(out.ptr_to([lane]), value)
            if write_before_peer_release:
                with txl.if_(lane == 0), txl.then_():
                    mk.give(launcher, lane, owns=owns)
            else:
                mk.give(launcher, lane, owns=owns)
        if write_before_peer_release:
            with txl.if_(lane == 0), txl.then_():
                with mk.task("premature_writer", 0):
                    mk.take(launcher, 0, owns=W(source[0:1]))
                    txl.ptx.st.global_.s32(source.ptr_to([0]), txl.int32(99))

    return kernel.func


def test_independent_lane_items_have_independent_read_leases():
    clean(
        check(_shared_reads(), {"source": np.array([7], np.int32), "out": np.zeros(32, np.int32)})
    )


def test_one_reader_cannot_release_another_items_read_lease():
    error(
        check(
            _shared_reads(write_before_peer_release=True),
            {"source": np.array([7], np.int32), "out": np.zeros(32, np.int32)},
        ),
        "share|permission|Held",
    )


def test_launcher_read_voucher_remains_usable_after_a_peer_warp_returns():
    clean(
        check(
            _shared_reads(warps=2),
            {"source": np.array([7], np.int32), "out": np.zeros(64, np.int32)},
        )
    )


def test_launcher_read_voucher_remains_usable_after_a_peer_cta_returns():
    clean(
        check(
            _shared_reads(ctas=2),
            {"source": np.array([7], np.int32), "out": np.zeros(64, np.int32)},
        )
    )


def test_returned_read_share_does_not_authorize_a_writer_ahead_of_other_readers():
    error(
        check(
            _shared_reads(warps=2, write_before_peer_release=True),
            {"source": np.array([7], np.int32), "out": np.zeros(64, np.int32)},
        ),
        "share|permission|Held",
    )


def _returned_read_voucher(*, collective_producer, fragmented=False):
    n = 2 if fragmented else 1
    from tests.analysis_tools.megaverify.support import R

    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel(source: txl.Tensor((n,), txl.i32), out: txl.Tensor((64,), txl.i32)):
        thread = txl.thread_id()
        launcher = mk.link()
        if collective_producer:
            with mk.task("prepare", 0):
                mk.take(launcher, 0, owns=W(source[0:n]))
                with txl.if_(thread == 0), txl.then_():
                    txl.ptx.st.global_.s32(source.ptr_to([0]), txl.int32(7))
                txl.cuda.cta_sync()
                mk.give(launcher, 0, owns=W(source[0:n]))
        else:
            with txl.if_(thread == 0), txl.then_():
                with mk.task("prepare", 0):
                    mk.take(launcher, 0, owns=W(source[0:n]))
                    txl.ptx.st.global_.s32(source.ptr_to([0]), txl.int32(7))
                    mk.give(launcher, 0, owns=W(source[0:n]))
        with txl.if_(thread % 32 == 0), txl.then_():
            with mk.task("consume", thread):
                idx = thread // 32 if fragmented else 0
                owns = (R(source[idx : idx + 1]), W(out[thread : thread + 1]))
                mk.take(launcher, thread, owns=owns)
                value = txl.local_scalar(txl.i32)
                txl.ptx.ld.global_.s32(value, source.ptr_to([idx]))
                txl.ptx.st.global_.s32(out.ptr_to([thread]), value)
                mk.give(launcher, thread, owns=owns)

    return kernel.func


def test_returned_shared_voucher_uses_its_original_collective_give():
    clean(
        check(
            _returned_read_voucher(collective_producer=True),
            {"source": np.zeros(1, np.int32), "out": np.zeros(64, np.int32)},
        )
    )


def test_returned_shared_voucher_does_not_erase_original_write_order():
    error(
        check(
            _returned_read_voucher(collective_producer=False),
            {"source": np.zeros(1, np.int32), "out": np.zeros(64, np.int32)},
        ),
        "returned by other threads",
    )


def test_collective_give_publication_follows_ready_handle_splits():
    clean(
        check(
            _returned_read_voucher(collective_producer=True, fragmented=True),
            {"source": np.zeros(2, np.int32), "out": np.zeros(64, np.int32)},
        )
    )


def _lane_device_handoff(*, count=32, overlap=False):
    from tests.analysis_tools.megaverify.support import init_barriers

    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(out: txl.Tensor((32,), txl.i32)):
        lane = txl.lane_id()
        pool = txl.smem_pool()
        shared = pool.alloc((32,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, count))
        launcher = mk.link()
        edge = mk.link(mk.contracts.Mbarrier, bar)
        index = 0 if overlap else lane
        with mk.task("produce_lane", lane):
            mk.take(launcher, lane, owns=W(shared[index : index + 1]))
            txl.ptx.st.shared.s32(shared.ptr_to([index]), lane)
            mk.give(edge, 0, owns=W(shared[index : index + 1]))
        with mk.task("consume_lane", lane):
            peer = 31 - lane
            mk.take(edge, 0, owns=W(shared[peer : peer + 1]))
            mk.take(launcher, lane, owns=W(out[lane : lane + 1]))
            value = txl.local_scalar(txl.i32)
            txl.ptx.ld.shared.s32(value, shared.ptr_to([peer]))
            txl.ptx.st.global_.s32(out.ptr_to([lane]), value)
            mk.give(launcher, lane, owns=(W(shared[peer : peer + 1]), W(out[lane : lane + 1])))

    return kernel.func


def test_one_device_impl_transfers_independent_lane_items():
    clean(check(_lane_device_handoff(), {"out": np.zeros(32, np.int32)}))


def test_lane_device_impl_retains_real_arrival_count_validation():
    error(
        check(_lane_device_handoff(count=16), {"out": np.zeros(32, np.int32)}),
        "arrivals|arrival|expected",
    )


def test_lane_device_impl_does_not_share_exclusive_producer_fragments():
    error(
        check(_lane_device_handoff(overlap=True), {"out": np.zeros(32, np.int32)}),
        "live shares|unordered write/write",
    )


def _shared_device_input(*, every_reader_waits):
    from tests.analysis_tools.megaverify.support import R, init_barriers

    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel(out: txl.Tensor((64,), txl.i32)):
        tid = txl.thread_id()
        pool = txl.smem_pool()
        shared = pool.alloc((1,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 1))
        launcher = mk.link()
        edge = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(tid == 0), txl.then_():
            with mk.task("publish", tid):
                mk.take(launcher, tid, owns=W(shared[:]))
                txl.ptx.st.shared.s32(shared.ptr_to([0]), txl.int32(17))
                mk.give(edge, 0, owns=W(shared[:]))
        with txl.if_(tid % 32 == 0), txl.then_():
            with txl.if_(tid >= 0 if every_reader_waits else tid == 0), txl.then_():
                with mk.task("prepare", tid):
                    mk.take(edge, 0, owns=R(shared[:]))
                    mk.give(launcher, tid, owns=R(shared[:]))
            with mk.task("consume", tid):
                mk.take(launcher, tid, owns=(R(shared[:]), W(out[tid : tid + 1])))
                value = txl.local_scalar(txl.i32)
                txl.ptx.ld.shared.s32(value, shared.ptr_to([0]))
                txl.ptx.st.global_.s32(out.ptr_to([tid]), value)
                mk.give(launcher, tid, owns=(R(shared[:]), W(out[tid : tid + 1])))

    return kernel.func


def test_launcher_reuses_an_ordered_read_share_from_a_device_boundary():
    clean(check(_shared_device_input(every_reader_waits=True), {"out": np.zeros(64, np.int32)}))


def test_read_share_alternatives_do_not_replace_a_missing_device_acquire():
    error(
        check(_shared_device_input(every_reader_waits=False), {"out": np.zeros(64, np.int32)}),
        "returned by other threads",
    )


def test_one_lane_out_of_range_is_its_own_error():
    """The other lanes' ranges still name their bytes, so the checker reports lane 31's range rather than the
    permission as a whole without exact bytes."""

    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(out: txl.Tensor((32,), txl.i32)):
        lane = txl.lane_id()
        launcher = mk.link()
        width = txl.if_then_else(lane == 31, -1, 1)
        with mk.task("lane_item", lane):
            mk.take(launcher, lane, owns=W(out[lane : lane + width]))
            mk.give(launcher, lane, owns=W(out[lane : lane + width]))

    error(
        check(kernel.func, {"out": np.zeros(32, dtype=np.int32)}),
        r"has range \[31, 30\) outside \[0, 32\)",
    )
