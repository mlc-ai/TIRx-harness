import numpy as np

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


def test_tile_access_requires_an_explicit_launcher_take():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(x: txl.Tensor((32,), txl.i32)):
        lane = txl.lane_id()
        value = txl.local_scalar(txl.i32)
        with mk.task("undeclared"):
            txl.ptx.ld.global_.s32(value, x.ptr_to([lane]))

    error(
        check(kernel.func, {"x": np.arange(32, dtype=np.int32)}),
        r"read of .* in Task \"undeclared\" .*: no permission covers it",
    )


def _overlapping_shared_views(offset):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel():
        warp = txl.warp_id()
        lane = txl.lane_id()
        pool = txl.smem_pool()
        backing = pool.alloc((64,), txl.i32)
        pool.commit()
        first = txl.decl_tensor((32,), txl.i32, data=backing.data, scope="shared")
        second = txl.decl_tensor(
            (32,),
            txl.i32,
            data=txl.ptr_byte_offset(backing.data, offset * 4, ty=backing.data.ty),
            scope="shared",
        )
        launcher = mk.link()
        with txl.if_(warp == 0), txl.then_():
            with mk.task("first"):
                mk.take(launcher, 0, owns=first)
                txl.ptx.st.shared.s32(first.ptr_to([lane]), lane)
        with txl.if_(warp == 1), txl.then_():
            with mk.task("second"):
                mk.take(launcher, 1, owns=second)
                txl.ptx.st.shared.s32(second.ptr_to([lane]), lane)

    return kernel.func


def test_disjoint_shared_views_of_one_backing_can_be_held_together():
    clean(check(_overlapping_shared_views(32)))


def test_overlapping_shared_views_cannot_be_held_together():
    error(
        check(_overlapping_shared_views(16)),
        r"Launcher take of v_\d+\[0:32\] \(W\) cannot be supplied by the Launcher: bytes shared#\d+\[64, 128\) are W "
        r'\(1 live shares: 1 held by Tiles \[Task "first".* in Task "second"',
    )


def _overlapping_global_views(offset):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel(x: txl.Tensor((64,), txl.i32)):
        warp = txl.warp_id()
        lane = txl.lane_id()
        first = txl.decl_tensor((32,), txl.i32, data=x.data)
        second = txl.decl_tensor(
            (32,), txl.i32, data=txl.ptr_byte_offset(x.data, offset * 4, ty=x.data.ty)
        )
        launcher = mk.link()
        with txl.if_(warp == 0), txl.then_():
            with mk.task("first"):
                mk.take(launcher, 0, owns=first)
                txl.ptx.st.global_.s32(first.ptr_to([lane]), lane)
        with txl.if_(warp == 1), txl.then_():
            with mk.task("second"):
                mk.take(launcher, 1, owns=second)
                txl.ptx.st.global_.s32(second.ptr_to([lane]), lane)

    return kernel.func, {"x": np.zeros(64, dtype=np.int32)}


def test_disjoint_global_views_of_one_parameter_can_be_held_together():
    clean(check(*_overlapping_global_views(32)))


def test_overlapping_global_views_cannot_be_held_together():
    error(
        check(*_overlapping_global_views(16)),
        r"Launcher take of v_\d+\[0:32\] \(W\) cannot be supplied by the Launcher: bytes global#\d+\[64, 128\) are W "
        r'\(1 live shares: 1 held by Tiles \[Task "first".* in Task "second"',
    )


def _split_occurrence(synchronize):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel():
        warp = txl.warp_id()
        lane = txl.lane_id()
        pool = txl.smem_pool()
        scratch = pool.alloc((1,), txl.i32)
        pool.commit()
        launcher = mk.link()
        with mk.task("split"):
            mk.take(launcher, 0, owns=scratch)
            with txl.if_(txl.And(warp == 0, lane == 0)), txl.then_():
                txl.ptx.st.shared.s32(scratch.ptr_to([0]), txl.int32(1))
        if synchronize:
            txl.cuda.cta_sync()
        with mk.task("split"):
            with txl.if_(txl.And(warp == 1, lane == 0)), txl.then_():
                value = txl.local_scalar(txl.i32)
                txl.ptx.ld.shared.s32(value, scratch.ptr_to([0]))

    return kernel.func


def test_sync_between_fragments_of_one_occurrence_orders_them():
    clean(check(_split_occurrence(True)))


def test_fragments_of_one_occurrence_without_sync_race():
    error(check(_split_occurrence(False)), r"unordered write/read")


def _selected_shared_store(hold_both):
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(pick: txl.i32):
        lane = txl.lane_id()
        pool = txl.smem_pool()
        first = pool.alloc((32,), txl.i32)
        second = pool.alloc((32,), txl.i32)
        pool.commit()
        launcher = mk.link()
        with mk.task("store"):
            owns = (first, second) if hold_both else first
            mk.take(launcher, 0, owns=owns)
            base = txl.Select(
                pick == 0,
                txl.cuda.cvta_generic_to_shared(first.ptr_to([0])),
                txl.cuda.cvta_generic_to_shared(second.ptr_to([0])),
            )
            txl.ptx.st.shared.s32(base + txl.cast(lane * 4, "uint32"), txl.int32(1))

    return kernel.func, {"pick": 1}


def test_raw_store_into_a_held_whole_shared_buffer_is_authorized():
    clean(check(*_selected_shared_store(True)))


def test_raw_store_into_an_unheld_shared_buffer_is_not_clean():
    error(
        check(*_selected_shared_store(False)),
        r'write of .* in Task "store" .*: no permission covers it',
    )


def _computed_address_read(declared):
    from tvm_tirx.ir import PrimType, PtrType

    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(x: txl.Tensor((32,), txl.i32)):
        lane = txl.lane_id()
        launcher = mk.link()
        with mk.task("read"):
            mk.take(launcher, 0, owns=R(x[0:declared]))
            base = txl.reinterpret(x.ptr_to([0]), ty="uint64")
            value = txl.local_scalar(txl.i32)
            txl.ptx.ld.global_.s32(
                value,
                txl.reinterpret(
                    base + txl.cast(lane, "uint64") * 4, ty=PtrType(PrimType("int32"), "global")
                ),
            )

    return kernel.func, {"x": np.arange(32, dtype=np.int32)}


def test_a_computed_address_read_goes_to_the_permission_that_declares_its_bytes():
    clean(check(*_computed_address_read(32)))


def test_a_computed_address_read_outside_every_permission_fails():
    error(
        check(*_computed_address_read(16)),
        r"read of .* in Task \"read\" .*: no permission covers it",
    )


def _unsigned_stage_kernel(permitted_stage, written_stage):
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        scratch = pool.alloc((2, 128), txl.u32, align=16)
        pool.commit()
        launcher = mk.link()
        value = txl.local_scalar(txl.u32, init=txl.uint32(0))
        stage = txl.local_scalar(txl.u32, init=txl.uint32(written_stage))
        with mk.task("store"):
            mk.take(launcher, 0, owns=scratch[permitted_stage : permitted_stage + 1])
            txl.ptx.st.shared.v4.u32(
                scratch.ptr_to([stage, txl.cast(txl.lane_id(), "uint32") * txl.uint32(4)]),
                value,
                value,
                value,
                value,
            )

    return kernel.func


def test_unsigned_index_vector_store_inside_its_region_is_clean():
    clean(check(_unsigned_stage_kernel(1, 1)))


def test_unsigned_index_vector_store_outside_its_region_is_rejected():
    error(
        check(_unsigned_stage_kernel(0, 1)),
        r"write of .* in Task \"store\" .*: no permission covers it",
    )


def _tensor_map_row_store(first_row, overlapping_rows=None):
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(tm: txl.Ptr(txl.TensorMap)):
        lane = txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((2, 32), txl.u32, align=128)
        pool.commit()
        launcher = mk.link()
        with mk.task("store"):
            mk.take(launcher, 0, owns=(stage, W((tm, (0, 32), (first_row, 4)))))
            for row in range(2):
                txl.ptx.st.shared.u32(stage.ptr_to([row, lane]), txl.cast(lane, "uint32"))
            txl.ptx.fence.proxy.async_.shared__cta()
            txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                txl.ptx["cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"](
                    txl.address_of(tm), txl.int32(0), txl.int32(2), stage.ptr_to([0, 0])
                )
                txl.ptx.cp.async_.bulk.commit_group()
                txl.ptx.cp.async_.bulk.wait_group(0)
        if overlapping_rows is not None:
            with mk.task("overlap"):
                mk.take(launcher, 1, owns=W((tm, (0, 32), overlapping_rows)))

    from tests.analysis_tools.megaverify.support import aligned_copy
    from tirx_harness.numsim.cases import TensorMap

    backing = aligned_copy(np.zeros((8, 32), dtype=np.uint32))
    tensor_map = TensorMap(
        base=backing,
        dtype="uint32",
        global_shape=(32, 8),
        global_strides=(32 * 4,),
        box_shape=(32, 2),
        element_strides=(1, 1),
        swizzle=None,
        fill_mode="none",
    ).numpy()
    return kernel.func, {"tm": tensor_map}


def test_tensor_map_region_authorizes_the_stored_box():
    clean(check(*_tensor_map_row_store(2)))


def test_tensor_map_region_missing_a_stored_row_is_not_clean():
    error(
        check(*_tensor_map_row_store(3)),
        r"async-group destination write of .* in Task \"store\" .*: no permission covers it",
    )


def test_overlapping_tensor_map_regions_are_incompatible():
    error(
        check(*_tensor_map_row_store(2, overlapping_rows=(3, 5))),
        r'Launcher take of tm\[0:32, 3:5\] \(W\) cannot be supplied by the Launcher: .*held by Tiles \[Task "store".* '
        r'in Task "overlap"',
    )


def _piece_one_lane_gives(upper_lane_store):
    @cuda_kernel(warps=2, grid=1, check_ir=False)
    def kernel():
        warp = txl.warp_id()
        lane = txl.lane_id()
        smem = txl.smem_pool()
        pool = smem.pool
        base = pool.offset
        data = pool.alloc((64,), "int32", align=16)
        pool.move_base_to(base + 128)
        upper = pool.alloc((32,), "int32", align=16)
        pool.move_base_to(base + 256)
        bar = txl.MBarrier(smem, 1)
        smem.commit()
        init_barriers((bar, 32))
        launcher = mk.link()
        handoff = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(warp == 0), txl.then_():
            with mk.task("split"):
                mk.take(launcher, 0, owns=data)
                mk.give(handoff, 0, owns=data[0 : 16 * txl.cast(lane == 0, "int32")])
                if upper_lane_store:
                    txl.ptx.st.shared.s32(upper.ptr_to([lane]), txl.int32(1))
        with txl.if_(warp == 1), txl.then_():
            with mk.task("take"):
                mk.take(handoff, 0, owns=data[0:16])

    return kernel.func


def test_a_piece_one_lane_gives_keeps_the_rest_reachable_through_another_view():
    clean(check(_piece_one_lane_gives(True)))
