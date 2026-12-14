import numpy as np
import pytest
import tvm_ffi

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


def _construct(*, kind="Mbarrier", completion="thread", tx=None, count=32, weight=None):
    @cuda_kernel(warps=1, grid=1, arch="sm_100a")
    def kernel():
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        if kind == "Mbarrier":
            edge = mk.link(mk.contracts.Mbarrier, bar)
        elif kind == "NamedBarrier":
            edge = mk.link(mk.contracts.NamedBarrier, count=32)
        elif kind == "Counter":
            edge = mk.link(mk.contracts.Counter, None)
        else:
            edge = mk.link()
        with mk.task("override_construction", 0):
            actual_count = txl.int32(32) if count == "dynamic" else count
            mk.give(
                edge,
                0,
                owns=(),
                completion=completion,
                tx=tx,
                arrival_count=actual_count,
                weight=weight,
            )

    return kernel.func


def _target_phase(*, count=32, rounds=1, mixed=False, fault=None):
    @cuda_kernel(warps=5, grid=1, arch="sm_100a")
    def kernel(source: txl.Tensor((128,), txl.i32), output: txl.Tensor((rounds * 128,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((128,), txl.i32, align=128)
        bar = txl.MBarrier(pool, 1)
        wrong = txl.MBarrier(pool, 1)
        free = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 160), (wrong, 160), (free, 128))
        launcher = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar, wait_hint="none")
        empty = mk.link(mk.contracts.Mbarrier, free, wait_hint="none")
        payload = (W(data[:]), R(source[:]))
        with txl.serial(0, rounds, unroll=False) as epoch:
            with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                with mk.task("actual_target_copy_and_counted_arrival", epoch):
                    with txl.if_(epoch == 0):
                        with txl.then_():
                            mk.take(launcher, 0, owns=payload)
                        with txl.else_():
                            mk.take(empty, epoch - 1, owns=payload)
                    txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                        data.ptr_to([0]),
                        source.ptr_to([0]),
                        txl.uint32(512),
                        wrong.ptr_to([0]) if fault == "wrong_target" else bar.ptr_to([0]),
                    )
                    if fault == "missing_target_tail":
                        mk.give(
                            ready, epoch, owns=(W(data[:124]), R(source[:124])), completion="target"
                        )
                    else:
                        mk.give(ready, epoch, owns=payload, completion="target")
                    if fault != "missing_arm":
                        mk.arm(ready, epoch, tx=512)
                    mk.give(ready, epoch, owns=(), arrival_count=16 if mixed else count)
            if mixed:
                with txl.if_((warp == 0) & (lane == 1)), txl.then_():
                    with mk.task("second_actual_counted_participant", epoch):
                        mk.give(ready, epoch, owns=(), arrival_count=16)
            with txl.if_(warp > 0), txl.then_():
                index = (warp - 1) * 32 + lane
                part = (W(data[index : index + 1]), R(source[index : index + 1]))
                out = W(output[epoch * 128 + index : epoch * 128 + index + 1])
                # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                # belong to different Tile occurrences).
                with mk.task(
                    "all128_actual_consumer_arrivals_and_waits_arrive", epoch * 128 + index
                ):
                    mk.give(ready, epoch, owns=())
                with mk.task("all128_actual_consumer_arrivals_and_waits", epoch * 128 + index):
                    mk.take(launcher, epoch * 128 + index, owns=out)
                    if fault != "delete_wait":
                        mk.take(ready, epoch, owns=part)
                    value = txl.local_scalar(txl.i32)
                    txl.ptx.ld.shared.s32(value, data.ptr_to([index]))
                    txl.ptx.st.global_.s32(output.ptr_to([epoch * 128 + index]), value)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(empty, epoch, owns=part)
                    mk.give(launcher, epoch * 128 + index, owns=out)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("final_actual_return_wait", rounds):
                mk.take(empty, rounds - 1, owns=payload)
                mk.give(launcher, 0, owns=payload)

    return (
        kernel.func,
        {
            "source": aligned_copy(np.arange(128, dtype=np.int32)),
            "output": np.full(rounds * 128, -1, np.int32),
        },
        {},
    )


def _target_phase_tx(*, count=32, rounds=1, mixed=False, fault=None):
    @cuda_kernel(warps=5, grid=1, arch="sm_100a")
    def kernel(source: txl.Tensor((128,), txl.i32), output: txl.Tensor((rounds * 128,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        data = pool.alloc((128,), txl.i32, align=128)
        bar = txl.MBarrier(pool, 1)
        wrong = txl.MBarrier(pool, 1)
        free = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 160), (wrong, 160), (free, 128))
        launcher = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar, wait_hint="none")
        empty = mk.link(mk.contracts.Mbarrier, free, wait_hint="none")
        payload = (W(data[:]), R(source[:]))
        with txl.serial(0, rounds, unroll=False) as epoch:
            with txl.if_((warp == 0) & (lane == 0)), txl.then_():
                with mk.task("actual_target_copy_and_counted_arrival", epoch):
                    with txl.if_(epoch == 0):
                        with txl.then_():
                            mk.take(launcher, 0, owns=payload)
                        with txl.else_():
                            mk.take(empty, epoch - 1, owns=payload)
                    txl.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                        data.ptr_to([0]),
                        source.ptr_to([0]),
                        txl.uint32(512),
                        wrong.ptr_to([0]) if fault == "wrong_target" else bar.ptr_to([0]),
                    )
                    if fault == "missing_target_tail":
                        mk.give(
                            ready, epoch, owns=(W(data[:124]), R(source[:124])), completion="target"
                        )
                    else:
                        mk.give(ready, epoch, owns=payload, completion="target")
                    if fault != "missing_arm":
                        mk.arm(ready, epoch, tx=496 if fault == "wrong_bytes" else 512)
                    mk.give(ready, epoch, owns=(), arrival_count=16 if mixed else count)
            if mixed:
                with txl.if_((warp == 0) & (lane == 1)), txl.then_():
                    with mk.task("second_actual_counted_participant", epoch):
                        mk.give(ready, epoch, owns=(), arrival_count=16)
            with txl.if_(warp > 0), txl.then_():
                index = (warp - 1) * 32 + lane
                part = (W(data[index : index + 1]), R(source[index : index + 1]))
                out = W(output[epoch * 128 + index : epoch * 128 + index + 1])
                # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                # belong to different Tile occurrences).
                with mk.task(
                    "all128_actual_consumer_arrivals_and_waits_arrive", epoch * 128 + index
                ):
                    mk.give(ready, epoch, owns=())
                with mk.task("all128_actual_consumer_arrivals_and_waits", epoch * 128 + index):
                    mk.take(launcher, epoch * 128 + index, owns=out)
                    if fault != "delete_wait":
                        mk.take(ready, epoch, owns=part)
                    value = txl.local_scalar(txl.i32)
                    txl.ptx.ld.shared.s32(value, data.ptr_to([index]))
                    txl.ptx.st.global_.s32(output.ptr_to([epoch * 128 + index]), value)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(empty, epoch, owns=part)
                    mk.give(launcher, epoch * 128 + index, owns=out)
        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            with mk.task("final_actual_return_wait", rounds):
                mk.take(empty, rounds - 1, owns=payload)
                mk.give(launcher, 0, owns=payload)

    return (
        kernel.func,
        {
            "source": aligned_copy(np.arange(128, dtype=np.int32)),
            "output": np.full(rounds * 128, -1, np.int32),
        },
        {},
    )


def _counted_peer_writes(*, count=32, warp_join=True):
    @cuda_kernel(warps=3, grid=1)
    def kernel(out: txl.Tensor((64,), txl.i32)):
        warp, lane = txl.warp_id(), txl.lane_id()
        pool = txl.smem_pool()
        stage = pool.alloc((64,), txl.i32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        init_barriers((bar, 64))
        launch = mk.link()
        ready = mk.link(mk.contracts.Mbarrier, bar)
        with txl.if_(warp < 2), txl.then_():
            with mk.task("write_warp_fragment", warp):
                mk.take(launch, 0, owns=W(stage[warp * 32 : warp * 32 + 32]))
                txl.ptx.st.shared.s32(stage.ptr_to([warp * 32 + lane]), warp * 32 + lane)
                if warp_join:
                    txl.cuda.warp_sync()
                with txl.if_(lane == 0), txl.then_():
                    mk.give(
                        ready, 0, owns=W(stage[warp * 32 : warp * 32 + 32]), arrival_count=count
                    )
        with txl.if_(warp == 2), txl.then_():
            with mk.task("read_two_warp_fragments", 0):
                mk.take(ready, 0, owns=R(stage[:]))
                mk.take(launch, 0, owns=W(out[:]))
                v = txl.local_scalar(txl.i32)
                for half in range(2):
                    txl.ptx.ld.shared.s32(v, stage.ptr_to([half * 32 + lane]))
                    txl.ptx.st.global_.s32(out.ptr_to([half * 32 + lane]), v)
                txl.cuda.warp_sync()
                mk.give(launch, 0, owns=(R(stage[:]), W(out[:])))

    return kernel.func, dict(out=np.zeros(64, np.int32))


def _physical_wait_deletion():
    from tvm_tirx import ir

    func, inputs, options = _target_phase_tx()
    before = func.script()
    removed = []

    def delete_wait(node):
        if "try_wait" in str(node.body):
            removed.append(str(node))
            return ir.Evaluate(0)
        return node

    def consumer_tile(node):
        if (
            node.op.name == "tirx.mk.task"
            and str(node.attrs["mk.payload"][0]) == "all128_actual_consumer_arrivals_and_waits"
        ):
            body = tvm_ffi.structural_map(node.body, (ir.While, delete_wait))
            return ir.RegionStmt(
                node.op, node.args, node.body_params, node.attrs, body, node.result_vars, node.loc
            )
        return node

    changed = func.with_body(tvm_ffi.structural_map(func.body, (ir.RegionStmt, consumer_tile)))
    assert len(removed) == 1

    def marks(fn):
        found = []

        def visit(node):
            if node.op.name.startswith("tirx.mk."):
                found.append((node.op.name, str(node.attrs["mk.payload"])))
            return node

        tvm_ffi.structural_map(fn.body, (ir.RegionStmt, visit))
        return found

    assert marks(func) == marks(changed)
    return (
        changed,
        inputs,
        {
            "_mutation": {
                "before_ir": before,
                "removed_actual_wait_loops": removed,
                "all_mk_annotations_equal": True,
            }
        },
    )


@pytest.mark.parametrize("count", [0, -1, True, False, 1.5, "32", 1 << 20, (1 << 32) - 1])
def test_construction_rejects_invalid_static_count(count):
    with pytest.raises(ValueError):
        mk.contracts.Mbarrier._validate_give_arrival_count(count)


@pytest.mark.parametrize(
    "options",
    [
        # A local target give armed by mk.arm takes arrival_count; a target give with tx does not.
        {"completion": "init"},
        {"completion": "tcgen05"},
        {"completion": "target", "tx": 128},
        {"completion": "cp_async"},
        {"tx": 128},
        {"kind": "Launcher"},
        {"kind": "NamedBarrier"},
        {"kind": "Counter"},
        {"count": "dynamic"},
        {"weight": 1},
    ],
)
def test_construction_rejects_incompatible_override(options):
    with pytest.raises((ValueError, TypeError)):
        _construct(**options)


@pytest.mark.parametrize("count", [1, 32, (1 << 20) - 1])
def test_construction_accepts_static_count(count):
    assert _construct(count=count).script()


@pytest.mark.parametrize("options", [{"rounds": 3}, {"rounds": 2, "mixed": True}])
def test_counted_arrival_reuses_the_real_160_count_phase(options):
    kernel, inputs, config = _target_phase(**options)
    clean(check(kernel, inputs, **config))


@pytest.mark.parametrize(
    "count,diagnostic", [(31, "deadlock"), (33, "161 lane arrivals, expected 160")]
)
def test_counted_arrival_requires_the_exact_total(count, diagnostic):
    kernel, inputs, config = _target_phase(count=count)
    error(check(kernel, inputs, **config), diagnostic)


@pytest.mark.parametrize("join", [True, False])
def test_counted_arrival_does_not_release_unjoined_peer_writes(join):
    kernel, inputs = _counted_peer_writes(warp_join=join)
    report = check(kernel, inputs)
    if join:
        clean(report)
    else:
        error(report, "give releases an access not ordered before it")


def test_counted_arrival_still_requires_the_actual_consumer_wait():
    kernel, inputs, config = _physical_wait_deletion()
    mutation = config.pop("_mutation")
    assert mutation["all_mk_annotations_equal"]
    assert len(mutation["removed_actual_wait_loops"]) == 1
    error(check(kernel, inputs, **config), r"Mbarrier take .*did not execute its wait")


def test_counted_arrival_keeps_transaction_byte_accounting():
    kernel, inputs, config = _target_phase_tx(fault="wrong_bytes")
    error(check(kernel, inputs, **config), "completed 512 transactions, expected 496")
