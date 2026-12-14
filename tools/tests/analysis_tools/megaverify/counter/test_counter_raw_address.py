"""A Counter word at a raw address argument (a view over an int64 kernel argument plus an offset) is bound at launch
to the allocation holding it, like a pointer argument: its launch value, its protocol and C-excl hold as for a
tensor argument's word."""

import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import clean, cuda_kernel, error
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check_sequence
from tirx_harness.megaverify.permission import R, W
from tvm_tirx.ir.type import PrimType, PtrType

GRID = 4
WORD = 24  # bytes into the workspace: the low half of a 64-bit slot


def _barrier(*, launch=0, stray=False, unbound=False):
    @cuda_kernel(warps=1, grid=GRID, arch="sm_100a")
    def kernel(
        ws_addr: "int64", slot: txl.Tensor((GRID,), txl.u32), total: txl.Tensor((GRID,), txl.u32)
    ):
        cta, lane = txl.cta_id(), txl.lane_id()
        word_ptr = txl.reinterpret(
            txl.cast(ws_addr, "uint64") + txl.uint64(WORD), ty=PtrType(PrimType("uint32"))
        )
        word = txl.decl_tensor((1,), "uint32", data=word_ptr, scope="global", elem_offset=0)
        launcher = mk.link()
        grid = mk.link(mk.contracts.Counter, word, sense=True)
        with txl.if_(lane == 0), txl.then_():
            mine, every = W(slot[cta : cta + 1]), R(slot[0:GRID])
            with mk.task("work", cta):
                mk.take(launcher, 0, owns=(mine, W(total[cta : cta + 1])))
                txl.ptx.st.global_.u32(slot.ptr_to([cta]), txl.cast(cta + 1, "uint32"))
                mk.give(grid, 0, at=(0, GRID), flip=cta == 0, owns=mine)
                mk.give(launcher, 1, owns=W(total[cta : cta + 1]))
            with mk.task("sum", cta):
                mk.take(grid, 0, at=(0, GRID), owns=every)
                mk.take(launcher, 1, owns=W(total[cta : cta + 1]))
                acc = txl.local_scalar("uint32", init=txl.uint32(0))
                value = txl.local_scalar("uint32")
                for c in range(GRID):
                    txl.ptx.ld.global_.u32(value, slot.ptr_to([c]))
                    txl.assign(acc, acc + value)
                txl.ptx.st.global_.u32(total.ptr_to([cta]), acc)
                mk.give(launcher, 0, owns=(every, W(total[cta : cta + 1])))
            if stray:
                # Outside every Task, through another pointer to the word.
                txl.ptx.st.global_.u32(
                    txl.reinterpret(txl.cast(ws_addr, "uint64") + txl.uint64(WORD), ty="handle"),
                    txl.uint32(0),
                )

    ws = np.zeros(8, np.uint64)
    ws.view(np.uint32)[WORD // 4] = launch
    inputs = {
        "ws_addr": np.int64(ws.ctypes.data),
        "slot": np.zeros(GRID, np.uint32),
        "total": np.zeros(GRID, np.uint32),
    }
    return check_sequence(
        [(kernel.func, inputs)],
        allocations={} if unbound else {"ws": ws},
        max_workers=2,
        num_sm=GRID,
    )


def test_a_round_on_a_raw_address_word_hands_over_every_cta_payload():
    clean(_barrier())


def test_the_raw_address_word_has_its_launch_value():
    error(_barrier(launch=5), r"launch value 0x5 has nonzero low 31 bits")


def test_a_raw_address_word_is_protocol_only():
    error(_barrier(stray=True), r"outside its protocol \(C-excl\)")


def test_a_word_outside_every_allocation_is_not_clean():
    report = _barrier(unbound=True)
    assert report.verdict != "clean", report.to_dict()
