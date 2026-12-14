import numpy as np

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import cuda_kernel


def build_word_probe(mode="initial_zero", *, release=True):
    assert mode in ("initial_zero", "relaxed_zero", "weighted_grid")
    count = 2 if mode == "weighted_grid" else 1

    @cuda_kernel(warps=1, arch="sm_100a", grid=count)
    def mega_word_protocol(
        counter: txl.Tensor((txl.int64(),), txl.u32),
        payload: txl.Tensor((txl.int64(),), txl.u32),
        observed: txl.Tensor((txl.int64(),), txl.u32),
    ):
        cta = txl.cta_id()
        with txl.if_(txl.thread_id() == 0), txl.then_():
            value = txl.local_scalar(txl.u32)
            if mode == "weighted_grid":
                old = txl.local_scalar(txl.u32)
                for generation in range(2):
                    txl.ptx.st.global_.u32(
                        payload.ptr_to([generation * 2 + cta]),
                        txl.cast(generation * 2 + cta + 1, "uint32"),
                    )
                    delta = txl.Select(
                        cta == 0, txl.uint32(0x80000000 - (count - 1)), txl.uint32(1)
                    )
                    if release:
                        txl.ptx.atom.release.gpu.global_.add.u32(old, counter.ptr_to([0]), delta)
                    else:
                        txl.ptx.atom.relaxed.gpu.global_.add.u32(old, counter.ptr_to([0]), delta)
                    txl.cuda.wait_until(
                        value,
                        counter.ptr_to([0]),
                        lambda seen: txl.bitwise_and(
                            txl.bitwise_xor(seen, old), txl.uint32(0x80000000)
                        )
                        != 0,
                        scope="gpu",
                        ptx_type="b32",
                    )
                    peer_value = txl.local_scalar(txl.u32)
                    txl.ptx.ld.global_.u32(peer_value, payload.ptr_to([generation * 2 + (cta ^ 1)]))
                    txl.ptx.st.global_.u32(observed.ptr_to([generation * 2 + cta]), peer_value)
            else:
                if mode == "relaxed_zero":
                    # Same numerical value as host initialization, but this is
                    # a new device write and conveys no release ordering.
                    txl.ptx.st.relaxed.gpu.global_.u32(counter.ptr_to([0]), txl.uint32(0))
                txl.cuda.wait_until(
                    value, counter.ptr_to([0]), value == txl.uint32(0), scope="gpu", ptx_type="b32"
                )
                txl.ptx.st.global_.u32(observed.ptr_to([0]), value)

    return mega_word_protocol


def inputs():
    return dict(
        counter=np.zeros(1, np.uint32),
        payload=np.zeros(4, np.uint32),
        observed=np.zeros(4, np.uint32),
    )


def build_count_snapshot():
    @cuda_kernel(warps=1, arch="sm_100a", grid=3)
    def mega_count_snapshot(
        counter: txl.Tensor((txl.int64(),), txl.u64), observed: txl.Tensor((txl.int64(),), txl.u32)
    ):
        cta = txl.cta_id()
        with txl.if_(txl.thread_id() == 0), txl.then_():
            value = txl.local_scalar(txl.u64)
            with txl.if_(cta < 2):
                with txl.then_():
                    txl.ptx.atom.sys.global_.add.u64(
                        value,
                        counter.ptr_to([0]),
                        txl.bitwise_or(txl.uint64(1 << 32), txl.cast(cta + 1, "uint64")),
                    )
                with txl.else_():
                    txl.cuda.wait_until(
                        value,
                        counter.ptr_to([0]),
                        txl.cast(txl.shift_right(value, 32), "int32") == 2,
                        scope="sys",
                        ptx_type="u64",
                    )
                    txl.ptx.st.global_.u32(observed.ptr_to([0]), txl.cast(value, "uint32"))

    return mega_count_snapshot
