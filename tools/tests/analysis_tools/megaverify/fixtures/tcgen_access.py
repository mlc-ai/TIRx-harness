import tirx_kernels.tirx_lite as txl


def _tcgen_load_16x256x8(tmem_address, values=None):
    if values is None:
        values = txl.alloc_local((32,), "float32")
    txl.ptx["tcgen05.ld.sync.aligned.16x256b.x8.b32"](
        *[values[index] for index in range(32)], txl.cast(tmem_address, "uint32")
    )
    return values


def _tcgen_store_16x256x8(tmem_address, values):
    txl.ptx["tcgen05.st.sync.aligned.16x256b.x8.b32"](
        txl.cast(tmem_address, "uint32"), *[values[index] for index in range(32)]
    )


def _tcgen_load_32x32x32(tmem_address):
    values = txl.alloc_local((32,), "float32")
    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
        *[values[index] for index in range(32)], txl.cast(tmem_address, "uint32")
    )
    return values


def _tcgen_store_32x32x32(tmem_address, values):
    txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
        txl.cast(tmem_address, "uint32"), *[values[index] for index in range(32)]
    )


def _tcgen_wait_load():
    txl.ptx.tcgen05.wait__ld.sync.aligned()


def _tcgen_wait_store():
    txl.ptx.tcgen05.wait__st.sync.aligned()
