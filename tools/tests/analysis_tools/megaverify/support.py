import contextlib
import functools
import inspect
import json
import re

import tirx_kernels.tirx_lite as txl
from tirx_harness import megaverify as mk

R = mk.permission.R
W = mk.permission.W
ADD = mk.permission.ADD


def cuda_kernel(
    *,
    warps,
    grid=None,
    cluster=None,
    preferred_cluster=None,
    arch="sm_100a",
    min_blocks_per_sm=None,
    check_ir=True,
    allowed_func_calls=(),
    host_prelude=None,
    pdl=False,
    cooperative=False,
):
    def flat(extents):
        if extents is None or not isinstance(extents, (list, tuple)):
            return extents
        product = 1
        for extent in extents:
            product = product * extent
        return [product]

    def decorator(fn):
        signature = inspect.signature(fn)
        names = [name for name in signature.parameters if name != "host"]

        def body(*args):
            params = dict(zip(names, args))
            host = (
                host_prelude(params) if host_prelude is not None else None
            )  # host code precedes the device entry
            dims = grid if grid is not None else params.get("num_sms", 1)
            dims = dims(params) if callable(dims) else dims
            config = dict(
                grid=flat(dims) if isinstance(dims, (list, tuple)) else dims, block=warps * 32
            )
            if cluster is not None:
                config["cluster"] = flat(cluster)
            if preferred_cluster is not None:
                config["preferred_cluster"] = flat(preferred_cluster)
            if pdl:
                config["programmatic_stream_serialization"] = True
            if cooperative:
                config["cooperative"] = True
            attrs = (
                txl.cuda.KernelAttributes(min_blocks_per_sm=min_blocks_per_sm)
                if min_blocks_per_sm
                else None
            )
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(**config),
                kernel_attrs=attrs,
                backend_config={"cuda": {"arch": arch}},
            )
            if host_prelude is None:
                fn(*args)
            else:
                fn(*args, host=host)

        functools.update_wrapper(body, fn)
        body.__signature__ = inspect.Signature([signature.parameters[name] for name in names])
        return txl.kernel(check_ir=check_ir, allowed_func_calls=tuple(allowed_func_calls))(body)

    return decorator


def cluster_rank(extents):
    rank = txl.cuda.cluster_cta_id("x")
    if len(extents) == 1:
        return rank
    coordinates, divisor = [], 1
    for extent in extents:
        coordinates.append((rank // divisor) % extent)
        divisor = divisor * extent
    return coordinates


def check(func, inputs=None, *, workers=1, **kwargs):
    from tirx_harness.megaverify.check import check as run

    return run(func, inputs or {}, max_workers=workers, **kwargs)


def _text(report):
    return json.dumps(report.to_dict(), ensure_ascii=False, default=str)


def clean(report):
    assert report.verdict == "clean", _text(report)[:3000]


def error(report, pattern):
    data = report.to_dict()
    assert data["verdict"] == "error", _text(report)[:3000]
    assert any(re.search(pattern, e) for e in data["errors"]), (
        f"no error matches /{pattern}/:\n" + "\n".join(data["errors"])[:3000]
    )


def warning(report, pattern):
    data = report.to_dict()
    assert data["verdict"] == "clean", _text(report)[:3000]
    assert any(re.search(pattern, w) for w in data["warnings"]), _text(report)[:3000]


@contextlib.contextmanager
def lane0(warp):
    with txl.if_(txl.And(txl.warp_id() == warp, txl.lane_id() == 0)), txl.then_():
        yield


def init_barriers(*barriers):
    for barrier, count in barriers:
        barrier.init(count)
    with txl.if_(txl.cuda.thread_rank() == 0), txl.then_():
        txl.ptx.fence.mbarrier_init.release.cluster()
    txl.cuda.cta_sync()


def write(buf, index, value=1):
    txl.ptx.st.shared.s32(buf.ptr_to([index]), txl.int32(value))


def read(buf, index):
    value = txl.local_scalar(txl.i32)
    txl.ptx.ld.shared.s32(value, buf.ptr_to([index]))
    return value


def aligned_copy(values, alignment=128):
    """A copy of ``values`` whose base is ``alignment``-byte aligned (a TensorMap base must be 128-byte aligned)."""
    import numpy as np

    source = np.asarray(values)
    storage = np.empty(source.nbytes + alignment, dtype=np.uint8)
    offset = (-storage.ctypes.data) % alignment
    result = storage[offset : offset + source.nbytes].view(source.dtype).reshape(source.shape)
    result[...] = source
    return result
