from __future__ import annotations

import re
import struct
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .lowering.program_builder import DTYPE_BITS


class InputError(ValueError):
    pass


class MissingBindingsError(InputError):
    def __init__(self, missing: list[str]):
        super().__init__(f"missing concrete inputs: {missing}")
        self.missing = missing


@dataclass(frozen=True)
class BoundInput:
    name: str
    kind: str
    native: tuple
    dtype: np.dtype | None = None
    shape: tuple[int, ...] | None = None
    base: str | None = None
    # Host data pointer of a buffer, so that a host pointer stored in memory
    # (a pointer table) resolves to it.
    host_addr: int | None = None
    patch_offset: int | None = None


_HOST_SCALARS = {
    "Pred": ("bool", None),
    "S8": ("int8", "<b"),
    "S16": ("int16", "<h"),
    "S32": ("int32", "<i"),
    "S64": ("int64", "<q"),
    "U8": ("uint8", "<B"),
    "U16": ("uint16", "<H"),
    "U32": ("uint32", "<I"),
    "U64": ("uint64", "<Q"),
    "F16": ("float16", None),
    "BF16": ("bfloat16", None),
    "TF32": ("float32", "<f"),
    "F32": ("float32", "<f"),
    "F64": ("float64", "<d"),
}


def _slot_kind(slot: Mapping[str, Any]) -> str:
    kind = slot.get("kind", "Buffer")
    if isinstance(kind, Mapping):  # ParamKind::ImplicitShape { buffer, axis }
        kind = next(iter(kind))
    return re.sub(r"(?<!^)(?=[A-Z])", "_", str(kind)).lower()


def _scalar_bits(name: str, value: Any, ty: Mapping[str, Any] | None) -> int:
    elem = str((ty or {}).get("elem", "S64"))
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]
    want, fmt = _HOST_SCALARS.get(elem, (None, None))
    if isinstance(value, np.generic):
        if (
            want is not None
            and want.startswith(("int", "uint"))
            and not isinstance(value, (np.integer, np.bool_))
        ):
            raise InputError(f"scalar {name!r} requires dtype {want}, got {value.dtype.name}")
        value = value.item()
    elif want is not None and want.startswith(("int", "uint")) and isinstance(value, float):
        raise InputError(f"scalar {name!r} requires dtype {want}, got float")
    if isinstance(value, (np.ndarray, list, tuple, bytes, bytearray, memoryview)) or hasattr(
        value, "__dlpack__"
    ):
        shape = getattr(value, "shape", None)
        what = (
            f"{type(value).__name__} of shape {tuple(shape)}"
            if shape is not None
            else type(value).__name__
        )
        raise InputError(
            f"scalar argument {name!r} has a buffer value ({what}); pass a Python or NumPy scalar"
        )
    if isinstance(value, (bool, np.bool_)) or elem == "Pred":
        return int(bool(value))
    if elem == "F16":
        return int(np.array(value, dtype=np.float16).view(np.uint16))
    if elem == "BF16":
        return int(np.array(value, dtype=np.float32).view(np.uint32)) >> 16
    if fmt is None:
        raise InputError(f"scalar argument {name!r} has unsupported dtype {elem}")
    try:
        packed = struct.pack(fmt, value)
    except struct.error as error:
        raise InputError(
            f"scalar argument {name!r}={value!r} is outside {want} range: {error}"
        ) from error
    return int.from_bytes(packed, "little")


# ml_dtypes types that store one sub-byte value per byte.
_UNPACKED_SUB_BYTE = frozenset(
    {"float4_e2m1fn", "int4", "uint4", "int2", "uint2", "float6_e2m3fn", "float6_e3m2fn"}
)
_SUB_BYTE_ELEMS = frozenset(dtype for dtype, bits in DTYPE_BITS.items() if bits < 8)


def _reject_unpacked_sub_byte(name: str, array: np.ndarray, slot: Mapping[str, Any]) -> None:
    """Sub-byte buffers must be bound packed, as uint8: a one-value-per-byte
    ml_dtypes array would silently be read as packed bytes."""

    elem = str((slot.get("dtype") or {}).get("elem", ""))
    if array.dtype.name in _UNPACKED_SUB_BYTE or (
        elem in _SUB_BYTE_ELEMS and array.dtype.itemsize != 1
    ):
        raise InputError(
            f"buffer argument {name!r} holds sub-byte {elem or array.dtype.name} values "
            "one per byte "
            f"({array.dtype}); bind the packed bytes as a contiguous uint8 array"
        )


def _byte_view(array: np.ndarray) -> memoryview:
    """No copy: the extension copies the bytes once, straight into the
    engine's buffer (a ``tobytes`` here would be a second full copy of every
    weight)."""

    return memoryview(array.view(np.uint8).reshape(-1))


def _names(module: Any) -> tuple[dict[str, Mapping[str, Any]], dict[str, str]]:
    slots: dict[str, Mapping[str, Any]] = {}
    lookup: dict[str, str] = {}
    for index, kernel in enumerate(module.kernels):
        names = [str(slot["name"]) for slot in kernel["host_abi"]]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise InputError(
                f"ambiguous host binding: kernel {index} has several parameters named {repeated}"
            )
        for slot in kernel["host_abi"]:
            canonical = str(slot["name"])
            slots.setdefault(canonical, slot)
            for alias in (canonical, slot.get("local_name"), *(slot.get("aliases") or ())):
                if alias:
                    lookup.setdefault(f"k{index}:{alias}", canonical)
                    previous = lookup.setdefault(str(alias), canonical)
                    if previous != canonical:
                        lookup[str(alias)] = ""
    return slots, lookup


def canonical_name(module: Any, given: str) -> str:
    canonical = _names(module)[1].get(given)
    if canonical is None:
        raise InputError(f"{given!r} names no parameter of the module")
    if canonical == "":
        raise InputError(f"{given!r} is ambiguous across kernels")
    return canonical


def _buffer_input(name: str, host: np.ndarray, array: np.ndarray, **fields: Any) -> BoundInput:
    return BoundInput(
        name,
        "buffer",
        ("buffer", _byte_view(array), None),
        dtype=array.dtype,
        shape=tuple(array.shape),
        host_addr=int(host.__array_interface__["data"][0]) if host.size else None,
        **fields,
    )


def canonicalize_inputs(
    module: Any, inputs: Mapping[str, Any], extra: Mapping[str, Any] | None = None
) -> dict[str, BoundInput]:
    """``extra`` binds arrays no parameter names (targets of host pointers
    stored in memory) under their labels."""

    slots, lookup = _names(module)
    bound: dict[str, BoundInput] = {}
    tensor_map_bases: dict[int, str] = {}
    given_objects: dict[str, Any] = {}

    def register_base(owner: str, base: np.ndarray) -> str:
        base_name = tensor_map_bases.get(id(base))
        if base_name is None:
            base_name = next(
                (n for n, given in inputs.items() if given is base and lookup.get(n)),
                f"{owner}.__base__",
            )
            base_name = lookup.get(base_name, base_name)
            tensor_map_bases[id(base)] = base_name
            if base_name not in bound:
                given_objects.setdefault(base_name, base)
                bound[base_name] = _buffer_input(base_name, base, np.ascontiguousarray(base))
        return base_name

    for given, value in inputs.items():
        canonical = lookup.get(given)
        if canonical is None:
            raise InputError(f"input {given!r} is unknown; expected one of {sorted(slots)}")
        if canonical == "":
            raise InputError(f"input {given!r} is ambiguous across kernels")
        if canonical in given_objects:
            # Kernel-qualified names (`k0:x`, `k1:x`) of one shared binding
            # may repeat when they carry the same value.
            if given_objects[canonical] is value:
                continue
            previous = bound[canonical]
            if not (
                isinstance(value, np.ndarray)
                and previous.kind == "buffer"
                and np.ascontiguousarray(value).view(np.uint8).tobytes() == previous.native[1]
            ):
                raise InputError(
                    f"input {canonical!r} is bound more than once with different values"
                )
            continue
        given_objects[canonical] = value
        slot = slots[canonical]
        kind = _slot_kind(slot)
        if isinstance(value, tuple) and value and value[0] == "pointer":
            bound[canonical] = BoundInput(
                canonical, "pointer", ("pointer", str(value[1]), int(value[2]))
            )
        elif kind in ("scalar", "implicit_shape"):
            bound[canonical] = BoundInput(
                canonical, "scalar", ("scalar", _scalar_bits(canonical, value, slot.get("dtype")))
            )
        elif kind == "tensor_map":
            image = np.ascontiguousarray(np.asarray(value)).view(np.uint8).reshape(-1)
            if image.size != 128:
                raise InputError(
                    f"tensor map {canonical!r} must be a 128-byte image, got {image.size} bytes"
                )
            base = getattr(value, "_tensor_map_base", None)
            if base is None:
                bound[canonical] = BoundInput(
                    canonical, "tensor_map", ("tensor_map", image.tobytes())
                )
                continue
            # A host descriptor (tirx_harness.numsim.cases.TensorMap) addresses
            # a host array: bind that array as a buffer and let the engine
            # encode the map against the array's engine address.
            base = np.asarray(base)
            base_name = register_base(canonical, base)
            pointer = int.from_bytes(image[0:8].tobytes(), "little")
            offset = pointer - int(base.__array_interface__["data"][0])
            if not 0 <= offset <= base.nbytes:
                raise InputError(f"tensor map {canonical!r} does not address its base array")
            bound[canonical] = BoundInput(
                canonical,
                "tensor_map",
                ("tensor_map_of", base_name, offset, image.tobytes()),
                base=base_name,
            )
        else:
            if hasattr(value, "detach") and hasattr(value, "cpu"):
                value = value.detach().cpu().numpy()
            host = np.asarray(value)
            array = np.ascontiguousarray(host)
            if array.dtype == object:
                raise InputError(f"buffer argument {canonical!r} is not a numeric array")
            _reject_unpacked_sub_byte(canonical, array, slot)
            descriptor_base = getattr(value, "_tensor_map_base", None)
            patch = base_name = None
            if descriptor_base is not None and array.nbytes == 128:
                # A host descriptor image (tirx_harness's TensorMap sets
                # `_tensor_map_base`) passed to a plain uint8[128] parameter:
                # its pointer must name the engine address of the base array,
                # not the host pointer.
                descriptor_base = np.asarray(descriptor_base)
                base_name = register_base(canonical, descriptor_base)
                pointer = int.from_bytes(array.view(np.uint8)[0:8].tobytes(), "little")
                patch = pointer - int(descriptor_base.__array_interface__["data"][0])
                if not 0 <= patch <= descriptor_base.nbytes:
                    raise InputError(f"descriptor {canonical!r} does not address its base array")
            bound[canonical] = _buffer_input(
                canonical, host, array, base=base_name, patch_offset=patch
            )
    for kernel in module.kernels:
        abi = kernel["host_abi"]
        for slot in abi:
            source = bound.get(str(slot["name"]))
            if source is None or source.kind != "buffer" or not slot.get("shape"):
                continue
            _bind_shape(slot, abi, source, bound)
    for kernel in module.kernels:
        abi = kernel["host_abi"]
        for slot in abi:
            kind = slot.get("kind")
            if not (isinstance(kind, Mapping) and "ImplicitShape" in kind):
                continue
            name = str(slot["name"])
            buffer = str(abi[int(kind["ImplicitShape"]["buffer"])]["name"])
            axis = int(kind["ImplicitShape"]["axis"])
            source = bound.get(buffer)
            if source is None or source.shape is None:
                continue  # reported as missing below
            if axis >= len(source.shape):
                raise InputError(
                    f"{name!r}: buffer {buffer!r} has rank {len(source.shape)}, needs axis {axis}"
                )
            value = _scalar_bits(name, int(source.shape[axis]), slot.get("dtype"))
            if name in bound and bound[name].native[1] != value:
                raise InputError(
                    f"{name!r} disagrees with {buffer!r}.shape[{axis}]={source.shape[axis]}"
                )
            bound[name] = BoundInput(name, "scalar", ("scalar", value))
    for label, value in (extra or {}).items():
        if label in bound:
            raise InputError(f"extra allocation {label!r} collides with an input")
        host = np.asarray(value)
        given_objects[label] = value
        bound[label] = _buffer_input(label, host, np.ascontiguousarray(host))
    _resolve_aliased_buffers(bound, given_objects)
    _patch_descriptor_pointers(module, bound)
    # A tensor-map parameter with no host value and no engine-encodable spec
    # is accepted for kernels that never use it: bind an all-zero image, which
    # the descriptor decoder rejects, so any use fails closed.
    for name, slot in slots.items():
        if (
            name not in bound
            and _slot_kind(slot) == "tensor_map"
            and not slot.get("tensor_map")
            and slot.get("implicit_base") is None
        ):
            bound[name] = BoundInput(name, "tensor_map", ("tensor_map", bytes(128)))
    missing = sorted(
        name
        for name, slot in slots.items()
        if name not in bound and not slot.get("tensor_map") and slot.get("implicit_base") is None
    )
    if missing:
        raise MissingBindingsError(missing)
    return bound


def _bind_shape(
    slot: Mapping[str, Any], abi: tuple, source: BoundInput, bound: dict[str, BoundInput]
) -> None:
    name = str(slot["name"])
    dims = list(slot["shape"])
    shape = source.shape or ()
    consts = [d.get("Const") if isinstance(d, Mapping) else None for d in dims]
    if len(dims) == len(shape):
        mismatch = [
            (axis, want, got)
            for axis, (want, got) in enumerate(zip(consts, shape))
            if want is not None and int(want) != int(got)
        ]
        if not mismatch:
            for axis, dim in enumerate(dims):
                if isinstance(dim, Mapping) and "Param" in dim:
                    target = abi[int(dim["Param"])]
                    target_name = str(target["name"])
                    value = int(shape[axis])
                    if target_name in bound:
                        given = bound[target_name]
                        if given.kind == "scalar" and given.native[1] != _scalar_bits(
                            target_name, value, target.get("dtype")
                        ):
                            raise InputError(
                                f"{target_name!r} disagrees with {name!r}.shape[{axis}]={value}"
                            )
                    else:
                        bound[target_name] = BoundInput(
                            target_name,
                            "scalar",
                            ("scalar", _scalar_bits(target_name, value, target.get("dtype"))),
                        )
            return
    # Different rank or dims: accept a reinterpretation of the same bytes
    # (e.g. fp8 data in a uint8 slot) when the slot is fully static.
    if all(c is not None for c in consts):
        elem = str((slot.get("dtype") or {}).get("elem", "U8"))
        lanes = int((slot.get("dtype") or {}).get("lanes", 1))
        bits = int(np.prod([int(c) for c in consts], dtype=np.int64)) * DTYPE_BITS[elem] * lanes
        nbytes = len(source.native[1])
        if (bits + 7) // 8 == nbytes:
            return
    raise InputError(
        f"buffer {name!r}: array shape {tuple(shape)} ({source.dtype}) does not match the kernel's "
        f"declared shape {[c if c is not None else '?' for c in consts]} ({slot.get('dtype')})"
    )


def _memory_span(value: Any) -> tuple[int, int] | None:
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return None  # torch tensors are copied to numpy; no host aliasing
    if not isinstance(value, np.ndarray) or value.nbytes == 0:
        return None
    lo, hi = np.lib.array_utils.byte_bounds(value)
    return lo, hi


def host_addresses(bound: Mapping[str, BoundInput]) -> dict[str, int]:
    return {
        name: b.host_addr
        for name, b in bound.items()
        if b.kind == "buffer" and b.host_addr is not None
    }


def _patch_descriptor_pointers(module: Any, bound: dict[str, BoundInput]) -> None:
    pending = {name: b for name, b in bound.items() if b.patch_offset is not None}
    if not pending:
        return
    natives = {name: b.native for name, b in bound.items()}
    addresses = module.plan_global_addresses(natives, host_addrs=host_addresses(bound))
    for name, b in pending.items():
        if b.base not in addresses:
            raise InputError(
                f"descriptor {name!r}: the engine placed no allocation for its base {b.base!r}"
            )
        image = bytearray(b.native[1])
        image[0:8] = int(addresses[b.base] + b.patch_offset).to_bytes(8, "little")
        bound[name] = replace(b, native=("buffer", bytes(image), None))


def _resolve_aliased_buffers(bound: dict[str, BoundInput], values: Mapping[str, Any]) -> None:
    """Buffer arguments bound to overlapping host memory share one engine
    allocation, so writes through one name are visible through the other and
    the checker sees the aliasing."""

    import ctypes

    spans: list[tuple[int, int, str]] = []
    for name, b in bound.items():
        if b.kind != "buffer" or name not in values:
            continue
        span = _memory_span(values[name])
        if span is not None:
            spans.append((span[0], span[1], name))
    spans.sort()
    groups: list[list[tuple[int, int, str]]] = []
    for lo, hi, name in spans:
        if groups and lo < max(h for _, h, _ in groups[-1]):
            groups[-1].append((lo, hi, name))
        else:
            groups.append([(lo, hi, name)])
    for index, group in enumerate(g for g in groups if len(g) > 1):
        for _, _, name in group:
            if not np.asarray(values[name]).flags.c_contiguous:
                raise NotImplementedError(
                    f"buffer argument {name!r} is a non-contiguous view aliasing another argument; "
                    "v2 binds aliased host memory as contiguous byte views"
                )
        lo = min(start for start, _, _ in group)
        hi = max(h for _, h, _ in group)
        region = f"__host_region_{index}"
        bound[region] = BoundInput(
            region,
            "buffer",
            ("buffer", ctypes.string_at(lo, hi - lo), None),
            dtype=np.dtype(np.uint8),
            shape=(hi - lo,),
            host_addr=lo,
        )
        for start, end, name in group:
            b = bound[name]
            bound[name] = BoundInput(
                name,
                "view",
                ("view", region, start - lo, end - start),
                dtype=b.dtype,
                shape=b.shape,
                base=region,
            )
