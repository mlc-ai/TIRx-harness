from __future__ import annotations

import re
import struct
from functools import cache
from typing import Any

from tvm_ffi import structural_visit

from tvm_tirx import ir

from . import program_builder as pb

_SCALAR_BITS = {name: pb.DTYPE_BITS[dtype] for name, dtype in pb.TVM_DTYPES.items()}

_VECTOR = re.compile(r"^(.*?)x(\d+)$")


def type_key(node: Any) -> str:
    info = getattr(type(node), "__tvm_ffi_type_info__", None)
    return info.type_key if info is not None else type(node).__name__


def handle(node: Any) -> int:
    return int(node.__chandle__())


def op_name(call: Any) -> str:
    return str(getattr(call.op, "name", ""))


def string_value(node: Any) -> str | None:
    return str(node.value) if type_key(node) == "ir.StringImm" else None


def int_value(node: Any) -> int | None:
    return int(node.value) if type_key(node) == "ir.IntImm" else None


def int32(value: int) -> Any:
    return ir.IntImm("int32", value)


def statements(body: Any) -> list[Any]:
    return list(body.seq) if type_key(body) == "ir.SeqStmt" else [body]


def reads_tensor(node: Any, tensor: Any) -> bool:
    found = False

    def on_load(load: Any, visitor: Any) -> None:
        nonlocal found
        found |= handle(load.source) == handle(tensor)
        visitor.default_visit(load)

    structural_visit(node, [(ir.TensorLoad, on_load)])
    return found


@cache
def split(dtype: str) -> tuple[str, int]:
    if dtype in _SCALAR_BITS:
        return dtype, 1
    match = _VECTOR.match(dtype)
    if match and match.group(1) in _SCALAR_BITS:
        return match.group(1), int(match.group(2))
    return dtype, 1


def bits(dtype: str) -> int:
    element, lanes = split(dtype)
    if element not in _SCALAR_BITS:
        raise ValueError(f"unknown dtype {dtype!r}")
    return _SCALAR_BITS[element] * lanes


def known(dtype: str) -> bool:
    return split(dtype)[0] in _SCALAR_BITS


def is_float(dtype: str) -> bool:
    element = split(dtype)[0]
    return element.startswith(("float", "bfloat", "tf32"))


def is_signed(dtype: str) -> bool:
    return split(dtype)[0].startswith("int")


def dtype_of(node: Any) -> str:
    ty = getattr(node, "ty", None)
    if ty is None:
        return ""
    if type_key(ty) in ("ir.PtrType", "tirx.TensorType", "tirx.TensorMapType"):
        return "handle"
    dtype = getattr(ty, "dtype", None)
    if dtype is None:
        return ""
    text = str(dtype)
    return "" if text == "void" else text


def _float_bits(element: str, value: float) -> int:
    if element == "float32":
        return int(struct.unpack("<I", struct.pack("<f", value))[0])
    if element == "float64":
        return int(struct.unpack("<Q", struct.pack("<d", value))[0])
    if element == "float16":
        return int(struct.unpack("<H", struct.pack("<e", value))[0])
    import ml_dtypes
    import numpy as np

    scalar = getattr(ml_dtypes, element, None)
    if scalar is None:
        raise ValueError(f"constant of dtype {element} is not encodable")
    raw = np.array([value], dtype=scalar).view(
        np.uint8 if np.dtype(scalar).itemsize == 1 else np.uint16
    )
    return int(raw[0]) & ((1 << _SCALAR_BITS[element]) - 1)


def encode(dtype: str, value: int | float) -> int:
    element, lanes = split(dtype)
    if element not in _SCALAR_BITS:
        raise ValueError(f"constant of dtype {dtype} is not encodable")
    width = _SCALAR_BITS[element]
    if is_float(element):
        lane = _float_bits(element, float(value))
    elif element == "bool":
        lane = int(bool(value))
    else:
        lane = int(value) & ((1 << width) - 1)
    result = 0
    for index in range(lanes):
        result |= lane << (index * width)
    return result


__all__ = [
    "bits",
    "dtype_of",
    "encode",
    "handle",
    "int32",
    "int_value",
    "is_float",
    "is_signed",
    "known",
    "op_name",
    "reads_tensor",
    "split",
    "statements",
    "string_value",
    "type_key",
]
