from __future__ import annotations

import operator
from typing import Any

import numpy as np

_PACKED_FLOAT4 = "float4_e2m1fn"
_LAUNCH_SHAPE = frozenset(
    f"{dim}.{axis}" for dim in ("grid", "block", "cluster", "preferred_cluster") for axis in "xyz"
)


class ConcretizeError(ValueError):
    pass


def concretize(func: Any, inputs: dict[str, Any] | None) -> tuple[Any, dict[str, Any] | None]:
    if not isinstance(inputs, dict) or not hasattr(func, "params"):
        return func, inputs
    func, inputs = _shapes(func, inputs)
    return _launch(func, inputs)


def _is_scalar(parameter: Any) -> bool:
    from tvm_tirx import ir, tirx

    return not tirx.is_tensor_var(parameter) and not isinstance(parameter.ty, ir.PtrType)


def _logical_shape(name: str, value: Any, dtype: str) -> tuple[int, ...]:
    array = np.asarray(value)
    if dtype == _PACKED_FLOAT4:
        if array.dtype != np.uint8 or not array.flags.c_contiguous:
            raise ConcretizeError(
                f"packed float4 buffer {name!r} requires a contiguous uint8 array"
            )
        return (array.size * 2,)
    return tuple(int(extent) for extent in array.shape)


def _scalar(name: str, value: Any) -> int | float | bool:
    if isinstance(value, np.ndarray) and value.ndim:
        raise ConcretizeError(f"scalar input {name!r} has a buffer value")
    value = value.item() if hasattr(value, "item") else value
    if not isinstance(value, (int, float, bool)):
        raise ConcretizeError(f"scalar input {name!r} is not a scalar value")
    return value


def _shapes(func: Any, inputs: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    from tvm_tirx import ir, tirx

    buffers = {
        str(parameter.name): parameter
        for parameter in func.params
        if tirx.is_tensor_var(parameter)
        and str(parameter.name) in inputs
        and any(isinstance(extent, tirx.Var) for extent in parameter.ty.shape)
    }
    if not buffers:
        return func, inputs
    bindings: dict[Any, Any] = {}
    for name, parameter in buffers.items():
        shape = _logical_shape(name, inputs[name], str(parameter.ty.dtype))
        if len(shape) != len(parameter.ty.shape):
            raise ConcretizeError(
                f"buffer {name!r} has rank {len(shape)}, expected {len(parameter.ty.shape)}"
            )
        for extent, size in zip(parameter.ty.shape, shape, strict=True):
            if isinstance(extent, tirx.Var):
                bound = bindings.setdefault(extent, ir.IntImm(str(extent.ty.dtype), size))
                if bound.value != size:
                    raise ConcretizeError(
                        f"input shapes disagree: {str(extent.name)!r} is {bound.value} and {size}"
                    )
    dimensions = {
        str(parameter.name): parameter
        for parameter in func.params
        if _is_scalar(parameter)
        and str(parameter.name) in inputs
        and any(
            parameter.same_as(extent) for buffer in buffers.values() for extent in buffer.ty.shape
        )
    }
    for name, parameter in dimensions.items():
        if _scalar(name, inputs[name]) != bindings[parameter].value:
            raise ConcretizeError(f"shape {name!r} disagrees with its scalar input")
    return _specialize(func, bindings), {k: v for k, v in inputs.items() if k not in dimensions}


def _launch(func: Any, inputs: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    from tvm_tirx import tirx

    used = _launch_dependencies(func)
    required = {
        parameter: _scalar(str(parameter.name), inputs[str(parameter.name)])
        for parameter in func.params
        if _is_scalar(parameter) and str(parameter.name) in inputs and parameter in used
    }
    if not required:
        return func, inputs
    specialized = _specialize(
        func,
        {
            parameter: tirx.const(value, str(parameter.ty.dtype))
            for parameter, value in required.items()
        },
    )
    names = {str(parameter.name) for parameter in required}
    return _fold_constants(specialized), {k: v for k, v in inputs.items() if k not in names}


def _launch_dependencies(func: Any) -> set[Any]:
    from tvm_ffi import structural_visit

    from tvm_tirx import ir, tirx

    body = func.body
    statements = list(body.seq) if isinstance(body, ir.SeqStmt) else [body]
    entry = next(
        (
            s
            for s in statements
            if isinstance(s, ir.RegionStmt) and str(s.op.name) == "tirx.device_entry"
        ),
        None,
    )
    fields = None if entry is None or entry.attrs is None else entry.attrs.get("cuda.launch_fields")
    if fields is None or len(fields) != len(entry.args):
        return set()
    binds = {s.var: s.value for s in statements if isinstance(s, ir.Bind)}

    def variables(node: Any) -> list[Any]:
        found: list[Any] = []
        structural_visit(node, [(tirx.Var, lambda var, _visitor: found.append(var))])
        return found

    pending = [
        var
        for field, arg in zip(fields, entry.args)
        if str(field) in _LAUNCH_SHAPE
        for var in variables(arg)
    ]
    seen: set[Any] = set()
    while pending:
        var = pending.pop()
        if var in seen:
            continue
        seen.add(var)
        if var in binds:
            pending += variables(binds[var])
    return seen


def _specialize(func: Any, bindings: dict[Any, Any]) -> Any:
    import tvm_ffi

    from tvm_tirx import tirx

    params = [parameter for parameter in func.params if parameter not in bindings]
    return tvm_ffi.structural_map(
        tirx.Function(params, func.body, func.ret_type, func.attrs, func.loc),
        [(tirx.Var, lambda var: bindings.get(var, var))],
    )


def _fold_constants(func: Any) -> Any:
    """Substituting launch scalars leaves a grid extent ``(h_q + 7) // 8`` as ``(64 + 7) // 8``,
    which lowering needs as one IntImm."""
    import tvm_ffi

    from tvm_tirx import ir, tirx

    ops = {
        tirx.Add: operator.add,
        tirx.Sub: operator.sub,
        tirx.Mul: operator.mul,
        tirx.FloorDiv: operator.floordiv,
        tirx.FloorMod: operator.mod,
    }

    def folder(kind):
        def fold(expr):
            a, b = expr.a, expr.b
            if not (isinstance(a, ir.IntImm) and isinstance(b, ir.IntImm)):
                return expr
            if kind in (tirx.FloorDiv, tirx.FloorMod) and b.value == 0:
                return expr
            return ir.IntImm(str(expr.ty.dtype), ops[kind](a.value, b.value))

        return fold

    return tvm_ffi.structural_map(func, [(kind, folder(kind)) for kind in ops])


__all__ = ["ConcretizeError", "concretize"]
