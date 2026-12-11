"""Promoted locals become plain registers, which carry no validity, so a read
before any write would go unreported: a local that *may* be read before it is
written stays in tracked memory.

The dataflow errs towards tracking. A loop body is analysed once from the
state before the loop, its first iteration: later iterations only see more
writes.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tvm_ffi import structural_visit

from tvm_tirx import ir

from . import builtins, ptx_decode
from .dtypes import handle, op_name, type_key

# `Space::Reg` buffers are bound per lane with `Init::Uninit` like `Local`, but
# their uninitialized reads report `space: register`.
TRACKED_SPACE = "Reg"

_UNROLL_LIMIT = 64
_ALL = None


class _Analysis:
    def __init__(self, candidates: dict[int, tuple[int, ...]]):
        self.shapes = candidates
        self.maybe_uninit: set[int] = set()
        self.pinned: set[int] = set()  # must stay registers (wait_until destinations)
        # Per node: unrolled loops visit one node many times.
        self._loads: dict[int, list[Any]] = {}
        self._decoded: dict[int, Any] = {}

    def value(self, node: Any, env: dict[int, int]) -> int | None:
        kind = type_key(node)
        if kind == "ir.IntImm":
            return int(node.value)
        if kind == "ir.Var":
            return env.get(handle(node))
        if kind == "ir.Cast":
            return self.value(node.value, env)
        ops: dict[str, Callable[[int, int], int | None]] = {
            "prim.Add": lambda a, b: a + b,
            "prim.Sub": lambda a, b: a - b,
            "prim.Mul": lambda a, b: a * b,
            "prim.FloorDiv": lambda a, b: a // b if b else None,
            "prim.FloorMod": lambda a, b: a % b if b else None,
        }
        if kind in ops:
            a, b = self.value(node.a, env), self.value(node.b, env)
            return None if a is None or b is None else ops[kind](a, b)
        return None

    def flat(self, buf: int, indices: Any, env: dict[int, int]) -> int | None:
        shape = self.shapes[buf]
        if len(indices) != len(shape):
            return None
        flat = 0
        for extent, index in zip(shape, indices):
            v = self.value(index, env)
            if v is None or not 0 <= v < extent:
                return None
            flat = flat * extent + v
        return flat

    def written(self, state: dict[int, Any], buf: int, flat: int | None) -> bool:
        have = state.get(buf, set())
        if have is _ALL:
            return True
        if flat is None:
            return False
        return flat in have

    def write(self, state: dict[int, Any], buf: int, flat: int | None) -> None:
        if flat is None:
            return
        have = state.setdefault(buf, set())
        if have is _ALL:
            return
        have.add(flat)
        numel = 1
        for extent in self.shapes[buf]:
            numel *= extent
        if len(have) >= numel:
            state[buf] = _ALL

    @staticmethod
    def copy(state: dict[int, Any]) -> dict[int, Any]:
        return {k: (v if v is _ALL else set(v)) for k, v in state.items()}

    @staticmethod
    def meet(a: dict[int, Any], b: dict[int, Any]) -> dict[int, Any]:
        out: dict[int, Any] = {}
        for key in a.keys() & b.keys():
            x, y = a[key], b[key]
            out[key] = y if x is _ALL else (x if y is _ALL else x & y)
        return out

    def reads(
        self, node: Any, state: dict[int, Any], env: dict[int, int], skip: Any = None
    ) -> None:
        if node is None:
            return
        skipped = None if skip is None else handle(skip)
        for load in self._loads_of(node):
            if skipped is not None and handle(load) == skipped:
                continue
            buf = handle(load.source)
            if buf in self.shapes and not self.written(
                state, buf, self.flat(buf, load.indices, env)
            ):
                self.maybe_uninit.add(buf)

    def _loads_of(self, node: Any) -> list[Any]:
        key = handle(node)
        loads = self._loads.get(key)
        if loads is None:
            loads = []

            def on_load(load: Any, visitor: Any) -> None:
                loads.append(load)
                for index in load.indices:
                    visitor.visit(index)

            structural_visit(node, [(ir.TensorLoad, on_load)])
            self._loads[key] = loads
        return loads

    def _decode(self, value: Any) -> Any:
        key = handle(value)
        if key not in self._decoded:
            try:
                self._decoded[key] = ptx_decode.decode(value)
            except ptx_decode.PtxDecodeError:
                self._decoded[key] = None
        return self._decoded[key]

    def stmt(
        self, node: Any, state: dict[int, Any], env: dict[int, int]
    ) -> tuple[dict[int, Any], bool]:
        kind = type_key(node)
        if kind == "ir.SeqStmt":
            breaks = False
            for child in node.seq:
                state, b = self.stmt(child, state, env)
                breaks = breaks or b
            return state, breaks
        if kind == "ir.RegionStmt":
            for arg in node.args:
                self.reads(arg, state, env)
            return self.stmt(node.body, state, env)
        if kind == "ir.Bind":
            value = node.value
            if type_key(value) == "ir.Call" and str(value.op.name) == "tirx.alloc_tensor":
                state = self.copy(state)
                state.pop(handle(node.var), None)
                return state, False
            self.reads(value, state, env)
            return state, False
        if kind == "ir.TensorStore":
            self.reads(node.value, state, env)
            for index in node.indices:
                self.reads(index, state, env)
            buf = handle(node.dest)
            if buf in self.shapes:
                state = self.copy(state)
                self.write(state, buf, self.flat(buf, node.indices, env))
            return state, False
        if kind == "ir.If":
            self.reads(node.condition, state, env)
            then_state, b1 = self.stmt(node.then_case, self.copy(state), env)
            if node.else_case is None:
                return self.meet(then_state, state), b1
            else_state, b2 = self.stmt(node.else_case, self.copy(state), env)
            return self.meet(then_state, else_state), b1 or b2
        if kind == "ir.For":
            return self.loop(node, state, env), False
        if kind == "ir.While":
            self.reads(node.condition, state, env)
            self.stmt(node.body, self.copy(state), env)
            return state, False
        if kind == "ir.Break":
            return state, True
        if kind == "ir.Evaluate":
            return self.evaluate(node.value, state, env), False
        self.reads(node, state, env)
        return state, False

    def loop(self, node: Any, state: dict[int, Any], env: dict[int, int]) -> dict[int, Any]:
        self.reads(node.begin, state, env)
        self.reads(node.end, state, env)
        start, stop = self.value(node.begin, env), self.value(node.end, env)
        step = 1 if node.step is None else self.value(node.step, env)
        var = handle(node.var)
        if (
            start is not None
            and stop is not None
            and step
            and step > 0
            and 0 < stop - start <= _UNROLL_LIMIT
        ):
            current, breaks = state, False
            for i in range(start, stop, step):
                current, b = self.stmt(node.body, self.copy(current), {**env, var: i})
                breaks = breaks or b
            return state if breaks else current
        inner = {k: v for k, v in env.items() if k != var}
        self.stmt(node.body, self.copy(state), inner)
        return state

    def evaluate(self, value: Any, state: dict[int, Any], env: dict[int, int]) -> dict[int, Any]:
        if type_key(value) != "ir.Call":
            self.reads(value, state, env)
            return state
        name = op_name(value)
        if name.startswith("tirx.ptx.") and ptx_decode.is_table_op(name):
            decoded = self._decode(value)
            if decoded is None:
                self.reads(value, state, env)
                return state
            writes: list[Any] = []
            for info, nodes in zip(decoded.operands, decoded.values):
                for item in nodes:
                    if isinstance(item, str) or item is ptx_decode.SINK:
                        continue
                    if info.rw == "w" and type_key(item) == "ir.TensorLoad":
                        for index in item.indices:
                            self.reads(index, state, env)
                        writes.append(item)
                    else:
                        self.reads(item, state, env)
            self.reads(decoded.predicate, state, env)
            if decoded.predicate is not None or decoded.preserve_dst:
                return state
            return self.store_all(writes, state, env)
        helper = builtins.HELPERS.get(name)
        if name == "tirx.cuda.wait_until" and value.args:
            # The destination is loaded before the predicate (which reads it) runs.
            if type_key(value.args[0]) == "ir.TensorLoad":
                self.pinned.add(handle(value.args[0].source))
            self.reads(value.args[1], state, env)
            state = self.store_all([value.args[0]], state, env)
            for arg in value.args[2:]:
                self.reads(arg, state, env)
            return state
        if helper is not None and any(r in "ox" for r in helper.roles.rstrip("*")):
            writes = []
            for position, arg in enumerate(value.args):
                role = builtins.role(helper.roles, position)
                target = (
                    arg.args[0]
                    if (type_key(arg) == "ir.Call" and op_name(arg) == "tirx.address_of")
                    else None
                )
                if role in "ox" and target is not None and type_key(target) == "ir.TensorLoad":
                    if role == "x":
                        self.reads(target, state, env)
                    else:
                        for index in target.indices:
                            self.reads(index, state, env)
                    writes.append(target)
                else:
                    self.reads(arg, state, env)
            return self.store_all(writes, state, env)
        self.reads(value, state, env)
        return state

    def store_all(
        self, loads: list[Any], state: dict[int, Any], env: dict[int, int]
    ) -> dict[int, Any]:
        state = self.copy(state)
        for load in loads:
            if type_key(load) != "ir.TensorLoad":
                continue
            buf = handle(load.source)
            if buf in self.shapes:
                self.write(state, buf, self.flat(buf, load.indices, env))
        return state


def maybe_uninit_locals(statements: list[Any], candidates: dict[int, tuple[int, ...]]) -> set[int]:
    if not candidates:
        return set()
    analysis = _Analysis(candidates)
    state: dict[int, Any] = {}
    for statement in statements:
        state, _ = analysis.stmt(statement, state, {})
    return analysis.maybe_uninit - analysis.pinned


__all__ = ["TRACKED_SPACE", "maybe_uninit_locals"]
