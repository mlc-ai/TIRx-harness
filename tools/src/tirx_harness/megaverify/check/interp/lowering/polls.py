"""A relaxed poll followed by one acquire load waits for ``v >= e`` at that
acquire: it reads a value coherence-after the one that met the target."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tvm_ffi import structural_equal, structural_visit

from tvm_tirx import ir, tirx

from . import ptx_decode
from .dtypes import dtype_of, handle, op_name, reads_tensor, statements, type_key
from .memory import RegArray

if TYPE_CHECKING:
    from .ir_walk import Lowerer


def _load(stmt: Any) -> tuple[Any, dict[str, Any]] | None:
    if type_key(stmt) != "ir.Evaluate" or type_key(stmt.value) != "ir.Call":
        return None
    call = stmt.value
    if op_name(call) != "tirx.ptx.ld":
        return None
    try:
        decoded = ptx_decode.decode(call)
    except ptx_decode.PtxDecodeError:
        return None
    if decoded.predicate is not None:
        return None
    names = [o.name for o in decoded.operands]
    if "d" not in names or "addr" not in names:
        return None
    dst = decoded.values[names.index("d")]
    addr = decoded.values[names.index("addr")]
    if len(dst) != 1 or len(addr) != 1:
        return None
    return call, {
        "sem": decoded.modifier("sem"),
        "scope": decoded.modifier("scope") or "gpu",
        "space": decoded.modifier("space"),
        "mmio": bool(decoded.modifier("mmio")),
        "dtype": dtype_of(dst[0]),
        "dst": dst[0],
        "addr": addr[0],
    }


def _same(a: Any, b: Any) -> bool:
    return structural_equal(a, b)


class PollMixin:
    def _local_dst(self: Lowerer, dst: Any) -> bool:
        return type_key(dst) == "ir.TensorLoad" and isinstance(
            self.refs.get(handle(dst.source)), RegArray
        )

    def _expected_ok(self: Lowerer, expected: Any, dst: Any) -> bool:
        ok = True

        def on_load(load: Any, visitor: Any) -> None:
            nonlocal ok
            ref = self.refs.get(handle(load.source))
            ok &= isinstance(ref, RegArray) and handle(load.source) != handle(dst.source)
            visitor.default_visit(load)

        def on_call(call: Any, visitor: Any) -> None:
            nonlocal ok
            ok = False

        structural_visit(expected, [(ir.TensorLoad, on_load), (ir.Call, on_call)])
        return ok

    def _retry(self: Lowerer, stmt: Any, load: Any) -> Any | None:
        if type_key(stmt) != "ir.While" or type_key(stmt.condition) != "prim.NE":
            return None
        body = statements(stmt.body)
        if len(body) != 1 or type_key(body[0]) != "ir.Evaluate":
            return None
        if not _same(body[0].value, load):
            return None
        return stmt.condition

    def poll(self: Lowerer, seq: list[Any], index: int) -> int:
        first = _load(seq[index])
        if first is None or index + 1 >= len(seq):
            return 0
        call, parts = first
        condition = self._retry(seq[index + 1], call)
        if condition is None or not self._poll_operands(parts, condition):
            return 0
        if parts["sem"] == "acquire" and parts["dtype"] == "uint32":
            accepted = tirx.EQ(condition.a, condition.b)
            self.emit_wait(
                call, parts["dst"], parts["addr"], accepted, parts["scope"], "global", "b32"
            )
            return 2
        if parts["sem"] == "relaxed" and parts["dtype"] == "uint32" and index + 2 < len(seq):
            last = _load(seq[index + 2])
            if last is None:
                return 0
            acquire_call, acquire = last
            if (
                acquire["sem"] != "acquire"
                or acquire["dtype"] != "uint32"
                or acquire["space"] != "global"
                or acquire["mmio"]
                or not _same(acquire["addr"], parts["addr"])
                or not _same(acquire["dst"], parts["dst"])
            ):
                return 0
            accepted = tirx.GE(condition.a, condition.b)
            self.emit_wait(
                acquire_call,
                acquire["dst"],
                acquire["addr"],
                accepted,
                acquire["scope"],
                "global",
                "b32",
            )
            return 3
        return 0

    def _poll_operands(self: Lowerer, parts: dict[str, Any], condition: Any) -> bool:
        dst = parts["dst"]
        return (
            parts["space"] == "global"
            and not parts["mmio"]
            and self._local_dst(dst)
            and _same(condition.a, dst)
            and not reads_tensor(parts["addr"], dst.source)
            and self._expected_ok(condition.b, dst)
        )

    def raw_poll(self: Lowerer, loop: Any) -> bool:
        condition = loop.condition
        if (
            type_key(condition) != "prim.EQ"
            or type_key(condition.b) != "ir.IntImm"
            or int(condition.b.value) != 0
        ):
            return False
        body = statements(loop.body)
        if not 1 <= len(body) <= 2:
            return False
        first = _load(body[0])
        if first is None:
            return False
        call, parts = first
        if (
            parts["sem"] != "acquire"
            or parts["space"] != "global"
            or parts["mmio"]
            or parts["dtype"] not in ("int32", "int64")
            or not self._local_dst(parts["dst"])
            or not _same(condition.a, parts["dst"])
        ):
            return False
        if len(body) == 2:
            backoff = body[1]
            if (
                type_key(backoff) != "ir.If"
                or backoff.else_case is not None
                or not _same(backoff.condition, condition)
            ):
                return False
            inner = statements(backoff.then_case)
            if (
                len(inner) != 1
                or type_key(inner[0]) != "ir.Evaluate"
                or type_key(inner[0].value) != "ir.Call"
                or str(inner[0].value.op.name) != "tirx.cuda.nano_sleep"
            ):
                return False
        cond = self.cast_to(self.expr(condition), "bool")
        site = self.site(loop)
        accepted = tirx.NE(condition.a, condition.b)
        width = "b64" if parts["dtype"] == "int64" else "b32"
        self.builder.guarded(
            cond,
            lambda: self.emit_wait(
                call, parts["dst"], parts["addr"], accepted, parts["scope"], "global", width
            ),
            site=site,
        )
        return True
