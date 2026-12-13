"""Values a marker reads from global memory are launch inputs: they are read
without an access (``MemMods.metadata``) and must not change during the launch.
"""

from __future__ import annotations

import re

from typing import TYPE_CHECKING, Any

from tvm_ffi import structural_visit

from tirx_harness.megaverify._marker import (
    EACH_EXTENTS,
    EACH_INDICES,
    EACH_PIECES,
    KEYS,
    LINK_AT,
    LINK_AT_FORM,
    LINK_COMPLETION,
    LINK_CONTRACT,
    LINK_DOMAIN,
    LINK_EVENT,
    LINK_ID,
    LINK_KIND,
    LINK_LAUNCH,
    LINK_LINK,
    LINK_OWNS,
    LINK_RESOURCES,
    LINK_SITE,
    OWN_CTAS,
    OWN_DTYPE,
    OWN_KIND,
    OWN_RANGES,
    OWN_SCOPE,
    OWN_SOURCE,
    PAYLOAD,
    TASK,
    TASK_ATOL,
    TASK_FORM,
    TASK_ITEMS,
    TASK_NAME,
    TASK_REFERENCE,
    TASK_RTOL,
    TASK_SCOPE,
)
from tvm_tirx import ir

from . import dtypes
from . import program_builder as pb
from .dtypes import dtype_of, handle, int_value, type_key
from .memory import MemRef, PtrRef, RegArray, _Unsupported

if TYPE_CHECKING:
    from .ir_walk import Lowerer

MARKERS = frozenset(KEYS)

_KINDS = {"init": "Init", "give": "Give", "take": "Take", "collect": "Collect"}
_PERMISSIONS = {"W": "Write", "R": "Read", "ADD": "Add", "APPEND": "Append"}
_LAUNCH = frozenset(
    {
        "",
        "publication_ge",
        "publication_eq",
        "publication_eq_u32",
        "physical_generation",
        "named_rendezvous",
        "warp_rendezvous",
        "bulk",
        "cp_async",
    }
)
_LAMPORT = re.compile(r"lamport_(load|report):[124]:[0-9a-f]+")


def _text(value: Any) -> str:
    return str(value)


def _int(node: Any, label: str) -> int:
    if type_key(node) != "ir.IntImm":
        raise _Unsupported(None, f"{label} must be a static integer")
    return int(node.value)


class MarkerMixin:
    marker_reads: bool = False

    def marker(self: Lowerer, node: Any) -> None:
        payload = list(node.attrs[PAYLOAD])
        if str(node.op.name) == TASK:
            self.task_marker(node, payload)
        else:
            self.link_marker(node, payload, supplied=None)

    def collection_loop(self: Lowerer, loop: Any) -> bool:
        body = loop.body
        if type_key(body) == "ir.SeqStmt":
            if len(body.seq) != 1:
                return False
            body = body.seq[0]
        if type_key(body) != "ir.RegionStmt" or str(body.op.name) != LINK_EVENT:
            return False
        if not _empty(body.body):
            return False
        payload = list(body.attrs[PAYLOAD])
        if _text(payload[LINK_KIND]) != "give" or _text(payload[LINK_COMPLETION]) != "target":
            return False
        if type_key(loop.begin) != "ir.IntImm" or type_key(loop.end) != "ir.IntImm":
            return False
        extent = int(loop.end.value) - int(loop.begin.value)
        step = loop.step
        if not 2 <= extent <= 1_000_000 or (step is not None and int_value(step) != 1):
            return False
        owns = list(payload[LINK_OWNS])
        if not owns or any(_text(entry[OWN_KIND]) == "EACH" for entry in owns):
            return False
        var = handle(loop.var)
        if any(index != LINK_OWNS and _mentions(value, var) for index, value in enumerate(payload)):
            return False

        def permissions() -> None:
            self.counted_loop(
                loop.var,
                int(loop.begin.value),
                int(loop.end.value),
                lambda: [
                    self.permission(entry, f"owns[{index}]") for index, entry in enumerate(owns)
                ],
            )

        self.link_marker(body, payload, supplied=permissions)
        return True

    def task_marker(self: Lowerer, node: Any, payload: list[Any]) -> None:
        if len(payload) not in (6, 7):
            raise _Unsupported(node, "tirx.mk.task expects 6 fields, or 7 with an explicit scope")
        scope = _text(payload[TASK_SCOPE]) if len(payload) == 7 else "cta"
        if scope not in ("cta", "cluster"):
            raise _Unsupported(node, "tirx.mk.task scope must be cta or cluster")
        form = _text(payload[TASK_FORM])
        items = list(payload[TASK_ITEMS])
        if (
            (form == "none" and items)
            or (form == "value" and len(items) != 1)
            or form
            not in (
                "none",
                "value",
                "tuple",
            )
        ):
            raise _Unsupported(node, "tirx.mk.task item form does not match its value count")
        task = {
            "name": _text(payload[TASK_NAME]),
            "reference": _text(payload[TASK_REFERENCE]),
            "rtol": _text(payload[TASK_RTOL]),
            "atol": _text(payload[TASK_ATOL]),
            "cluster": scope == "cluster",
        }
        values = self.marker_values(items)
        site = self.site(node)
        self.emit_marker(site, {"kind": "TaskEnter", "task": task, "link": None}, values)
        self.stmt(node.body)
        self.emit_marker(site, {"kind": "TaskExit", "task": task, "link": None}, values)

    def link_marker(self: Lowerer, node: Any, payload: list[Any], supplied: Any) -> None:
        if len(payload) != 12:
            raise _Unsupported(
                node, f"tirx.mk.link_event marker has {len(payload)} fields, expected 12"
            )
        kind = _KINDS.get(_text(payload[LINK_KIND]))
        if kind is None:
            raise _Unsupported(
                node, f"tirx.mk.link_event has unknown kind {_text(payload[LINK_KIND])!r}"
            )
        at_form = _text(payload[LINK_AT_FORM])
        positions = list(payload[LINK_AT])
        if (
            (at_form == "none" and positions)
            or (at_form == "value" and len(positions) != 1)
            or (at_form not in ("none", "value", "tuple"))
        ):
            raise _Unsupported(node, "tirx.mk.link_event at form does not match its value count")
        contract = _text(payload[LINK_CONTRACT])
        domain = _text(payload[LINK_DOMAIN])
        if domain not in ("warp", "cta", "cluster", "grid"):
            raise _Unsupported(node, f"tirx.mk.link_event has unknown domain {domain!r}")
        launch = _text(payload[LINK_LAUNCH])
        counted = contract == "Counter" and launch in ("count", "sense")
        if not counted and launch not in _LAUNCH and not _LAMPORT.fullmatch(launch):
            raise _Unsupported(node, f"tirx.mk.link_event has unknown launch contract {launch!r}")
        if (contract == "Collection") != (kind == "Collect"):
            raise _Unsupported(
                node, "a permission collection is only collected, and collect names a collection"
            )
        link = {
            "link": _int(payload[LINK_LINK], "tirx.mk.link_event link"),
            "site": _int(payload[LINK_SITE], "tirx.mk.link_event site"),
            "contract": contract,
            "domain": domain,
            "completion": _text(payload[LINK_COMPLETION]),
            "launch": launch,
            "resources": [self.link_resource(value, contract) for value in payload[LINK_RESOURCES]],
        }
        values = self.marker_values([payload[LINK_ID], *positions])
        owns = list(payload[LINK_OWNS])

        def permissions() -> None:
            if supplied is not None:
                supplied()
            else:
                self.permissions(owns)

        site = self.site(node)
        event = {"kind": kind, "task": None, "link": link}
        if contract in ("Launch", "Collection"):
            if contract == "Launch" and kind not in ("Take", "Give"):
                raise _Unsupported(node, "the launch link is taken or given")
            if positions:
                raise _Unsupported(node, "the launch link has no physical position")
            self.emit_marker(site, event, values, permissions)
            self.stmt(node.body)
            return
        bare = {**link}
        self.emit_marker(site, {"kind": "ContractEnter", "task": None, "link": bare}, values)
        if kind == "Give":
            self.emit_marker(site, event, values, permissions)
            self.stmt(node.body)
            self.emit_marker(site, {"kind": "ContractExit", "task": None, "link": bare}, values)
        else:
            self.stmt(node.body)
            self.emit_marker(site, event, values, permissions)

    def marker_values(self: Lowerer, nodes: list[Any]) -> list[pb.Operand]:
        """Evaluate once: every marker of the region sees the same values."""
        out = []
        for node in nodes:
            value = self.marker_expr(node)
            if isinstance(value, pb.Reg):
                copy = self.builder.reg(self.operand_ty(value), uniform=self.is_uniform(value))
                self.builder.emit("Mov", dst=copy, src=value)
                value = copy
            out.append(value)
        return out

    def marker_expr(self: Lowerer, node: Any) -> pb.Operand:
        previous = self.marker_reads
        self.marker_reads = True
        try:
            return self.expr(node)
        finally:
            self.marker_reads = previous

    def emit_marker(
        self: Lowerer, site: int, decl: dict[str, Any], values: list[pb.Operand], body: Any = None
    ) -> None:
        markers = self.builder.program.markers
        markers.append(decl)
        self.builder.emit("MarkerBegin", site=site, marker=len(markers) - 1, values=values)
        if body is not None:
            body()
        self.builder.emit("MarkerEnd")

    def permissions(self: Lowerer, owns: list[Any]) -> None:
        for index, entry in enumerate(owns):
            entry = list(entry)
            if _text(entry[OWN_KIND]) == "EACH":
                self.each(entry, f"owns[{index}]")
            else:
                self.permission(entry, f"owns[{index}]")

    def each(self: Lowerer, entry: list[Any], label: str) -> None:
        indices = list(entry[EACH_INDICES])
        extents, pieces = list(entry[EACH_EXTENTS]), list(entry[EACH_PIECES])
        if not indices or len(indices) != len(extents) or not pieces:
            raise _Unsupported(None, f"{label} each() needs one extent per index and a piece")
        if any(_text(list(piece)[OWN_KIND]) == "EACH" for piece in pieces):
            raise _Unsupported(None, f"{label} each() nests another each()")

        def axis(level: int) -> None:
            if level == len(indices):
                for number, piece in enumerate(pieces):
                    self.permission(list(piece), f"{label} piece[{number}]")
                return
            extent = _int(extents[level], f"{label} extent[{level}]")
            if not 1 <= extent <= 2**31 - 1:
                raise _Unsupported(None, f"{label} extent[{level}] is outside 1..=i32::MAX")
            self.counted_loop(indices[level], 0, extent, lambda: axis(level + 1))

        axis(0)

    def counted_loop(self: Lowerer, var: Any, begin: int, end: int, body: Any) -> None:
        b = self.builder
        ty = self.ty(dtype_of(var))
        counter = b.reg(ty, name=str(var.name), uniform=True)
        b.emit("Mov", dst=counter, src=self.const(ty, begin))
        previous = self.vars.get(handle(var))
        self.vars[handle(var)] = counter

        def head() -> pb.Reg:
            cond = b.reg(pb.Ty("Pred"), uniform=True)
            b.emit("Compare", op="Lt", ty=ty, dst=cond, a=counter, b=self.const(ty, end))
            return cond

        def step() -> None:
            body()
            b.emit("Binary", op="Add", ty=ty, dst=counter, a=counter, b=self.const(ty, 1))

        b.loop(head, step)
        if previous is None:
            del self.vars[handle(var)]
        else:
            self.vars[handle(var)] = previous

    def permission(self: Lowerer, entry: list[Any], label: str) -> None:
        if len(entry) != 6:
            raise _Unsupported(None, f"{label} has {len(entry)} fields, expected 6")
        kind = _text(entry[OWN_KIND])
        if kind == "COLLECTION":
            self.emit_permission(
                {
                    "kind": "Write",
                    "source": {"Collection": _int(entry[OWN_SOURCE], label)},
                    "buffer": "collection",
                    "scope": "collection",
                    "dtype": "",
                },
                [],
                [],
                None,
            )
            return
        if kind not in _PERMISSIONS:
            raise _Unsupported(None, f"{label} has unknown kind {kind!r}")
        kind = _PERMISSIONS[kind]
        source, scope, dtype = entry[OWN_SOURCE], _text(entry[OWN_SCOPE]), _text(entry[OWN_DTYPE])
        ranges = [(self.marker_expr(r[0]), self.marker_expr(r[1])) for r in entry[OWN_RANGES]]
        ctas = list(entry[OWN_CTAS])
        if len(ctas) not in (0, 2):
            raise _Unsupported(None, f"{label} ctas has {len(ctas)} fields, expected 0 or 2")
        cta_range = (self.marker_expr(ctas[0]), self.marker_expr(ctas[1])) if ctas else None
        decl = {"kind": kind, "scope": scope, "dtype": dtype}
        if scope == "tensormap":
            if dtype != "image" or ctas or kind not in ("Read", "Write"):
                raise _Unsupported(
                    None, "TensorMap image projection requires R/W, dtype image, and no ctas"
                )
            if not 1 <= len(ranges) <= 5:
                raise _Unsupported(None, "TensorMap image projection requires one to five ranges")
            address = self.marker_expr(source)
            self.emit_permission(
                {**decl, "source": "TensorMapImage", "buffer": "tensor_map_image"},
                [],
                ranges,
                None,
                address=self.cast_to(address, pb.Ty("U64")),
            )
            return
        ref = self.refs.get(handle(source)) if type_key(source) == "ir.Var" else None
        if scope == "tmem":
            capacity = 576 if self.builder.program.arch == "sm_107a" else 512
            shape = {1: [capacity], 2: [128, capacity]}.get(len(ranges))
            if shape is None:
                raise _Unsupported(
                    None, f"{label} TMEM permission requires a column interval or a rectangle"
                )
            self.emit_permission(
                {**decl, "source": "Tmem", "buffer": "implicit_tmem"},
                [self.const("int64", n) for n in shape],
                ranges,
                cta_range,
            )
            return
        if isinstance(ref, MemRef) and self.tensor_map_slot(ref.buf):
            if ctas:
                raise _Unsupported(None, f"{label} TensorMap backing permission cannot use ctas=")
            self.emit_permission(
                {
                    **decl,
                    "source": {"TensorMap": {"buf": ref.buf}},
                    "buffer": self.builder.program.buffers[ref.buf].name,
                },
                [],
                ranges,
                None,
            )
            return
        if ref is None or isinstance(ref, RegArray):
            raise _Unsupported(None, f"{label} source is not a memory tensor")
        if scope == "param":
            scope = "global"
        itemsize = dtypes.bits(dtype) // 8 if dtype else 0
        shape = [self.marker_expr(extent) for extent in ref.info.shape]
        row_major = ref.info.layout is None
        layout = None if row_major or itemsize == 0 else self.layout_program(ref.info.layout)
        decl = {**decl, "scope": scope}
        if isinstance(ref, MemRef):
            base = ref.info.elem_base * dtypes.bits(ref.info.dtype) // 8
            self.emit_permission(
                {
                    **decl,
                    "buffer": self.logical_name(source),
                    "source": {
                        "Buffer": {
                            "buf": ref.buf,
                            "base": base,
                            "itemsize": itemsize,
                            "row_major": row_major,
                            "layout": layout,
                        }
                    },
                },
                shape,
                ranges,
                cta_range,
            )
            return
        assert isinstance(ref, PtrRef)
        self.emit_permission(
            {
                **decl,
                "buffer": self.logical_name(source),
                "source": {
                    "Pointer": {
                        "space": ref.space,
                        "itemsize": itemsize,
                        "row_major": row_major,
                        "layout": layout,
                    }
                },
            },
            shape,
            ranges,
            cta_range,
            address=ref.base,
        )

    def emit_permission(
        self: Lowerer,
        decl: dict[str, Any],
        shape: list[pb.Operand],
        ranges: list[tuple[pb.Operand, pb.Operand]],
        ctas: tuple[pb.Operand, pb.Operand] | None,
        address: pb.Operand | None = None,
    ) -> None:
        permissions = self.builder.program.permissions
        try:
            index = permissions.index(decl)
        except ValueError:
            permissions.append(decl)
            index = len(permissions) - 1
        self.builder.emit(
            "MarkerPermission",
            perm=index,
            shape=shape,
            ranges=ranges,
            ctas=ctas,
            address=address,
        )

    def tensor_map_slot(self: Lowerer, buf: int) -> bool:
        return any(
            slot.kind == "TensorMap" and slot.buf == buf for slot in self.builder.program.host_abi
        )

    def link_resource(self: Lowerer, node: Any, contract: str) -> dict[str, Any]:
        if type_key(node) == "ir.Var":
            # A link's resource is a buffer, also when it lies at a raw address argument.
            self.bind_at_launch(node)
        ref = self.refs.get(handle(node)) if type_key(node) == "ir.Var" else None
        buf = ref.buf if isinstance(ref, MemRef) else None
        if buf is not None and contract == "Counter":
            # A Counter's words are synchronization words: the engine keeps
            # their history and reports what each write leaves.
            self.set_sync_words(buf)
        return {"name": self.resource_name(node), "buf": buf}

    def resource_name(self: Lowerer, node: Any) -> str:
        """The logical identity accesses through ``node`` carry (``SiteInfo.buffers``)."""
        ref = self.refs.get(handle(node)) if type_key(node) == "ir.Var" else None
        if isinstance(ref, (MemRef, PtrRef)):
            return self.logical_name(node)
        raise _Unsupported(None, "tirx.mk.link_event resources must name memory tensors")


def _empty(stmt: Any) -> bool:
    kind = type_key(stmt)
    if kind == "ir.Evaluate":
        return int_value(stmt.value) == 0
    if kind == "ir.SeqStmt":
        return all(_empty(s) for s in stmt.seq)
    return False


def _mentions(value: Any, var: int) -> bool:
    if isinstance(value, str):
        return False
    if type_key(value) == "ir.Var":
        return handle(value) == var
    if not hasattr(value, "dtype"):
        return any(_mentions(item, var) for item in value) if hasattr(value, "__iter__") else False
    found = False

    def on_var(node: Any, visitor: Any) -> None:
        nonlocal found
        found |= handle(node) == var

    structural_visit(value, [(ir.Var, on_var)])
    return found
