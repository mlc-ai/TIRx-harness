from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from tvm_ffi import structural_visit

from tirx_harness.megaverify._marker import KEYS
from tvm_tirx import ir, tirx

from . import builtins, dtypes
from . import program_builder as pb
from .dtypes import handle, int32, op_name, type_key
from .uninit import TRACKED_SPACE

if TYPE_CHECKING:
    from .ir_walk import Lowerer


_SPACES = {
    "global": "Global",
    "shared": "Shared",
    "shared.dyn": "Shared",
    "local": "Local",
    "param": "Param",
}

_WEAK = {"sem": "Weak", "scope": "Gpu"}


class _Unsupported(Exception):
    def __init__(self, node: Any, reason: str):
        super().__init__(reason)
        self.node = node
        self.reason = reason


@dataclass
class Shape:
    dtype: str
    shape: tuple[Any, ...]
    layout: Any | None
    elem_base: int = 0

    @property
    def static_shape(self) -> tuple[int, ...] | None:
        out = []
        for extent in self.shape:
            if type_key(extent) != "ir.IntImm":
                return None
            out.append(int(extent.value))
        return tuple(out)


@dataclass
class RegArray:
    regs: list[pb.Reg]
    info: Shape


@dataclass
class MemRef:
    buf: int
    space: str
    info: Shape
    identity: tuple[Any, str] | None = None


@dataclass
class PtrRef:
    base: pb.Operand
    info: Shape
    space: str = "Generic"
    # A global view over a raw address argument: the address expression (`bind_at_launch`).
    address: Any = None


BufferRef = RegArray | MemRef | PtrRef


def buffer_shape(ty: Any) -> Shape:
    layout = getattr(ty, "layout", None)
    if layout is not None and layout.is_trivial():
        layout = None
    return Shape(dtype=str(ty.dtype.dtype), shape=tuple(ty.shape), layout=layout)


def tensor_call(value: Any, op: str) -> bool:
    return type_key(value) == "ir.Call" and str(value.op.name) == op


def escaped_locals(body: Any) -> set[int]:
    escaped: set[int] = set()

    def addressed(node: Any) -> int | None:
        if type_key(node) == "ir.TensorLoad":
            return handle(node.source)
        if type_key(node) == "ir.Var":
            return handle(node)
        return None

    def visit_call(call: Any, visitor: Any) -> None:
        name = op_name(call)
        if name in ("tirx.address_of", "tirx.tensor_data_ptr"):
            target = addressed(call.args[0]) if call.args else None
            if target is not None:
                escaped.add(target)
            visitor.default_visit(call)
            return
        helper = builtins.HELPERS.get(name)
        if helper is not None and any(r in "ox" for r in helper.roles.rstrip("*")):
            for position, arg in enumerate(call.args):
                role = builtins.role(helper.roles, position)
                if (
                    role in "ox"
                    and tensor_call(arg, "tirx.address_of")
                    and type_key(arg.args[0]) == "ir.TensorLoad"
                ):
                    for index in arg.args[0].indices:
                        visitor.visit(index)
                    continue
                visitor.visit(arg)
            return
        visitor.default_visit(call)

    structural_visit(body, [(ir.Call, visit_call)])
    return escaped


def executable_vars(body: Any) -> set[int]:
    """A variable only MK marker payloads use is metadata: e.g. a
    ``decl_tensor`` over a pointer loaded from an input, naming bytes a
    permission covers."""
    roots: set[int] = set()
    deps: dict[int, set[int]] = {}
    into: list[set[int]] = [roots]

    def on_region(node: Any, visitor: Any) -> None:
        if op_name(node) in KEYS:
            visitor.visit(node.body)
            return
        visitor.default_visit(node)

    def on_bind(node: Any, visitor: Any) -> None:
        into.append(deps.setdefault(handle(node.var), set()))
        visitor.visit(node.value)
        into.pop()

    def on_var(node: Any, visitor: Any) -> None:
        into[-1].add(handle(node))

    structural_visit(body, [(ir.RegionStmt, on_region), (ir.Bind, on_bind), (ir.Var, on_var)])
    used: set[int] = set()
    pending = list(roots)
    while pending:
        var = pending.pop()
        if var not in used:
            used.add(var)
            pending.extend(deps.get(var, ()))
    return used


def sum_bases(buffers: list[pb.BufferDecl], index: int) -> int:
    total = 0
    while (parent := buffers[index].view_of) is not None:
        total += buffers[index].base
        index = parent
    return total


def promotable_locals(body: Any, escaped: set[int]) -> dict[int, tuple[int, ...]]:
    found: dict[int, tuple[int, ...]] = {}

    def on_bind(node: Any, visitor: Any) -> None:
        if tensor_call(node.value, "tirx.alloc_tensor"):
            var = node.var
            info = buffer_shape(var.ty)
            static = info.static_shape
            if (
                str(var.ty.scope) == "local"
                and static is not None
                and info.layout is None
                and handle(var) not in escaped
            ):
                found[handle(var)] = tuple(static)
        visitor.default_visit(node)

    structural_visit(body, [(ir.Bind, on_bind)])
    return found


def parent_name(lowerer: Lowerer, ref: MemRef) -> str:
    return (
        ref.identity[1]
        if ref.identity is not None
        else lowerer.builder.program.buffers[ref.buf].name
    )


class MemoryMixin:
    def declare_alloc(self: Lowerer, var: Any, call: Any) -> None:
        ty = var.ty
        scope = str(ty.scope)
        info = buffer_shape(ty)
        static = info.static_shape
        name = str(var.name)
        elem_ty = self.ty(info.dtype, call)
        if (
            scope == "local"
            and static is not None
            and info.layout is None
            and handle(var) not in self.escaped
            and handle(var) not in self.uninit_locals
        ):
            regs = [self.builder.reg(elem_ty, name=name) for _ in range(_numel(static))]
            self.refs[handle(var)] = RegArray(regs=regs, info=info)
            return
        space = _SPACES.get(scope)
        if handle(var) in self.uninit_locals:
            space = TRACKED_SPACE
        if space not in ("Local", "Shared", "Reg") or static is None:
            raise _Unsupported(
                call, f"allocation in scope {scope!r} with shape {[str(s) for s in info.shape]}"
            )
        numel = _numel(static)
        buf = self.builder.buffer(
            pb.BufferDecl(
                name=name,
                space=space,
                dtype=elem_ty,
                shape=tuple(pb.DimExpr.const(e) for e in static),
                byte_len=pb.DimExpr.const(
                    (_layout_span(info.layout, numel) * dtypes.bits(info.dtype) + 7) // 8
                ),
                align=_allocation_alignment(ty, info),
            )
        )
        if scope == "shared.dyn":
            self.dyn_pools.add(buf)
        self.refs[handle(var)] = MemRef(buf=buf, space=space, info=info)

    def pointer_target(self: Lowerer, ptr: Any) -> tuple[BufferRef | None, int]:
        offset = 0
        while True:
            if tensor_call(ptr, "tirx.ptr_byte_offset"):
                delta = ptr.args[1]
                if type_key(delta) != "ir.IntImm":
                    return None, 0
                offset += int(delta.value)
                ptr = ptr.args[0]
            elif (
                tensor_call(ptr, "tirx.reinterpret")
                and dtypes.dtype_of(ptr) == "handle"
                and dtypes.dtype_of(ptr.args[0]) == "handle"
            ):
                ptr = ptr.args[0]
            else:
                break
        if tensor_call(ptr, "tirx.tensor_data_ptr"):
            return self.refs.get(handle(ptr.args[0])), offset
        if tensor_call(ptr, "tirx.address_of") and type_key(ptr.args[0]) == "ir.TensorLoad":
            load = ptr.args[0]
            ref = self.refs.get(handle(load.source))
            shape = ref.info.static_shape if isinstance(ref, MemRef) else None
            bits = dtypes.bits(ref.info.dtype) if isinstance(ref, MemRef) else 0
            indices = list(load.indices)
            if (
                shape is None
                or ref.info.layout is not None
                or bits % 8
                or len(indices) != len(shape)
                or any(type_key(i) != "ir.IntImm" for i in indices)
            ):
                return None, 0
            flat = 0
            for index, extent in zip(indices, shape):
                flat = flat * extent + int(index.value)
            return ref, offset + flat * bits // 8
        return None, 0

    def declare_view(self: Lowerer, var: Any, call: Any) -> None:
        ty = var.ty
        scope = str(ty.scope)
        info = buffer_shape(ty)
        name = str(var.name)
        elem_ty = self.ty(info.dtype, call)
        if scope not in ("global", "shared", "shared.dyn", "local"):
            raise _Unsupported(call, f"view in scope {scope!r}")
        ptr = call.args[0]
        backing, byte_offset = self.pointer_target(ptr)
        if isinstance(backing, RegArray):
            raise _Unsupported(call, "view of a register-promoted local (escape analysis gap)")
        if isinstance(backing, MemRef):
            buffers = self.builder.program.buffers
            parent = buffers[backing.buf]
            byte_offset += backing.info.elem_base * dtypes.bits(backing.info.dtype) // 8
            bits = dtypes.bits(info.dtype)
            if (
                parent.space == "Global"
                and parent.view_of is None
                and parent.dtype == elem_ty
                and info.layout is None
                and (byte_offset * 8) % bits == 0
            ):
                # A same-dtype view of a global tensor is an offset into it, like a
                # C pointer: indices may legally reach before or past the view
                # (mega_moe's signed delta to a sibling plane), so it is addressed
                # in the root.
                info.elem_base = byte_offset * 8 // bits
                identity = backing.identity
                root_shape = backing.info.static_shape
                own_shape = info.static_shape
                whole = (
                    info.elem_base == backing.info.elem_base
                    and own_shape is not None
                    and root_shape is not None
                    and _numel(own_shape) == _numel(root_shape)
                )
                # A view is its parent's identity only over the parent's exact
                # bytes, and only as a reshape or under the parent's own name
                # (`ir_walk._same_identity`).
                if not (whole and (own_shape != root_shape or name == parent_name(self, backing))):
                    identity = (("var", handle(var)), name)
                self.refs[handle(var)] = MemRef(
                    buf=backing.buf, space=backing.space, info=info, identity=identity
                )
                return
            static = info.static_shape
            shape = (
                tuple(pb.DimExpr.const(e) for e in static)
                if static is not None
                else tuple(self.dim_expr(e) for e in info.shape)
            )
            span = _numel(static) if static is not None else None
            if span is not None and info.layout is not None:
                span = _layout_span(info.layout, span)
            byte_len = pb.DimExpr.const((span * bits + 7) // 8) if span is not None else None
            # BufferDecl.base is relative to view_of; a view starting before its
            # parent hangs off the chain root instead.
            view_of, base = backing.buf, byte_offset
            if base < 0:
                base += sum_bases(buffers, view_of)
                while buffers[view_of].view_of is not None:
                    view_of = buffers[view_of].view_of
            buf = self.builder.buffer(
                pb.BufferDecl(
                    name=name,
                    space=parent.space,
                    dtype=elem_ty,
                    shape=shape,
                    byte_len=byte_len,
                    align=int(ty.data_alignment),
                    view_of=view_of,
                    base=base,
                )
            )
            self.refs[handle(var)] = MemRef(buf=buf, space=backing.space, info=info)
            return
        if isinstance(backing, PtrRef):
            base = backing.base
            if byte_offset:
                base = self.binary("Add", pb.Ty("U64"), base, self.const("uint64", byte_offset))
            self.refs[handle(var)] = PtrRef(base=base, info=info, space=backing.space)
            return
        # A view only markers use reads its pointer as metadata (no load of
        # the kernel's; the input must stay immutable for the launch).
        value = self.expr(ptr) if handle(var) in self.executable else self.marker_expr(ptr)
        space = "Generic"
        if scope in ("shared", "shared.dyn") and self.is_cluster_window(value):
            # A shared-scope tensor over a `mapa.shared::cluster` result: the base
            # is a shared::cluster window address, not a generic pointer.
            space = "SharedCluster"
        self.refs[handle(var)] = PtrRef(
            base=self.as_address(value),
            info=info,
            space=space,
            address=ptr if scope == "global" else None,
        )

    def bind_at_launch(self: Lowerer, var: Any) -> None:
        """A global view over a raw address that is a launch-time expression of scalar arguments
        becomes a buffer bound at launch to the allocation holding the address, as a pointer
        argument is."""
        ref = self.refs.get(handle(var))
        if not isinstance(ref, PtrRef) or ref.address is None:
            return
        ptr = ref.address
        while tensor_call(ptr, "tirx.reinterpret"):
            ptr = ptr.args[0]
        try:
            address = self.dim_expr(ptr)
        except _Unsupported:
            return
        static = ref.info.static_shape
        if static is None or ref.info.layout is not None:
            return
        bits = dtypes.bits(ref.info.dtype)
        buf = self.builder.buffer(
            pb.BufferDecl(
                name=str(var.name),
                space="Global",
                dtype=self.ty(ref.info.dtype),
                shape=tuple(pb.DimExpr.const(e) for e in static),
                byte_len=pb.DimExpr.const((_numel(static) * bits + 7) // 8),
                align=int(var.ty.data_alignment),
                address=address,
            )
        )
        self.refs[handle(var)] = MemRef(buf=buf, space="Global", info=ref.info)

    def is_cluster_window(self: Lowerer, value: pb.Operand) -> bool:
        seen: set[int] = set()
        pending = [value]
        while pending:
            operand = pending.pop()
            if not isinstance(operand, pb.Reg) or operand.index in seen:
                if not isinstance(operand, pb.Reg):
                    return False
                continue
            seen.add(operand.index)
            writers = [i for i in self.builder.code if operand in i.writes()]
            if not writers:
                return False
            for instr in writers:
                if instr.variant == "Mapa":
                    if instr.space != "SharedCluster":
                        return False
                elif instr.variant in ("Mov", "Cast"):
                    pending.append(instr.fields["src"])
                else:
                    return False
        return True

    def finish_shared(self: Lowerer) -> int:
        program = self.builder.program
        ends: dict[int, int] = {}
        for decl in program.buffers:
            if decl.view_of is not None and decl.byte_len is not None and decl.byte_len.is_const:
                end = decl.base + decl.byte_len.value
                ends[decl.view_of] = max(ends.get(decl.view_of, 0), end)
        cursor = 0
        for index, decl in enumerate(program.buffers):
            if decl.space != "Shared" or decl.view_of is not None:
                continue
            size = decl.byte_len.value if decl.byte_len is not None else 0
            if (
                index in self.dyn_pools
                and self.dyn_smem_bytes is not None
                and len(self.dyn_pools) == 1
            ):
                size = max(size, self.dyn_smem_bytes)
            elif size == 0:
                size = ends.get(index, 0)
            # Otherwise a pool is its allocation (what CUDA codegen launches with): a
            # `decl_buffer` view whose declared extent overruns it does not grow it,
            # and its accesses past the pool fail as out_of_bounds at run time.
            align = max(16, decl.align)
            cursor = (cursor + align - 1) // align * align
            program.buffers[index] = dataclasses.replace(
                decl, base=cursor, byte_len=pb.DimExpr.const(size), align=align
            )
            cursor += size
        return cursor

    def index_dtype(self: Lowerer, indices: Any) -> str:
        for index in indices:
            if dtypes.dtype_of(index) in ("int64", "uint64"):
                return "int64"
        return "int32"

    def flat_offset(self: Lowerer, ref: BufferRef, indices: Any) -> tuple[pb.Operand, int]:
        info = ref.info
        lanes = 1
        idx_dtype = self.index_dtype(indices)
        lowered = []
        for index in indices:
            if type_key(index) == "prim.Ramp":
                stride = index.stride
                if type_key(stride) != "ir.IntImm" or int(stride.value) != 1:
                    raise _Unsupported(index, "non-unit Ramp index")
                lanes = int(index.lanes)
                index = index.base
            lowered.append(self.cast_to(self.expr(index), idx_dtype))
        flat = lowered[0] if lowered else self.const(idx_dtype, 0)
        for axis in range(1, len(lowered)):
            flat = self.mul_extent(flat, info.shape[axis], idx_dtype)
            flat = self.binary("Add", idx_dtype, flat, lowered[axis])
        if info.layout is not None:
            flat = self.apply_layout(info.layout, flat, idx_dtype)
        if isinstance(ref, MemRef) and info.elem_base:
            if idx_dtype == "int32" and not -(1 << 31) <= info.elem_base < (1 << 31):
                idx_dtype = "int64"
                flat = self.cast_to(flat, idx_dtype)
            flat = self.binary("Add", idx_dtype, flat, self.const(idx_dtype, info.elem_base))
        if isinstance(ref, MemRef):
            # Buffer-relative offsets count scalar elements of the buffer's
            # `dtype.elem`, not whole vector elements.
            vector = _vector_lanes(info.dtype)
            if vector > 1:
                flat = self.mul_extent(flat, int32(vector), idx_dtype)
        return flat, lanes

    def mul_extent(self: Lowerer, value: pb.Operand, factor: Any, dtype: str) -> pb.Operand:
        if type_key(factor) == "ir.IntImm":
            amount = int(factor.value)
            if amount == 1:
                return value
            if isinstance(value, pb.Const):
                return self.const(dtype, self.const_int(value) * amount)
            return self.binary("Mul", dtype, value, self.const(dtype, amount))
        return self.binary("Mul", dtype, value, self.cast_to(self.expr(factor), dtype))

    def apply_layout(self: Lowerer, layout: Any, flat: pb.Operand, dtype: str) -> pb.Operand:
        key = handle(layout)
        cached = self.layout_exprs.get(key)
        if cached is None:
            var = tirx.Var("flat", dtype)
            mapped = layout.apply(var)
            axes = {str(k): v for k, v in mapped.items()}
            threads = {name: v for name, v in axes.items() if name != "m"}
            unknown = sorted(set(threads) - set(_THREAD_AXES))
            if unknown:
                raise _Unsupported(None, f"layout maps to non-memory axes {sorted(axes)}")
            cached = (var, axes.get("m"), threads)
            self.layout_exprs[key] = cached
        var, expr, threads = cached
        self.vars[handle(var)] = flat
        try:
            # Register (fragment) layouts: element -> (owning thread coordinates,
            # register m). The storage is per thread, so the offset is `m`.
            for name, coordinate in threads.items():
                owner = self.cast_to(self.expr(coordinate), "int32")
                own = self.thread_coordinate(name)
                ok = self.builder.reg(pb.Ty("Pred"))
                self.builder.emit("Compare", op="Eq", ty=pb.Ty("S32"), dst=ok, a=owner, b=own)
                site = self.site(self.access_node) if self.access_node is not None else None
                self.builder.emit(
                    "Assert",
                    site=site,
                    cond=ok,
                    msg=self.builder.string(
                        f"register-layout element owned by another thread ({name})"
                    ),
                )
            if expr is None:
                return self.const(dtype, 0)
            return self.cast_to(self.expr(expr), dtype)
        finally:
            del self.vars[handle(var)]

    def thread_coordinate(self: Lowerer, axis: str) -> pb.Operand:
        sreg, modulus = _THREAD_AXES[axis]
        reg = self.builder.reg(pb.Ty("S32"), name=axis)
        self.builder.emit("ReadSpecial", dst=reg, sreg=sreg)
        if modulus is None:
            return reg
        return self.binary("FloorMod", "int32", reg, self.const("int32", modulus))

    def element_bytes(self: Lowerer, dtype: str, offset: pb.Operand) -> pb.Operand:
        width = dtypes.bits(dtype)
        wide = self.cast_to(offset, "int64")
        if width % 8 == 0:
            scaled = (
                wide
                if width == 8
                else self.binary("Mul", "int64", wide, self.const("int64", width // 8))
            )
        else:
            scaled = self.binary(
                "Shr",
                "int64",
                self.binary("Mul", "int64", wide, self.const("int64", width)),
                self.const("int64", 3),
            )
        return self.reinterpret(scaled, pb.Ty("U64"))

    def as_address(self: Lowerer, value: pb.Operand) -> pb.Operand:
        ty = self.operand_ty(value)
        if ty == pb.Ty("U64"):
            return value
        if ty.bits == 64:
            return self.reinterpret(value, pb.Ty("U64"))
        return self.cast_to(value, pb.Ty("U64"))

    def ref_of(self: Lowerer, var: Any) -> BufferRef | None:
        return self.refs.get(handle(var))

    def buffer_key(self: Lowerer, var: Any) -> int | str:
        ref = self.refs.get(handle(var))
        identity = getattr(ref, "identity", None)
        if identity is not None:
            return self.unique_name(*identity)
        buf = getattr(ref, "buf", None)
        return buf if buf is not None else self.unique_name(("var", handle(var)), str(var.name))

    def logical_name(self: Lowerer, var: Any) -> str:
        key = self.buffer_key(var)
        return key if isinstance(key, str) else self.logical_identity(key)[0]

    def set_sync_words(self: Lowerer, buf: int) -> None:
        buffers = self.builder.program.buffers
        buffers[buf] = dataclasses.replace(buffers[buf], sync_words=True)

    def access_ty(self: Lowerer, ref: BufferRef, lanes: int, node: Any) -> pb.Ty:
        ty = self.ty(ref.info.dtype, node)
        return ty if lanes == 1 else ty.with_lanes(ty.lanes * lanes)

    def load(self: Lowerer, node: Any) -> pb.Operand:
        ref = self.ref_of(node.source)
        if ref is None:
            raise _Unsupported(node, f"load from unknown buffer {node.source.name}")
        if isinstance(ref, RegArray):
            return self.reg_array_read(node, ref, node.indices)
        self.access_node = node
        offset, lanes = self.flat_offset(ref, node.indices)
        ty = self.access_ty(ref, lanes, node)
        dst = self.builder.reg(ty)
        if isinstance(ref, MemRef):
            site = self.site(node, buffer=self.buffer_key(node.source))
            self.builder.emit(
                "Load",
                site=site,
                ty=ty,
                dst=dst,
                buf=ref.buf,
                offset=offset,
                mods=pb.mem_mods(metadata=self.marker_reads),
                **_WEAK,
            )
        else:
            addr = self.ptr_address(ref, offset)
            space = ref.space
            if space == "SharedCluster":
                addr = self.cast_to(addr, pb.Ty("U32"))  # 32-bit shared::cluster window address
            self.builder.emit(
                "LoadAddr",
                site=self.site(node),
                ty=ty,
                dst=dst,
                addr=addr,
                space=space,
                mods=pb.mem_mods(metadata=self.marker_reads),
                **_WEAK,
            )
        return dst

    def store(self: Lowerer, node: Any, var: Any, indices: Any, value: pb.Operand) -> None:
        ref = self.ref_of(var)
        if ref is None:
            raise _Unsupported(node, f"store to unknown buffer {var.name}")
        if isinstance(ref, RegArray):
            self.reg_array_write(node, ref, indices, value)
            return
        self.access_node = node
        offset, lanes = self.flat_offset(ref, indices)
        ty = self.access_ty(ref, lanes, node)
        value = self.cast_to(value, ty)
        if isinstance(ref, MemRef):
            site = self.site(node, buffer=self.buffer_key(var))
            self.builder.emit(
                "Store",
                site=site,
                ty=ty,
                buf=ref.buf,
                offset=offset,
                value=value,
                mods=pb.mem_mods(),
                **_WEAK,
            )
        else:
            addr = self.ptr_address(ref, offset)
            space = ref.space
            if space == "SharedCluster":
                addr = self.cast_to(addr, pb.Ty("U32"))  # 32-bit shared::cluster window address
            self.builder.emit(
                "StoreAddr",
                site=self.site(node),
                ty=ty,
                addr=addr,
                space=space,
                value=value,
                mods=pb.mem_mods(),
                **_WEAK,
            )

    def ptr_address(self: Lowerer, ref: PtrRef, offset: pb.Operand) -> pb.Operand:
        return self.binary(
            "Add", pb.Ty("U64"), ref.base, self.element_bytes(ref.info.dtype, offset)
        )

    def address_of(self: Lowerer, node: Any) -> pb.Operand:
        target = node.args[0]
        kind = type_key(target)
        if kind == "ir.Var":
            ref = self.refs.get(handle(target))
            if isinstance(ref, MemRef):
                return self.addr_of(ref.buf, self.const("int32", 0))
            raise _Unsupported(node, f"address of variable {target.name}")
        if kind != "ir.TensorLoad":
            raise _Unsupported(node, f"address of {kind}")
        ref = self.ref_of(target.source)
        if ref is None:
            raise _Unsupported(node, f"address of unknown buffer {target.source.name}")
        if isinstance(ref, RegArray):
            raise _Unsupported(node, "address of a register-promoted local")
        offset, _ = self.flat_offset(ref, target.indices)
        if isinstance(ref, MemRef):
            return self.addr_of(ref.buf, offset)
        return self.ptr_address(ref, offset)

    def addr_of(self: Lowerer, buf: int, offset: pb.Operand) -> pb.Reg:
        dst = self.builder.reg(pb.Ty("U64"))
        self.builder.emit("AddrOf", dst=dst, buf=buf, offset=offset)
        return dst

    def tensor_data_ptr(self: Lowerer, node: Any) -> pb.Operand:
        var = node.args[0]
        ref = self.refs.get(handle(var))
        if isinstance(ref, MemRef):
            return self.addr_of(ref.buf, self.const("int32", 0))
        if isinstance(ref, PtrRef):
            return self.ptr_address(ref, self.const("int32", 0))
        raise _Unsupported(node, f"tensor_data_ptr of {var.name}")

    def buffer_target(self: Lowerer, addr_node: Any) -> tuple[int, pb.Operand] | None:
        if type_key(addr_node) != "ir.Call" or op_name(addr_node) != "tirx.address_of":
            return None
        target = addr_node.args[0]
        if type_key(target) != "ir.TensorLoad":
            return None
        ref = self.ref_of(target.source)
        if not isinstance(ref, MemRef):
            return None
        offset, lanes = self.flat_offset(ref, target.indices)
        return ref.buf, offset

    def reg_array_slot(self: Lowerer, ref: RegArray, indices: Any) -> int | pb.Operand:
        static = ref.info.static_shape
        assert static is not None
        if all(type_key(i) == "ir.IntImm" for i in indices):
            flat = 0
            for extent, index in zip(static, indices):
                flat = flat * extent + int(index.value)
            if not 0 <= flat < len(ref.regs):
                # Out of bounds: keep it a run-time access so the engine reports it.
                return self.const("int32", flat)
            return flat
        offset, lanes = self.flat_offset(ref, indices)
        if lanes != 1:
            raise _Unsupported(None, "vector access to a register-promoted local")
        return offset

    def reg_array_read(self: Lowerer, node: Any, ref: RegArray, indices: Any) -> pb.Operand:
        if any(type_key(i) == "prim.Ramp" for i in indices):
            raise _Unsupported(node, "vector (Ramp) read of a register-promoted local")
        slot = self.reg_array_slot(ref, indices)
        if isinstance(slot, int):
            reg = ref.regs[slot]
            return self.pred_args.get(reg.index, reg)
        dst = self.builder.reg(self.builder.reg_ty(ref.regs[0]))
        self.builder.emit(
            "LoadRegIndexed",
            site=self.site(node),
            dst=dst,
            base=ref.regs[0],
            len=len(ref.regs),
            idx=slot,
        )
        return dst

    def reg_array_write(
        self: Lowerer, node: Any, ref: RegArray, indices: Any, value: pb.Operand
    ) -> None:
        if any(type_key(i) == "prim.Ramp" for i in indices):
            raise _Unsupported(node, "vector (Ramp) write of a register-promoted local")
        elem = self.builder.reg_ty(ref.regs[0])
        value = self.cast_to(value, elem)
        slot = self.reg_array_slot(ref, indices)
        if isinstance(slot, int):
            reg = ref.regs[slot]
            self.builder.set_uniform(reg, False)
            self.builder.emit("Mov", dst=reg, src=value)
            return
        self.builder.emit(
            "StoreRegIndexed",
            site=self.site(node),
            base=ref.regs[0],
            len=len(ref.regs),
            idx=slot,
            value=value,
        )

    def lvalue_target(self: Lowerer, node: Any, ty_hint: pb.Ty | None = None) -> tuple[pb.Reg, Any]:
        kind = type_key(node)
        if kind == "ir.Call" and str(node.op.name) == "tirx.address_of":
            node = node.args[0]
            kind = type_key(node)
        if kind != "ir.TensorLoad":
            raise _Unsupported(node, f"destination operand is a {kind}")
        ref = self.ref_of(node.source)
        if isinstance(ref, RegArray) and not any(type_key(i) == "prim.Ramp" for i in node.indices):
            slot = self.reg_array_slot(ref, node.indices)
            if isinstance(slot, int):
                reg = ref.regs[slot]
                self.builder.set_uniform(reg, False)
                return reg, None
        dtype = dtypes.dtype_of(node)
        temp_ty = self.ty(dtype, node) if dtype else ty_hint
        if temp_ty is None:
            raise _Unsupported(node, "destination operand without a dtype")
        temp = self.builder.reg(temp_ty)
        source, indices = node.source, node.indices

        def write_back() -> None:
            self.store(node, source, indices, temp)

        return temp, write_back


_THREAD_AXES = {
    "laneid": ("LaneId", None),
    "tid_in_wg": ("ThreadInCta", 128),
    "tid_in_cta": ("ThreadInCta", None),
    "wid_in_wg": ("WarpInCta", 4),
    "warpid": ("WarpInCta", None),
}


def _vector_lanes(dtype: str) -> int:
    try:
        return pb.Ty.from_tvm(str(dtype)).lanes
    except pb.UnrepresentableType:
        return 1


# TVM's default `Buffer.data_alignment` (no `align=` in the source).
DEFAULT_DATA_ALIGNMENT = 64


def _allocation_alignment(ty: Any, info: Shape) -> int:
    """An explicit ``align=`` is the placement contract. Without one, a swizzled
    operand starts on its swizzle repeat, as TIRx's pool allocator places MMA
    operands.
    """
    declared = int(ty.data_alignment)
    if declared != DEFAULT_DATA_ALIGNMENT:
        return max(16, declared)
    return max(16, declared, _swizzle_period_bytes(info.layout, info.dtype))


def _swizzle_period_bytes(layout: Any, dtype: str) -> int:
    """TIRx swizzles relative to the buffer start, while tcgen05/wgmma matrix
    descriptors and TMA swizzle the absolute shared address (PTX matrix
    descriptor "base offset" 0): the two agree only when the buffer starts on a
    multiple of the pattern's repeat, 2**(per_element + atom_len + swizzle_len)
    elements (256B for SWIZZLE_32B, 512B for 64B, 1024B for 128B). TIRx's own
    pool allocator places these operands at ``align=1024`` for the same reason.
    """
    if layout is None or type_key(layout) != "tirx.ComposeLayout":
        return 0
    try:
        bits = int(layout.per_element) + int(layout.atom_len) + int(layout.swizzle_len)
    except (AttributeError, TypeError, ValueError):
        return 0
    return max(16, ((1 << bits) * dtypes.bits(dtype) + 7) // 8)


def _layout_span(layout: Any, numel: int) -> int:
    """A padded, swizzled or offset layout may reach past ``numel`` (ComposeLayout
    padding, ``layout.storage()`` offsets)."""
    if layout is None or numel <= 0 or numel > (1 << 16):
        return numel
    index = tirx.Var("index", "int32")
    try:
        mapped = {str(k): v for k, v in layout.apply(index).items()}
        if set(mapped) != {"m"}:
            return numel
        offsets = _evaluate(mapped["m"], index, np.arange(numel, dtype=np.int64))
    except Exception:
        return numel
    return max(numel - 1, int(np.max(offsets))) + 1


# TIR semantics on the non-negative values a layout produces.
_LAYOUT_ARITHMETIC = {
    "prim.Add": np.add,
    "prim.Sub": np.subtract,
    "prim.Mul": np.multiply,
    "prim.FloorDiv": np.floor_divide,
    "prim.FloorMod": np.mod,
    "prim.Min": np.minimum,
    "prim.Max": np.maximum,
    "prim.BitwiseAnd": np.bitwise_and,
    "prim.BitwiseOr": np.bitwise_or,
    "prim.BitwiseXor": np.bitwise_xor,
    "prim.LShift": np.left_shift,
    "prim.RShift": np.right_shift,
}


def _evaluate(expr: Any, index: Any, values: Any) -> Any:
    kind = type_key(expr)
    if kind == "ir.IntImm":
        return int(expr.value)
    if kind == "ir.Var" and expr.same_as(index):
        return values
    if kind == "prim.Cast" and dtypes.dtype_of(expr).startswith(("int", "uint")):
        return _evaluate(expr.value, index, values)
    op = _LAYOUT_ARITHMETIC.get(kind)
    if op is None:
        raise ValueError(f"layout expression {kind}")
    return op(_evaluate(expr.a, index, values), _evaluate(expr.b, index, values))


def _numel(shape: tuple[int, ...] | None) -> int:
    total = 1
    for extent in shape or ():
        total *= extent
    return total


__all__ = ["BufferRef", "MemRef", "MemoryMixin", "PtrRef", "RegArray", "escaped_locals"]
