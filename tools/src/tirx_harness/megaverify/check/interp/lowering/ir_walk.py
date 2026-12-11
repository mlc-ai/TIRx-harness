"""Dispatch is on the FFI ``type_key`` so a new node kind lands in
``unsupported`` instead of being skipped."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from tvm_ffi import structural_visit

from tvm_tirx import ir

from . import builtins, dtypes
from . import program_builder as pb
from .calls import CallsMixin
from .dtypes import dtype_of, handle, op_name, type_key
from .host_prelude import PreludeMixin
from .markers import MARKERS, MarkerMixin
from .memory import (
    MemoryMixin,
    MemRef,
    _Unsupported,
    escaped_locals,
    executable_vars,
    promotable_locals,
)
from .polls import PollMixin
from .uninit import maybe_uninit_locals


class LoweringUnsupported(Exception):
    def __init__(self, program: pb.Program):
        self.program = program
        self.reasons = list(program.unsupported)
        head = "; ".join(self.reasons[:8])
        more = f" (+{len(self.reasons) - 8} more)" if len(self.reasons) > 8 else ""
        super().__init__(f"{program.name}: unsupported TIRx: {head}{more}")


_BINARY = {
    "prim.Add": "Add",
    "prim.Sub": "Sub",
    "prim.Mul": "Mul",
    "prim.Div": "Div",
    "prim.Mod": "Mod",
    "prim.FloorDiv": "FloorDiv",
    "prim.FloorMod": "FloorMod",
    "prim.Min": "Min",
    "prim.Max": "Max",
    "prim.BitwiseAnd": "And",
    "prim.BitwiseOr": "Or",
    "prim.BitwiseXor": "Xor",
    "prim.LShift": "Shl",
    "prim.RShift": "Shr",
    "prim.And": "And",
    "prim.Or": "Or",
}

_COMPARE = {
    "prim.EQ": "Eq",
    "prim.NE": "Ne",
    "prim.LT": "Lt",
    "prim.LE": "Le",
    "prim.GT": "Gt",
    "prim.GE": "Ge",
}

# Stream, priority and programmatic stream serialization only schedule the
# launch.
_LAUNCH_FIELDS = frozenset(
    {f"{dim}.{axis}" for dim in ("grid", "block", "cluster", "preferred_cluster") for axis in "xyz"}
    | {
        "dynamic_smem_bytes",
        "stream",
        "priority",
        "programmatic_stream_serialization",
        "cooperative",
    }
)

# Loop annotations that only steer code generation (no numerical semantics).
_LOOP_ANNOTATIONS = frozenset({"tirx.pragma_unroll", "tirx.disable_unroll"})

_FOR_DEFAULT = int(ir.ForKind.DEFAULT)
_FOR_UNROLLED = int(ir.ForKind.UNROLLED)

_HALF_CHAIN_BINARY = frozenset(
    {"prim.Add", "prim.Sub", "prim.Mul", "prim.Div", "prim.Min", "prim.Max"}
)


def _numpy_half(dtype: str) -> Any:
    import ml_dtypes
    import numpy as np

    return np.float16 if dtypes.split(dtype)[0] == "float16" else ml_dtypes.bfloat16


_ELECT_OPS = frozenset({"tirx.cuda.elect_sync", "tirx.ptx.elect_sync"})

MAX_THREADS_PER_CTA = 1024
MAX_CTAS_PER_CLUSTER = 64  # engine limit; the hardware cluster limit (16) is not checked
# Per-CTA shared-memory capacity (static + dynamic, opt-in maximum) by target:
# 227 KB on SM100/SM103 (CUDA Programming Guide, compute capability 10.0/10.3).
# Other targets (sm_107a, no tirx.cuda_arch) are not checked.
_SHARED_CAPACITY = (re.compile(r"sm_10[03][af]?"), 227 * 1024)
U64 = pb.Ty("U64")
_INTEGER_ELEMS = frozenset({"Pred", "U8", "S8", "U16", "S16", "U32", "S32", "U64", "S64"})


class Lowerer(MemoryMixin, CallsMixin, PreludeMixin, MarkerMixin, PollMixin):
    def __init__(self, func: Any, name: str, nvshmem: tuple[int, int] | None = None):
        self.func = func
        self.nvshmem = nvshmem
        self.builder = pb.ProgramBuilder(name)
        self.vars: dict[int, pb.Operand] = {}
        self.refs: dict[int, Any] = {}
        self.scalar_slots: dict[int, int] = {}
        self.host_binds: dict[int, Any] = {}
        self.layout_exprs: dict[int, Any] = {}
        self.layout_programs: dict[int, int | None] = {}
        self.dyn_pools: set[int] = set()
        self.loop_scopes: list[Any] = []
        self.dyn_smem_bytes: int | None = None
        self.min_blocks_per_sm: int | None = None
        self.pred_args: dict[int, pb.Reg] = {}
        self.pending_preds: list[tuple[list[pb.Instr], list[int], pb.Reg, pb.Reg, bool]] = []
        self.elect_buffers: set[int] = set()
        self.escaped: set[int] = set()
        self.uninit_locals: set[int] = set()
        self.wide_params: set[int] = set()
        self.access_node: Any = None
        self.root_names: dict[Any, str] = {}
        self.root_taken: set[str] = set()

    def unsupported(self, node: Any, reason: str) -> None:
        site = (
            self.site(node)
            if node is not None
            else self.builder.site(pb.SiteInfo(kind="", spans=()))
        )
        kind = type_key(node) if node is not None else "?"
        self.builder.program.unsupported.append(f"site#{site} {kind}: {reason}")
        self.builder.emit("Unsupported", site=site, reason=self.builder.string(reason))

    def site(
        self,
        node: Any,
        op_name: str | None = None,
        buffer: int | str | None = None,
        operands: list[Any] | None = None,
    ) -> int:
        """``operands``: the pointer operands of ``node`` in operand order; each
        one's logical buffer goes to ``SiteInfo.buffers``."""
        spans = _spans(getattr(node, "loc", None))
        key = (
            (handle(node), op_name, buffer, len(operands or ()))
            if hasattr(node, "__chandle__")
            else None
        )
        reserve = "mbarrier" not in (op_name or "")
        buffers: tuple[str | None, ...] = ()
        if operands:
            # Name each operand as it is resolved: both steps take unique names.
            found, names = [], []
            for operand in operands:
                found.append(_operand_buffer(operand, self))
                names.append(
                    self.logical_identity(found[-1], reserve)[0]
                    if isinstance(found[-1], int)
                    else found[-1]
                )
            buffers = tuple(names)
            if buffer is None:
                buffer = next((f for f in found if f is not None), None)
        if buffer is None:
            buffer = _logical_buffer(node, self)
        root, view = (
            self.logical_identity(buffer, reserve) if isinstance(buffer, int) else (buffer, None)
        )
        text = (
            _source_text(spans)
            or op_name
            or (str(getattr(getattr(node, "op", None), "name", "")) or type_key(node))
        )
        if view and view != root:
            text = f"{text} [view {view}]"
        return self.builder.site(
            pb.SiteInfo(
                kind=type_key(node),
                spans=spans,
                op_name=op_name or "",
                text=text[:200],
                dtype=dtype_of(node) or None,
                buffer=buffers[0] if buffers else root,
                buffers=buffers,
            ),
            key=key,
        )

    def unique_name(self, key: Any, name: str, reserve: bool = True) -> str:
        """tvm-tirx names every ``view``/``rearrange`` result ``v``. A use that
        does not ``reserve`` (an mbarrier operand) reads the name without taking
        one."""
        found = self.root_names.get(key)
        if found is None and not reserve:
            return name
        if found is None:
            found, suffix = name, 1
            while found in self.root_taken:
                suffix += 1
                found = f"{name}_{suffix}"
            self.root_names[key] = found
            self.root_taken.add(found)
        return found

    def logical_identity(self, buf: int, reserve: bool = True) -> tuple[str, str]:
        buffers = self.builder.program.buffers
        own = buffers[buf].name
        # Same-dtype reshape/rearrange views keep the root's identity; a
        # dtype-changing view (`.view("uint16")` over u32) is a new logical
        # identity, like a union member. The dyn-smem pool is never one.
        while True:
            parent = buffers[buf].view_of
            if (
                parent is None
                or parent in self.dyn_pools
                or not _same_identity(buffers[buf], buffers[parent])
            ):
                break
            buf = parent
        return self.unique_name(("buf", buf), buffers[buf].name, reserve), own

    def ty(self, dtype: str | pb.Ty, node: Any = None) -> pb.Ty:
        if isinstance(dtype, pb.Ty):
            return dtype
        try:
            return pb.Ty.from_tvm(dtype)
        except pb.UnrepresentableType as error:
            raise _Unsupported(node, str(error)) from error

    def is_uniform(self, operand: pb.Operand) -> bool:
        if isinstance(operand, pb.Const):
            return True
        return self.builder.reg_uniform(operand)

    def operand_ty(self, operand: pb.Operand) -> pb.Ty:
        if isinstance(operand, pb.Const):
            return self.builder.const_ty(operand)
        return self.builder.reg_ty(operand)

    def const(self, dtype: str | pb.Ty, value: int | float) -> pb.Const:
        if isinstance(dtype, pb.Ty):
            if dtype.elem in _INTEGER_ELEMS or dtype.elem == "B128":
                bits = int(value) & ((1 << dtype.bits) - 1)
                return self.builder.const(dtype, bits)
            raise ValueError(f"float constant of Ty {dtype} needs a TVM dtype")
        if dtype == "handle":
            return self.builder.const(U64, int(value) & ((1 << 64) - 1))
        return self.builder.const(self.ty(dtype), dtypes.encode(dtype, value))

    def const_int(self, operand: pb.Const) -> int:
        return self.builder.program.consts[operand.index][1]

    def lower(self) -> pb.Program:
        try:
            self.bind_params()
            prelude, entry = self.split_prelude(self.func.body)
            self.builder.program.arch = _cuda_arch(self.func, entry)
        except _Unsupported as error:
            self.unsupported(error.node if error.node is not None else self.func.body, error.reason)
            return self.finish()
        self.escaped = escaped_locals(self.func.body)
        self.executable = executable_vars(self.func.body)
        self.uninit_locals = maybe_uninit_locals(
            [*prelude, entry.body], promotable_locals(self.func.body, self.escaped)
        )
        self.collect_topology(entry)
        self.read_params()
        for statement in prelude:
            self.stmt(statement)
        self.stmt(entry.body)
        return self.finish()

    def finish(self) -> pb.Program:
        static_smem = self.finish_shared()
        program = self.builder.finish()
        for code, sites, arg, result, reads_memory in self.pending_preds:
            start = len(program.code)
            program.code.extend(code)
            program.code_sites.extend(sites)
            program.preds.append(
                pb.PredProgram(
                    arg=arg,
                    start=start,
                    end=len(program.code),
                    result=result,
                    reads_memory=reads_memory,
                )
            )
        if program.topology is None:
            program.topology = pb.Launch(grid=(pb.DimExpr.const(1),) * 3)
        program.topology.static_smem_bytes = static_smem
        pattern, capacity = _SHARED_CAPACITY
        if program.arch is not None and pattern.fullmatch(program.arch) and static_smem > capacity:
            program.unsupported.append(
                f"shared memory: the CTA needs {static_smem} bytes of shared memory, above the "
                f"{capacity}-byte per-CTA capacity of {program.arch}"
            )
        threads = program.topology.block[0] * program.topology.block[1] * program.topology.block[2]
        if threads > MAX_THREADS_PER_CTA:
            program.unsupported.append(
                f"topology: {threads} threads ({-(-threads // 32)} warps) per CTA, "
                f"maximum {MAX_THREADS_PER_CTA} ({MAX_THREADS_PER_CTA // 32} warps)"
            )
        cluster = program.topology.cluster
        ctas = cluster[0] * cluster[1] * cluster[2]
        if ctas > MAX_CTAS_PER_CLUSTER:
            program.unsupported.append(
                f"topology: {ctas} CTAs per cluster, maximum {MAX_CTAS_PER_CLUSTER}"
            )
        program.topology.dyn_smem_bytes = pb.DimExpr.const(0)
        program.topology.min_blocks_per_sm = self.min_blocks_per_sm
        if any(i.variant in ("TcgenAlloc", "TcgenDealloc") for i in program.code):
            program.requirements.dynamic_tmem_lifecycle = True
        return program

    def collect_topology(self, entry: Any) -> None:
        fields = entry.attrs.get("cuda.launch_fields") if entry.attrs is not None else None
        if fields is None:
            values: dict[str, Any] = {}
        elif len(fields) != len(entry.args):
            raise _Unsupported(
                entry, "device_entry launch fields must describe every launch operand"
            )
        else:
            values = {str(field): value for field, value in zip(fields, entry.args)}
        unknown = sorted(set(values) - _LAUNCH_FIELDS)
        if unknown:
            raise _Unsupported(entry, f"device_entry launch fields {unknown}")

        def const(field: str) -> int:
            if field not in values:
                return 1
            dim = self.dim_expr(values[field])
            if not dim.is_const:
                raise _Unsupported(entry, f"topology: {field} is not statically known")
            return dim.value

        grid = tuple(
            self.dim_expr(values[f"grid.{axis}"])
            if f"grid.{axis}" in values
            else pb.DimExpr.const(1)
            for axis in "xyz"
        )
        block = tuple(const(f"block.{axis}") for axis in "xyz")
        cluster = tuple(const(f"cluster.{axis}") for axis in "xyz")
        if any(f"preferred_cluster.{axis}" in values for axis in "xyz") and cluster != tuple(
            const(f"preferred_cluster.{axis}") for axis in "xyz"
        ):
            raise _Unsupported(entry, "topology: preferred_cluster must equal cluster")
        for axis, (g, c) in enumerate(zip(grid, cluster)):
            if g.is_const and g.value % c:
                raise _Unsupported(
                    entry,
                    f"topology: grid.{'xyz'[axis]} {g.value} is not divisible by "
                    f"cluster.{'xyz'[axis]} {c}",
                )
        if "programmatic_stream_serialization" in values:
            # A PDL launch: its threads may run before the prerequisite grid
            # completes, until each one's griddepcontrol.wait.
            self.builder.program.requirements.overlapping_launch = bool(
                const("programmatic_stream_serialization")
            )
        attrs = entry.attrs.get("cuda.kernel_attrs") if entry.attrs is not None else None
        if attrs is not None and "min_blocks_per_sm" in attrs:
            self.min_blocks_per_sm = int(attrs["min_blocks_per_sm"])
        # A cooperative launch: every CTA is resident at once (grid.sync's precondition).
        self.builder.program.topology = pb.Launch(
            grid=grid,
            cluster=cluster,
            block=block,
            cooperative="cooperative" in values and bool(const("cooperative")),
        )

    def stmt(self, node: Any) -> None:
        kind = type_key(node)
        method = getattr(self, "stmt_" + kind.replace(".", "_"), None)
        if method is None:
            self.unsupported(node, "statement kind not lowered")
            return
        try:
            method(node)
        except _Unsupported as error:
            self.unsupported(error.node if error.node is not None else node, error.reason)
        except pb.UnrepresentableType as error:
            self.unsupported(node, str(error))

    def stmt_ir_SeqStmt(self, node: Any) -> None:
        statements = list(node.seq)
        index = 0
        while index < len(statements):
            covered = self.poll(statements, index)
            if covered:
                index += covered
                continue
            self.stmt(statements[index])
            index += 1

    def stmt_ir_RegionStmt(self, node: Any) -> None:
        name = str(node.op.name)
        if name in MARKERS:
            self.marker(node)
            return
        raise _Unsupported(node, f"region {name}")

    def stmt_ir_Bind(self, node: Any) -> None:
        value = node.value
        if type_key(value) == "ir.Call":
            op = str(value.op.name)
            if op == "tirx.alloc_tensor":
                self.declare_alloc(node.var, value)
                return
            if op == "tirx.decl_tensor":
                self.declare_view(node.var, value)
                return
            if op == "tirx.stack_alloca":
                raise _Unsupported(node, "tirx.stack_alloca on the device")
        operand = self.expr(value)
        ty = self.ty(dtype_of(node.var), node)
        reg = self.builder.reg(ty, name=str(node.var.name), uniform=self.is_uniform(operand))
        self.builder.emit("Mov", dst=reg, src=self.cast_to(operand, ty))
        self.vars[handle(node.var)] = reg

    def stmt_ir_TensorStore(self, node: Any) -> None:
        value = self.expr(node.value)
        self.store(node, node.dest, node.indices, value)

    def stmt_ir_If(self, node: Any) -> None:
        cond = self.cast_to(self.expr(node.condition), pb.Ty("Pred"))
        elect = self.is_elect(node.condition)
        self.builder.guarded(
            cond,
            lambda: self.stmt(node.then_case),
            None if node.else_case is None else lambda: self.stmt(node.else_case),
            site=self.site(node),
            elect=elect,
        )

    def stmt_ir_For(self, node: Any) -> None:
        if self.collection_loop(node):
            return
        kind = int(node.kind)
        # DEFAULT and UNROLLED run serially; a PARALLEL or VECTORIZED loop's
        # iterations are one SIMD step, not a sequence: both are rejected.
        if kind not in (_FOR_DEFAULT, _FOR_UNROLLED):
            raise _Unsupported(node, f"for-loop kind {ir.ForKind(kind).name}")
        unknown = sorted(
            str(k) for k in (node.annotations or {}).keys() if str(k) not in _LOOP_ANNOTATIONS
        )
        if unknown:
            raise _Unsupported(node, f"for-loop annotations {unknown} have no modeled semantics")
        b = self.builder
        ty = self.ty(dtype_of(node.var), node)
        start = self.cast_to(self.expr(node.begin), ty)
        stop = self.cast_to(self.expr(node.end), ty)
        step = (
            self.cast_to(self.expr(node.step), ty) if node.step is not None else self.const(ty, 1)
        )
        if not isinstance(step, pb.Const):
            # A zero or negative step never terminates: a run-time error, not a
            # loop-budget stop.
            positive = b.reg(pb.Ty("Pred"))
            b.emit("Compare", op="Gt", ty=ty, dst=positive, a=step, b=self.const(ty, 0))
            b.emit(
                "Assert",
                site=self.site(node),
                cond=positive,
                msg=b.string("For step must be positive"),
            )
        elif _signed_value(b.program.const_value(step), ty) <= 0:
            raise _Unsupported(node, "For step must be positive")
        uniform = all(self.is_uniform(v) for v in (start, stop, step))
        var = b.reg(ty, name=str(node.var.name), uniform=uniform)
        # `continue` jumps to the loop head, so with a Continue in the body the
        # increment lives at the head (var starts one step early); otherwise it
        # stays at the end of the body.
        head_increment = _has_continue(node.body)
        b.emit("Mov", dst=var, src=self.binary("Sub", ty, start, step) if head_increment else start)
        self.vars[handle(node.var)] = var

        def head() -> pb.Reg:
            if head_increment:
                b.emit("Binary", op="Add", ty=ty, dst=var, a=var, b=step)
            cond = b.reg(pb.Ty("Pred"), uniform=uniform)
            b.emit("Compare", op="Lt", ty=ty, dst=cond, a=var, b=stop)
            return cond

        def body() -> None:
            self.loop_scopes.append(node)
            try:
                self.stmt(node.body)
            finally:
                self.loop_scopes.pop()
            if not head_increment:
                b.emit("Binary", op="Add", ty=ty, dst=var, a=var, b=step)

        b.loop(head, body, site=self.site(node))

    def stmt_ir_While(self, node: Any) -> None:
        if self.raw_poll(node):
            return
        b = self.builder
        site = self.site(node)
        begin_pc = b.pc

        def head() -> pb.Operand:
            try:
                return self.cast_to(self.expr(node.condition), pb.Ty("Pred"))
            except _Unsupported:
                b.truncate(begin_pc)  # no loop without its condition
                raise

        b.loop(head, lambda: self.stmt(node.body), site=site)

    def stmt_ir_Break(self, node: Any) -> None:
        self.builder.emit("Break")

    def stmt_ir_Continue(self, node: Any) -> None:
        self.builder.emit("Continue")

    def stmt_ir_Return(self, node: Any) -> None:
        self.builder.emit("Exit")

    def stmt_ir_AssertStmt(self, node: Any) -> None:
        cond = self.cast_to(self.expr(node.condition), pb.Ty("Pred"))
        parts = [str(getattr(p, "value", "")) for p in (node.message_parts or ())]
        self.builder.emit(
            "Assert", site=self.site(node), cond=cond, msg=self.builder.string("".join(parts))
        )

    def stmt_ir_Evaluate(self, node: Any) -> None:
        value = node.value
        kind = type_key(value)
        if kind == "ir.Call":
            self.call(value)
            return
        if kind in ("ir.IntImm", "ir.FloatImm", "ir.Var"):
            return
        # A pure expression statement: evaluate it for its memory reads (they are
        # accesses the checker must see) and discard the value.
        self.expr(value)

    def is_elect(self, cond: Any) -> bool:
        found = False

        def on_call(node: Any, visitor: Any) -> None:
            nonlocal found
            if op_name(node) in _ELECT_OPS:
                found = True
            visitor.default_visit(node)

        def on_load(node: Any, visitor: Any) -> None:
            nonlocal found
            if handle(node.source) in self.elect_buffers:
                found = True
            visitor.default_visit(node)

        structural_visit(cond, [(ir.Call, on_call), (ir.TensorLoad, on_load)])
        return found

    # A TIR expression tree of f16/bf16 dtype keeps its intermediate values in
    # f32 registers; it is rounded to the half type only where the value leaves
    # the chain.
    def is_half_chain(self, node: Any) -> bool:
        dtype = dtype_of(node)
        if not dtype or dtypes.split(dtype)[0] not in ("float16", "bfloat16"):
            return False
        kind = type_key(node)
        if kind in _HALF_CHAIN_BINARY or kind == "prim.Select":
            return True
        if kind == "ir.Call":
            name = op_name(node)
            return name in builtins.UNARY_OPS or name == "prim.fma"
        return False

    def wide(self, node: Any) -> pb.Operand:
        dtype = dtype_of(node)
        lanes = dtypes.split(dtype)[1]
        f32 = pb.Ty("F32", lanes)
        if self.is_half_chain(node):
            return self.half_chain(node)
        if type_key(node) == "ir.FloatImm" and lanes == 1:
            import numpy as np

            rounded = float(np.array([float(node.value)], dtype=_numpy_half(dtype))[0])
            return self.const("float32", rounded)
        return self.cast_to(self.expr(node), f32)

    def half_chain(self, node: Any) -> pb.Operand:
        kind = type_key(node)
        lanes = dtypes.split(dtype_of(node))[1]
        f32 = pb.Ty("F32", lanes)
        if kind in _HALF_CHAIN_BINARY:
            return self.binary(_BINARY[kind], f32, self.wide(node.a), self.wide(node.b))
        if kind == "prim.Select":
            cond = self.cast_to(self.expr(node.condition), pb.Ty("Pred"))
            a, b = self.wide(node.true_value), self.wide(node.false_value)
            dst = self.builder.reg(f32, uniform=all(self.is_uniform(v) for v in (cond, a, b)))
            self.builder.emit("Select", ty=f32, dst=dst, cond=cond, a=a, b=b)
            return dst
        name = str(node.op.name)
        if name == "prim.fma":
            a, b, c = (self.wide(x) for x in node.args)
            dst = self.builder.reg(f32, uniform=all(self.is_uniform(v) for v in (a, b, c)))
            self.builder.emit("Ternary", op="Fma", ty=f32, dst=dst, a=a, b=b, c=c)
            return dst
        value = self.wide(node.args[0])
        dst = self.builder.reg(f32, uniform=self.is_uniform(value))
        self.builder.emit("Unary", op=builtins.UNARY_OPS[name], ty=f32, dst=dst, a=value)
        return dst

    def expr(self, node: Any) -> pb.Operand:
        kind = type_key(node)
        dtype = dtype_of(node)
        if self.is_half_chain(node):
            return self.cast_to(self.half_chain(node), dtype)
        if kind in ("ir.IntImm", "ir.FloatImm"):
            value = int(node.value) if kind == "ir.IntImm" else float(node.value)
            try:
                return self.const(dtype, value)
            except (ValueError, pb.UnrepresentableType) as error:
                raise _Unsupported(node, str(error)) from error
        if kind == "ir.Var":
            return self.var(node)
        if kind == "ir.TensorLoad":
            return self.load(node)
        if kind in ("prim.And", "prim.Or") and not self.is_pure(node.b):
            # `&&` / `||` short-circuit: the right operand runs only on lanes the
            # left one does not decide.
            ty = self.ty(dtype, node)
            lhs = self.cast_to(self.expr(node.a), ty)

            def rhs() -> pb.Operand:
                return self.cast_to(self.expr(node.b), ty)

            if kind == "prim.And":
                return self.choose_lazily(node, lhs, ty, rhs, lambda: lhs)
            return self.choose_lazily(node, lhs, ty, lambda: lhs, rhs)
        if kind in _BINARY:
            ty = self.ty(dtype, node)
            a, b = self.cast_to(self.expr(node.a), ty), self.cast_to(self.expr(node.b), ty)
            return self.binary(_BINARY[kind], ty, a, b)
        if kind in _COMPARE:
            operand_ty = self.ty(dtype_of(node.a), node)
            a, b = (
                self.cast_to(self.expr(node.a), operand_ty),
                self.cast_to(self.expr(node.b), operand_ty),
            )
            dst = self.builder.reg(
                self.ty(dtype, node), uniform=self.is_uniform(a) and self.is_uniform(b)
            )
            self.builder.emit("Compare", op=_COMPARE[kind], ty=operand_ty, dst=dst, a=a, b=b)
            return dst
        if kind in ("prim.Not", "prim.BitwiseNot"):
            ty = self.ty(dtype, node)
            if kind == "prim.BitwiseNot" and ty.lanes > 1:
                # TVM's C/CUDA codegen prints `(~x)` for any lane count, and CUDA
                # vector types (int2, ...) have no `~`: not compilable.
                raise _Unsupported(node, f"bitwise_not on vector operand {dtype}")
            a = self.cast_to(self.expr(node.a), ty)
            dst = self.builder.reg(ty, uniform=self.is_uniform(a))
            self.builder.emit(
                "Unary", op="Not" if kind == "prim.Not" else "BitNot", ty=ty, dst=dst, a=a
            )
            return dst
        if kind == "prim.Cast":
            return self.cast_to(self.expr(node.value), dtype)
        if kind == "prim.Select":
            return self.conditional(node, node.condition, node.true_value, node.false_value)
        if kind == "prim.Broadcast":
            ty = self.ty(dtype, node)
            a = self.expr(node.value)
            return self.pack([a] * ty.lanes, ty)
        if kind == "prim.Shuffle":
            if any(type_key(i) != "ir.IntImm" for i in node.indices):
                raise _Unsupported(node, "Shuffle with dynamic indices")
            lanes: list[pb.Operand] = []
            for vector in node.vectors:
                part = self.expr(vector)
                count = self.operand_ty(part).lanes
                lanes.extend([part] if count == 1 else self.unpack(part, count))
            if any(not 0 <= int(i.value) < len(lanes) for i in node.indices):
                raise _Unsupported(node, "Shuffle index outside the concatenated lanes")
            picked = [lanes[int(i.value)] for i in node.indices]
            ty = self.ty(dtype, node)
            return picked[0] if len(picked) == 1 else self.pack(picked, ty)
        if kind == "prim.Let":
            self.vars[handle(node.var)] = self.cast_to(self.expr(node.value), dtype_of(node.var))
            return self.expr(node.body)
        if kind == "ir.Call":
            result = self.call(node)
            if result is None:
                raise _Unsupported(node, "void call used as a value")
            return result
        raise _Unsupported(node, "expression kind not lowered")

    def var(self, node: Any) -> pb.Operand:
        key = handle(node)
        operand = self.vars.get(key)
        if operand is not None:
            return operand
        bound = self.host_binds.get(key)
        if bound is not None:
            return self.expr(bound)
        if key in self.wide_params:
            raise _Unsupported(
                node, f"{node.name} is wider than a register (256 bits) and used as a value"
            )
        ref = self.refs.get(key)
        if isinstance(ref, MemRef):
            return self.addr_of(ref.buf, self.const("int32", 0))
        raise _Unsupported(node, f"unbound variable {node.name}")

    def conditional(self, node: Any, cond_node: Any, then_node: Any, else_node: Any) -> pb.Operand:
        """A ``Select`` of pure arms; otherwise only the selected arm is
        evaluated, so the condition can guard an out-of-bounds load."""
        ty = self.ty(dtype_of(node), node)
        cond = self.cast_to(self.expr(cond_node), pb.Ty("Pred"))
        if not (self.is_pure(then_node) and self.is_pure(else_node)):
            return self.choose_lazily(
                node,
                cond,
                ty,
                lambda: self.cast_to(self.expr(then_node), ty),
                lambda: self.cast_to(self.expr(else_node), ty),
            )
        a, b = self.cast_to(self.expr(then_node), ty), self.cast_to(self.expr(else_node), ty)
        dst = self.builder.reg(ty, uniform=all(self.is_uniform(v) for v in (cond, a, b)))
        self.builder.emit("Select", ty=ty, dst=dst, cond=cond, a=a, b=b)
        return dst

    def choose_lazily(
        self,
        node: Any,
        cond: pb.Operand,
        ty: pb.Ty,
        then_value: Callable[[], pb.Operand],
        else_value: Callable[[], pb.Operand],
    ) -> pb.Operand:
        builder = self.builder
        dst = builder.reg(ty)
        cond = self.cast_to(cond, pb.Ty("Pred"))
        builder.guarded(
            cond,
            lambda: builder.emit("Mov", dst=dst, src=then_value()),
            lambda: builder.emit("Mov", dst=dst, src=else_value()),
            site=self.site(node),
        )
        return dst

    def binary(self, op: str, ty: str | pb.Ty, a: pb.Operand, b: pb.Operand) -> pb.Operand:
        ty = self.ty(ty)
        dst = self.builder.reg(ty, uniform=self.is_uniform(a) and self.is_uniform(b))
        self.builder.emit("Binary", op=op, ty=ty, dst=dst, a=a, b=b)
        return dst

    def cast_to(self, value: pb.Operand, target: str | pb.Ty) -> pb.Operand:
        if not target:
            return value
        ty = self.ty(target)
        source = self.operand_ty(value)
        if source == ty:
            return value
        if isinstance(value, pb.Const) and _is_int(source) and _is_int(ty):
            raw = self.const_int(value)
            if source.elem.startswith("S") and raw >> (source.bits - 1):
                raw -= 1 << source.bits
            if ty.elem == "Pred":
                raw = int(raw != 0)
            return self.const(ty, raw)
        dst = self.builder.reg(ty, uniform=self.is_uniform(value))
        self.builder.emit_cast(dst, value, source, ty)
        return dst

    def reinterpret(self, value: pb.Operand, ty: pb.Ty) -> pb.Operand:
        """A ``Mov`` between types of one width reinterprets the bits."""
        source = self.operand_ty(value)
        if source == ty:
            return value
        if source.bits != ty.bits:
            return self.cast_to(value, ty)
        if isinstance(value, pb.Const):
            return self.builder.const(ty, self.const_int(value))
        dst = self.builder.reg(ty, uniform=self.is_uniform(value))
        self.builder.emit("Mov", dst=dst, src=value)
        return dst

    def convert(self, value: pb.Operand, ty: pb.Ty) -> pb.Operand:
        source = self.operand_ty(value)
        if source.bits == ty.bits:
            return self.reinterpret(value, ty)
        return self.cast_to(value, ty)

    def assign(self, dst: pb.Reg, value: pb.Operand) -> None:
        self.builder.emit("Mov", dst=dst, src=self.convert(value, self.builder.reg_ty(dst)))

    def pack(self, values: list[pb.Operand], ty: pb.Ty) -> pb.Reg:
        dst = self.builder.reg(ty)
        op = self.builder.op(pb.OpKey("numsim.pack", (f"ty={ty.elem}x{ty.lanes}",)))
        self.builder.emit("Ptx", op=op, dsts=[dst], srcs=list(values), pred=None, keep_dst=False)
        return dst

    def unpack(self, value: pb.Operand, lanes: int) -> list[pb.Reg]:
        ty = self.operand_ty(value)
        elem = pb.Ty(ty.elem, ty.lanes // lanes)
        dsts = [self.builder.reg(elem) for _ in range(lanes)]
        op = self.builder.op(pb.OpKey("numsim.unpack", (f"ty={ty.elem}x{ty.lanes}",)))
        self.builder.emit("Ptx", op=op, dsts=dsts, srcs=[value], pred=None, keep_dst=False)
        return dsts

    def address_in(self, value: pb.Operand, space: str) -> pb.Operand:
        bits = self.operand_ty(value).bits
        if space in ("Shared", "SharedCluster") and bits == 64:
            dst = self.builder.reg(pb.Ty("U32"))
            self.builder.emit("Cvta", dst=dst, src=value, space=space, to_generic=False)
            return dst
        if space in ("Generic", "Global", "Local", "Param", "Const") and bits != 64:
            return self.cast_to(value, U64)
        return value

    def buffer_access(self, addr_node: Any, space_token: str) -> tuple[int, pb.Operand] | None:
        node = addr_node
        if type_key(node) == "ir.Call" and op_name(node) == "tirx.cuda.cvta_generic_to_shared":
            node = node.args[0]
            if space_token not in ("shared", "shared::cta"):
                return None
        target = self.buffer_target(node)
        if target is None:
            return None
        buf, _ = target
        decl = self.builder.program.buffers[buf]
        root = decl
        while root.view_of is not None:
            root = self.builder.program.buffers[root.view_of]
        expected = {
            "": None,
            "global": "Global",
            "shared": "Shared",
            "shared::cta": "Shared",
            "local": "Local",
        }.get(space_token, "?")
        if expected == "?" or (expected is not None and expected != root.space):
            return None
        return target


def _same_identity(child: pb.BufferDecl, parent: pb.BufferDecl) -> bool:
    """tvm-tirx names every ``view``/``rearrange`` result ``v``."""
    return (
        child.dtype == parent.dtype
        and child.base == 0
        and child.byte_len is not None
        and child.byte_len == parent.byte_len
        and (
            child.shape != parent.shape
            or child.name == parent.name
            or not child.name
            or not parent.name
        )
    )


def _operand_buffer(operand: Any, lowerer: Lowerer) -> int | str | None:
    if operand is None or isinstance(operand, str):
        return None
    if type_key(operand) == "ir.TensorLoad":
        return lowerer.buffer_key(operand.source)
    if type_key(operand) == "ir.Var":
        return None if lowerer.refs.get(handle(operand)) is None else lowerer.buffer_key(operand)
    return _addressed_buffer((operand,), lowerer)


def _logical_buffer(node: Any, lowerer: Lowerer) -> int | str | None:
    kind = type_key(node)
    if kind == "ir.TensorLoad":
        return lowerer.buffer_key(node.source)
    if kind == "ir.TensorStore":
        return lowerer.buffer_key(node.dest)
    if kind != "ir.Call":
        return None
    return _addressed_buffer(node.args, lowerer)


def _addressed_buffer(nodes: Any, lowerer: Lowerer) -> int | str | None:
    found: list[int | str] = []

    def on_call(sub: Any, visitor: Any) -> None:
        if found:
            return
        if op_name(sub) in ("tirx.address_of", "tirx.buffer_data") and sub.args:
            target = sub.args[0]
            if type_key(target) == "ir.TensorLoad":
                found.append(lowerer.buffer_key(target.source))
            elif type_key(target) == "ir.Var":
                found.append(lowerer.buffer_key(target))
            return
        visitor.default_visit(sub)

    for node in nodes:
        structural_visit(node, [(ir.Call, on_call)])
        if found:
            return found[0]
    return None


def _cuda_arch(func: Any, entry: Any) -> str | None:
    import json

    for attrs in (entry.attrs, func.attrs):
        config = attrs.get("backend_config") if attrs is not None else None
        if config is None:
            continue
        arch = json.loads(str(config)).get("cuda", {}).get("arch")
        if arch is not None:
            return str(arch)
    return None


def _is_int(ty: pb.Ty) -> bool:
    return ty.lanes == 1 and ty.elem in _INTEGER_ELEMS


def _source_text(spans: tuple[pb.SourceSpan, ...]) -> str:
    import linecache

    for span in spans:
        if not span.file or span.line <= 0:
            continue
        last = max(span.line, span.end_line)
        lines = [
            linecache.getline(span.file, n) for n in range(span.line, min(last, span.line + 8) + 1)
        ]
        text = " ".join(" ".join(lines).split())
        if text:
            return text
    return ""


def _spans(loc: Any) -> tuple[pb.SourceSpan, ...]:
    key = type_key(loc) if loc is not None else ""
    if key == "ir.CallSiteLoc":
        return _spans(loc.callee) + _spans(loc.caller)
    if key != "ir.SourceLoc":
        return ()
    return (
        pb.SourceSpan(
            file=str(loc.source_name.name),
            line=max(0, int(loc.start_line)),
            column=max(0, int(loc.start_column)),
            end_line=max(0, int(loc.end_line)),
            end_column=max(0, int(loc.end_column)),
        ),
    )


def lower(
    func: Any,
    *,
    name: str | None = None,
    strict: bool = True,
    nvshmem: tuple[int, int] | None = None,
) -> pb.Program:
    """With ``strict=False`` unsupported constructs stay in the program as
    ``Unsupported`` instructions (run-time ``incomplete`` if reached)."""

    if name is None:
        attrs = func.attrs
        name = (
            str(attrs["global_symbol"])
            if attrs is not None and "global_symbol" in attrs
            else "kernel"
        )
    lowerer = Lowerer(func, name, nvshmem)
    program = lowerer.lower()
    if strict and program.unsupported:
        raise LoweringUnsupported(program)
    return program


def _has_continue(body: Any) -> bool:
    found = False

    def on_continue(node: Any, visitor: Any) -> None:
        nonlocal found
        found = True

    def skip_loop(node: Any, visitor: Any) -> None:
        return None  # a nested loop's continue targets that loop

    structural_visit(
        body,
        [
            (ir.Continue, on_continue),
            (ir.For, skip_loop),
            (ir.While, skip_loop),
        ],
    )
    return found


def _signed_value(bits: int, ty: pb.Ty) -> int:
    width = ty.bits
    if ty.elem.startswith("S") and bits >> (width - 1) & 1:
        return bits - (1 << width)
    return bits


def lower_module(
    funcs: Any, *, strict: bool = True, nvshmem: tuple[int, int] | None = None
) -> pb.Module:
    items = list(funcs) if isinstance(funcs, (list, tuple)) else [funcs]
    programs = [lower(f, strict=strict, nvshmem=nvshmem) for f in items]
    if len(programs) > 1:
        qualify_module_slots(programs)
    return pb.Module(kernels=programs)


def qualify_module_slots(programs: list[pb.Program]) -> None:
    """A canonical name is one binding for the whole Module, but kernels of one
    Module are often unrelated and reuse parameter names for different arrays,
    so a slot name more than one kernel declares becomes ``k<i>:<name>``.
    Kernels that really share memory are bound to the same host array, which
    the binder aliases onto one allocation, so launches in order still see
    each other's writes.
    """
    owners: dict[str, set[int]] = {}
    for index, program in enumerate(programs):
        for slot in program.host_abi:
            owners.setdefault(slot.name, set()).add(index)
    for index, program in enumerate(programs):
        for slot in program.host_abi:
            if len(owners[slot.name]) > 1:
                slot.local_name = slot.local_name or slot.name
                slot.name = f"k{index}:{slot.name}"


__all__ = ["Lowerer", "LoweringUnsupported", "lower", "lower_module", "qualify_module_slots"]
