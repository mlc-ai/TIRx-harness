"""The checker reads the function before this pass; NumSim and the upstream checkers read the
lowered function."""

from collections import Counter

import tvm_ffi

from tirx_harness.megaverify._marker import (
    FENCE_RELEASE_SHARED_CTA,
    KEYS,
    LINK_COMPLETION,
    LINK_CONTRACT,
    LINK_EVENT,
    LINK_KIND,
    PAYLOAD,
)
from tvm_tirx import ir

_PURE_BINARY = (
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Mod",
    "FloorDiv",
    "FloorMod",
    "Min",
    "Max",
    "EQ",
    "NE",
    "LT",
    "LE",
    "GT",
    "GE",
    "And",
    "Or",
)


def _pure_alias_address(expr):
    """Loads are allowed only while deciding whether an otherwise dead metadata
    alias can disappear. Real uses keep the declaration and receive normal
    low-level validation.
    """
    prim = ir.prim
    if isinstance(expr, (ir.Var, ir.IntImm, ir.FloatImm)):
        return True
    if isinstance(expr, ir.TensorLoad):
        return all(_pure_alias_address(index) for index in expr.indices)
    if isinstance(expr, prim.Cast):
        return _pure_alias_address(expr.value)
    if isinstance(expr, prim.Select):
        return all(
            _pure_alias_address(x) for x in (expr.condition, expr.true_value, expr.false_value)
        )
    if isinstance(expr, tuple(getattr(prim, name) for name in _PURE_BINARY)):
        return _pure_alias_address(expr.a) and _pure_alias_address(expr.b)
    if isinstance(expr, prim.Not):
        return _pure_alias_address(expr.a)
    if isinstance(expr, ir.Call):
        name = getattr(expr.op, "name", "")
        if name == "tirx.tensor_data_ptr":
            return len(expr.args) == 1 and isinstance(expr.args[0], ir.Var)
        if name in ("tirx.reinterpret", "tirx.address_of"):
            return len(expr.args) == 1 and _pure_alias_address(expr.args[0])
    return False


def _alias_view(stmt):
    if not isinstance(stmt, ir.Bind):
        return None
    value = stmt.value
    if not (
        isinstance(value, ir.Call)
        and getattr(value.op, "name", "") == "tirx.decl_tensor"
        and len(value.args) == 1
    ):
        return None
    return stmt.var, value.args[0]


def _metadata_tensors(root):
    tensors = set()

    def remember(var):
        tensors.add(var)
        return var

    def visit(region):
        if region.op.name in KEYS:
            payload = region.attrs.get(PAYLOAD)
            if payload is not None:
                tvm_ffi.structural_map(payload, (ir.Var, remember))
        return region

    tvm_ffi.structural_map(root, (ir.RegionStmt, visit))
    return tensors


def _prune_metadata_aliases(root, metadata_tensors):
    # A declaration uses its physical address, not the alias name it binds.
    while True:
        referenced = set()

        def use(var):
            referenced.add(var)
            return var

        def without_binder(stmt):
            alias = _alias_view(stmt)
            return ir.Evaluate(alias[1]) if alias is not None else stmt

        def without_payload(region):
            if region.op.name not in KEYS:
                return region
            return region.body

        executable = tvm_ffi.structural_map(root, (ir.RegionStmt, without_payload))
        tvm_ffi.structural_map(
            tvm_ffi.structural_map(executable, (ir.Bind, without_binder)), (ir.Var, use)
        )
        changed = False

        def prune(stmt):
            nonlocal changed
            alias = _alias_view(stmt)
            if (
                alias is not None
                and alias[0] in metadata_tensors
                and alias[0] not in referenced
                and _pure_alias_address(alias[1])
            ):
                changed = True
                return ir.Evaluate(ir.IntImm("int32", 0))
            return stmt

        root = tvm_ffi.structural_map(root, (ir.Bind, prune))
        if not changed:
            return root


def erase_markers(func):
    metadata_tensors = _metadata_tensors(func.body)

    def erase(region):
        return region.body if region.op.name in KEYS else region

    body = tvm_ffi.structural_map(func.body, (ir.RegionStmt, erase))
    if metadata_tensors:
        body = _prune_metadata_aliases(body, metadata_tensors)
    return func.with_body(body)


def discard_unused_counter_results(func):
    """CUDA codegen can retain an ATOMG even with an unused output."""
    candidates = set()

    def collect(region):
        if region.op.name != LINK_EVENT:
            return region
        payload = region.attrs[PAYLOAD]
        if (
            len(payload) > LINK_COMPLETION
            and str(payload[LINK_KIND]) == "give"
            and str(payload[LINK_CONTRACT]) == "Counter"
            and str(payload[LINK_COMPLETION]) == "thread"
        ):

            def remember(call):
                if getattr(call.op, "name", "") == "tirx.ptx.atom" and tuple(
                    getattr(arg, "value", None) for arg in call.args[3:7]
                ) == ("release", "gpu", "global", "add"):
                    candidates.add(call)
                return call

            tvm_ffi.structural_map(region.body, (ir.Call, remember))
        return region

    tvm_ffi.structural_map(func, (ir.RegionStmt, collect))
    if not candidates:
        return func
    uses = Counter()

    def count(load):
        uses[load.source] += 1
        return load

    tvm_ffi.structural_map(func, (ir.TensorLoad, count))

    def lower(call):
        if call not in candidates or uses[call.args[0].source] != 1:
            return call
        return ir.Call(
            ir.Op.get("tirx.ptx.red"),
            list(call.args[1:]),
            attrs=call.attrs,
            ty_args=list(call.ty_args),
            loc=call.loc,
            ty=call.ty,
        )

    return tvm_ffi.structural_map(func, (ir.Call, lower))


# The upstream checkers read this exact source.
FENCE_RELEASE_SHARED_CTA_SOURCE = (
    "__forceinline__ __device__ void mk_fence_release_shared_cta_cluster() "
    '{ asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory"); }'
)


def lower_fences(func):
    from tvm_tirx.backend.cuda.op import func_call

    def lower(call):
        if getattr(call.op, "name", "") != FENCE_RELEASE_SHARED_CTA:
            return call
        return func_call("mk_fence_release_shared_cta_cluster", FENCE_RELEASE_SHARED_CTA_SOURCE)

    return tvm_ffi.structural_map(func, (ir.Call, lower))


def lower(func):
    return erase_markers(lower_fences(discard_unused_counter_results(func)))


def erase_metadata_aliases_for_inspection(body):
    """Only the inspector sees this copy. Region bodies stay, so it still diagnoses their real loads
    and calls."""
    metadata_tensors = _metadata_tensors(body)
    return _prune_metadata_aliases(body, metadata_tensors) if metadata_tensors else body
