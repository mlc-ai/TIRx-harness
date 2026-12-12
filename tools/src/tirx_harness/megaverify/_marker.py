import contextlib

import tvm_ffi

from tirx_harness.megaverify.permission import Collection, Each, Shared, _TensorMapImage
from tvm_tirx import ir, tirx
from tvm_tirx.tirx.script import ir_builder as I

TASK = "tirx.mk.task"
LINK_EVENT = "tirx.mk.link_event"
KEYS = (TASK, LINK_EVENT)
PAYLOAD = "mk.payload"
FENCE_RELEASE_SHARED_CTA = "tirx.mk.fence_release_shared_cta_cluster"


def _value(value):
    if isinstance(value, int):
        dtype = "int32" if -(1 << 31) <= value < (1 << 31) else "int64"
        return tirx.const(value, dtype)
    return value


def _form(value):
    if value is None:
        return "none", ()
    if isinstance(value, tuple):
        return "tuple", value
    return "value", (value,)


def _task(name, item, reference, tol, scope="cta"):
    form, values = _form(item)
    fields = [
        tvm_ffi.convert(name),
        tvm_ffi.convert(form),
        tvm_ffi.convert([_value(value) for value in values]),
        tvm_ffi.convert(reference),
        tvm_ffi.convert(str(tol[0])),
        tvm_ffi.convert(str(tol[1])),
    ]
    if scope != "cta":
        fields.append(tvm_ffi.convert(scope))
    return tvm_ffi.convert(fields)


@contextlib.contextmanager
def task(name, item=None, *, reference="", tol=(0.0, 0.0), scope="cta"):
    with I.region(TASK, [], attrs={PAYLOAD: _task(name, item, reference, tol, scope)}):
        yield


def _range(lo, extent):
    return tvm_ffi.convert([_value(lo), _value(extent)])


def _dtype_text(dtype):
    """tvm-tirx tensors and tirx-lite tiles report a PrimType, not a string."""
    inner = getattr(dtype, "dtype", None)
    return str(inner) if inner is not None else str(dtype)


def _is_tensor_map(value):
    ty = getattr(value, "ty", None)
    element_type = getattr(ty, "element_type", None)
    return isinstance(element_type, tirx.TensorMapType)


def _owned_view(value):
    if isinstance(value, Each):
        indices = [tirx.Var(f"mk_each_{axis}", "int32") for axis in range(len(value.extents))]
        pieces = value.fn(*indices)
        pieces = pieces if isinstance(pieces, tuple) else (pieces,)
        if not pieces or any(isinstance(piece, (Collection, Each)) for piece in pieces):
            raise TypeError("each() builds at least one permission, and no collection or each()")
        return tvm_ffi.convert(
            [
                tvm_ffi.convert("EACH"),
                tvm_ffi.convert(indices),
                tvm_ffi.convert("each"),
                tvm_ffi.convert(""),
                tvm_ffi.convert([_value(n) for n in value.extents]),
                tvm_ffi.convert([_owned_view(piece) for piece in pieces]),
            ]
        )
    if isinstance(value, Collection):
        return tvm_ffi.convert(
            [
                tvm_ffi.convert("COLLECTION"),
                _value(value.id),
                tvm_ffi.convert("collection"),
                tvm_ffi.convert(""),
                tvm_ffi.convert([]),
                tvm_ffi.convert([]),
            ]
        )

    permission, scope, dtype, ctas = "W", None, None, None
    explicit = isinstance(value, Shared)
    if explicit:
        permission, ctas, value = value.kind.value, value.ctas, value.value

    name = type(value).__name__
    if isinstance(value, _TensorMapImage):
        if not explicit:
            raise TypeError("a tensor_map image view must be wrapped in an explicit permission")
        if permission not in ("R", "W") or ctas is not None:
            raise ValueError("tensor_map image views require R/W and cannot specify ctas")
        source = value.descriptor_ptr
        ranges = [_range(lo, hi - lo) for lo, hi in value.ranges]
        scope, dtype = "tensormap", "image"
    elif isinstance(value, tuple) and value and _is_tensor_map(value[0]):
        if not explicit:
            raise TypeError(
                "a TensorMap (tensor_map, (lo, hi), ...) region must be wrapped in an "
                "explicit permission"
            )
        source = value[0]
        ranges = [_range(lo, hi - lo) for lo, hi in value[1:]]
        if not ranges:
            raise TypeError("a TensorMap region names at least one (lo, hi) range")
        scope, dtype = "global", "uint8"
    elif isinstance(value, tuple) and len(value) in (3, 5):
        if not explicit:
            raise TypeError("a TMEM interval or rectangle must use an explicit permission")
        source = value[0]
        if len(value) == 3:
            _, lo, hi = value
            ranges = [_range(lo, hi - lo)]
        else:
            _, row_lo, row_hi, col_lo, col_hi = value
            ranges = [_range(row_lo, row_hi - row_lo), _range(col_lo, col_hi - col_lo)]
        scope, dtype = "tmem", "column"
    elif name == "KTileView":
        source = value.tile.buf
        stage = [] if value.stage is None else [_range(value.stage, 1)]
        ranges = [*stage, _range(0, value.rows), _range(0, value.cols)]
        scope, dtype = "shared.dyn", _dtype_text(value.dtype)
    elif name == "KTile":
        source = value.buf
        ranges = [_range(0, n) for n in value.shape]
        scope, dtype = "shared.dyn", _dtype_text(value.dtype)
    elif name in ("TensorRegion", "BufferRegion"):
        source = value.source if hasattr(value, "source") else value.buffer
        ranges = value.region
    elif name in ("TensorLoad", "BufferLoad"):
        source = value.source if hasattr(value, "source") else value.buffer
        ranges = [_range(index, 1) for index in value.indices]
    elif _is_tensor_map(value):
        source = value
        ranges = []
        scope, dtype = "global", "uint8"
    elif hasattr(value, "shape"):
        source = value
        ranges = [_range(0, n) for n in value.shape]
    else:
        raise TypeError(
            "owns= entries must be tirx-lite buffers, rectangular views, TensorMap backing "
            f"regions, or permissions of them; got {type(value).__name__}"
        )

    encoded_ranges = []
    for region in ranges:
        if type(region).__name__ == "Array":
            encoded_ranges.append(region)
        elif hasattr(region, "begin") and hasattr(region, "extent"):
            encoded_ranges.append(_range(region.begin, region.extent))
        elif hasattr(region, "min") and hasattr(region, "extent"):
            encoded_ranges.append(_range(region.min, region.extent))
        else:
            encoded_ranges.append(_range(region[0], region[1] - region[0]))
    if scope is None:
        scope = str(source.scope()) if hasattr(source, "scope") else ""
        dtype = _dtype_text(getattr(source, "dtype", ""))
    encoded_ctas = [] if ctas is None else [_value(ctas[0]), _value(ctas[1])]
    return tvm_ffi.convert(
        [
            tvm_ffi.convert(permission),
            source,
            tvm_ffi.convert(scope),
            tvm_ffi.convert(dtype),
            tvm_ffi.convert(encoded_ranges),
            tvm_ffi.convert(encoded_ctas),
        ]
    )


def _owns(owns):
    if owns is None:
        raise TypeError("owns= is a resource/permission or a flat tuple; use () for none")
    if isinstance(owns, list):
        raise TypeError("owns= collections must be tuples, not lists")
    if isinstance(owns, tuple):
        values = tuple(owns)
        if (
            len(values) in (3, 5)
            and not isinstance(values[0], Shared)
            and not any(
                isinstance(value, Shared)
                or hasattr(value, "shape")
                or type(value).__name__
                in (
                    "TensorRegion",
                    "BufferRegion",
                    "TensorLoad",
                    "BufferLoad",
                    "KTile",
                    "KTileView",
                )
                for value in values[1:]
            )
        ):
            raise TypeError(
                "a TMEM interval or rectangle must be explicit; wrap it in mk.permission.W(...)"
            )
    else:
        values = (owns,)
    return tvm_ffi.convert([_owned_view(value) for value in values])


@contextlib.contextmanager
def link_event(
    kind,
    link,
    id,
    at,
    site,
    owns,
    contract,
    domain,
    completion,
    resources,
    launch="",
):
    at_form, at_values = _form(at)
    fields = [
        tvm_ffi.convert(kind),
        _value(link),
        _value(id),
        tvm_ffi.convert(at_form),
        tvm_ffi.convert([_value(value) for value in at_values]),
        _value(site),
        tvm_ffi.convert(contract),
        tvm_ffi.convert(domain),
        tvm_ffi.convert(completion),
        _owns(owns),
        tvm_ffi.convert(resources),
        tvm_ffi.convert(launch),
    ]
    with I.region(LINK_EVENT, [], attrs={PAYLOAD: tvm_ffi.convert(fields)}):
        yield


# ``link_event``'s payload fields.
(
    LINK_KIND,
    LINK_LINK,
    LINK_ID,
    LINK_AT_FORM,
    LINK_AT,
    LINK_SITE,
    LINK_CONTRACT,
    LINK_DOMAIN,
    LINK_COMPLETION,
    LINK_OWNS,
    LINK_RESOURCES,
    LINK_LAUNCH,
) = range(12)
# ``_task``: the optional scope is last.
TASK_NAME, TASK_FORM, TASK_ITEMS, TASK_REFERENCE, TASK_RTOL, TASK_ATOL, TASK_SCOPE = range(7)
# One ``_owned_view`` entry.
OWN_KIND, OWN_SOURCE, OWN_SCOPE, OWN_DTYPE, OWN_RANGES, OWN_CTAS = range(6)
EACH_INDICES, EACH_EXTENTS, EACH_PIECES = OWN_SOURCE, OWN_RANGES, OWN_CTAS


def kind(stmt):
    if isinstance(stmt, ir.RegionStmt) and stmt.op.name == LINK_EVENT:
        return str(stmt.attrs[PAYLOAD][LINK_KIND])
    return None


def canonical_markers(funcs):
    """Link, collection and reference ids come from process-wide counters. Number them by first
    appearance across the launches, so two traces of one kernel (in this process or another) are
    structurally equal."""
    tables = {"link": {}, "collection": {}, "reference": {}}

    def renumber(value, table):
        number = tables[table].setdefault(int(value), len(tables[table]))
        return number if isinstance(value, int) else ir.IntImm(str(value.ty.dtype), number)

    def entry(node):
        if not hasattr(node, "__len__") or isinstance(node, str):
            return node
        try:
            items = list(node)
        except TypeError:
            return node
        if len(items) >= 2 and str(items[0]) == "COLLECTION":
            items[1] = renumber(items[1], "collection")
            return items
        return [entry(item) for item in items]

    def canonical(func):
        def event(region):
            if region.op.name == TASK:
                items = list(region.attrs[PAYLOAD])
                reference = str(items[TASK_REFERENCE])
                if not reference:
                    return region
                items[TASK_REFERENCE] = f"#{renumber(int(reference[1:]), 'reference')}"
            elif region.op.name == LINK_EVENT:
                items = list(region.attrs[PAYLOAD])
                items[1] = renumber(
                    items[1], "collection" if str(items[0]) == "collect" else "link"
                )
                items = [items[0], items[1]] + [entry(item) for item in items[2:]]
            else:
                return region
            attrs = {str(key): value for key, value in region.attrs.items()}
            attrs["mk.payload"] = items
            return ir.RegionStmt(
                region.op,
                region.args,
                region.body_params,
                attrs,
                region.body,
                region.result_vars,
                region.loc,
            )

        return func.with_body(tvm_ffi.structural_map(func.body, (ir.RegionStmt, event)))

    return [canonical(func) for func in funcs]
