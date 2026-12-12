"""The numerical check of Tasks that declare a reference:
``mk.task(name, item, ref=f, tol=(rtol, atol))``.

``f(item, taken, scalars)`` sees one Tile occurrence. ``taken[x]`` lists, for each storage object
``x`` the occurrence's takes named (a buffer, a kernel argument, the storage of a TMEM region), the
values one take received, in the occurrence's order. ``f`` returns ``{x: [values, ...]}``: for each
object the occurrence's gives write (W or ADD), the values each give releases, in order. An object
given back unchanged may be left out; ``{x: None}`` leaves ``x`` unchecked (scratch), a None in the
list one give.

A take's values are a ``Box``: the bounding box of its regions, ``origin`` its lower corner in the
object's coordinates (a leading CTA axis with ``ctas=``; a TensorMap's axes outermost first);
``absolute(box)`` places it in the object's coordinates. Bytes outside the regions read NaN (0 for
integers). TMEM cells read as float32. An expected value has the give's box shape or covers it in
the object's coordinates; with a smaller element type (fp16 packed in TMEM cells) the given bytes
are read as that type.

The engine reads a take's bytes when it completes and a give's bytes when its holding has certainly
ended (``numsim-core/src/numerics.rs``). The values are those the program computed only when the
separation check is clean.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np


class _Incomplete(Exception):
    pass


class Box(np.ndarray):
    """Values in a bounding box; ``origin``: its lower corner (None on arrays computed from it)."""

    origin: tuple[int, ...] | None

    def __new__(cls, values: np.ndarray, origin: tuple[int, ...]) -> Box:
        box = np.asarray(values).view(cls)
        box.origin = origin
        return box

    def __array_finalize__(self, obj: Any) -> None:
        self.origin = None


def absolute(box: Box, shape: tuple[int, ...] | None = None) -> np.ndarray:
    """``box`` in its object's coordinates (``shape``, default the box's upper corner); the rest NaN
    or 0."""
    if box.origin is None:
        raise ValueError("absolute() takes a value as the reference received it")
    upper = tuple(o + n for o, n in zip(box.origin, box.shape))
    out = np.zeros(shape or upper, dtype=box.dtype)
    if _floating(box.dtype):
        out[...] = np.nan
    out[tuple(slice(o, u) for o, u in zip(box.origin, upper))] = np.asarray(box)
    return out


# ---- block-scaled formats: decoders for references ----

_E2M1 = np.array(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32
)


def fp4_e2m1(packed: Any) -> np.ndarray:
    """Two e2m1 values a byte, the low nibble first: the last axis doubles."""
    p = np.asarray(packed, dtype=np.uint8)
    return _E2M1[np.stack([p & 0xF, p >> 4], axis=-1).reshape(*p.shape[:-1], p.shape[-1] * 2)]


def ue4m3(raw: Any) -> np.ndarray:
    """Unsigned e4m3 scale factors (NVFP4)."""
    import ml_dtypes

    return np.asarray(raw, dtype=np.uint8).view(ml_dtypes.float8_e4m3fn).astype(np.float32)


def ue8m0(raw: Any) -> np.ndarray:
    """Power-of-two scale factors (MX formats): 2^(x - 127); 0xFF is NaN."""
    e = np.asarray(raw, dtype=np.uint8).astype(np.int32)
    return np.where(e == 255, np.nan, np.exp2(e - 127.0)).astype(np.float32)


def scale_factor_atoms(raw: Any, rows: int) -> np.ndarray:
    """Scale factors in the 128x4 tiled layout (cuBLAS, CUTLASS): 512-byte atoms of 128 rows by 4 K
    blocks, row r and block k at (r % 32) * 16 + (r // 32) * 4 + k; atoms follow along K, then along
    rows. ``raw`` holds ``rows`` rows of atoms; returns (rows, K blocks), still encoded."""
    b = np.asarray(raw, dtype=np.uint8).reshape(-1)
    atoms = b.reshape(rows // 128, -1, 32, 4, 4)  # row atom, K atom, r % 32, r // 32, k % 4
    return atoms.transpose(0, 3, 2, 1, 4).reshape(rows, -1)


def _dtype(text: str) -> np.dtype[Any]:
    if text == "column":
        return np.dtype(np.float32)
    try:
        return np.dtype(text)
    except TypeError:
        import ml_dtypes

        if not hasattr(ml_dtypes, text):
            raise _Incomplete(f"no NumPy dtype for {text}") from None
        return np.dtype(getattr(ml_dtypes, text))


def _floating(dtype: np.dtype[Any]) -> bool:
    return dtype.kind == "f" or "float" in dtype.name


def storage(value: Any) -> Any:
    """The object a permission (or a reference's key) names: a buffer, an argument, a TMEM region's
    storage."""
    from tirx_harness.megaverify.permission import Shared

    if isinstance(value, Shared):
        value = value.value
    if isinstance(value, tuple) and value:
        return value[0]
    name = type(value).__name__
    if name == "KTileView":
        return value.tile.buf
    if name == "KTile":
        return value.buf
    if name in ("TensorRegion", "BufferRegion", "TensorLoad", "BufferLoad"):
        return value.source if hasattr(value, "source") else value.buffer
    return value


def _same(a: Any, b: Any) -> bool:
    if a is b:
        return True
    same_as = getattr(a, "same_as", None)
    try:
        return bool(same_as(b)) if same_as is not None else False
    except TypeError:
        return False


class Values:
    """Values by storage object, looked up by identity."""

    def __init__(self) -> None:
        self._items: list[tuple[Any, list[Any]]] = []

    def entry(self, key: Any) -> list[Any]:
        key = storage(key)
        for k, values in self._items:
            if _same(k, key):
                return values
        self._items.append((key, []))
        return self._items[-1][1]

    def __getitem__(self, key: Any) -> list[Any]:
        key = storage(key)
        for k, values in self._items:
            if _same(k, key):
                return values
        raise KeyError(f"the Task took nothing from {key!r}")

    def get(self, key: Any, default: list[Any]) -> list[Any]:
        key = storage(key)
        return next((values for k, values in self._items if _same(k, key)), default)

    def __contains__(self, key: Any) -> bool:
        key = storage(key)
        return any(_same(k, key) for k, _ in self._items)

    def items(self) -> list[tuple[Any, list[Any]]]:
        return list(self._items)


def _owned_storage(owns: Any) -> list[Any] | None:
    """The storage of each permission a marker emits, in order; None if not one per ``owns=``
    entry."""
    from tirx_harness.megaverify.permission import Collection, Each

    values = owns if isinstance(owns, tuple) else (owns,)
    if any(isinstance(value, Each) for value in values):
        return None
    return [None if isinstance(value, Collection) else storage(value) for value in values]


def _image(
    records: list[dict[str, Any]], dtype: np.dtype[Any]
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    for r in records:
        if r["itemsize"] != dtype.itemsize:
            raise _Incomplete(f"{r['itemsize']}-byte elements read as {dtype}")
    boxes = [box for r in records for box in r["boxes"]]
    if len({len(lower) for lower, _ in boxes}) != 1:
        raise _Incomplete("its regions have different ranks")
    data = [np.frombuffer(r["data"], dtype=dtype) for r in records]
    if len(boxes) == 1:
        lower, extent = boxes[0]
        return data[0].reshape(extent).copy(), np.ones(extent, dtype=bool), tuple(lower)
    # Boxes that tile one box along the first axis (a warp's rows each): stacked in that order.
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][0])
    if all(
        boxes[a][0][1:] == boxes[b][0][1:]
        and boxes[a][1][1:] == boxes[b][1][1:]
        and boxes[a][0][0] + boxes[a][1][0] == boxes[b][0][0]
        for a, b in itertools.pairwise(order)
    ):
        flat = np.concatenate(data)
        sizes = [int(np.prod(e)) for _, e in boxes]
        starts = np.cumsum([0, *sizes])
        parts = [flat[starts[i] : starts[i + 1]].reshape(boxes[i][1]) for i in order]
        values = np.concatenate(parts, axis=0)
        return values, np.ones(values.shape, dtype=bool), tuple(boxes[order[0]][0])
    lowers = np.array([lower for lower, _ in boxes], dtype=np.int64)
    extents = np.array([extent for _, extent in boxes], dtype=np.int64)
    lo = lowers.min(axis=0)
    shape = tuple(int(n) for n in (lowers + extents).max(axis=0) - lo)
    data = np.concatenate(data)
    origin = tuple(int(n) for n in lo)
    values = np.zeros(shape, dtype=dtype)
    if _floating(dtype):
        values[...] = np.nan
    mask = np.zeros(shape, dtype=bool)
    if len(boxes) <= 64:
        at = 0
        for lower, extent in boxes:
            where = tuple(slice(int(a - b), int(a - b + e)) for a, b, e in zip(lower, lo, extent))
            size = int(np.prod(extent))
            values[where] = data[at : at + size].reshape(extent)
            mask[where] = True
            at += size
        return values, mask, origin
    sizes = extents.prod(axis=1)
    starts = np.cumsum(sizes) - sizes
    # Boxes of one extent are placed together: every element's flat index in the image and in
    # ``data``.
    kinds, inverse = np.unique(extents, axis=0, return_inverse=True)
    for kind, extent in enumerate(kinds):
        rows = np.flatnonzero(inverse.reshape(-1) == kind)
        grid = np.indices(tuple(int(n) for n in extent)).reshape(len(extent), -1)
        points = (lowers[rows] - lo)[:, :, None] + grid[None]
        flat = np.ravel_multi_index(
            tuple(np.moveaxis(points, 1, 0).reshape(len(extent), -1)), shape
        )
        source = (starts[rows][:, None] + np.arange(grid.shape[1])[None]).reshape(-1)
        values.reshape(-1)[flat] = data[source]
        mask.reshape(-1)[flat] = True
    return values, mask, origin


def _values(program: dict[str, Any], trace: dict[str, Any], records: list[dict[str, Any]]):
    """(taken, given, names): a Box, or (values, mask, origin) for a give, or the reason it was not
    read."""
    events: dict[tuple[bool, bool, int, int], list[dict[str, Any]]] = {}
    for r in records:
        events.setdefault((r["give"], r.get("held", False), r["link"], r["count"]), []).append(r)
    order = sorted(events, key=lambda key: (min(r["ordinal"] for r in events[key]), key[2], key[1]))
    taken, given, names = Values(), Values(), Values()
    # Gives: (ordinal, object, origin, mask); held takes: (ordinal, object, value).
    gives: list[tuple[int, Any, tuple[int, ...], np.ndarray]] = []
    held: list[tuple[int, Any, Any]] = []
    for key in order:
        give, keep, link, _ = key
        ordinal = min(r["ordinal"] for r in events[key])
        site = program["markers"][link]["link"]["site"]
        owned = _owned_storage(trace["link_events"][site]["owns"])
        if owned is None:
            raise _Incomplete("a take or give with each() names no storage per permission")
        by_object: list[tuple[Any, list[dict[str, Any]]]] = []
        for r in events[key]:
            obj = owned[r["index"]]
            if obj is None:
                continue
            for k, rs in by_object:
                if _same(k, obj):
                    rs.append(r)
                    break
            else:
                by_object.append((obj, [r]))
        for obj, rs in by_object:
            decl = program["permissions"][rs[0]["perm"]]
            name = names.entry(obj)
            if not name:
                name.append(decl["buffer"])
            unread = [r["unread"] for r in rs if "unread" in r]
            if unread:
                value: Any = unread[0]
            else:
                value = _image(rs, _dtype(rs[0].get("dtype") or decl["dtype"]))
                if not give and not keep:
                    value = Box(value[0], value[2])
            if keep:
                held.append((ordinal, obj, value))
            elif give:
                given.entry(obj).append(value)
                if not isinstance(value, str):
                    gives.append((ordinal, obj, value[2], value[1]))
            else:
                taken.entry(obj).append(value)
    # W bytes the occurrence took and did not give back are released when its holding ends: its last
    # outputs.
    for ordinal, obj, (values, mask, lower) in (
        (o, k, v) for o, k, v in held if not isinstance(v, str)
    ):
        covered = np.zeros(mask.shape, dtype=bool)
        for o, k, origin, given_mask in gives:
            if o <= ordinal or not _same(k, obj) or len(origin) != len(lower):
                continue
            lo = [max(a, b) for a, b in zip(lower, origin)]
            hi = [
                min(a + n, b + m) for a, n, b, m in zip(lower, mask.shape, origin, given_mask.shape)
            ]
            if all(a < b for a, b in zip(lo, hi)):
                mine = tuple(slice(a - b, c - b) for a, c, b in zip(lo, hi, lower))
                theirs = tuple(slice(a - b, c - b) for a, c, b in zip(lo, hi, origin))
                covered[mine] |= given_mask[theirs]
        if (mask & ~covered).any():
            given.entry(obj).append((values, mask & ~covered, lower))
    return taken, given, names


def _unchanged(got: Any, taken: list[Any], index: int) -> bool:
    """``got`` equals a value the Task took (the index-th take first: a ring returns its stages in
    order)."""
    if isinstance(got, str):
        return False
    values, mask, origin = got
    order = taken[index:] + taken[:index]
    return any(
        not isinstance(t, str)
        and t.shape == values.shape
        and t.origin == origin
        and np.array_equal(np.asarray(t)[mask].view(np.uint8), values[mask].view(np.uint8))
        for t in order
    )


def _expected(want: Any, got: np.ndarray, mask: np.ndarray, origin: tuple[int, ...]):
    """(given values, mask, expected values) in one shape and type, or the reason they do not
    match."""
    want = np.asarray(want)
    if (
        want.dtype.itemsize < got.dtype.itemsize
        and got.dtype.itemsize % want.dtype.itemsize == 0
        and got.ndim
    ):
        ratio = got.dtype.itemsize // want.dtype.itemsize
        got = np.ascontiguousarray(got).view(want.dtype)
        mask = np.repeat(mask, ratio, axis=-1)
        origin = (*origin[:-1], origin[-1] * ratio)
    if want.shape != got.shape:
        covers = want.ndim == got.ndim and all(
            w >= o + n for w, o, n in zip(want.shape, origin, got.shape)
        )
        if not covers:
            return (
                f"the reference's values have shape {want.shape}, the give {got.shape} at {origin}"
            )
        want = want[tuple(slice(o, o + n) for o, n in zip(origin, got.shape))]
    return got, mask, want


def _compare(
    given: Values, taken: Values, expected: Any, tol: tuple[float, float], names: Values
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    incomplete: list[str] = []
    if not isinstance(expected, dict):
        return [f"the reference returned {type(expected).__name__}, not a dict"], []
    pairs = [(storage(k), v) for k, v in expected.items()]
    rtol, atol = tol
    for obj, actual in given.items():
        name = names[obj][0]
        match = [v for k, v in pairs if _same(k, obj)]
        if not match:
            before = taken.get(obj, [])
            if not all(_unchanged(got, before, index) for index, got in enumerate(actual)):
                errors.append(
                    f"the Task changes {name}, but the reference gives no value for it "
                    "(None skips it)"
                )
            continue
        values = match[0]
        if values is None:
            continue
        if not isinstance(values, (list, tuple)):
            errors.append(
                f"{name}: the reference gives {type(values).__name__}, "
                "not a list of the gives' values"
            )
            continue
        if len(values) != len(actual):
            errors.append(
                f"{name}: the Task gives it {len(actual)} times, "
                f"the reference has {len(values)} values"
            )
            continue
        for index, (want, got) in enumerate(zip(values, actual)):
            if isinstance(got, str):
                incomplete.append(f"{name} give {index}: not read ({got})")
                continue
            if want is None:
                continue
            matched = _expected(want, *got)
            if isinstance(matched, str):
                errors.append(f"{name} give {index}: {matched}")
                continue
            got, mask, want = matched
            bad = np.zeros(mask.shape, dtype=bool)
            a, b = got[mask], np.asarray(want)[mask]
            if _floating(got.dtype):
                bad[mask] = ~np.isclose(
                    a.astype(np.float64), b.astype(np.float64), rtol=rtol, atol=atol, equal_nan=True
                )
            else:
                bad[mask] = a != b
            if bad.any():
                first = tuple(int(i) for i in np.argwhere(bad)[0])
                errors.append(
                    f"{name} give {index}: {int(bad.sum())} of {int(mask.sum())} elements differ; "
                    f"first at {first}: "
                    f"{got[first]!r}, expected {want[first]!r}"
                )
    for k, _ in pairs:
        if k not in given:
            errors.append(
                f"the reference gives values for {getattr(k, 'name', k)!r}, "
                "which the Task does not give"
            )
    return errors, incomplete


def evaluate(
    document: dict[str, Any],
    records: list[dict[str, Any]],
    scalars: list[dict[str, Any]],
    clean: bool,
) -> dict[str, Any] | None:
    """None when no Task declares a reference."""
    from tirx_harness.megaverify.api import REFERENCES

    programs = document["kernels"]
    if not any((m.get("task") or {}).get("reference") for p in programs for m in p["markers"]):
        return None
    if not clean:
        return {
            "status": "incomplete",
            "checked": 0,
            "errors": [],
            "incomplete": ["the separation check is not clean, so the values are not determined"],
        }
    # An occurrence is (CTA, Task name, item), whichever mk.task sites enter it.
    occurrences: dict[tuple[int, int, str, tuple[int, ...]], list[dict[str, Any]]] = {}
    for r in records:
        name = programs[r["kernel"]]["markers"][r["task"]]["task"]["name"]
        occurrences.setdefault((r["kernel"], r["cta"], name, tuple(r["item"])), []).append(r)
    checked, errors, incomplete = 0, [], []
    for (kernel, cta, name, item), rs in sorted(occurrences.items(), key=lambda kv: kv[0]):
        label = f"Task {name} item {item} in CTA {cta}"
        entries = [
            REFERENCES.get(int(programs[kernel]["markers"][m]["task"]["reference"][1:]))
            for m in sorted({r["task"] for r in rs})
        ]
        if any(e is None for e in entries):
            incomplete.append(f"{label}: its reference is not in this process")
            continue
        if len({id(e["ref"]) for e in entries}) != 1:
            incomplete.append(f"{label}: its mk.task sites declare different references")
            continue
        entry = entries[0]
        try:
            taken, given, names = _values(programs[kernel], entry["trace"], rs)
        except _Incomplete as error:
            incomplete.append(f"{label}: {error}")
            continue
        declared = entry["item"]
        value = item if isinstance(declared, tuple) else (None if declared is None else item[0])
        try:
            with np.errstate(all="ignore"):
                expected = entry["ref"](value, taken, scalars[kernel])
        except Exception as error:
            unread = [x for _, xs in taken.items() for x in xs if isinstance(x, str)]
            (incomplete if unread else errors).append(
                f"{label}: the reference raised {type(error).__name__}: {error}"
                + (f" (unread inputs: {unread[0]})" if unread else "")
            )
            continue
        bad, partial = _compare(given, taken, expected, entry["tol"], names)
        errors.extend(f"{label}: {e}" for e in bad)
        incomplete.extend(f"{label}: {e}" for e in partial)
        checked += not bad and not partial
    status = (
        "error"
        if errors
        else "incomplete"
        if incomplete
        else "checked"
        if checked
        else "incomplete"
    )
    if status == "incomplete" and not incomplete:
        incomplete.append("no Task with a reference ran")
    return {"status": status, "checked": checked, "errors": errors, "incomplete": incomplete}
