"""TMEM accepts ``(storage, col_lo, col_hi)`` for all 128 rows, or
``(storage, row_lo, row_hi, col_lo, col_hi)`` for a rectangle. All bounds
are half-open and describe the physical TMEM rows and columns.
"""

import itertools
from dataclasses import dataclass
from enum import Enum


class Kind(Enum):
    W = "W"
    R = "R"
    ADD = "ADD"
    APPEND = "APPEND"


@dataclass(frozen=True)
class Shared:
    value: object
    kind: Kind
    ctas: tuple | None = None


@dataclass(frozen=True)
class _TensorMapImage:
    descriptor_ptr: object
    ranges: tuple


def tensor_map(descriptor_ptr, *ranges):
    """Name backing coordinates of an actual TensorMap image in memory, in TMA
    coordinate order (innermost first). This view performs no descriptor acquire
    or synchronization.
    """
    from tvm_tirx.ir import Expr

    if not isinstance(descriptor_ptr, Expr):
        raise TypeError("tensor_map descriptor_ptr must be a TIR pointer expression")
    if not 1 <= len(ranges) <= 5:
        raise ValueError("tensor_map requires 1..5 half-open coordinate ranges")
    for axis in ranges:
        if not isinstance(axis, tuple) or len(axis) != 2:
            raise TypeError("tensor_map ranges must be (lo, hi) tuples")
        lo, hi = axis
        if type(lo) is int and type(hi) is int and hi < lo:
            raise ValueError("tensor_map range end must not precede its start")
    return _TensorMapImage(descriptor_ptr, tuple(ranges))


_COLLECTION_IDS = itertools.count(1)


class Collection:
    __slots__ = ("id",)

    def __init__(self):
        self.id = next(_COLLECTION_IDS)

    def __repr__(self):
        return f"Collection({self.id})"


def collection():
    """A permission collection of the CTA (checker-design §1.7).

    ``owns=c`` names every piece whose collect happens before the use (same
    warp, or ordered by synchronization). It is checker state only: it moves no
    permission.
    """
    return Collection()


@dataclass(frozen=True)
class Each:
    extents: tuple
    fn: object


def each(count, fn):
    """The pieces ``fn(i)`` for ``i`` in ``range(count)``, in that order (a tuple ``count``: first
    axis outermost), named in one ``owns=`` entry.

    ``fn`` builds its pieces once, from TIR index variables, so a piece's bounds are expressions of
    the indices and of runtime values, without Python branches on the indices. The checker evaluates
    the pieces once per index, exactly as the unrolled tuple would name them.
    """
    extents = count if isinstance(count, tuple) else (count,)
    if not extents or any(type(n) is not int or n <= 0 for n in extents):
        raise ValueError("each() counts are static positive ints")
    return Each(extents, fn)


def collect(c, owns):
    """Record ``owns``, spelled as for ``owns=``, in ``c`` at this lane; inside a Tile, no
    instruction."""
    from tirx_harness.megaverify import api

    api._collect(c, owns)


def _wrap(kind):
    def wrap(value, *, ctas=None):
        if isinstance(value, Collection):
            raise TypeError("a collection is named directly by owns=, not wrapped in a permission")
        if isinstance(value, _TensorMapImage):
            if kind not in (Kind.R, Kind.W):
                raise ValueError("tensor_map image views support only R and W")
            if ctas is not None:
                raise ValueError("tensor_map image views cannot specify ctas")
        if ctas is not None:
            if not isinstance(ctas, tuple) or len(ctas) != 2:
                raise TypeError("ctas= must be a (first, end) half-open range")
        return Shared(value, kind, ctas)

    return wrap


W = _wrap(Kind.W)
R = _wrap(Kind.R)
ADD = _wrap(Kind.ADD)
APPEND = _wrap(Kind.APPEND)
