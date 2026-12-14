import contextlib
import contextvars
import itertools
import math
from collections.abc import Callable
from typing import Any, Literal

import tirx_kernels.tirx_lite as txl
from tirx_harness.megaverify import _marker
from tirx_kernels.tirx_lite.entry import current as _current_session

_ACTIVE_TASK = contextvars.ContextVar("mk_task", default=None)
_LINK_IDS = itertools.count()
# A Task's reference, by the number its marker names ("#<number>"); like link ids, numbered
# process-wide.
REFERENCES = {}
_REFERENCE_IDS = itertools.count()


class Link:
    """A link between tasks, returned by ``mk.link``."""

    def __init__(self, contract=None, domain=None):
        from tirx_harness.megaverify.contracts import LINK_CONTRACTS

        if contract is None:
            if domain is not None:
                raise ValueError("the launch link has no device synchronization domain")
            self.contract = None
            self.domain = "grid"
            self.id = next(_LINK_IDS)
            return
        if type(contract) not in LINK_CONTRACTS:
            raise ValueError(
                "a link contract must be one of the contracts exported by mk.contracts"
            )
        self.contract = contract
        self.domain = contract._domain if domain is None else domain
        if self.domain not in ("warp", "cta", "cluster", "grid"):
            raise ValueError("link domain must be warp, cta, cluster, or grid")
        self.id = next(_LINK_IDS)


def link(
    contract: type | None = None, *args: Any, domain: str | None = None, **kwargs: Any
) -> Link:
    """Create a link between tasks, synchronized by ``contract``."""
    from tirx_harness.megaverify.contracts import LINK_CONTRACTS

    if contract is None:
        if args or kwargs:
            raise TypeError("the launch link accepts no contract arguments")
        return Link(domain=domain)
    if contract not in LINK_CONTRACTS:
        raise ValueError("the first link argument must be a class exported by mk.contracts")
    built = contract(*args, **kwargs)
    if hasattr(built, "_declare"):
        built._declare()
    return Link(built, domain=domain)


def _scope():
    scope = _ACTIVE_TASK.get()
    if scope is None:
        raise ValueError("mk.init/give/take must be inside mk.task")
    return scope


def _launch_scope():
    if _ACTIVE_TASK.get() is not None:
        raise ValueError("a launch give (completion='init') is written outside every mk.task")
    session = _current_session(required=True)
    trace = getattr(session, "_mk_trace", None)
    if trace is None:
        trace = session._mk_trace = {"tasks": [], "link_events": []}
    return trace, None


def _reference_key(ref):
    if ref is None:
        return None
    if not callable(ref):
        raise TypeError("task ref must be a callable or None")
    return next(_REFERENCE_IDS)


def _tolerance(tol):
    if not isinstance(tol, tuple) or len(tol) != 2:
        raise TypeError("task tol must be a (rtol, atol) tuple")
    rtol, atol = tol
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in tol):
        raise TypeError("task rtol and atol must be real numbers")
    rtol, atol = float(rtol), float(atol)
    if not math.isfinite(rtol) or not math.isfinite(atol) or rtol < 0 or atol < 0:
        raise ValueError("task rtol and atol must be finite and non-negative")
    return rtol, atol


@contextlib.contextmanager
def task(
    name: str,
    item: Any = None,
    *,
    ref: Callable | None = None,
    tol: tuple[float, float] = (0.0, 0.0),
    scope: Literal["cta", "cluster"] = "cta",
):
    """Declare one piece of work, run by the threads of a CTA or a cluster."""
    if scope not in ("cta", "cluster"):
        raise ValueError("task scope must be 'cta' or 'cluster'")
    if _ACTIVE_TASK.get() is not None:
        raise ValueError("mk.task scopes do not nest")
    session = _current_session(required=True)
    trace = getattr(session, "_mk_trace", None)
    if trace is None:
        trace = session._mk_trace = {"tasks": [], "link_events": []}
    task_id = len(trace["tasks"])
    number = _reference_key(ref)
    tol = _tolerance(tol)
    reference_key = "" if number is None else f"#{number}"
    if number is not None:
        REFERENCES[number] = {"ref": ref, "tol": tol, "name": name, "item": item, "trace": trace}
    trace["tasks"].append(
        dict(name=name, item=item, ref=ref, reference_key=reference_key, tol=tol, scope=scope)
    )
    token = _ACTIVE_TASK.set((trace, task_id))
    try:
        with _marker.task(name, item, reference=reference_key, tol=tol, scope=scope):
            yield
    finally:
        _ACTIVE_TASK.reset(token)


@contextlib.contextmanager
def _link_event(kind, link, id, at, owns, **extra):
    if not isinstance(link, Link):
        raise ValueError("the first argument is a mk.link")
    if isinstance(id, (tuple, list)):
        raise ValueError("a link round id is one integer expression, not a tuple")
    trace, task_id = (
        _launch_scope() if extra.get("completion") in ("init", "available") else _scope()
    )
    site = len(trace["link_events"])
    trace["link_events"].append(
        dict(
            kind=kind,
            link=link,
            id=id,
            at=at,
            owns=owns,
            task=task_id,
            **extra,
        )
    )
    if link.contract is None:
        if kind == "init":
            raise ValueError("the launch link is taken or given, never initialized")
        if at is not None:
            raise ValueError("the launch link has no physical at= position")
        physical = None
        contract_name = "Launch"
        resources = ()
        launch = ""
    else:
        physical = link.contract._marker_position(kind, id, at)
        contract_name = getattr(link.contract, "_summary_name", type(link.contract).__name__)
        resources = getattr(link.contract, "_marker_resources", ())
        launch = getattr(link.contract, "_marker_launch", "")
        # Each trailing value is a checked operand, not part of the (word,
        # target) handoff identity.
        if extra.get("weight") is not None:
            physical = (*physical, extra["weight"])
        if extra.get("old") is not None:
            physical = (*physical, extra["old"])
        if extra.get("pred") is not None:
            physical = (*physical, extra["pred"])
    with _marker.link_event(
        kind,
        link.id,
        id,
        physical,
        site,
        owns,
        contract_name,
        link.domain,
        extra.get("completion", "thread"),
        resources,
        launch,
    ):
        yield


def _collect(c, owns):
    from tirx_harness.megaverify.permission import Collection

    if not isinstance(c, Collection):
        raise TypeError("collect's first argument is a mk.permission.collection()")
    values = owns if isinstance(owns, tuple) else (owns,)
    if not values:
        raise ValueError("collect names at least one piece")
    if any(isinstance(value, Collection) for value in values):
        raise ValueError("a collection collects pieces, not another collection")
    trace, task_id = _scope()
    site = len(trace["link_events"])
    trace["link_events"].append(
        dict(kind="collect", link=None, id=0, at=None, owns=owns, task=task_id)
    )
    with _marker.link_event(
        "collect", c.id, 0, None, site, owns, "Collection", "cta", "thread", ()
    ):
        pass


def launch_available(*owns):
    """Declare global bytes that no grid which may overlap this launch writes
    (tools/docs/megaverify/checker-design.md §3.17).

    On a launch with ``programmatic_stream_serialization``, a thread may access global memory before
    its ``griddepcontrol.wait`` only to read these bytes; no thread of the launch writes them.
    Written in the kernel prologue by every thread; it grants no task permission.
    """
    from tirx_harness.megaverify.permission import Kind, Shared

    if not owns or any(not isinstance(value, Shared) or value.kind is not Kind.R for value in owns):
        raise ValueError("mk.launch_available declares one or more R permissions")
    with _link_event("give", Link(), 0, None, owns, completion="available"):
        pass


def init(b, *, at=None):
    _scope()
    if not isinstance(b, Link) or b.contract is None:
        raise ValueError("mk.init requires a link with a device contract")
    with _link_event("init", b, -1, at, ()):
        out = b.contract.init(at=at)
    return out


def _no_lamport_permission(b, owns):
    from tirx_harness.megaverify.contracts import Lamport

    if isinstance(b, Link) and type(b.contract) is Lamport and owns != ():
        raise ValueError("a Lamport give or take hands over no permission: owns=()")


def take(b: Link, id: Any, *, owns: Any, at: Any = None) -> None:
    """Take the permissions ``owns`` where the source waits."""
    _scope()
    from tirx_harness.megaverify.contracts import Counter

    _no_lamport_permission(b, owns)
    sense = type(b.contract) is Counter and b.contract.sense
    # A sense take compares with the value its contract kept from the thread's last give; the marker
    # carries it for the checker's cross-check.
    old = b.contract._old if sense else None
    with _link_event("take", b, id, at, owns, old=old):
        if b.contract is not None:
            b.contract._take(id, at=at)


def arm(b, id, *, tx, at=None):
    """The source's standalone ``mbarrier.expect_tx``, on the same link and
    generation as the later arrival and target-completed payload gives. It
    transfers no permission and supplies no memory-ordering edge.
    """
    from tirx_harness.megaverify.contracts import Mbarrier

    if not isinstance(b, Link) or type(b.contract) is not Mbarrier:
        raise ValueError("mk.arm requires an Mbarrier link")
    if tx is None or isinstance(tx, bool) or (isinstance(tx, int) and not 0 <= tx <= 0xFFFFFFFF):
        raise ValueError("mk.arm requires a uint32 transaction byte count")
    _scope()
    with _link_event("give", b, id, at, (), completion="target"):
        b.contract.arm(id, at=at, tx=tx)


def give(
    b: Link,
    id: Any,
    *,
    owns: Any,
    at: Any = None,
    completion: Literal["thread", "target", "tcgen05", "cp_async", "init"] = "thread",
    tx: int | None = None,
    weight: int | None = None,
    arrival_count: int | None = None,
    flip: Any = None,
    pred: Any = None,
) -> Any:
    """Give the permissions ``owns`` where the source signals."""
    # completion="init", written in the kernel prologue after the barrier's init, emits no
    # instruction: the barrier's initial state already completes the phase that handoff ``id``
    # names, so a ring's first cycle takes ``owns`` from it, with their stated kind (default W). On
    # the launch link it declares only initial R shares and supplies no happens-before edge: a later
    # writer must recover every reader's share through real synchronization.
    #
    # An additive Counter give returns ``old + delta == target``, whether it is the last arrival
    # for that target; that result does not replace a take's acquire. ``weight`` is the positive,
    # non-wrapping increment of the actual release RMW, not a count of payload elements. A
    # sense-reversing Counter give takes ``flip=`` (the round's one flipper) and returns nothing:
    # the contract keeps the value its add read for the round's take.
    #
    # ``arrival_count`` affects only the actual decrement; it does not add participating threads
    # or order their accesses. ``pred``: only the lanes whose ``pred`` holds give and release; the
    # arrive, commit or arming arrive is the source's predicated instruction.
    if not isinstance(b, Link):
        raise ValueError("the first argument is a mk.link")
    from tirx_harness.megaverify.contracts import Counter, Mbarrier

    if arrival_count is not None:
        armed = (
            completion == "target" and type(b.contract) is Mbarrier and b.contract.remote is None
        )
        if (
            type(b.contract) is not Mbarrier
            or (completion != "thread" and not armed)
            or tx is not None
        ):
            raise ValueError(
                "arrival_count= applies only to a thread-completed Mbarrier give, or a local "
                "target give armed by mk.arm, without tx"
            )
        Mbarrier._validate_give_arrival_count(arrival_count)
    if weight is not None and (
        type(b.contract) is not Counter
        or b.contract.publication is not None
        or b.contract.sense
        or completion != "thread"
    ):
        raise ValueError("weight= applies only to an additive thread-completed Counter give")
    if (flip is not None) != (
        type(b.contract) is Counter and b.contract.sense and completion == "thread"
    ):
        raise ValueError("flip= is required by, and only by, a sense-reversing Counter give")
    if pred is not None and (
        type(b.contract) is not Mbarrier
        or arrival_count is not None
        or not (completion in ("thread", "tcgen05") or (completion == "target" and tx is not None))
    ):
        raise ValueError(
            "pred= applies only to a thread-, TCGen- or armed target-completed Mbarrier give "
            "without "
            "arrival_count"
        )
    if pred is not None and getattr(pred, "ty", None) is None and not isinstance(pred, bool):
        # A comparison still in its operator form (`lane == 0`) becomes the boolean expression it
        # names.
        pred = txl.cast(pred, "bool")
    if completion == "init":
        if b.contract is None:
            from tirx_harness.megaverify.permission import Kind, Shared

            values = owns if isinstance(owns, tuple) else (owns,)
            if not values or any(
                not isinstance(value, Shared) or value.kind is not Kind.R for value in values
            ):
                raise ValueError(
                    "a launcher init give requires one or more explicit R permissions; "
                    "other initial gives name a contracted link"
                )
            if tx is not None:
                raise ValueError("a launcher init give has no target transaction")
        with _link_event("give", b, id, at, owns, completion=completion):
            if b.contract is not None:
                b.contract._give(id, at=at, completion=completion)
        return None
    _scope()
    _no_lamport_permission(b, owns)
    if b.contract is None:
        if completion != "thread":
            raise ValueError("a launcher give has thread completion")
        with _link_event("give", b, id, at, owns, completion=completion):
            pass
        return None
    if tx is not None and completion != "target":
        raise ValueError("tx= arms a target-completed give")
    with _link_event(
        "give",
        b,
        id,
        at,
        owns,
        completion=completion,
        weight=weight,
        pred=None if pred is None else txl.cast(pred, "int32"),
    ):
        options = {}
        if weight is not None:
            options["weight"] = weight
        if arrival_count is not None:
            options["arrival_count"] = arrival_count
        if flip is not None:
            options["flip"] = flip
        if pred is not None:
            options["pred"] = pred
        out = b.contract._give(id, at=at, completion=completion, tx=tx, **options)
    return out
