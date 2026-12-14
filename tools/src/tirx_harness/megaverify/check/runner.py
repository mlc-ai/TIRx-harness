from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Literal

from tirx_harness.megaverify.check.error import CheckError


@dataclass(frozen=True)
class MkCheckReport:
    """The result of :func:`check`."""

    payload: dict[str, Any]

    @property
    def verdict(self) -> str:
        """``clean``, ``incomplete`` or ``error``."""
        return str(self.payload.get("verdict", "error"))

    @property
    def errors(self) -> tuple[str, ...]:
        return tuple(str(item) for item in self.payload.get("errors", ()))

    @property
    def incomplete(self) -> tuple[str, ...]:
        return tuple(str(item) for item in self.payload.get("incomplete", ()))

    @property
    def warnings(self) -> tuple[str, ...]:
        """Accepted deviations, such as a missing tcgen05 fence; not findings."""
        return tuple(str(item) for item in self.payload.get("warnings", ()))

    @property
    def numerical(self) -> dict[str, Any] | None:
        """The numerical check, with its ``status``; ``None`` when no task declares a reference."""
        return self.payload.get("numerical")

    @property
    def findings(self) -> tuple[dict[str, Any], ...]:
        """The errors and incomplete items, each with the fields of the other checkers'
        findings: of kind ``separation`` from the check of tasks and links, of kind
        ``numerical`` from the reference functions."""
        numerical = self.numerical or {}
        lists = (
            ("error", "separation", self.errors),
            ("incomplete", "separation", self.incomplete),
            ("error", "numerical", numerical.get("errors", ())),
            ("incomplete", "numerical", numerical.get("incomplete", ())),
        )
        return tuple(
            {
                "id": _finding_id(kind, str(message)),
                "status": status,
                "kind": kind,
                "message": str(message),
                "details": {},
            }
            for status, kind, messages in lists
            for message in messages
        )

    def to_dict(self) -> dict[str, Any]:
        """The report as a JSON-safe dictionary."""
        import copy

        return copy.deepcopy(self.payload)

    def format(self) -> str:
        """The verdict, then each finding and each warning, one per line."""
        findings = self.findings
        lines = [f"megaverify {self.verdict.upper()} - {len(findings)} finding(s)"]
        lines.extend(f"  [{f['status'].upper()}] {f['kind']}: {f['message']}" for f in findings)
        lines.extend(f"  [WARNING] {warning}" for warning in self.warnings)
        if self.numerical is not None:
            lines.append(f"  numerical: {self.numerical.get('status')}")
        return "\n".join(lines)

    def print(self) -> None:
        """Print :meth:`format`."""
        print(self.format())

    def require_clean(self) -> MkCheckReport:
        """Raise ``CheckError`` unless the report has no finding."""
        findings = self.findings
        if not findings and self.verdict == "clean":
            return self
        details = [f"[{f['status']}] {f['kind']}: {f['message']}" for f in findings] or [
            f"verdict {self.verdict}"
        ]
        raise CheckError("mkcheck not clean:\n" + "\n".join(details))


def _finding_id(kind: str, message: str) -> str:
    """TIRx-harness's ``stable_finding_id("mkcheck", kind, message)``."""
    payload = json.dumps([message], sort_keys=True, separators=(",", ":"))
    return f"mkcheck:{kind}:{hashlib.sha256(payload.encode()).hexdigest()[:16]}"


def _source_kernels(source: Any) -> tuple[Any, ...]:
    from tvm_tirx.tirx import Function

    funcs = tuple(source) if isinstance(source, (list, tuple)) else (source,)
    if not funcs:
        raise ValueError("mkcheck cannot check an empty kernel sequence")
    for func in funcs:
        if not isinstance(func, Function):
            raise TypeError(f"mkcheck expects tvm_tirx.tirx.Function, got {type(func).__name__}")
    return funcs


def _execution_context(value: dict[str, int] | None) -> dict[str, int]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError("execution_context must be a dict or None")
    if not value:
        return {}
    if set(value) != {"nvshmem_rank", "nvshmem_npes"}:
        raise ValueError("execution_context requires exactly nvshmem_rank and nvshmem_npes")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in value.values()):
        raise TypeError("NVSHMEM rank and npes must be integers")
    rank, npes = value["nvshmem_rank"], value["nvshmem_npes"]
    if not 0 <= rank < npes <= 2**31 - 1:
        raise ValueError("NVSHMEM context requires 0 <= rank < npes <= INT32_MAX")
    return dict(value)


def _missing_execution_context(source: Any, context: dict[str, int]) -> bool:
    if context:
        return False
    import tvm_ffi

    from tvm_tirx.ir import Call

    required = False

    def visit(call):
        nonlocal required
        required |= getattr(call.op, "name", "") in {"tirx.nvshmem.my_pe", "tirx.nvshmem.n_pes"}
        required |= (
            getattr(call.op, "name", "") == "tirx.call_extern"
            and len(call.args) > 0
            and getattr(call.args[0], "value", None) == "nvshmem_ptr"
        )
        return call

    for func in _source_kernels(source):
        tvm_ffi.structural_map(func.body, (Call, visit))
    return required


def _workers(max_workers: int | Literal["auto"]) -> int:
    if max_workers == "auto":
        return os.cpu_count() or 1
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers <= 0:
        raise ValueError("mkcheck max_workers must be a positive integer or 'auto'")
    return max_workers


def _interp_module(
    launches: Any, context: dict[str, int]
) -> tuple[Any, list[dict[str, Any] | None], float] | str:
    from tirx_harness.megaverify.check import interp
    from tirx_harness.megaverify.check.concretize import concretize

    concrete = [concretize(kernel, inputs) for kernel, inputs in launches]
    concretized = time.perf_counter()
    funcs = [func for func, _ in concrete]
    if any(_missing_execution_context(func, context) for func in funcs):
        return (
            "NVSHMEM queries require explicit execution_context with nvshmem_rank and nvshmem_npes"
        )
    nvshmem = (context["nvshmem_rank"], context["nvshmem_npes"]) if context else None
    try:
        module = interp.load(funcs, nvshmem=nvshmem)
    except interp.LoweringUnsupported as error:
        return f"lowering: {error}"
    return module, [execution_inputs for _, execution_inputs in concrete], concretized


def _assumed(context: dict[str, int]) -> list[str]:
    if not context:
        return []
    return [
        f"NVSHMEM PE context: rank={context['nvshmem_rank']}, npes={context['nvshmem_npes']}; "
        "only read-only PE queries and same-rank pointer identity are modeled; "
        "external communication and peer "
        "synchronization are not proved"
    ]


def _report(expected: int, context: dict[str, int], **fields: Any) -> MkCheckReport:
    payload: dict[str, Any] = {
        "verdict": "incomplete",
        "errors": [],
        "incomplete": [],
        "warnings": [],
        "assumed": _assumed(context),
        "phases": [],
        "expected_phases": expected,
        "completed_phases": 0,
        "stats": {},
        "outputs": {},
        **fields,
    }
    if context:
        payload["execution_context"] = dict(context)
    return MkCheckReport(payload)


def _run(
    launches: list[tuple[Any, dict[str, Any] | None]],
    *,
    allocations: dict[str, Any] | None,
    capture: tuple[str, ...] | list[str],
    max_workers: int | Literal["auto"],
    native_loop_iteration_budget: int,
    num_sm: int | None,
    context: dict[str, int],
) -> MkCheckReport:
    import numpy as np

    from tirx_harness.megaverify.check import interp
    from tirx_harness.megaverify.check.interp.bind import canonical_name

    started = time.perf_counter()
    workers = _workers(max_workers)
    if num_sm is not None and (
        isinstance(num_sm, bool) or not isinstance(num_sm, int) or num_sm <= 0
    ):
        raise ValueError("mkcheck num_sm must be a positive integer or None")
    extras = {}
    for label, array in (allocations or {}).items():
        if not isinstance(label, str) or not label or not isinstance(array, np.ndarray):
            raise TypeError("each sequence allocation needs a nonempty label and a NumPy array")
        extras[f"__mk_pointer_target__:{label}"] = array
    built = _interp_module(launches, context)
    if isinstance(built, str):
        return _report(len(launches), context, incomplete=[built])
    module, launch_inputs, concretized = built
    lowered = time.perf_counter()
    # Launch i's names select its own parameters (`k<i>:<name>`); one array
    # given to several launches is one allocation.
    inputs = {
        f"k{index}:{name}": value
        for index, execution_inputs in enumerate(launch_inputs)
        for name, value in (execution_inputs or {}).items()
    }
    try:
        captured = {name: canonical_name(module, name) for name in capture}
    except interp.InputError as error:
        raise ValueError(f"unknown captured sequence buffers: {error}") from None
    try:
        raw = interp.check_module(
            module,
            inputs,
            workers=workers,
            loop_budget=native_loop_iteration_budget,
            outputs=sorted(set(captured.values())),
            num_sm=num_sm,
            extra=extras,
        )
    except interp.MissingBindingsError as error:
        return _report(len(launches), context, incomplete=[str(error)])
    executed = time.perf_counter()
    prefix = (lambda index: f"phase {index}: ") if len(launches) > 1 else (lambda index: "")
    phases, errors, incomplete, warnings, stats = [], [], [], [], {}
    for index, report in enumerate(raw["launches"]):
        phase = {
            "index": index,
            "name": module.kernels[report["kernel"]]["name"],
            "verdict": report["verdict"],
            "errors": list(report["errors"]),
            "incomplete": list(report["incomplete"]),
            "warnings": list(report["warnings"]),
            "stats": dict(report["counters"]),
        }
        phases.append(phase)
        for key, dest in (("errors", errors), ("incomplete", incomplete), ("warnings", warnings)):
            dest.extend(prefix(index) + entry for entry in phase[key])
        for key, count in phase["stats"].items():
            stats[key] = stats.get(key, 0) + count
        if phase["verdict"] != "clean":
            break
    if not phases:
        incomplete.append(f"the launch did not start: {raw['status']}")
    elif len(phases) != len(launches):
        incomplete.append(f"sequence stopped after {len(phases)} of {len(launches)} launches")
    verdict = (
        "error"
        if errors or any(p["verdict"] == "error" for p in phases)
        else (
            "clean"
            if len(phases) == len(launches) and all(p["verdict"] == "clean" for p in phases)
            else "incomplete"
        )
    )
    from tirx_harness.megaverify.check.numerical import evaluate

    scalars = [
        {
            name: value
            for name, value in (execution_inputs or {}).items()
            if not isinstance(value, np.ndarray)
        }
        for execution_inputs in launch_inputs
    ]
    numerical = evaluate(
        module.document, raw.get("numerics", []), scalars, clean=verdict == "clean"
    )
    outputs = {}
    bound = raw["bound"]
    for name, canonical in captured.items():
        data = raw["outputs"].get(canonical)
        b = bound.get(canonical)
        if data is None or b is None or b.dtype is None:
            continue
        value = np.frombuffer(data, dtype=b.dtype).reshape(b.shape)
        outputs[name] = {
            "dtype": b.dtype.str,
            "shape": list(b.shape),
            "data_hex": value.tobytes(order="C").hex(),
        }
    return _report(
        len(launches),
        context,
        verdict=verdict,
        errors=errors,
        incomplete=incomplete,
        warnings=warnings,
        phases=phases,
        completed_phases=sum(p["verdict"] == "clean" for p in phases),
        stats=stats,
        outputs=outputs,
        pointer_targets=sorted(allocations or {}),
        **({"numerical": numerical} if numerical is not None else {}),
        execution={"status": raw["status"], **raw["stats"]},
        timing_seconds={
            "concretize": concretized - started,
            "lower": lowered - concretized,
            "execute": executed - lowered,
            "total": time.perf_counter() - started,
        },
    )


def check(
    kernel: Any,
    inputs: dict[str, Any] | None = None,
    *,
    max_workers: int | Literal["auto"] = 8,
    native_loop_iteration_budget: int = 1_000_000,
    num_sm: int | None = None,
    execution_context: dict[str, int] | None = None,
) -> MkCheckReport:
    """Check one launch of a decomposed kernel on the CPU."""
    if isinstance(kernel, (list, tuple)):
        raise TypeError("check executes one launch; use check_sequence for ordered launches")
    context = _execution_context(execution_context)
    if inputs is not None and not isinstance(inputs, dict):
        raise TypeError("mkcheck inputs must be a dict or None")
    _source_kernels(kernel)
    return _run(
        [(kernel, inputs)],
        allocations=None,
        capture=(),
        max_workers=max_workers,
        native_loop_iteration_budget=native_loop_iteration_budget,
        num_sm=num_sm,
        context=context,
    )


def check_sequence(
    launches: list[tuple[Any, dict[str, Any]]] | tuple[tuple[Any, dict[str, Any]], ...],
    *,
    allocations: dict[str, Any] | None = None,
    capture: tuple[str, ...] | list[str] = (),
    max_workers: int | Literal["auto"] = 8,
    native_loop_iteration_budget: int = 1_000_000,
    num_sm: int | None = None,
    execution_context: dict[str, int] | None = None,
) -> MkCheckReport:
    """Check complete launches in stream order over one global-memory snapshot,
    not concurrent streams.

    Shared NumPy allocations retain their identity even when parameter names
    differ. ``allocations`` registers arrays reachable through pointer tables;
    its labels are evidence names, not extra kernel parameters. No host address
    is dereferenced unless it belongs to a supplied allocation.

    ``capture`` selects final buffer snapshots by canonical name (``k1:out`` for
    the second launch; single-launch sequences use ``out``). The caller's arrays
    are never modified. A non-clean launch stops the sequence, including live
    async work or loans.
    """
    context = _execution_context(execution_context)
    if not isinstance(launches, (list, tuple)) or not launches:
        raise ValueError("check_sequence requires at least one (kernel, inputs) pair")
    for pair in launches:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not isinstance(pair[1], dict):
            raise TypeError("each sequence launch must be a (PrimFunc, input dict) pair")
        _source_kernels(pair[0])
    if allocations is not None and not isinstance(allocations, dict):
        raise TypeError("sequence allocations must be a mapping of labels to NumPy arrays")
    if (
        isinstance(capture, str)
        or not isinstance(capture, (list, tuple))
        or any(not isinstance(n, str) for n in capture)
    ):
        raise TypeError("sequence capture must be a list or tuple of canonical buffer names")
    return _run(
        list(launches),
        allocations=allocations,
        capture=capture,
        max_workers=max_workers,
        native_loop_iteration_budget=native_loop_iteration_budget,
        num_sm=num_sm,
        context=context,
    )


__all__ = ["MkCheckReport", "check", "check_sequence"]
