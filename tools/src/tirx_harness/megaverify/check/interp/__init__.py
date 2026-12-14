from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .bind import BoundInput, InputError, MissingBindingsError, canonicalize_inputs, host_addresses
from .lowering import LoweringUnsupported, lower_module
from .native import native


@dataclass
class Module:
    document: dict[str, Any]
    handle: Any

    @property
    def kernels(self) -> list[dict[str, Any]]:
        return self.document["kernels"]

    def plan_global_addresses(
        self, inputs: dict[str, Any], host_addrs: dict[str, int]
    ) -> dict[str, int]:
        return native().plan_global_addresses(self.handle, inputs, host_addrs=host_addrs)


def load(funcs: Any, *, nvshmem: tuple[int, int] | None = None) -> Module:
    import json

    document = lower_module(funcs, nvshmem=nvshmem).to_dict()
    return Module(document, native().load_module(json.dumps(document, separators=(",", ":"))))


@dataclass
class Result:
    status: dict[str, Any]
    diagnostics: list[dict[str, Any]]
    outputs: dict[str, np.ndarray]
    stats: dict[str, Any]
    timing: dict[str, float] = field(default_factory=dict)


def run(
    module: Module,
    inputs: dict[str, Any],
    *,
    workers: int = 1,
    outputs: list[str] | None = None,
    loop_budget: int | None = None,
    validity: str = "zero_and_report",
) -> Result:
    """``outputs``: the buffers to return (default: every buffer argument)."""
    started = time.perf_counter()
    bound = canonicalize_inputs(module, inputs)
    natives = {name: b.native for name, b in bound.items()}
    raw = native().run(
        module.handle,
        natives,
        workers=workers,
        loop_budget=loop_budget,
        validity=validity,
        host_addrs=host_addresses(bound),
        outputs=outputs,
    )
    arrays = {}
    for name, data in raw["outputs"].items():
        b = bound.get(name)
        if b is None or b.dtype is None:
            continue
        arrays[name] = np.frombuffer(data, dtype=b.dtype).reshape(b.shape).copy()
    return Result(
        status=raw["status"],
        diagnostics=raw["diagnostics"],
        outputs=arrays,
        stats=raw["stats"],
        timing={"bind_and_run": time.perf_counter() - started, "engine": raw["run_ms"] / 1e3},
    )


def check_module(
    module: Module,
    inputs: dict[str, Any],
    *,
    workers: int = 1,
    loop_budget: int | None = None,
    outputs: list[str] | None = None,
    num_sm: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    bound = canonicalize_inputs(module, inputs, extra)
    natives = {name: b.native for name, b in bound.items()}
    raw = native().check(
        module.handle,
        natives,
        workers=workers,
        loop_budget=loop_budget,
        host_addrs=host_addresses(bound),
        outputs=outputs if outputs is not None else [],
        num_sm=num_sm,
    )
    raw["bound"] = bound
    return raw


def concretize(kernel: Any, inputs: dict[str, Any] | None) -> tuple[Any, dict[str, Any]]:
    from tirx_harness.megaverify.check.concretize import concretize as substitute

    return substitute(kernel, inputs)


def execute(kernel: Any, inputs: dict[str, Any], **options: Any) -> Result:
    func, execution_inputs = concretize(kernel, inputs)
    return run(load(func), execution_inputs, **options)


__all__ = [
    "BoundInput",
    "InputError",
    "LoweringUnsupported",
    "MissingBindingsError",
    "Module",
    "Result",
    "check_module",
    "concretize",
    "execute",
    "load",
    "run",
]
