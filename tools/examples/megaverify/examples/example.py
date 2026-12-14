# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""The base of every example's ``frontier.py``: the cases and the kernel-specific inputs are the example's, the rest
is here.

An example (``examples/<name>/``) subclasses ``Example`` and binds ``EXAMPLE = <subclass>()``; every tool reads
that object: ``python -m mvtools.example <command> <name>`` (check, faults, gpu, bench, report, ...).

``program.py`` is the decomposed kernel; its configurations, inputs and reference are the original's (tirx_kernels).

    class FlashAttention4(Example):
        original, program = original, program
        small = (...)                   # checker frontiers (also the GPU correctness cases)
        large = (...)                   # real shapes (part of the checker frontiers)
        pressure = (...)                # benchmark shapes, checked only when named (check --pressure)
        gpu_only = covering(...)        # the original's configurations covering what no frontier takes: GPU only
        cost = (...)                    # each with a "series" and a "size"
        bench = (...)                   # the original's benchmark configurations: GPU only
        faults = {"no_p_fence": Fault(old, new, {"s256_h1": "error"}), ...}

        def checker_inputs(self, case): ...

A case is a dict: its ``label``, the kernel's arguments, and the keys in ``META`` (plus the example's ``meta``),
which are not arguments.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import os
import re
import sys
import types
from pathlib import Path

META = frozenset({"label", "series", "size", "expected_verdicts", "expected_numerical", "upstream_not_run"})

# A file replacing ``program.py`` for every tool in this process and its children (``--variant``).
VARIANT_ENV = "MK_EXAMPLE_VARIANT"


@dataclasses.dataclass(frozen=True)
class Fault:
    """A control: ``program.py`` with ``old`` replaced by ``new`` (exactly ``count`` occurrences; None: every one, at
    least one), and its verdict on each frontier (``"error"``, or ``{"verdict": ..., "pattern": ...}``; the verdict
    ``"numerical"``: clean, and the numerical check reports an error)."""

    old: str
    new: str
    expect: dict
    count: int | None = 1


@dataclasses.dataclass(frozen=True)
class Defect:
    """A defect of the original the checker found (the port repairs it): ``kind`` groups defects across examples
    (sync, tcgen05, proxy, lifetime, race, ...), ``ptx`` is the section whose text it violates, ``control`` the fault
    that puts the original's code back at the repaired site (MK must report it: the evidence that MK finds the
    defect), ``upstream`` the upstream checker that also reports it on the original, when known."""

    name: str
    kind: str
    ptx: str
    control: str | None = None
    upstream: str | None = None


def warned(fault, kind, frontiers=None):
    """``fault`` with its expected errors on ``frontiers`` (None: every one) turned into the warning ``kind``
    (``"W-tcgen"``, ``"W-scope"``, ``"W-proxy"``): the checker accepts that control with a warning of that kind."""

    def want(frontier, expect):
        verdict = expect if isinstance(expect, str) else expect.get("verdict")
        if verdict != "error" or (frontiers is not None and frontier not in frontiers):
            return expect
        return {"verdict": "warning", "pattern": f"accepted: {kind}"}

    return dataclasses.replace(fault, expect={f: want(f, e) for f, e in fault.expect.items()})


AFTER_FENCE = "txl.ptx.tcgen05.fence__after_thread_sync()"


def without_after_fence(program, anchor, expect, count=1):
    """A control deleting the ``tcgen05.fence::after_thread_sync`` that ``program`` (a program.py path) writes as the
    statement right after the take whose text contains ``anchor`` (each of ``count`` occurrences; None: every one).
    The checker accepts a missing fence after a take with a warning (W-tcgen), so ``expect`` is usually
    ``"warning"``."""
    import ast

    source = Path(program).read_text()
    offsets = [0]
    for line in source.split("\n"):
        offsets.append(offsets[-1] + len(line) + 1)

    def at(lineno, col):
        return offsets[lineno - 1] + col

    edits = set()
    found = 0
    for node in ast.walk(ast.parse(source)):
        for body in (getattr(node, field, None) for field in ("body", "orelse", "finalbody")):
            if not isinstance(body, list):
                continue
            for statement, following in zip(body, body[1:]):
                if not (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
                        and ast.unparse(statement.value.func) == "mk.take"):
                    continue
                start = at(statement.lineno, statement.col_offset)
                end = at(statement.end_lineno, statement.end_col_offset)
                if anchor not in source[start:end]:
                    continue
                found += 1
                if ast.unparse(following) != AFTER_FENCE:
                    raise ValueError(f"{program}: the take with {anchor!r} is not followed by {AFTER_FENCE}")
                edits.add((source[start:at(following.end_lineno, following.end_col_offset)], source[start:end]))
    if not found or (count is not None and found != count):
        raise ValueError(f"{program}: {anchor!r} in {found} takes, expected {count or 'some'}")
    # A plain "warning" means the W-tcgen warning the deleted fence leaves.
    expect = {f: ({"verdict": "warning", "pattern": "accepted: W-tcgen"} if e == "warning" else e)
              for f, e in expect.items()}
    if len(edits) == 1:
        old, new = edits.pop()
        return Fault(old, new, expect, count=found if count is not None else None)
    # Takes of different text: one edit each (``fault_kernel`` applies the pairs in turn).
    pairs = sorted(edits)
    return Fault(tuple(o for o, _ in pairs), tuple(n for _, n in pairs), expect, count=None)


def covering(configs, pairs=(), covered=(), view=None):
    """``gpu_only``: the configurations of ``configs`` (in their order) that, with the ``covered`` cases (every case
    the GPU already runs: the frontiers, pressure and bench cases), take every value of every parameter at least
    once, and every pair of values of two ``pairs`` parameters that some configuration takes. ``view`` maps a case
    to its parameters (default: the keys not in META); a parameter a case lacks has the value None. Greedy: add the
    configuration taking the most values and pairs not yet taken (the first on a tie) until none is left."""
    view = view or (lambda case: {key: value for key, value in case.items() if key not in META})
    keys = sorted({key for config in configs for key in view(config)})
    pair_keys = [key for key in keys if key in set(pairs)]

    def items(case):
        params = view(case)
        values = {key: _hashable(params.get(key)) for key in keys}
        taken = {(key, values[key]) for key in keys}
        taken |= {((a, values[a]), (b, values[b])) for i, a in enumerate(pair_keys) for b in pair_keys[i + 1:]}
        return taken

    candidates = [items(config) for config in configs]
    left = set().union(*candidates) - set().union(*(items(case) for case in covered))
    chosen = []
    while left:
        best = max(range(len(configs)), key=lambda i: (len(candidates[i] & left), -i))
        chosen.append(best)
        left -= candidates[best]
    return tuple(configs[i] for i in sorted(chosen))


def _hashable(value):
    try:
        hash(value)
        return value
    except TypeError:
        return repr(value)


class Example:
    original: types.ModuleType      # the tirx_kernels module program.py replaces
    program: types.ModuleType
    backend = {"cuda": {"arch": "sm_100a"}}
    meta = frozenset()              # the example's own case keys that are not kernel arguments
    small = ()
    large = ()
    pressure = ()
    gpu_only = ()
    cost = ()
    bench = ()
    gpu_skip = {}                   # frontier label -> why it cannot run on a GPU (excluded from GPU_CASES)
    gpu_known = {}                  # GPU case label -> why run_test fails there for the original too (not counted)
    faults = {}
    defects = ()                    # the original's defects the checker found (Defect)

    def __init__(self):
        self.name = type(self).__module__.split(".")[-2]
        # The program's source: program.py, or the variant that replaces it.
        self.source = Path(os.environ.get(VARIANT_ENV) or self.program.__file__)
        if os.environ.get(VARIANT_ENV):
            self.program = self.load_program(self.source.read_text(), "variant")
        self._witnesses = {}

    # ---- what an example writes ---------------------------------------------------------------------------------
    def checker_inputs(self, case):
        raise NotImplementedError

    def checker_options(self, case):
        return {}

    def gpu_entry(self, case):
        """The tirx_kernels module whose ``run_test`` and ``run_bench`` ``call`` runs (default: the original)."""
        return self.original

    def call(self, function, case, ours=True, **kwargs):
        """The original's ``function`` (``run_test``, ``run_bench``) on ``case``: its inputs, reference and timer.
        With ``ours``, every function the program redefines replaces the original's meanwhile, so that it runs the
        program's kernel."""
        import contextlib
        import inspect
        from unittest import mock

        with contextlib.ExitStack() as stack:
            for name, value in vars(self.program).items() if ours else ():
                if (inspect.isfunction(value) and value.__module__ == self.program.__name__
                        and inspect.isfunction(getattr(self.original, name, None))):
                    stack.enter_context(mock.patch.object(self.original, name, value))
            entry = self.gpu_entry(case)
            return getattr(entry, function)(**self.arguments(case), backend_config=self.backend, **kwargs)

    def gpu_test(self, case):
        """The GPU test of one case (mvtools/gpu.py): the original's ``run_test`` on the program's kernel; it raises
        unless the kernel agrees with the reference."""
        self.call("run_test", case)

    def arguments(self, case):
        """The kernel's arguments of ``case``."""
        return {key: value for key, value in case.items() if key not in META and key not in self.meta}

    def get_kernel(self, module, case):
        return module.get_kernel(**self.arguments(case), backend_config=self.backend)

    # ---- provided ---------------------------------------------------------------------------------------------
    def kernel(self, case):
        """The program's kernel of ``case`` (what MK checks)."""
        return self.get_kernel(self.program, case)

    def case(self, label, **changes):
        """A case outside the declared ones: the first small case with ``changes`` (``cost --shape``)."""
        base = {key: value for key, value in self.small[0].items() if key not in META}
        unknown = set(changes) - set(base)
        if unknown:
            raise ValueError(f"{self.name}: no case key {sorted(unknown)}; keys are {sorted(base)}")
        return {**base, **changes, "label": label}

    def load_program(self, source, suffix):
        """``source`` traced as ``program.py`` would be (same file name, package and imports)."""
        package = f"examples.{self.name}"
        program = importlib.import_module(f"{package}.program")
        module = types.ModuleType(f"{package}.program_{suffix}")
        module.__file__ = program.__file__
        module.__package__ = package
        sys.modules[module.__name__] = module
        exec(compile(source, program.__file__, "exec", dont_inherit=True), module.__dict__)
        return module

    def fault_kernel(self, fault, case):
        label = fault["label"]
        f = self.faults[label]
        source = self.source.read_text()
        pairs = tuple(zip(f.old, f.new)) if isinstance(f.old, tuple) else ((f.old, f.new),)
        witnesses = []
        for old, new in pairs:
            matches = source.count(old)
            if (matches != f.count) if (f.count is not None and len(pairs) == 1) else not matches:
                raise RuntimeError(f"{label}: expected {f.count or 'some'} source matches, found {matches}")
            source = source.replace(old, new)
            witnesses.append({"before": old, "after": new, "matches": matches})
        mutated = self.get_kernel(self.load_program(source, label), case)
        self._witnesses[id(mutated)] = witnesses
        return mutated

    def fault_witness(self, fault, case, baseline, mutated):
        import tvm_ffi

        from tirx_harness.megaverify._marker import canonical_markers

        edits = self._witnesses.pop(id(mutated), None)
        # Link ids are process-wide counters, so a kernel traced twice differs by them alone: compare canonically.
        # A kernel pipeline (ordered launches) is numbered across its launches.
        def canonical(kernel):
            return canonical_markers(list(kernel) if isinstance(kernel, (list, tuple)) else [kernel])

        a, b = canonical(baseline), canonical(mutated)
        changed = not tvm_ffi.structural_equal(a, b, map_free_vars=True)
        return {"kind": "source_patch_and_structural_change", "edits": edits, "structural_changed": changed,
                "passed": bool(edits) and changed}

    def hashes(self):
        return file_hashes(self.name, self.source)

    # ---- the names the tools read -------------------------------------------------------------------------------
    @property
    def CHECKER_CASES(self):
        return tuple(self.small) + tuple(self.large)

    @property
    def LARGE_CASES(self):
        return tuple(self.large)

    @property
    def PRESSURE_CASES(self):
        return tuple(self.pressure)

    @property
    def COST_CASES(self):
        return tuple(self.cost)

    @property
    def GPU_CASES(self):
        """The checker frontiers (the GPU shows the kernel MK checked agrees with its reference, case for case), the
        pressure frontiers, and the configurations no frontier takes."""
        cases = self.CHECKER_CASES + self.PRESSURE_CASES + tuple(self.gpu_only)
        return tuple(c for c in cases if c["label"] not in self.gpu_skip)

    @property
    def GPU_BENCH_CASES(self):
        return tuple(self.bench)

    @property
    def FAULTS(self):
        return tuple({"label": label, "expected": {frontier: v if isinstance(v, dict) else {"verdict": v}
                                                   for frontier, v in f.expect.items()}}
                     for label, f in self.faults.items())


def load(name):
    """The ``EXAMPLE`` of ``examples/<name>/frontier.py``."""
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise ValueError(f"invalid example name: {name!r}")
    return importlib.import_module(f"examples.{name}.frontier").EXAMPLE


def names():
    """Every example."""
    root = Path(__file__).parent
    return sorted(path.parent.name for path in root.glob("*/frontier.py"))


def original_source(name):
    """The original's source file: examples/<name>/original.py when the example keeps a snapshot, otherwise the
    module of tirx_kernels its plan names."""
    snapshot = Path(__file__).parent / name / "original.py"
    if snapshot.exists():
        return snapshot
    import tirx_kernels

    plan = (Path(__file__).parent / "records" / name / "plan.md").read_text()
    source = re.search(r'^source = "([^" ]+)"', plan, re.M).group(1)
    return Path(tirx_kernels.__file__).parent.parent / source


def file_hashes(name, program=None):
    """The files a result of example ``name`` depends on (``program``: the file that replaces program.py)."""
    root = Path(__file__).parent / name
    files = {path.name: path for path in (root / "program.py", root / "frontier.py") if path.exists()}
    files["original.py"] = original_source(name)
    if program is not None:
        files["program.py"] = Path(program)
    return {key: hashlib.sha256(path.read_bytes()).hexdigest()[:16] for key, path in files.items()}
