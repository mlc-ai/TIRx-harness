# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

from __future__ import annotations

import itertools
import time

from mvtools import ROOT

MK = "mk"
UPSTREAM = ("racecheck", "synccheck", "racecheck-port", "synccheck-port")
CHECKERS = (MK, *UPSTREAM)
VERDICTS = {"clean", "error", "incomplete", "review", "crash"}
KEPT_DIAGNOSTICS = 8


def load(name):
    from examples import example

    spec = example.load(name)

    def labels(cases, table):
        values = [case["label"] for case in cases]
        if len(values) != len(set(values)):
            raise ValueError(f"{name}: duplicate labels in {table}")
        return set(values)

    frontiers = labels(spec.CHECKER_CASES, "CHECKER_CASES")
    labels(spec.GPU_CASES, "GPU_CASES")
    for case in spec.CHECKER_CASES + spec.PRESSURE_CASES:
        for checker, expected in case.get("expected_verdicts", {}).items():
            verdicts = {expected} if isinstance(expected, str) else set(expected)
            if checker not in CHECKERS or not verdicts or not verdicts <= VERDICTS:
                raise ValueError(f"{name} {case['label']}: invalid expected verdicts {checker}: {expected!r}")
            if checker == MK and verdicts != {"incomplete"}:
                raise ValueError(f"{name} {case['label']}: MK may be expected incomplete only, not {expected!r}")
    labels(spec.FAULTS, "FAULTS")
    missing = [
        d.name for d in getattr(spec, "defects", ()) if d.control and d.control not in {f["label"] for f in spec.FAULTS}
    ]
    if missing:
        raise ValueError(f"{name}: defects name controls that are not faults: {missing}")
    for fault in spec.FAULTS:
        if set(fault["expected"]) - frontiers:
            raise ValueError(f"{name} fault {fault['label']}: unknown frontiers {set(fault['expected']) - frontiers}")
    if any("size" not in case for case in spec.COST_CASES):
        raise ValueError(f"{name}: COST_CASES without a size")
    return spec


def expected(case, checker):
    value = case.get("expected_verdicts", {}).get(checker)
    if checker == MK:
        return {"clean"} | ({"incomplete"} if value else set())
    if value is None:
        return {"clean"}
    return {value} if isinstance(value, str) else set(value)


def selected(spec, frontiers):
    """The frontiers of a check: the checker frontiers, or the named ones (pressure frontiers only when named)."""
    if not frontiers:
        return list(spec.CHECKER_CASES)
    return [case for case in spec.CHECKER_CASES + spec.PRESSURE_CASES if case["label"] in frontiers]


def cost_cases(spec, frontiers=None, shape=None, sweep=None):
    cases = (
        [c for c in spec.CHECKER_CASES + spec.COST_CASES if c["label"] in frontiers]
        if frontiers
        else ([] if sweep else list(spec.COST_CASES))
    )
    if sweep:
        keys = list(sweep)
        lengths = {len(v) for v in sweep.values()}
        if len(lengths) != 1:
            raise ValueError(f"--sweep: every key needs as many values: {sweep}")
        for i in range(lengths.pop()):
            point = {**(shape or {}), **{k: sweep[k][i] for k in keys}}
            label = "sweep_" + "_".join(f"{k}{v}" for k, v in point.items())
            cases.append({**spec.case(label, **point), "series": "sweep:" + ",".join(keys), "size": point[keys[0]]})
    return cases


def check_jobs(name, spec, checkers, frontiers):
    return [
        {"kind": "check", "example": name, "frontier": c["label"], "checkers": list(checkers)}
        for c in selected(spec, frontiers)
    ]


def fault_jobs(name, spec, frontiers):
    """One job per (frontier, control): the controls are independent untimed runs, so they spread over every worker."""
    return [
        {"kind": "faults", "example": name, "frontier": frontier, "faults": [fault["label"]]}
        for fault in spec.FAULTS
        for frontier in fault["expected"]
        if not frontiers or frontier in frontiers
    ]


def cost_jobs(name, cases, times, one_worker=False):
    return [
        {"kind": "cost", "example": name, "frontier": c["label"], "case": c, "times": times, "one_worker": one_worker}
        for c in cases
    ]


def _case(spec, label, table=None):
    cases = getattr(spec, table) if table else spec.CHECKER_CASES + spec.PRESSURE_CASES
    return next(c for c in cases if c["label"] == label)


def _mk(spec, kernel, case, workers):
    from tirx_harness.megaverify.check import check, check_sequence

    started = time.perf_counter()
    if isinstance(kernel, list | tuple):
        launches = list(zip(kernel, spec.checker_inputs(case), strict=True))
        report = check_sequence(launches, max_workers=workers, **spec.checker_options(case))
    else:
        report = check(kernel, spec.checker_inputs(case), max_workers=workers, **spec.checker_options(case))
    wall = time.perf_counter() - started
    payload = report.to_dict()
    numerical = payload.get("numerical")
    if numerical is not None:
        numerical = {
            "status": numerical["status"],
            "checked": numerical["checked"],
            "diagnostics": (numerical["errors"] + numerical["incomplete"])[:KEPT_DIAGNOSTICS],
        }
    return {
        "verdict": report.verdict,
        "numerical": numerical,
        "wall_seconds": wall,
        "execute_seconds": (payload.get("timing_seconds") or {}).get("execute"),
        "diagnostics": (payload.get("errors", []) + payload.get("incomplete", []))[:KEPT_DIAGNOSTICS],
        "warnings": payload.get("warnings", [])[:KEPT_DIAGNOSTICS],
        "stats": payload.get("stats") or {},
    }


def _without_helpers(func):
    """The interpreter runs no helper bodies, and a fence is one instruction of the program's time."""
    import tvm_ffi
    from tvm_tirx import ir

    def drop(call):
        if getattr(call.op, "name", "") == "tirx.cuda.func_call" and str(call.args[0]).strip('"').startswith("mk_"):
            return ir.IntImm("int32", 0)
        return call

    return tvm_ffi.structural_map(func, (ir.Call, drop))


def _floor_module(spec, kernel, case):
    from tirx_harness.megaverify.check import interp
    from tirx_harness.megaverify.check.concretize import concretize
    from tirx_harness.megaverify.lowering import lower

    if isinstance(kernel, list | tuple):
        raise ValueError("a launch sequence has no floor")
    func, inputs = concretize(_without_helpers(lower(kernel)), spec.checker_inputs(case))
    return interp.load(func), inputs


def _count_only(job):
    """In its own process: the mode is read once per process. It inherits this process's CPUs."""
    import json
    import os
    import subprocess
    import sys

    count_job = {**job, "times": False, "one_worker": False}
    done = subprocess.run(
        [sys.executable, "-m", "mvtools.example", "--worker", json.dumps(count_job)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "MKCHECK_COUNT_ONLY": "1"},
    )
    lines = done.stdout.strip().splitlines()
    return json.loads(lines[-1]).get("mk_seconds") if done.returncode == 0 and lines else None


def work(job, workers):
    spec = load(job["example"])
    kind = job["kind"]
    if kind == "check":
        case = _case(spec, job["frontier"])
        program = spec.kernel(case)
        cells = []
        for checker in job["checkers"]:
            if checker == MK:
                result = _mk(spec, program, case, workers)
                result.pop("stats")
            else:
                result = {"verdict": "not_run", "reason": "upstream checkers are not run by mvtools.example yet"}
            numerical = (result.get("numerical") or {}).get("status")
            cells.append(
                {
                    "checker": checker,
                    **result,
                    "passed": (
                        result["verdict"] in expected(case, checker)
                        and numerical in (None, case.get("expected_numerical", "checked"))
                    )
                    if checker == MK
                    else None,
                }
            )
        return {**job, "status": "completed", "cells": cells}
    if kind == "faults":
        case = _case(spec, job["frontier"])
        baseline = spec.kernel(case)
        cells = []
        for label in job["faults"]:
            fault = next(f for f in spec.FAULTS if f["label"] == label)
            mutant = spec.fault_kernel(fault, case)
            witness = spec.fault_witness(fault, case, baseline, mutant)
            result = _mk(spec, mutant, case, workers)
            result.pop("stats")
            want = fault["expected"][job["frontier"]]
            import re

            pattern = want.get("pattern")
            if want["verdict"] == "numerical":
                # A computation the separation check cannot see: clean, and the numerical check reports it.
                numerical = result.get("numerical") or {}
                caught = result["verdict"] == "clean" and numerical.get("status") == "error"
                verdict = "numerical" if caught else result["verdict"]
                matched = pattern is None or any(re.search(pattern, d) for d in numerical.get("diagnostics", ()))
            elif want["verdict"] == "warning":
                # A control the checker accepts with a warning (W-tcgen, W-scope, W-proxy): clean, and a warning
                # (matching the pattern, when given).
                verdict = "warning" if result["verdict"] == "clean" and result["warnings"] else result["verdict"]
                matched = pattern is None or any(re.search(pattern, w) for w in result["warnings"])
            else:
                verdict = result["verdict"]
                matched = pattern is None or any(re.search(pattern, d) for d in result["diagnostics"])
            cells.append(
                {
                    "fault": label,
                    **result,
                    "verdict": verdict,
                    "expected": want["verdict"],
                    "witness": witness,
                    "passed": bool(witness.get("passed")) and verdict == want["verdict"] and matched,
                }
            )
        return {**job, "status": "completed", "cells": cells}
    if kind == "cost":
        case = job.get("case") or _case(spec, job["frontier"], "COST_CASES")
        kernel = spec.kernel(case)
        out = {**job, "status": "completed", "series": case.get("series", ""), "size": case.get("size")}
        if job.get("times"):
            from tirx_harness.megaverify.check import interp

            try:
                module, inputs = _floor_module(spec, kernel, case)
            except Exception as error:
                module, out["floor_error"] = None, f"{type(error).__name__}: {error}"[:300]
                out["floor_seconds"] = out["floor_one_seconds"] = out["p_eff"] = None
            if module is not None:
                for key, count in (("floor_seconds", workers), ("floor_one_seconds", 1)):
                    started = time.perf_counter()
                    interp.run(module, inputs or {}, workers=count)
                    out[key] = time.perf_counter() - started
                out["p_eff"] = out["floor_one_seconds"] / out["floor_seconds"]
        result = _mk(spec, kernel, case, workers)
        stats = result["stats"]
        out.update(
            verdict=result["verdict"],
            mk_seconds=result["execute_seconds"],
            counts={k[2:]: v for k, v in stats.items() if k.startswith("n_")},
            drivers={k: v for k, v in stats.items() if k.startswith("d_")},
            diagnostics=result["diagnostics"][:2],
        )
        if job.get("times"):
            out["times_ms"] = {k[2:-3]: v for k, v in stats.items() if k.startswith("t_")}
            # Of each term's time, the waits for a lock another worker held: contention, not the term's work.
            out["waits_ms"] = {k[2:-3]: v for k, v in stats.items() if k.startswith("w_")}
            if out.get("mk_seconds") and out["floor_seconds"]:
                out["ratio"] = out["mk_seconds"] / out["floor_seconds"]
                # The terms are CPU time over the workers: their wall share is their sum over the engine's speedup.
                out["rest_seconds"] = out["mk_seconds"] - sum(out["times_ms"].values()) / 1000 / out["p_eff"]
            out["engine_seconds"] = _count_only(job)
            if job.get("one_worker"):
                one = _mk(spec, kernel, case, 1)
                out["mk_one_seconds"] = one["execute_seconds"]
                out["times_one_ms"] = {k[2:-3]: v for k, v in one["stats"].items() if k.startswith("t_")}
        return out
    raise ValueError(f"unknown job {job}")


def growth(rows):
    import math

    series = {}
    for row in rows:
        if row.get("status") == "completed" and row.get("size"):
            series.setdefault(row["series"], []).append(row)
    out = []
    for name, points in series.items():
        points.sort(key=lambda r: r["size"])
        for low, high in itertools.pairwise(points):
            ratio = math.log(high["size"] / low["size"])
            if ratio <= 0:
                continue

            def exponent(a, b):
                return math.log(b / a) / ratio if a and b else None

            terms = {}
            for term, n in low["counts"].items():
                alpha = exponent(n, high["counts"].get(term))
                if alpha is None:
                    continue
                beta = wait = None
                if "times_ms" in low:

                    def work(row):
                        return row["times_ms"].get(term, 0) - row.get("waits_ms", {}).get(term, 0)

                    if work(low) > 0 and work(high) > 0:
                        beta = exponent(work(low) / n, work(high) / high["counts"][term])
                    if high["times_ms"].get(term):
                        wait = high.get("waits_ms", {}).get(term, 0) / high["times_ms"][term]
                terms[term] = {"alpha": alpha, "beta": beta, "wait": wait}
            out.append(
                {
                    "series": name,
                    "from": low["frontier"],
                    "to": high["frontier"],
                    "terms": terms,
                    "floor": exponent(low.get("floor_seconds"), high.get("floor_seconds")),
                    "engine": exponent(low.get("engine_seconds"), high.get("engine_seconds")),
                    "mk": exponent(low.get("mk_seconds"), high.get("mk_seconds")),
                }
            )
    return out
