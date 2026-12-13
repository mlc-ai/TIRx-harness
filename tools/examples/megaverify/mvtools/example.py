# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""The acceptance of the examples (examples/<name>/), one entry:

    python -m mvtools.example <command> <name ...|all> [options]

    check    each chosen checker on each frontier: clean, and its execution time within --timeout
    faults   each control on its frontiers: the mutant changed the kernel and the checker reports what it expects
    gpu      on local GPUs: every GPU case runs the original's run_test on the program's kernel (Example.call)
    bench    every benchmark case's time, the program's kernel against the original's, with the original's
             run_bench, on one local GPU (--gpus) or KCoral (--kcoral) (mvtools/bench.py); report puts it in the
             gpu rows
    cost     the cost model's inputs on the cost cases (or --frontiers, or a --sweep): every term's count, and with
             --times the floor and every term's time; each series' alpha and beta per term
    report   the latest evidence of each mode into examples/records/<name>/report.csv, and a line per example

check and cost --times are timed: they run in --lanes pinned lanes of --lane-cpus CPUs each (the least-loaded
physical cores when the run starts, kept for the whole run), one job per lane at a time, and only on a quiet machine
(load below --max-load, its lane and their sibling hyperthreads idle); a job whose siblings got busy meanwhile runs
again. faults and cost without --times are not timed: they run unpinned, as many at once as fit.
The checkers are mk (default) and, as an interface not run yet, racecheck, synccheck, racecheck-port,
synccheck-port. Evidence: .scratch/example-results/<name>/<command>-<time>.json; a run's log:
.scratch/example-results/runs/<command>-<time>.log.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

from mvtools import RESULTS, ROOT, save

sys.path.insert(0, str(ROOT))

COMMANDS = ("check", "faults", "gpu", "bench", "cost", "report")
SETUP_ALLOWANCE = 1800  # a job's process may trace and lower its kernels this long beyond its checkers' time


def _names(args):
    from examples import example

    every = example.names()
    if args.names == ["all"]:
        return every
    unknown = sorted(set(args.names) - set(every))
    if unknown:
        raise SystemExit(f"no example {unknown}")
    return args.names


def _run_log(command):
    from mvtools.schedule import log_to

    stamp = datetime.datetime.now(datetime.UTC).isoformat().replace(":", "")
    path = RESULTS / "runs" / f"{command}-{stamp}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"log={path.relative_to(ROOT)}", flush=True)
    return log_to(path)


def _pool_size(args, per_job):
    return args.jobs or max(1, (os.cpu_count() or 4) // per_job)


def _timed(command, names, specs, args, jobs_of, summarize, pinned=True):
    from mvtools import schedule

    log = _run_log(command)
    jobs = [j for n in names for j in jobs_of(n, specs[n])]
    results = {n: [] for n in names}
    pending = {n: sum(1 for j in jobs if j["example"] == n) for n in names}
    log(
        f"{command}: {len(jobs)} jobs "
        + (
            f"in {args.lanes} lanes of {args.lane_cpus} CPUs"
            if pinned
            else f"unpinned, {_pool_size(args, args.workers)} at once"
        )
    )

    def done(result):
        name = result["example"]
        results[name].append(result)
        for line in summarize(result, args):
            log(f"{command} {name} {line}")
        pending[name] -= 1
        if pending[name] == 0:
            _save(command, name, results[name], args)

    def per_job(job):
        return args.timeout * max(1, len(job.get("checkers") or job.get("faults") or [1])) + SETUP_ALLOWANCE

    if pinned:
        schedule.pinned(jobs, per_job, done, log=log, count=args.lanes, width=args.lane_cpus, max_load=args.max_load)
    else:
        schedule.pool(jobs, per_job, done, workers=_pool_size(args, args.workers))
    for name in names:
        if pending[name]:
            _save(command, name, results[name], args)
    failed = [n for n in names if not _passed(results[n])]
    log(f"{command}: {len(names) - len(failed)}/{len(names)} passed" + (f"; failed: {failed}" if failed else ""))
    return 1 if failed else 0


def _cells(results):
    for result in results:
        if result.get("status") != "completed":
            yield result, {"verdict": result.get("status"), "passed": False}
            continue
        for cell in result["cells"]:
            yield result, cell


def _passed(results):
    return all(cell["passed"] is not False for _result, cell in _cells(results))


def _over(cell, limit):
    seconds = cell.get("execute_seconds")
    return seconds is not None and seconds > limit


def _save(command, name, results, args):
    cells = [{"frontier": r.get("frontier"), **c} for r, c in _cells(results)]
    over = [c for c in cells if _over(c, args.timeout)]
    save(
        name,
        command,
        passed=_passed(results),
        protocol={
            "timeout": args.timeout,
            "workers": args.workers,
            "lanes": args.lanes,
            "lane_cpus": args.lane_cpus,
            "checkers": args.checkers,
            "frontiers": args.frontiers,
        },
        over_limit=[
            {
                "frontier": c["frontier"],
                "cell": c.get("checker") or c.get("fault"),
                "execute_seconds": c["execute_seconds"],
            }
            for c in over
        ],
        cells=cells,
    )


def _summary_check(result, args):
    if result.get("status") != "completed":
        return [f"{result.get('frontier')}: {result.get('status')} {result.get('stderr', '')[-300:]}"]
    lines = []
    for c in result["cells"]:
        t = c.get("execute_seconds")
        flag = "" if c["passed"] is not False else " FAILED"
        flag += " OVER-LIMIT" if t is not None and t > args.timeout else ""
        detail = f" {c['diagnostics'][0][:200]}" if c.get("diagnostics") and c["passed"] is False else ""
        lines.append(
            f"{result['frontier']} {c['checker']} {c['verdict']}"
            + (f" {t:.1f} s" if t is not None else "")
            + flag
            + detail
        )
    return lines


def _summary_faults(result, args):
    if result.get("status") != "completed":
        return [f"{result.get('frontier')}: {result.get('status')} {result.get('stderr', '')[-300:]}"]
    return [
        f"{c['fault']}@{result['frontier']} {c['verdict']} (expected {c['expected']})"
        + ("" if c["passed"] else " FAILED")
        for c in result["cells"]
    ]


def cmd_check(names, specs, args):
    from mvtools import cells

    return _timed(
        "check",
        names,
        specs,
        args,
        lambda n, s: cells.check_jobs(n, s, args.checkers, args.frontiers),
        _summary_check,
        pinned=not args.unpinned,
    )


def cmd_faults(names, specs, args):
    from mvtools import cells

    return _timed(
        "faults", names, specs, args, lambda n, s: cells.fault_jobs(n, s, args.frontiers), _summary_faults, pinned=False
    )


def cmd_cost(names, specs, args):
    from mvtools import cells, schedule

    log = _run_log("cost")
    shape = dict(_pairs(args.shape))
    sweep = {k: [_value(x) for x in v.split(",")] for k, v in (item.split("=", 1) for item in (args.sweep or []))}
    cases = {n: cells.cost_cases(specs[n], args.frontiers, shape, sweep) for n in names}
    jobs = [j for n in names for j in cells.cost_jobs(n, cases[n], args.times, args.one_worker)]
    results = {n: [] for n in names}
    log(f"cost: {len(jobs)} cases, " + ("timed, pinned" if args.times else "count-only, unpinned"))

    def done(result):
        results[result["example"]].append(result)
        line = f"cost {result['example']} {result.get('frontier')} {result.get('status')} {result.get('verdict', '')}"
        if result.get("floor_error"):
            line += (
                f" (no floor: {result['floor_error'][:120]}), MK {_fmt(result.get('mk_seconds'))} s,"
                f" engine {_fmt(result.get('engine_seconds'))} s"
            )
        if result.get("ratio"):
            line += (
                f" floor {result['floor_seconds']:.1f} s (P_eff {result['p_eff']:.1f}),"
                f" MK {result['mk_seconds']:.1f} s,"
                f" ratio {result['ratio']:.2f}, engine {_fmt(result.get('engine_seconds'))} s,"
                f" rest {_fmt(result.get('rest_seconds'))} s"
                + (f", MK one worker {_fmt(result.get('mk_one_seconds'))} s" if result.get("one_worker") else "")
            )
        log(line)

    if args.times:
        schedule.pinned(
            jobs,
            lambda _job: SETUP_ALLOWANCE + (40 if args.one_worker else 6) * args.timeout,
            done,
            log=log,
            count=args.lanes,
            width=args.lane_cpus,
            max_load=args.max_load,
        )
    else:
        # The term counts come from the MK observer: MKCHECK_COUNT_ONLY (no observer) would leave them empty.
        schedule.pool(jobs, lambda _job: SETUP_ALLOWANCE + args.timeout, done, workers=_pool_size(args, args.workers))
    for name in names:
        growth = cells.growth(results[name])
        ok = all(r.get("status") == "completed" and r.get("verdict") == "clean" for r in results[name])
        save(name, "cost", passed=ok, cases=results[name], growth=growth, times=args.times)
        for g in growth:
            ranked = sorted(g["terms"].items(), key=lambda kv: -(kv[1]["alpha"] + (kv[1]["beta"] or 0)))
            terms = ranked[:4] + [kv for kv in ranked[4:] if (kv[1].get("wait") or 0) >= 0.2]
            log(
                f"cost {name} {g['series']} {g['from']} -> {g['to']}: floor {_fmt(g['floor'])}, "
                f"engine {_fmt(g.get('engine'))}, MK {_fmt(g['mk'])}; "
                + ", ".join(
                    f"{k} a {v['alpha']:.2f} b {_fmt(v['beta'])}" + (f" wait {v['wait']:.0%}" if v.get("wait") else "")
                    for k, v in terms
                )
            )
    return 0


def _fmt(x):
    return "-" if x is None else f"{x:.2f}"


def _value(text):
    if text in ("True", "False"):
        return text == "True"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def _pairs(items):
    return [(k, _value(v)) for k, v in (item.split("=", 1) for item in (items or []))]


def main():
    parser = argparse.ArgumentParser(
        prog="python -m mvtools.example", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", nargs="?", choices=COMMANDS)
    parser.add_argument("names", nargs="*", help="examples, or all")
    parser.add_argument(
        "--checkers",
        nargs="+",
        choices=("mk", "racecheck", "synccheck", "racecheck-port", "synccheck-port"),
        default=["mk"],
    )
    parser.add_argument("--frontiers", nargs="+", help="only these frontiers")
    parser.add_argument("--small", action="store_true", help="check, faults: only the small frontiers (no large ones)")
    parser.add_argument(
        "--pressure",
        action="store_true",
        help="build, check: only the pressure frontiers (PRESSURE_CASES); their limit is "
        "max(300 s, 5 x the case's NumSim floor), so pass it as --timeout",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("check", "faults", "gpu", "cost"),
        help="report: rewrite only these modes' rows of report.csv, keep the others",
    )
    parser.add_argument(
        "--unpinned",
        action="store_true",
        help="check: run unpinned and without waiting for a quiet machine (verdicts only; times unreliable)",
    )
    parser.add_argument(
        "--timeout", type=float, default=300, help="checker execution limit (s), tracing and lowering excluded"
    )
    parser.add_argument("--workers", type=int, default=16, help="threads of a checker run")
    parser.add_argument("--lanes", type=int, default=4, help="pinned lanes (check, faults)")
    parser.add_argument("--lane-cpus", type=int, default=16, help="CPUs of a lane")
    parser.add_argument(
        "--max-load",
        type=float,
        default=48,
        help="check: a timed job starts only below this 1-minute load, on idle lane CPUs",
    )
    parser.add_argument("--jobs", type=int, help="cost: jobs at once (default: CPUs / threads per job)")
    parser.add_argument("--shape", nargs="+", help="cost: KEY=VALUE changes to the first small case (with --sweep)")
    parser.add_argument("--sweep", nargs="+", help="cost: KEY=V1,V2,... one series (several keys: equal lengths)")
    parser.add_argument(
        "--times",
        action="store_true",
        help="cost: also the floor (P workers and one), the count-only engine time, every term's time and "
        "the rest, pinned on a quiet machine",
    )
    parser.add_argument(
        "--one-worker",
        action="store_true",
        help="cost --times: also MK with one worker (which terms are serial); slow on large cases",
    )
    parser.add_argument(
        "--gpus", type=lambda text: [int(x) for x in text.split(",")], default=[0], help="gpu: the GPUs, e.g. 0,1,2"
    )
    parser.add_argument("--gpu-timeout", type=float, default=7200, help="gpu, bench: the limit of one process (s)")
    parser.add_argument("--kcoral", action="store_true", help="bench: on KCoral (KCORAL_URL) instead of a local GPU")
    parser.add_argument("--rounds", type=int, default=2, help="bench: rounds of ours, original, original, ours")
    parser.add_argument("--variant", type=Path, help="a file replacing program.py (one example)")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.variant:
        os.environ["MK_EXAMPLE_VARIANT"] = str(args.variant.resolve())
    if args.worker:
        from mvtools import cells

        print(json.dumps(cells.work(json.loads(args.worker), args.workers), default=str), flush=True)
        return 0
    if args.command is None or not args.names:
        parser.error("a command and one or more examples (or all) are required")
    names = _names(args)
    if args.command == "report":
        from mvtools import report

        return report.cmd_report(names, args)
    if args.command == "gpu":
        from mvtools import gpu

        return gpu.cmd_gpu(names, args, _run_log("gpu"))
    if args.command == "bench":
        from mvtools import bench

        return bench.cmd_bench(names, args, _run_log("bench"))
    from mvtools import cells

    specs = {n: cells.load(n) for n in names}
    if args.small and args.pressure:
        parser.error("--small and --pressure select different frontiers")
    if args.pressure:
        args.frontiers = [
            c["label"]
            for n in names
            for c in specs[n].PRESSURE_CASES
            if not args.frontiers or c["label"] in args.frontiers
        ]
        if not args.frontiers:
            parser.error("--pressure: no pressure frontier selected")
    if args.small:
        args.frontiers = [
            c["label"] for n in names for c in specs[n].small if not args.frontiers or c["label"] in args.frontiers
        ]
    return {"check": cmd_check, "faults": cmd_faults, "cost": cmd_cost}[args.command](names, specs, args)


if __name__ == "__main__":
    raise SystemExit(main())
