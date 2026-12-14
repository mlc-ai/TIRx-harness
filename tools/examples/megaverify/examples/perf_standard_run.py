# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Time the checker performance standard (examples/perf_standard.py) with two checker libraries.

    python -m examples.perf_standard_run --old OLD.so --new NEW.so --log runs.jsonl \
        [--workers 16] [--reps 1] [--only PORT ...] [--env K=V ...] [--new-env K=V ...] [--timeout 3600]

Every run is a fresh process with ``MK_CHECK_NATIVE`` set to the library; the two sides alternate, and their order
flips each repetition. ``--env`` applies to both sides, ``--new-env`` to the new side only. The seconds are the
``check`` call's (kernel build and inputs excluded); the table shows the minimum over the repetitions."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from examples.perf_standard import FRONTIERS

ROOT = Path(__file__).resolve().parents[1]


def _one(port, label, workers):
    from tirx_harness.megaverify.check import check
    from examples import example

    spec = example.load(port)
    case = next(c for c in spec.CHECKER_CASES + spec.PRESSURE_CASES if c["label"] == label)
    kernel, options = spec.kernel(case), spec.checker_options(case)
    inputs = spec.checker_inputs(case)
    start = time.perf_counter()
    report = check(kernel, inputs, max_workers=workers, **options)
    print("RESULT " + json.dumps({"verdict": report.verdict, "seconds": round(time.perf_counter() - start, 3)}))


def _run(port, label, side, library, env, args, rep):
    record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "port": port, "label": label, "side": side,
              "library": str(library), "env": env, "workers": args.workers, "rep": rep}
    command = [sys.executable, "-m", "examples.perf_standard_run", "--one", port, label,
               "--workers", str(args.workers)]
    try:
        done = subprocess.run(command, cwd=ROOT, env={**os.environ, **env, "MK_CHECK_NATIVE": str(library)},
                              capture_output=True, text=True, timeout=args.timeout)
        lines = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
        if lines:
            record.update(json.loads(lines[-1][len("RESULT "):]))
        else:
            record.update(verdict="failed", returncode=done.returncode, stderr=done.stderr[-4000:])
    except subprocess.TimeoutExpired:
        record.update(verdict="timeout", seconds=args.timeout)
    with open(args.log, "a") as log:
        log.write(json.dumps(record) + "\n")
    return record


def _bad(record):
    return record["verdict"] in ("failed", "timeout")


def _pairs(values):
    return dict(value.split("=", 1) for value in values)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--one", nargs=2, metavar=("PORT", "LABEL"), help=argparse.SUPPRESS)
    parser.add_argument("--old", type=Path)
    parser.add_argument("--new", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--only", nargs="+", default=(), metavar="PORT")
    parser.add_argument("--env", nargs="+", default=(), metavar="K=V")
    parser.add_argument("--new-env", nargs="+", default=(), metavar="K=V")
    parser.add_argument("--timeout", type=float, default=3600)
    args = parser.parse_args()
    if args.one:
        _one(*args.one, args.workers)
        return
    if not (args.old and args.new and args.log):
        parser.error("--old, --new and --log are required")
    env = _pairs(args.env)
    sides = {"old": (args.old.resolve(), env), "new": (args.new.resolve(), {**env, **_pairs(args.new_env)})}
    frontiers = [(p, l) for p, l in FRONTIERS if not args.only or p in args.only]
    best = {}
    for port, label in frontiers:
        for rep in range(args.reps):
            for side in ("old", "new") if rep % 2 == 0 else ("new", "old"):
                r = _run(port, label, side, *sides[side], args, rep)
                print(f"{port} {label} {side} rep {rep}: {r['verdict']} {r.get('seconds', '-')} s", flush=True)
                # A failed or timed-out run stands for its side; otherwise the fastest run does.
                prev = best.get((port, label, side))
                if prev is None or (not _bad(prev) and (_bad(r) or r["seconds"] < prev["seconds"])):
                    best[(port, label, side)] = r
    print(f"\n{'frontier':<80} {'old':>16} {'new':>16} {'new/old':>8}")
    for port, label in frontiers:
        old, new = best[(port, label, "old")], best[(port, label, "new")]
        cells = [f"{r['verdict']} {r['seconds']:.1f}" if "seconds" in r else r["verdict"] for r in (old, new)]
        ratio = "-" if _bad(old) or _bad(new) else f"{new['seconds'] / old['seconds']:.2f}"
        print(f"{port[:40] + ' ' + label:<80} {cells[0]:>16} {cells[1]:>16} {ratio:>8}")


if __name__ == "__main__":
    main()
