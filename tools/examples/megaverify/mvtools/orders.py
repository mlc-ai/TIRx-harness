# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Delivery-order invariance of the examples' verdicts (TIRx-harness tools/docs/megaverify/checker-design.md §5):

    python -m mvtools.orders <name ...|all> --out DIR [--commands check faults] [--modes none identity ...]
        [--frontiers F ...] [--baseline DIR] [--audit] [--analyze]

Each mode runs ``python -m mvtools.example <command> <names> --small --unpinned`` once with MK_EFFECT_PERMUTE set
(``none``: the engine's own, parallel order; any other: that linearization, delivered sequentially). The evidence
JSONs newer than the run's start are kept in DIR/<mode>-<command>/<name>.json. Then, per cell (example, frontier,
fault), the verdict in each mode; the cells whose verdict differs across modes, with each mode's first diagnostic.
``--baseline DIR`` (a directory of check-*.json / faults-*.json or <name>.json files, one per example) compares the
engine-order run with it: verdict and pass changes. Fault cells whose unmutated frontier is not clean in the same
mode are listed: they count for nothing. ``--audit`` also checks each permuted stream against the delivery contract
(the checker then reads the engine's order) and lists the violations. ``--analyze`` only reads DIR again.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from mvtools import RESULTS, ROOT

MODES = ("none", "identity", "reverse", "random:1", "random:2")


def _dir(out, mode, command):
    return out / f"{mode.replace(':', '-')}-{command}"


def _run(names, mode, command, out, args):
    target = _dir(out, mode, command)
    target.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("MK_EFFECT_")}
    if mode != "none":
        env["MK_EFFECT_PERMUTE"] = mode
    if args.audit:
        env["MK_EFFECT_AUDIT"] = "1"
        env["MK_EFFECT_AUDIT_LOG"] = str(target / "audit-{pid}.jsonl")
    # A permuted stream is delivered sequentially: one checker thread, more processes.
    workers, jobs = (4, args.jobs or 24) if mode == "none" else (1, args.permuted_jobs)
    command_line = [
        sys.executable,
        "-m",
        "mvtools.example",
        command,
        *names,
        "--small",
        "--unpinned",
        "--workers",
        str(workers),
        "--jobs",
        str(jobs),
    ]
    if args.frontiers:
        command_line += ["--frontiers", *args.frontiers]
    start = time.time()
    with open(target / "log.txt", "w") as log:
        log.write(f"{' '.join(command_line)}\nmode={mode} audit={args.audit}\n")
        log.flush()
        code = subprocess.run(command_line, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        log.write(f"exit {code} seconds {time.time() - start:.0f}\n")
    for name in names:
        found = sorted(f for f in (RESULTS / name).glob(f"{command}-*.json") if f.stat().st_mtime >= start)
        if found:
            (target / f"{name}.json").write_text(found[-1].read_text())
    print(f"{mode} {command}: exit {code}, {time.time() - start:.0f} s", flush=True)


def _load(files):
    cells = {}
    for f in sorted(files):
        d = json.loads(Path(f).read_text())
        name = d.get("example") or Path(f).stem
        for c in d.get("cells", []):
            diagnostics = c.get("diagnostics") or []
            cells[(name, c.get("frontier"), c.get("fault") or "-")] = {
                "verdict": c.get("verdict"),
                "passed": c.get("passed"),
                "first": diagnostics[0] if diagnostics else "",
            }
    return cells


def _head(text, n=140):
    text = text or ""
    return text[:n] + ("..." if len(text) > n else "")


def _baseline(path, command):
    """A baseline directory: the newest <command>-*.json per example, or <name>.json files."""
    path = Path(path)
    newest = {}
    for f in sorted(path.glob(f"**/{command}-*.json")):
        newest[f.parent] = f
    return _load(newest.values() or path.glob("*.json"))


def analyze(out, modes, commands, names, baseline=None):
    runs = {(m, c): _load(_dir(out, m, c).glob("*.json")) for m in modes for c in commands}
    keep = (lambda k: True) if names == ["all"] else (lambda k: k[0] in names)
    for command in commands:
        keys = sorted({k for m in modes for k in runs[(m, command)] if keep(k)}, key=str)
        differ = []
        for k in keys:
            got = [runs[(m, command)].get(k) for m in modes]
            if len({g["verdict"] if g else "missing" for g in got}) > 1:
                differ.append((k, got))
        print(f"\n## {command}: {len(keys)} cells, {len(differ)} with a verdict that differs across modes\n")
        if differ:
            print("| example | frontier | fault | " + " | ".join(modes) + " |")
            print("|" + "---|" * (3 + len(modes)))
            for k, got in differ:
                print(
                    f"| {k[0]} | {k[1]} | {k[2]} | " + " | ".join(g["verdict"] if g else "missing" for g in got) + " |"
                )
            for k, got in differ:
                print(f"- {k[0]} / {k[1]} / {k[2]}")
                for m, g in zip(modes, got):
                    print(f"  - {m}: {g['verdict'] if g else 'missing'}: {_head(g['first']) if g else ''}")
        if command == "faults" and "check" in commands:
            for m in modes:
                frontiers = runs[(m, "check")]
                bad = sorted(
                    {
                        (k[0], k[1])
                        for k in runs[(m, "faults")]
                        if keep(k)
                        and (frontiers.get((k[0], k[1], "-")) or {}).get("verdict") not in ("clean", "warning")
                    }
                )
                if bad:
                    print(
                        f"\nfault cells counting for nothing in mode {m} (unmutated frontier not clean or not run): "
                        + ", ".join(f"{e}/{f}" for e, f in bad)
                    )
        if baseline and "none" in modes:
            base, now = _baseline(baseline, command), runs[("none", command)]
            common = [k for k in sorted(set(base) & set(now), key=str) if keep(k)]
            changed = [
                k for k in common if (base[k]["verdict"], base[k]["passed"]) != (now[k]["verdict"], now[k]["passed"])
            ]
            missing = [k for k in base if keep(k) and k[0] in {n[0] for n in now} and k not in now]
            print(
                f"\n### {command}, engine order against the baseline: {len(common)} common cells,"
                f" {len(changed)} changed, "
                f"{len(missing)} not run now"
            )
            for k in changed:
                print(
                    f"- {k[0]} / {k[1]} / {k[2]}: {base[k]['verdict']} (passed {base[k]['passed']}) -> "
                    f"{now[k]['verdict']} (passed {now[k]['passed']})\n  - base: {_head(base[k]['first'])}\n"
                    f"  - now: {_head(now[k]['first'])}"
                )
    for m in modes:
        for c in commands:
            records = []
            for f in _dir(out, m, c).glob("audit-*.jsonl"):
                records += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
            if records:
                bad = [r for r in records if r.get("violations")]
                print(f"\naudit {m} {c}: {len(records)} launches, {len(bad)} with violations")
                for r in bad[:10]:
                    print(f"- {r.get('kernels')}: {r['violations'][:2]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="+", help="examples, or all")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--commands", nargs="+", choices=("check", "faults"), default=("check", "faults"))
    parser.add_argument(
        "--modes",
        nargs="+",
        default=MODES,
        help="none (engine order), identity, reverse, random:N, runahead, roundrobin",
    )
    parser.add_argument("--frontiers", nargs="+")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--analyze", action="store_true", help="only analyze --out again")
    parser.add_argument("--jobs", type=int, help="processes of the engine-order run (default 24)")
    parser.add_argument("--permuted-jobs", type=int, default=64, help="processes of a permuted run")
    args = parser.parse_args()
    names = args.names
    if not args.analyze:
        if names == ["all"]:
            from examples import example

            names = list(example.names())
        for command in args.commands:
            for mode in args.modes:
                _run(names, mode, command, args.out, args)
    analyze(args.out, list(args.modes), list(args.commands), args.names, args.baseline)


if __name__ == "__main__":
    main()
