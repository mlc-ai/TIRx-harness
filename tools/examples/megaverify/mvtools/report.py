# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

from __future__ import annotations

import csv

from mvtools import RESULTS, ROOT, hashes, latest

MODES = ("check", "faults", "gpu", "cost")


def _same_files(files, current):
    """Whether evidence recorded with ``files`` holds for the ``current`` hashes (files no longer hashed ignored)."""
    return all((files or {}).get(key) == value for key, value in current.items())


def _stale(name, evidence):
    return evidence is not None and not _same_files(evidence.get("files"), hashes(name))


def _first(cells):
    bad = next((c for c in cells if c.get("passed") is False), None)
    if bad is None:
        return ""
    what = bad.get("checker") or bad.get("fault") or ""
    diag = (bad.get("diagnostics") or [bad.get("verdict") or ""])[0]
    return f"{bad.get('frontier')} {what}: {str(diag)[:160]}"


def latest_gpu(name):
    import json

    files = sorted((RESULTS / name).glob("gpu-*.json"))
    current = hashes(name)
    runs = [json.loads(f.read_text()) for f in files]
    runs = [r for r in runs if _same_files(r.get("files"), current) and not r.get("variant")]
    if not runs:
        return latest(name, "gpu")
    rows = {}
    for run in runs:
        for r in run.get("rows") or []:
            rows[r["label"]] = r
    merged = dict(runs[-1], rows=list(rows.values()))
    merged["passed"] = bool(rows) and all(r.get("correct") or "known" in r for r in rows.values())
    return merged


COLUMNS = (
    "example",
    "check",
    "frontiers",
    "max_exec_s",
    "over_limit",
    "faults_caught",
    "faults_total",
    "gpu_correct",
    "gpu_cases",
    "cost",
    "first_failure",
    "stale",
)


def row(name):
    out = dict.fromkeys(COLUMNS, "")
    out["example"] = name
    failures = []
    e = latest(name, "check")
    if e:
        mk = [c for c in e["cells"] if c.get("checker") == "mk"]
        out.update(
            check="pass" if e["passed"] else "FAIL",
            frontiers=len(mk),
            max_exec_s=round(max((c.get("execute_seconds") or 0 for c in mk), default=0), 1),
            over_limit=len(e.get("over_limit") or []),
        )
        failures.append(_first(e["cells"]) and "check: " + _first(e["cells"]))
    e = latest(name, "faults")
    if e:
        out.update(faults_caught=sum(1 for c in e["cells"] if c.get("passed")), faults_total=len(e["cells"]))
        failures.append(_first(e["cells"]) and "faults: " + _first(e["cells"]))
    e = latest_gpu(name)
    if e:
        rows = e.get("rows") or []
        out.update(gpu_correct=sum(1 for r in rows if r.get("correct")), gpu_cases=len(rows))
        wrong = next((r for r in rows if not r.get("correct") and "known" not in r), None)
        failures.append(
            f"gpu: {wrong['label']}: {wrong.get('error', '')[:160]}" if wrong else (e.get("error") or "")[:160]
        )
    e = latest(name, "cost")
    if e:
        out["cost"] = "pass" if e["passed"] else "FAIL"
    out["first_failure"] = next((f for f in failures if f), "")
    out["stale"] = " ".join(m for m in MODES if _stale(name, latest_gpu(name) if m == "gpu" else latest(name, m)))
    return out


# ratio, ours_us, original_us of a gpu row: the latest bench (mvtools/bench.py) for the cases it timed, what
# report.csv holds for the others; noise: only in the older records (bench does not measure it).
TIMES = ("ratio", "noise", "ours_us", "original_us")
DETAIL = (
    "mode",
    "item",
    "checker",
    "result",
    "expected",
    "seconds",
    "ratio",
    "noise",
    "ours_us",
    "original_us",
    "note",
)


def detail(name):
    rows = []
    e = latest(name, "check")
    if e:
        for c in e["cells"]:
            limit = (e.get("protocol") or {}).get("timeout")
            over = c.get("execute_seconds") is not None and limit and c["execute_seconds"] > limit
            rows.append(
                {
                    "mode": "check",
                    "item": c["frontier"],
                    "checker": c.get("checker"),
                    "result": c.get("verdict"),
                    "seconds": round(c["execute_seconds"], 2) if c.get("execute_seconds") is not None else "",
                    "note": "; ".join(
                        filter(
                            None,
                            [
                                "over limit" if over else "",
                                (c.get("diagnostics") or [""])[0][:200] if c.get("passed") is False else "",
                            ],
                        )
                    ),
                }
            )
    e = latest(name, "faults")
    if e:
        rows += [
            {
                "mode": "faults",
                "item": f"{c.get('fault')}@{c['frontier']}",
                "checker": "mk",
                "result": c.get("verdict"),
                "expected": c.get("expected"),
                "note": "" if c.get("passed") else "not caught",
            }
            for c in e["cells"]
        ]
    e = latest_gpu(name)
    if e:
        times = {}
        path = ROOT / "examples" / "records" / name / "report.csv"
        if path.exists():
            with path.open(newline="") as f:
                times = {r["item"]: {k: r[k] for k in TIMES} for r in csv.DictReader(f) if r["mode"] == "gpu"}
        for r in (latest(name, "bench") or {}).get("rows") or []:
            if "ratio" in r:
                times[r["label"]] = {"noise": ""} | {k: round(r[k], 3) for k in TIMES if k in r}
        for r in e.get("rows") or []:
            rows.append(
                {
                    "mode": "gpu",
                    "item": r["label"],
                    "result": "correct" if r.get("correct") else "known" if "known" in r else "WRONG",
                    "seconds": r.get("seconds", ""),
                    **times.get(r["label"], {}),
                    "note": "; ".join(filter(None, (r.get("known", ""), r.get("error", "")[:200]))),
                }
            )
        if e.get("error"):
            rows.append({"mode": "gpu", "item": "run", "result": "FAIL", "note": e["error"][:300]})
    e = latest(name, "cost")
    if e:
        for c in e.get("cases") or []:
            rows.append(
                {
                    "mode": "cost",
                    "item": c.get("frontier"),
                    "result": c.get("verdict") or c.get("status"),
                    "seconds": round(c["mk_seconds"], 2) if c.get("mk_seconds") is not None else "",
                    "ratio": round(c["ratio"], 3) if c.get("ratio") else "",
                    "note": "; ".join(
                        filter(
                            None,
                            [
                                f"floor {c['floor_seconds']:.2f} s, P_eff {c['p_eff']:.1f}"
                                if c.get("floor_seconds")
                                else "",
                                f"engine {c['engine_seconds']:.2f} s" if c.get("engine_seconds") else "",
                                f"rest {c['rest_seconds']:.2f} s" if c.get("rest_seconds") is not None else "",
                                f"MK one worker {c['mk_one_seconds']:.2f} s" if c.get("mk_one_seconds") else "",
                            ],
                        )
                    ),
                }
            )
        for g in e.get("growth") or []:
            ranked = sorted(g["terms"].items(), key=lambda kv: -(kv[1]["alpha"] + (kv[1]["beta"] or 0)))
            top = ranked[:3] + [kv for kv in ranked[3:] if (kv[1].get("wait") or 0) >= 0.2]
            rows.append(
                {
                    "mode": "cost",
                    "item": f"{g['series']} {g['from']}->{g['to']}",
                    "note": "; ".join(
                        filter(
                            None,
                            [
                                f"floor {g['floor']:.2f}" if g.get("floor") is not None else "",
                                f"engine {g['engine']:.2f}" if g.get("engine") is not None else "",
                                f"MK {g['mk']:.2f}" if g.get("mk") is not None else "",
                                ", ".join(
                                    f"{k} alpha {v['alpha']:.2f}"
                                    + (f" beta {v['beta']:.2f}" if v["beta"] is not None else "")
                                    + (f" wait {v['wait']:.0%}" if v.get("wait") else "")
                                    for k, v in top
                                ),
                            ],
                        )
                    ),
                }
            )
    rows += [
        {
            "mode": "defect",
            "item": d["name"],
            "checker": "mk",
            "result": d["found"],
            "expected": "warning" if d["found"] == "warning" else "error",
            "note": d["kind"]
            + (f"; PTX {d['ptx']}" if d["ptx"] else "")
            + (f"; control {d['control']}" if d["control"] else "")
            + (f"; upstream {d['upstream']}" if d["upstream"] else ""),
        }
        for d in defects(name)
    ]
    stale = [m for m in MODES if _stale(name, latest_gpu(name) if m == "gpu" else latest(name, m))]
    if stale:
        rows.append({"mode": "stale", "note": "files changed since: " + " ".join(stale)})
    return rows


def defects(name):
    from examples import example

    spec = example.load(name)
    faults = latest(name, "faults")
    verdict = {}
    for cell in (faults or {}).get("cells", []):
        if cell.get("fault"):
            verdict.setdefault(cell["fault"], set()).add(cell.get("verdict") if cell.get("passed") else "not caught")
    out = []
    for d in spec.defects:
        if d.control is None:
            found = "no control"
        elif d.control not in verdict:
            found = "not run"
        else:
            # Found: every frontier gave what the control expects there (some frontiers do not reach the defect
            # and expect clean), and at least one reported it.
            seen = verdict[d.control]
            found = (
                "error"
                if "error" in seen and "not caught" not in seen
                else "warning"
                if "warning" in seen and "not caught" not in seen
                else "/".join(sorted(seen))
            )
        out.append(
            {"name": d.name, "kind": d.kind, "ptx": d.ptx, "control": d.control, "upstream": d.upstream, "found": found}
        )
    return out


LEADERBOARD = ("example", "defects", "found_by_mk", "confirmed_by_control", "no_control", "also_upstream", "kinds")


def leaderboard(names):
    rows, total = [], dict.fromkeys(LEADERBOARD[1:-1], 0)
    kinds_total = {}
    for name in names:
        found = defects(name)
        if not found:
            continue
        kinds = {}
        for d in found:
            kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
            kinds_total[d["kind"]] = kinds_total.get(d["kind"], 0) + 1
        row = {
            "example": name,
            "defects": len(found),
            # every declared defect is MK's finding; a control that ran and was not reported refutes it
            "found_by_mk": sum(1 for d in found if d["found"] in ("error", "warning", "no control", "not run")),
            "confirmed_by_control": sum(1 for d in found if d["found"] in ("error", "warning")),
            "no_control": sum(1 for d in found if d["found"] == "no control"),
            "also_upstream": sum(1 for d in found if d["upstream"]),
            "kinds": " ".join(f"{k}:{v}" for k, v in sorted(kinds.items())),
        }
        rows.append(row)
        for key in total:
            total[key] += row[key]
    rows.append({"example": "TOTAL", **total, "kinds": " ".join(f"{k}:{v}" for k, v in sorted(kinds_total.items()))})
    return rows


def cmd_report(names, args):
    if args.names == ["all"]:
        path = ROOT / "examples" / "records" / "defects.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=LEADERBOARD, lineterminator="\n")
            writer.writeheader()
            writer.writerows(leaderboard(names))
        print(f"wrote {path.relative_to(ROOT)}")
    modes = set(getattr(args, "modes", None) or ())
    for name in names:
        path = ROOT / "examples" / "records" / name / "report.csv"
        rows = detail(name)
        if modes and path.exists():
            with path.open(newline="") as f:
                kept = [r for r in csv.DictReader(f) if r["mode"] not in modes and r["mode"] != "stale"]
            fresh = [r for r in rows if r["mode"] in modes]
            order = {m: i for i, m in enumerate((*MODES, "defect"))}
            rows = sorted(kept + fresh, key=lambda r: order.get(r["mode"], len(order)))
            stale = [m for m in modes if _stale(name, latest_gpu(name) if m == "gpu" else latest(name, m))]
            if stale:
                rows.append({"mode": "stale", "note": "files changed since: " + " ".join(stale)})
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=DETAIL, lineterminator="\n")
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in DETAIL})
        summary = row(name)
        print(
            f"{name}: check {summary['check'] or '-'}, faults {summary['faults_caught']}/{summary['faults_total']}, "
            f"gpu {summary['gpu_correct']}/{summary['gpu_cases']}, cost {summary['cost'] or '-'}"
            + (f"; {summary['first_failure']}" if summary["first_failure"] else "")
            + (f"; stale {summary['stale']}" if summary["stale"] else "")
            + f" -> {path.relative_to(ROOT)}"
        )
    return 0
