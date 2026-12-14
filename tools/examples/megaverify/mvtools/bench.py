# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""``bench``: the program's kernel against the original's on each benchmark case (GPU_BENCH_CASES), with the
original's ``run_bench`` (tirx_kernels' timer, its own inputs; references off): ``Example.call`` with and without the
program's functions. On one local GPU (--gpus) or with --kcoral on KCoral (KCORAL_URL, default localhost:8901).
Each side runs in its own process, in the order ours, original, original, ours, ... for ``--rounds`` pairs; a
side's time is its median, the ratio ours / original."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys

from mvtools import ROOT, save

PREFIX = "BENCH_JSON "


def _rows(stdout):
    return [json.loads(line[len(PREFIX) :]) for line in stdout.splitlines() if line.startswith(PREFIX)]


def _local(name, order, labels, gpu, timeout):
    """(rows, error) of each side in ``order`` on local GPU ``gpu``."""
    out = []
    for ours in order:
        command = [sys.executable, "-m", "mvtools.bench", name, "ours" if ours else "original", *labels]
        done = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
        )
        out.append((_rows(done.stdout), done.stderr[-2000:] if done.returncode else None))
    return out


def _kcoral(name, order, labels, archive, url, timeout):
    """(rows, error) of each side in ``order``: one KCoral request (mvtools/kcoral.py) runs them one after another on
    its GPU; requests are serialized through /tmp/tirx-kcoral.lock (concurrent ones jam the server)."""
    import fcntl

    from mvtools import kcoral

    commands = [["-m", "mvtools.bench", name, "ours" if ours else "original", *labels] for ours in order]
    with open("/tmp/tirx-kcoral.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = kcoral.request(archive, commands, url, timeout=timeout)
    runs = result["execution"]["runs"]
    out = [(_rows(r["stdout"]), r["stderr"][-2000:] if r["returncode"] else None) for r in runs]
    return out + [([], "not run: an earlier side failed")] * (len(order) - len(out)), result["execution"]["device"]


def cmd_bench(names, args, log):
    order = [True, False, False, True] * args.rounds
    labels = args.frontiers or []
    if args.kcoral:
        from mvtools import kcoral

        url = os.getenv("KCORAL_URL", "http://localhost:8901")
        tmp, archive, digest, _ = kcoral.snapshot()
        log(f"bench: KCoral {url}, snapshot {digest[:12]}")
    else:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        gpu = visible.split(",")[args.gpus[0]] if visible else str(args.gpus[0])
    for name in names:
        if args.kcoral:
            sides, device = _kcoral(name, order, labels, archive, url, args.gpu_timeout)
            where = f"KCoral {device['name']} {device['uuid']}"
        else:
            sides, where = _local(name, order, labels, gpu, args.gpu_timeout), f"GPU {gpu}"
        times, errors = {}, [error for _, error in sides if error]
        for ours, (rows, _) in zip(order, sides):
            for row in rows:
                errors += [f"{row['label']}: {row['error']}"] if "error" in row else []
                times.setdefault(row["label"], {True: [], False: []})[ours].append(row.get("us"))
        out = []
        for label, both in times.items():
            ours_us, original_us = ([t for t in both[side] if t] for side in (True, False))
            row = {"label": label}
            if ours_us and original_us:
                row.update(ours_us=statistics.median(ours_us), original_us=statistics.median(original_us))
                row["ratio"] = row["ours_us"] / row["original_us"]
            out.append(row)
        save(name, "bench", rows=out, rounds=args.rounds, error="; ".join(errors) or None, where=where)
        timed = [r for r in out if "ratio" in r]
        mean = statistics.geometric_mean([r["ratio"] for r in timed]) if timed else None
        log(
            f"bench {name} ({where}): {len(timed)}/{len(out)} timed"
            + (f", geometric mean {mean:.3f}" if mean else "")
            + (f"; {errors[0][-300:]}" if errors else "")
        )
    if args.kcoral:
        tmp.cleanup()
    return 0


def main(name, side, labels):
    sys.path.insert(0, str(ROOT))
    from examples import example

    spec = example.load(name)
    for case in spec.GPU_BENCH_CASES:
        if labels and case["label"] not in labels:
            continue
        row = {"label": case["label"]}
        try:
            (row["us"],) = spec.call("run_bench", case, ours=side == "ours")["impls"].values()  # references off
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"[:500]
        print(PREFIX + json.dumps(row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
