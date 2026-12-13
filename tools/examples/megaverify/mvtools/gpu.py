# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""``gpu``: each GPU case of an example runs the original's ``run_test`` on the program's kernel (Example.call) on a
local GPU: it compiles the kernel MK checked, launches it and compares the result with the reference. One process
per example (a hang or a fault ends only that example), the examples spread over ``--gpus``."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from mvtools import ROOT, save

PREFIX = "GPU_JSON "


def cases(spec, labels=()):
    chosen = {c["label"]: c for c in (*spec.GPU_CASES, *spec.GPU_BENCH_CASES)}
    return [c for label, c in chosen.items() if not labels or label in labels]


def _one(name, args, gpu):
    started = time.time()
    command = [sys.executable, "-m", "mvtools.gpu", name, *(args.frontiers or [])]
    try:
        done = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=args.gpu_timeout,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
        )
        stdout, error = done.stdout, done.stderr[-2000:] if done.returncode else None
    except subprocess.TimeoutExpired as timeout:
        stdout = timeout.stdout.decode() if isinstance(timeout.stdout, bytes) else timeout.stdout or ""
        error = f"timeout after {args.gpu_timeout} s"
    rows = [json.loads(line[len(PREFIX) :]) for line in stdout.splitlines() if line.startswith(PREFIX)]
    return rows, error, time.time() - started


def cmd_gpu(names, args, log):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else None
    free = queue.Queue()
    for index in args.gpus:
        free.put(devices[index] if devices else str(index))

    def run(name):
        gpu = free.get()
        try:
            rows, error, seconds = _one(name, args, gpu)
        finally:
            free.put(gpu)
        wrong = [r for r in rows if not r["correct"] and "known" not in r]
        passed = bool(rows) and not wrong and not error
        save(name, "gpu", passed=passed, rows=rows, error=error, where=f"GPU {gpu}", seconds=seconds)
        log(
            f"gpu {name}: correct {len(rows) - len(wrong)}/{len(rows)} in {seconds:.0f} s"
            + (f"; WRONG {[(r['label'], r['error'][:120]) for r in wrong][:3]}" if wrong else "")
            + (f"; {error[-300:]}" if error else "")
        )
        return passed

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        passed = list(pool.map(run, names))
    return 0 if all(passed) else 1


def main(name, labels):
    sys.path.insert(0, str(ROOT))
    from examples import example

    spec = example.load(name)
    for case in cases(spec, labels):
        started = time.time()
        row = {"label": case["label"], "correct": True}
        if case["label"] in spec.gpu_known:
            row["known"] = spec.gpu_known[case["label"]]
        try:
            spec.gpu_test(case)
        except Exception as error:
            row.update(correct=False, error=f"{type(error).__name__}: {error}"[:2000])
            traceback.print_exc()
        row["seconds"] = round(time.time() - started, 2)
        print(PREFIX + json.dumps(row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
