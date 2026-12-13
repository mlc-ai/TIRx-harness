# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mvtools import ROOT

LANES, LANE_CPUS = 4, 16
MAX_LOAD = 48
QUIET = 0.10  # not 0: others' processes migrate across all CPUs, so one is usually on some core
DISTURBED = 0.20
RETRIES = 2


def _load():
    text = subprocess.run(["mpstat", "-P", "ALL", "10", "1"], capture_output=True, text=True).stdout
    return {
        int(p[1]): 100 - float(p[-1])
        for p in (line.split() for line in text.splitlines())
        if len(p) > 2 and p[0].startswith("Average") and p[1].isdigit()
    }


def _topology():
    text = subprocess.run(["lscpu", "-p=CPU,CORE,NODE"], capture_output=True, text=True).stdout
    cores, nodes = {}, {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        cpu, core, node = map(int, line.split(","))
        cores.setdefault(core, []).append(cpu)
        nodes[cpu] = node
    return cores, nodes


def _stat():
    """iowait counted as idle."""
    out = {}
    for line in Path("/proc/stat").read_text().splitlines():
        parts = line.split()
        if parts[0].startswith("cpu") and parts[0] != "cpu":
            values = list(map(int, parts[1:]))
            idle = values[3] + values[4]
            out[int(parts[0][3:])] = (sum(values) - idle, sum(values))
    return out


def _busy(before, after, cpus):
    busy = sum(after[c][0] - before[c][0] for c in cpus)
    total = sum(after[c][1] - before[c][1] for c in cpus)
    return busy / total if total else 0.0


def _siblings(cpus):
    cores, _nodes = _topology()
    by_cpu = {c: group for group in cores.values() for c in group}
    return sorted({s for c in cpus for s in by_cpu[c] if s not in cpus})


def wait_quiet(cpus, siblings, max_load, log=None, label=""):
    import time

    waited = False
    while True:
        load = float(Path("/proc/loadavg").read_text().split()[0])
        before = _stat()
        time.sleep(3)
        busy = _busy(before, _stat(), list(cpus) + list(siblings))
        if load < max_load and busy < QUIET:
            if waited and log:
                log(f"{label}quiet again (load {load:.0f}, lane {busy:.0%})")
            return load
        if not waited and log:
            log(f"{label}waiting for a quiet machine (load {load:.0f} >= {max_load} or lane {busy:.0%} busy)")
        waited = True
        time.sleep(30)


def lanes(count=LANES, width=LANE_CPUS):
    load = _load()
    cores, nodes = _topology()
    allowed = os.sched_getaffinity(0)
    by_node = {}
    for core, cpus in cores.items():
        if min(cpus) in allowed:
            by_node.setdefault(nodes[cpus[0]], []).append((sum(load.get(c, 0) for c in cpus), min(cpus)))
    full = {}
    for node in sorted(by_node):
        ranked = [cpu for _, cpu in sorted(by_node[node])]
        full[node] = [sorted(ranked[i * width : (i + 1) * width]) for i in range(len(ranked) // width)]
    groups = []
    while len(groups) < count and any(full.values()):
        for node in sorted(full):
            if full[node] and len(groups) < count:
                groups.append(full[node].pop(0))
    return groups


def _run(job, timeout, env=None, cpus=None):
    command = [sys.executable, "-m", "mvtools.example", "--worker", json.dumps(job)]
    if cpus:
        command = ["taskset", "-c", ",".join(map(str, cpus)), *command]
    try:
        done = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=None if env is None else {**os.environ, **env},
        )
    except subprocess.TimeoutExpired:
        return {**job, "status": "timeout", "timeout_seconds": timeout}
    lines = done.stdout.strip().splitlines()
    if done.returncode or not lines:
        return {**job, "status": "crash", "returncode": done.returncode, "stderr": done.stderr[-4000:]}
    return json.loads(lines[-1])


def pinned(jobs, timeout, on_result, log=None, count=LANES, width=LANE_CPUS, max_load=MAX_LOAD):
    wait_quiet([], [], max_load, log, "lanes: ")
    groups = lanes(count, width)
    if len(groups) < count or any(len(g) < width for g in groups):
        raise RuntimeError(f"cannot form {count} lanes of {width} physical cores: {groups}")
    if log:
        log(f"lanes: {['%s' % ','.join(map(str, g)) for g in groups]}")
    queue = list(jobs)
    lock = threading.Lock()

    def lane(cpus):
        siblings = _siblings(cpus)
        label = f"lane {','.join(map(str, cpus[:2]))}..: "
        while True:
            with lock:
                if not queue:
                    return
                job = queue.pop(0)
            for attempt in range(RETRIES + 1):
                load = wait_quiet(cpus, siblings, max_load, log, label)
                before = _stat()
                result = _run(job, timeout(job), cpus=cpus)
                disturbed = _busy(before, _stat(), siblings)
                result["machine"] = {"load_at_start": load, "sibling_busy": round(disturbed, 3), "attempt": attempt}
                if disturbed <= DISTURBED:
                    break
                if log:
                    log(
                        f"{label}{job.get('example')} {job.get('frontier')}: disturbed"
                        f" (siblings {disturbed:.0%} busy), again"
                    )
            with lock:
                on_result(result)

    threads = [threading.Thread(target=lane, args=(g,)) for g in groups]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return groups


def pool(jobs, timeout, on_result, env=None, workers=None):
    workers = workers or max(1, (os.cpu_count() or 4) // 4)
    lock = threading.Lock()

    def one(job):
        result = _run(job, timeout(job), env=env)
        with lock:
            on_result(result)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(one, jobs))


def log_to(path: Path):
    lock = threading.Lock()

    def log(line):
        print(line, flush=True)
        with lock, path.open("a") as f:
            f.write(line + "\n")

    return log
