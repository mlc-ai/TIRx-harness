# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import tarfile
import tempfile
import uuid
from pathlib import Path

import tirx_harness
import tirx_kernels

ROOT = Path(__file__).resolve().parents[1]


def retain_snapshot(archive, digest, file_hashes):
    output = ROOT / ".scratch" / "release-results"
    output.mkdir(exist_ok=True)
    destination = output / f"archive-{digest}.tar.gz"
    if not destination.exists():
        temporary = output / f".archive-{uuid.uuid4().hex}.tar.gz"
        try:
            shutil.copyfile(archive, temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    (output / f"snapshot-{digest}.json").write_text(json.dumps(file_hashes, indent=2) + "\n")


def _snapshot_ignore(directory, names):
    """Generated evidence is omitted: it accumulates while ports are validated and can exceed the server's upload
    limit. Only at the top of examples and of each example: the pinned package, test data and nested
    runtime-data directories keep theirs.
    """
    ignored = set(shutil.ignore_patterns("__pycache__", "*.pyc", "target", ".git")(directory, names))
    directory = Path(directory)
    try:
        relative = directory.relative_to(ROOT / "examples")
    except ValueError:
        return ignored
    if not relative.parts and (directory / "_checker_evidence").is_dir():
        ignored.add("_checker_evidence")
    if len(relative.parts) == 1:
        for name in names:
            path = directory / name
            if (name in {"evidence", "validation"} and path.is_dir()) or (
                path.is_file() and name.endswith("validation.json")
            ):
                ignored.add(name)
    return ignored


def snapshot(extra=None):
    scratch = ROOT / ".scratch"
    scratch.mkdir(exist_ok=True)
    tmp = tempfile.TemporaryDirectory(prefix="release-remote-", dir=scratch)
    directory = Path(tmp.name)
    stage = directory / "snapshot"
    stage.mkdir()
    shutil.copytree(ROOT / "examples", stage / "examples", ignore=_snapshot_ignore)
    shutil.copytree(ROOT / "mvtools", stage / "mvtools", ignore=_snapshot_ignore)
    # The examples import MegaVerify (tirx_harness.megaverify); GPU compilation needs its Python sources, not the
    # checker's native build (target, ignored).
    harness = Path(tirx_harness.__file__).parent
    shutil.copytree(harness, stage / "tirx_harness", ignore=_snapshot_ignore)
    # Its version is read from the distribution's metadata.
    (metadata,) = harness.parent.glob("tirx_harness-*.dist-info")
    shutil.copytree(metadata, stage / metadata.name)
    # The originals: the installed tirx_kernels.
    shutil.copytree(Path(tirx_kernels.__file__).parent, stage / "tirx_kernels", ignore=_snapshot_ignore)
    # tirx_kernels' timer imports tvm_tirx.testing, which imports pytest; the server's environment has none.
    for module in ("pytest", "_pytest", "pluggy", "iniconfig", "py"):
        origin = Path(importlib.util.find_spec(module).origin)
        if origin.name == "__init__.py":
            shutil.copytree(origin.parent, stage / module, ignore=_snapshot_ignore)
        else:
            shutil.copy(origin, stage / origin.name)
    for name, path in (extra or {}).items():
        (stage / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, stage / name)
    digest = hashlib.sha256()
    file_hashes = {}
    for path in sorted(stage.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(stage)).encode() + b"\0")
            content = path.read_bytes()
            digest.update(content)
            file_hashes[str(path.relative_to(stage))] = hashlib.sha256(content).hexdigest()
    archive = directory / "snapshot.tar.gz"
    with tarfile.open(archive, "w:gz") as package:
        package.add(stage, arcname="snapshot")
    retain_snapshot(archive, digest.hexdigest(), file_hashes)
    return tmp, archive, digest.hexdigest(), file_hashes


# Imported in the remote request as a module (its top level runs under the GPU lease, so it only defines functions);
# subprocesses get isolated profiler/compiler state.
REMOTE_SOURCE = '''
def _run(root, env, args, timeout):
    import subprocess, sys
    try:
        proc = subprocess.run([sys.executable, *args], cwd=root, env=env, text=True, capture_output=True,
                              timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        def decoded(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else (value or "")
        return {"argv": args, "returncode": 124, "timeout_seconds": timeout,
                "stdout": decoded(exc.stdout), "stderr": decoded(exc.stderr)}
    return {"argv": args, "returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}


def _env(root):
    import os
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(root), env.get("PYTHONPATH", "")])
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def prepare(archive, commands, arch, num_sms, timeout=900):
    """CPU only (cpu_only=True: the worker hands the GPU to another request meanwhile): unpack the snapshot and run
    the compile commands with CUDA hidden, for the server's arch and SM count."""
    import io, pathlib, tarfile, time
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as package:
        package.extractall(".", filter="data")
    root = pathlib.Path("snapshot").resolve()
    env = _env(root)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TIRX_PREPARE_CUDA_ARCH"] = arch
    env["TIRX_PREPARE_NUM_SMS"] = str(num_sms)
    started = time.time()
    runs = [_run(root, env, args, timeout) for args in commands]
    return {"root": str(root), "runs": runs, "seconds": time.time() - started}


def execute(prepared, commands, workers=1, timeout=900):
    import os, pathlib, time, torch, tvm_tirx
    root = pathlib.Path(prepared["root"])
    env = _env(root)
    # The release defaults to a 148-SM compile profile before CUDA initializes. Pin this GPU's real profile for
    # compilation, descriptor construction and all subsequent calls in each subprocess.
    properties = torch.cuda.get_device_properties(0)
    env["TIRX_PREPARE_NUM_SMS"] = str(properties.multi_processor_count)
    env["TIRX_PREPARE_CUDA_ARCH"] = "sm_" + "".join(map(str, torch.cuda.get_device_capability())) + "a"
    device = {"name": torch.cuda.get_device_name(),
              "capability": list(torch.cuda.get_device_capability()),
              "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "num_sms": properties.multi_processor_count,
              "uuid": str(properties.uuid),
              "compile_profile": {k: env[k] for k in ("TIRX_PREPARE_NUM_SMS", "TIRX_PREPARE_CUDA_ARCH")},
              "torch": torch.__version__, "tvm_tirx": tvm_tirx.__version__}
    started = time.time()
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:
            runs = list(pool.map(lambda args: _run(root, env, args, timeout), commands))
    else:
        runs = []
        for args in commands:
            run = _run(root, env, args, timeout)
            runs.append(run)
            if run["returncode"]:
                break
    generated = root / ".scratch" / "source"
    artifacts = {}
    if generated.exists():
        for path in generated.rglob("*"):
            if path.is_file() and path.suffix in (".cu", ".sass", ".ptx", ".json"):
                artifacts[str(path.relative_to(generated))] = path.read_text()
    return {"device": device, "prepare": {"runs": prepared["runs"], "seconds": prepared["seconds"]},
            "gpu_seconds": time.time() - started, "runs": runs, "artifacts": artifacts}
'''

# B200's SM count, which the CPU step compiles for (the server reports only its arch); a GPU with another count
# ignores the compiled libraries.
NUM_SMS = 148


def request(archive, commands, url, workers=1, timeout=900, prepare=()):
    from kcoral import Client, Program

    with Client(url) as client:
        arch = client.target()["arch"]
        program = Program()
        archive_input = program.upload(id="archive", kind="bytes", value=archive.read_bytes())
        module = program.upload(id="module", kind="module", source=REMOTE_SOURCE)
        prepare_fn = program.get_function(id="prepare", module=module, name="prepare", cpu_only=True)
        prepared = program.run(
            id="prepared", fn=prepare_fn, args=[archive_input, list(prepare), arch, NUM_SMS, timeout]
        )
        execute_fn = program.get_function(id="execute", module=module, name="execute")
        result = program.run(id="result", fn=execute_fn, args=[prepared, commands, workers, timeout])
        program.return_(key="execution", value=result)
        return client.execute(program, timeout_seconds=max(3600, timeout + 600), output_limit_bytes=16 * 1024 * 1024)
