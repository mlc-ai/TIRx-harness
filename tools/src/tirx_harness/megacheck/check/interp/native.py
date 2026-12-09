"""Built with cargo on first use: cargo's own fingerprinting makes an
up-to-date build a no-op."""

from __future__ import annotations

import fcntl
import importlib.machinery
import importlib.util
import os
import subprocess
from functools import cache
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1] / "native" / "interp-rs"
NAME = "mkcheck_native"


class BuildError(RuntimeError):
    pass


def _build() -> Path:
    target = ROOT / "target"
    target.mkdir(exist_ok=True)
    # Concurrent checker processes share one target directory: build one at a time.
    with (target / ".mkcheck-build.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        completed = subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--locked",
                "-p",
                "mkcheck-py",
                "--features",
                "extension-module",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    if completed.returncode != 0:
        raise BuildError(f"cargo build of {NAME} failed:\n{completed.stderr[-12000:]}")
    return target / "release" / f"lib{NAME}.so"


@cache
def native() -> ModuleType:
    library = Path(os.environ.get("MK_CHECK_NATIVE") or _build())
    loader = importlib.machinery.ExtensionFileLoader(NAME, str(library))
    spec = importlib.util.spec_from_file_location(NAME, library, loader=loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


__all__ = ["BuildError", "native"]
