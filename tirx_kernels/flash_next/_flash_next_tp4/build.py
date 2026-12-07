# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Build packaged SM107a kernels once for the installed CUDA toolkit."""

import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent


@lru_cache
def binaries():
    digest = hashlib.sha256(subprocess.check_output(["nvcc", "--version"]))
    for path in sorted(
        [
            *HERE.glob("*.cu"),
            HERE / "runtime/vllm_gdn_mtp.cu",
            HERE / "signatures.json",
            Path(__file__),
        ]
    ):
        digest.update(path.read_bytes())
    cache = (
        Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "tirx_kernels" / "flash_next"
    )
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / digest.hexdigest()
    with (cache / (dest.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.is_dir():
            return dest
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            output = Path(tmp) / "binaries"
            output.mkdir()
            manifest = json.loads((HERE / "signatures.json").read_text())
            for src in sorted([*HERE.glob("*.cu"), HERE / "runtime/vllm_gdn_mtp.cu"]):
                name = src.stem
                if name in manifest:
                    binary = output / (name + ".cubin")
                    flags = ["-std=c++17"]
                else:
                    binary = output / (name + ".sm_107a.cubin")
                    flags = ["-O3", "-ftz=true", "-prec-div=false", "-prec-sqrt=false", "-lineinfo"]
                subprocess.run(
                    ["nvcc", "-arch=sm_107a", "-cubin", *flags, str(src), "-o", str(binary)],
                    check=True,
                )
                checksum = hashlib.sha256(binary.read_bytes()).hexdigest()
                if name in manifest:
                    manifest[name]["cubin_sha256"] = checksum
                else:
                    (output / (name + ".json")).write_text(json.dumps({"cubin_sha256": checksum}))
            (output / "kernels.json").write_text(json.dumps(manifest))
            output.rename(dest)
    return dest


if __name__ == "__main__":
    print(binaries())
