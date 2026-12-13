# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / ".scratch" / "example-results"


def hashes(name):
    from examples import example

    return example.file_hashes(name, os.environ.get(example.VARIANT_ENV))


def save(name, command, **fields):
    stamp = datetime.datetime.now(datetime.UTC).isoformat()
    evidence = {
        "example": name,
        "command": command,
        "timestamp": stamp,
        "files": hashes(name),
        "variant": os.environ.get("MK_EXAMPLE_VARIANT"),
        **fields,
    }
    out = RESULTS / name / f"{command}-{stamp.replace(':', '')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, indent=1, default=str) + "\n")
    print(f"evidence={out.relative_to(ROOT)}", flush=True)
    return evidence


def latest(name, command):
    files = sorted((RESULTS / name).glob(f"{command}-*.json"))
    return json.loads(files[-1].read_text()) if files else None


def table(header, rows):
    widths = [max(len(str(x)) for x in column) for column in zip(header, *rows)]
    for line in (header, *rows):
        print("  ".join(str(x).ljust(w) for x, w in zip(line, widths)).rstrip(), flush=True)
