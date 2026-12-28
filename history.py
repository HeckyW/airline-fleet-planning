"""Portable, finite JSON reports. No raw prompts, model traces or credentials."""

import json
from hashlib import sha256
from pathlib import Path

from prepare import DATA


def input_hashes():
    return {
        p: sha256((DATA / p).read_bytes()).hexdigest()
        for p in ("schedule.csv", "loads.csv", "shocks.csv")
    }


def encode(report):
    return json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False)


def save(path, report):
    Path(path).write_text(encode(report) + "\n", encoding="utf-8")
