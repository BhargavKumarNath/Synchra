"""Reads the raw rows. See results/README.md for what each file holds."""

import json

from experiments.paths import ROWS


def read(name: str) -> list[dict]:
    """All rows of results/rows/NAME.jsonl, or none if the file is missing.

    A few runs were scored twice and left two equal rows. Exact copies count once.
    """
    path = ROWS / f"{name}.jsonl"
    lines = path.read_text().splitlines() if path.exists() else []
    return [json.loads(line) for line in dict.fromkeys(lines)]
