"""Hears stored conversations again and compares every question and every bit with the stored row.

    uv run python -m scripts.replay            # 20 news runs and 8 surprising endings
    uv run python -m scripts.replay --quick    # 4 short ones, about 2 minutes
    uv run python -m scripts.replay --frozen DIR    # also runs the code of the tag, see below

Needs `uv run python scripts/fetch_assets.py huh`, or `method` for --quick. Another kind of
processor can round differently and then ask other questions. The text must still be right.

To tell rounding from a change in the code, DIR holds the code as it was before the package
existed, and both run on this machine. Then every question and every bit must be the same:

    git worktree add DIR research-log-final && ln -s "$PWD/hf_cache" DIR/hf_cache
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments.hash_until_heard import data, exp19_run
from experiments.rows import read
from huh.listener import Listener, Manner
from huh.model import mind
from huh.protocol import SafeSpeaker, Speaker
from huh.safe import SafeListener


def jobs(quick: bool) -> list[tuple]:
    """(listener, model, case, message) of rows in huh.jsonl and huh_safe.jsonl."""
    if quick:
        return [("old", "smol", "exact copy", i) for i in (24, 25)] + [
            ("safe", "smol", "ending", i) for i in (60, 72)
        ]
    news = [
        ("old", name, case, i)
        for name, i in (("smol", 24), ("smol", 25), ("gpt2", 24), ("qwen", 24))
        for case in data.CASES
    ]
    return news + [("safe", "smol", "ending", i) for i in range(56, 64)]


def stored(kind: str, name: str, case: str, i: int) -> dict:
    if kind == "old":
        rows = [r for r in read("huh") if r.get("version") == 2 and not r.get("stream")]
    else:
        rows = [
            r for r in read("huh_safe") if r["kind"] == kind and r["job"] == "endings"
        ]
    return next(r for r in rows if (r["mind"], r["case"], r["i"]) == (name, case, i))


def hear(kind: str, name: str, case: str, i: int) -> dict:
    if kind == "old":
        pairs = data.stories("test", 48)
        context, text = data.knowledge(case, i, pairs), " " + pairs[i][1]
        return Listener(mind(name), context, Manner()).hear(Speaker(text))
    *_, context, text = exp19_run.endings("test", range(i, i + 1))[0]
    got = SafeListener(mind(name), context, minutes=60).hear(SafeSpeaker(text))
    return got | {"right": got["text"] == text.encode()}


FROZEN = """
import json, sys
import numpy as np, torch
import huh, huh_safe
assert huh.__file__.endswith("huh.py"), huh.__file__
torch.set_num_threads(1)
np.seterr(over="ignore", divide="ignore")
kind, name, case, i = json.loads(sys.argv[1])
if kind == "old":
    pairs = huh.stories("test", 48)
    context, text = huh.knowledge(case, i, pairs), " " + pairs[i][1]
    got = huh.Listener(huh.mind(name), context, huh.Manner()).hear(huh.Speaker(text))
else:
    *_, context, text = huh_safe.endings("test", range(i, i + 1))[0]
    listener = huh_safe.Listener(huh.mind(name), context, minutes=60)
    got = listener.hear(huh_safe.Speaker(text))
print(json.dumps([got["questions"], got["answer_bits"], got["question_bits"]], default=int))
"""


def frozen(folder: Path, job: tuple) -> dict:
    """The same conversation with the code in `folder`, in a process of its own."""
    command = [sys.executable, "-c", FROZEN, json.dumps(job)]
    done = subprocess.run(
        command, cwd=folder, check=True, stdout=subprocess.PIPE, text=True
    )
    values = json.loads(done.stdout.splitlines()[-1])
    return dict(zip(("questions", "answer_bits", "question_bits"), values, strict=True))


def alike(a: dict, b: dict) -> bool:
    bits = [r["answer_bits"] + r["question_bits"] for r in (a, b)]
    return a["questions"] == b["questions"] and abs(bits[0] - bits[1]) < 1e-6


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--frozen", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    np.seterr(over="ignore", divide="ignore")
    wrong = 0
    for job in jobs(args.quick)[args.part :: args.parts]:
        before = frozen(args.frozen, job) if args.frozen else None
        start, row, got = time.time(), stored(*job), hear(*job)
        bits = [r["answer_bits"] + r["question_bits"] for r in (row, got)]
        wrong += not got["right"]
        words = [
            "right" if got["right"] else "NOT RIGHT",
            "as stored" if alike(row, got) else "not as stored",
            f"stored {bits[0]:.1f} now {bits[1]:.1f}",
        ]
        if before:
            wrong += not alike(before, got)
            words.append("as frozen" if alike(before, got) else "NOT AS FROZEN")
        print(*job, *words, f"{time.time() - start:.0f} s", sep=", ", flush=True)
    sys.exit(wrong > 0)


if __name__ == "__main__":
    main()
