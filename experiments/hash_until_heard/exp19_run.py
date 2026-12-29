"""Experiment 19: the safe version against the listener of Experiment 17.

    uv run python -m experiments.hash_until_heard.exp19_run JOB --part 0 --parts 4

JOB is one of the names in JOBS. As in the audit, the listener lives in a process of its own.
"""

from __future__ import annotations

import argparse
import json
import random
import string
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from experiments.hash_until_heard import data
from experiments.hash_until_heard.exp18_audit import Length, Noted
from experiments.paths import ROWS
from huh import model as models
from huh.protocol import LENGTH_BITS, TAG_BITS, SafeSpeaker
from huh.safe import Care, SafeListener

OUT = ROWS / "huh_safe.jsonl"


# ---------------------------------------------------------------- two processes, as in the audit

KINDS = {
    "old": None,  # the listener of Experiment 17
    "no escape": {
        "care": Care(window=0)
    },  # the tag and the repaired rounding, nothing else
    "safe": {},
    # A stress test of the tag: a listener that accepts on weak evidence, with and without it
    "careless": {"seal": 2, "sure": 1.0},
    "careless, no tag": {"seal": 2, "sure": 1.0, "care": Care(tag=False)},
}


class Remote:
    """The listener's end of the line. It holds the length of the text and nothing else."""

    def __init__(self, line, size: int):
        self.line, self.text = line, Length(size)

    def __getattr__(self, what: str):
        def ask(*args):
            self.line.send((what, args))
            return self.line.recv()

        return ask


def listen(line) -> None:
    torch.set_num_threads(1)
    np.seterr(over="ignore", divide="ignore")
    while (job := line.recv()) is not None:
        name, kind, context, size, minutes = job
        mind, changes = (
            models.mind(name),
            KINDS.get(kind) if isinstance(kind, str) else {},
        )
        if changes is None:
            listener = Noted(mind, context, minutes=minutes)
        else:
            if isinstance(kind, dict):  # settings to try, from the command line
                care = {k: v for k, v in kind.items() if k in Care.__annotations__}
                rest = {k: v for k, v in kind.items() if k not in care}
                changes = rest | {"care": Care(**care)}
            listener = SafeListener(mind, context, **{"minutes": minutes, **changes})
        got = listener.hear(Remote(line, size))
        got.pop("log", None)
        line.send(("done", got))


def talk(line, name: str, kind, context: str, text: str, minutes: float) -> dict:
    """The speaker's side. It counts the bits it sends by itself."""
    speaker, sent = SafeSpeaker(text), LENGTH_BITS
    line.send((name, kind, context, len(speaker.text), minutes))
    while True:
        what, args = line.recv()
        if what == "done":
            break
        reply = getattr(speaker, what)(*args)
        sent += {"reply": args[-1], "tag": TAG_BITS, "spell": 0}[what]
        sent += 8 * len(reply) if what == "spell" else 0
        line.send(reply)
    found = args.pop("text")
    if found is not None and found != speaker.text:
        args["accepted"] = found.decode(errors="replace")
    assert args["answer_bits"] == sent
    return args | {"right": found == speaker.text}


# ---------------------------------------------------------------- the jobs


def code(seed: int, n: int) -> str:
    return "".join(
        random.Random(seed).choices(string.ascii_lowercase + string.digits, k=n)
    )


def endings(split: str, spots: range, inside: bool = False) -> list[tuple]:
    """The stress test of Experiment 18: the last word becomes 8 random letters and digits.
    With `inside` it is a word in the middle. The listener holds the message without the code."""
    pairs, out = data.stories(split, spots.stop), []
    for i in spots:
        words = pairs[i][1].split()
        words[len(words) // 2 if inside else -1] = code(i, 8)
        context = f"First version: {pairs[i][1]}\n\nFinal version:"
        case = "code inside" if inside else "ending"
        out.append((split, "smol", case, i, context, " " + " ".join(words)))
    return out


def gibberish(n: int) -> list[tuple]:
    """Nothing to predict at all: 60 random letters and digits."""
    context = "News summary:"
    return [
        ("made", "smol", "gibberish", i, context, code(1000 + i, 60)) for i in range(n)
    ]


def news(split: str, spots: range, mind: str) -> list[tuple]:
    pairs = data.stories(split, spots.stop + 1)
    return [
        (split, mind, case, i, data.knowledge(case, i, pairs), " " + pairs[i][1])
        for i in spots
        for case in data.CASES
    ]


JOBS = {  # name: (texts, kinds). Test messages 56 to 123 were never used before
    "endings": (lambda: endings("test", range(56, 96)), ["old", "no escape", "safe"]),
    "news": (lambda: news("test", range(96, 104), "smol"), ["old", "safe"]),
    "news_gpt2": (lambda: news("test", range(96, 104), "gpt2"), ["old", "safe"]),
    "news_qwen": (lambda: news("test", range(96, 100), "qwen"), ["old", "safe"]),
    "inside": (lambda: endings("test", range(104, 124), True), ["safe"]),
    "gibberish": (lambda: gibberish(10), ["safe"]),
    "careless": (
        lambda: endings("test", range(56, 76)),
        ["careless", "careless, no tag"],
    ),
}
MINUTES = 15


def run(job: str, part: int, parts: int, out: Path, kinds: dict) -> None:
    np.seterr(over="ignore")
    rows = [json.loads(x) for x in out.read_text().splitlines()] if out.exists() else []
    keys = ("job", "split", "mind", "case", "i", "kind")
    done = {tuple(r[k] for k in keys) for r in rows}
    ours, theirs = get_context("spawn").Pipe()
    child = get_context("spawn").Process(target=listen, args=(theirs,), daemon=True)
    child.start()
    theirs.close()
    texts, names = JOBS[job]
    for split, mind, case, i, context, text in texts()[part::parts]:
        for kind in kinds or names:
            key = (job, split, mind, case, i, kind)
            if key in done:
                continue
            start = time.time()
            got = talk(ours, mind, kinds.get(kind, kind), context, text, MINUTES)
            row = dict(zip(keys, key, strict=True)) | {"bytes": len(text.encode())}
            row |= {"brotli_bits": data.zipped(text.strip())} | got
            row["seconds"] = round(time.time() - start, 1)
            with out.open("a") as file:
                file.write(json.dumps(row) + "\n")
            bits = round(row["answer_bits"] + row["question_bits"])
            spells = [q for q in row["questions"] if isinstance(q, list)]
            print(*key, bits, len(row["questions"]), spells, end=" ")
            print(row["heard"], row["right"], row["seconds"], flush=True)
    ours.send(None)
    child.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=tuple(JOBS))
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--kinds", default="{}", help="settings to try, as JSON")
    args = parser.parse_args()
    run(args.job, args.part, args.parts, args.out, json.loads(args.kinds))
