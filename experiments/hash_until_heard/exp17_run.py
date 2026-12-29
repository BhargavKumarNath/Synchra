"""Experiment 17: the listener on news summaries, with five kinds of knowledge.

uv run python -m experiments.hash_until_heard.exp17_run --split test --part 0 --parts 4
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.hash_until_heard.data import CASES, knowledge, stories, zipped
from experiments.paths import ROWS
from huh.listener import VERSION, Listener, Manner
from huh.model import mind
from huh.protocol import Speaker


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--minds", default="smol,qwen,gpt2")
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--stream", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROWS / "huh.jsonl")
    args = parser.parse_args()
    torch.set_num_threads(1)
    np.seterr(over="ignore")
    out, done = args.out, set()
    if out.exists():
        rows = [json.loads(x) for x in out.read_text().splitlines()]
        rows = [r for r in rows if r.get("version", 1) == VERSION]
        done = {(r["split"], r["mind"], r["case"], r["i"], r["stream"]) for r in rows}
    pairs = stories(args.split, args.n)
    manner = Manner(stream=args.stream, minutes=15 if args.stream else np.inf)
    for name in args.minds.split(","):
        for i in range(args.first + args.part, len(pairs), args.parts):
            for case in args.cases.split(","):
                if (args.split, name, case, i, args.stream) in done:
                    continue
                text, context = " " + pairs[i][1], knowledge(case, i, pairs)
                start = time.time()
                got = Listener(mind(name), context, manner).hear(Speaker(text))
                row = {
                    "split": args.split,
                    "mind": name,
                    "case": case,
                    "i": i,
                    "version": VERSION,
                    "stream": args.stream,
                    "bytes": len(text.encode()),
                    "surprise": round(
                        float(mind(name).surprise(context, text).sum()), 2
                    ),
                    "brotli_bits": zipped(pairs[i][1]),
                    **got,
                    "seconds": round(time.time() - start, 1),
                }
                with out.open("a") as file:
                    file.write(json.dumps(row) + "\n")
                print(
                    name,
                    i,
                    case,
                    row["surprise"],
                    row["answer_bits"],
                    row["question_bits"],
                    got["heard"],
                    got["right"],
                    row["seconds"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
