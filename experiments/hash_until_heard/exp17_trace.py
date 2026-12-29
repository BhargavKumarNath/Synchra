"""Experiment 17: writes down whole conversations, one row per question.

uv run python -m experiments.hash_until_heard.exp17_trace 28
"""

import json
import sys

import numpy as np
import torch

from experiments.hash_until_heard.data import CASES, knowledge, stories
from experiments.paths import ROWS
from experiments.rows import read
from huh.listener import Listener, Manner
from huh.model import mind
from huh.protocol import Speaker


class Traced(Listener):
    """A listener that notes what it believed before each question."""

    def _drop(self, position: int, turn: int, bits: int, value: int) -> None:
        share = np.exp2((self.l_bel - self.l_bel.max()).astype(np.float64))
        share /= share.sum()
        leaf, _, _ = self._leader(share)
        texts: dict[bytes, float] = {}
        for x in np.argsort(-share)[:2000]:
            text = self._bytes(x)
            texts[text] = texts.get(text, 0.0) + float(share[x])
        best = sorted(texts.items(), key=lambda kv: -kv[1])[:3]
        self.log.append(
            {
                "position": position,
                "bits": bits,
                "answer": value,
                "G": round(self._useful(position, bits, share), 2),
                "stories": len(share),
                "leader": ""
                if leaf is None
                else self._bytes(leaf).decode("utf8", "replace"),
                "best": [[t.decode("utf8", "replace"), round(s, 3)] for t, s in best],
            }
        )
        super()._drop(position, turn, bits, value)


if __name__ == "__main__":
    torch.set_num_threads(1)
    np.seterr(over="ignore")
    i, pairs = int(sys.argv[1]), stories("test", 48)
    done = {(r["i"], r["case"]) for r in read("huh_trace")}
    for case in CASES:
        if (i, case) in done:
            continue
        listener = Traced(mind("smol"), knowledge(case, i, pairs), Manner())
        listener.log = []
        got = listener.hear(Speaker(" " + pairs[i][1]))
        row = {"i": i, "mind": "smol", "case": case, "message": pairs[i][1], **got}
        with (ROWS / "huh_trace.jsonl").open("a") as file:
            file.write(json.dumps(row | {"trace": listener.log}) + "\n")
