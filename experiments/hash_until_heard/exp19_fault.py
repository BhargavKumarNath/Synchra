"""Watch the old listener refuse to ask because of rounding (Experiment 19).

uv run python -m experiments.hash_until_heard.exp19_fault audit 15      # ending 15 of Experiment 18
uv run python -m experiments.hash_until_heard.exp19_fault test 84       # ending 84 of Experiment 19. Also 60, 72, 78, 85, 92
"""

import json
import sys

from experiments.hash_until_heard import exp18_audit, exp19_run
from experiments.paths import ROWS
from experiments.rows import read
from huh.listener import Listener, Manner
from huh.model import Mind
from huh.protocol import STEPS, Speaker


class Watched(Listener):
    """The listener of Experiment 17, unchanged. It also counts its refusals when lost."""

    def _where(self, share, demand):
        step = super()._where(share, demand)
        if demand == 0.0:
            ahead = [s for s in STEPS if 0 < self.at + s < self.size]
            if ahead:
                worth = [self._useful(self.at + s, 8, share) for s in ahead]
                self.seen.append((step is None, float(max(worth))))
        return step


def main() -> None:
    source, i = sys.argv[1], int(sys.argv[2])
    if (source, i) in {(r["source"], r["i"]) for r in read("huh_safe_fault")}:
        sys.exit("this ending is already in results/rows/huh_safe_fault.jsonl")
    texts = (
        exp18_audit.endings()
        if source == "audit"
        else exp19_run.endings("test", range(i, i + 1))
    )
    _, mind, *_, context, text = next(t for t in texts if t[-3] == i)
    listener = Watched(Mind(mind), context, Manner(minutes=15))
    listener.seen = []
    got = listener.hear(Speaker(text))
    refused = [worth for no, worth in listener.seen if no]
    row = {"source": source, "i": i, "heard": got["heard"], "stories": got["stories"]}
    row |= {"questions": len(got["questions"]), "lost": len(listener.seen)}
    row |= {"refused": len(refused), "lowest": min(refused, default=None)}
    row |= {"highest": max(refused, default=None)}
    with (ROWS / "huh_safe_fault.jsonl").open("a") as file:
        file.write(json.dumps(row) + "\n")
    print(row)


if __name__ == "__main__":
    main()
