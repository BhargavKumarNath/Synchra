"""Audit of Experiment 17 (Experiment 18). Imports huh.py and changes nothing in it.

    uv run huh_audit.py maths                      # checks the propositions on random beliefs
    uv run huh_audit.py run JOB --part 0 --parts 4 # JOB is one of the names in JOBS
    uv run huh_audit.py prompts                    # a stronger prompt for the shared model

In every run the listener lives in a process of its own. It gets its context, the length of the
text, and the answers to its questions. The text never enters that process.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import string
import time
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

import huh

OUT = Path("results/rows/huh_audit.jsonl")


# ---------------------------------------------------------------- the maths


def bound(q: np.ndarray, b: int) -> float:
    """G of Experiment 17. `q` holds the shares of the versions that reach the position."""
    return float((q * (b - np.log2(1 + q * (2**b - 1)))).sum())


def exact(q: np.ndarray, bucket: np.ndarray, b: int) -> float:
    """What the answer really tells: its entropy, less the noise from stories that fall short."""
    short = max(0.0, 1 - q.sum())
    p = np.bincount(bucket, q, minlength=2**b) + short / 2**b
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum() - short * b)


def collision(q: np.ndarray, b: int) -> float:
    """The rule of version 1, times the belief that has reached the position."""
    there = q.sum()
    return float(there * (b - np.log2(1 + (2**b - 1) * (q**2).sum() / there)))


def maths() -> None:
    """Proposition 1: collision bound <= G <= E[exact] <= min(b, H), over random hashes."""
    rng, worst, gaps = np.random.default_rng(0), np.inf, []
    for trial in range(400):
        b, n = int(rng.choice([2, 4, 6, 8])), int(rng.integers(1, 2000))
        q = rng.dirichlet(np.full(n, rng.choice([0.01, 0.1, 1.0])))
        q = q[q > 1e-30] * (1 - rng.choice([0, rng.random()]))  # some fall short
        got = [exact(q, rng.integers(0, 2**b, len(q)), b) for _ in range(200)]
        middle, error = np.mean(got), np.std(got) / 200**0.5
        g, entropy = bound(q, b), float(-(q * np.log2(q)).sum())
        if (short := 1 - q.sum()) > 1e-12:
            entropy -= short * np.log2(short)
        slack = (g - collision(q, b), middle - g + 4 * error, min(b, entropy) - middle)
        assert np.isfinite(slack).all()
        worst = min(worst, *slack)
        gaps.append((g, middle, b))
    g, middle, b = np.array(gaps).T
    print("smallest slack in the chain", worst, "(must not be below about -1e-9)")
    print("mean of exact - G", (middle - g).mean(), "largest", (middle - g).max())
    # stories that fall short but turn into a version that is already there break the bound
    print("counterexample: G", bound(np.array([0.5]), 8), "while the truth is 0")


# ---------------------------------------------------------------- listeners


class Noted(huh.Listener):
    """The listener of Experiment 17, which also notes what it believed before each question."""

    def __init__(self, mind, context, **changes):
        super().__init__(mind, context, huh.Manner(**changes))

    def hear(self, speaker) -> dict:
        self.notes, self.last = [], b""
        got = super().hear(speaker)
        got["text"] = self.last if got["heard"] else None
        got["log"] = [self._judge(*note) for note in self.notes] if got["heard"] else []
        return got

    def _bytes(self, leaf: int) -> bytes:
        self.last = super()._bytes(leaf)
        return self.last

    def _versions(
        self, length: int, share: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The texts up to `length` that some story has reached, and the belief in each."""
        part, power, up = self.mind.part, self.mind.power, np.array(self.parent)
        s_len, s_hash = np.array(self.s_len), np.array(self.s_hash, np.uint64)
        start, begin = s_len[up], s_len[self.l_slot]
        start[0] = self.size
        s = np.flatnonzero((start < length) & (s_len >= length))
        x = np.flatnonzero((begin < length) & (self.l_len >= length))
        k, n = length - start[s], length - begin[x]
        inner = s_hash[up[s]] * power[k] + part[k, np.array(self.token)[s]]
        outer = s_hash[self.l_slot[x]] * power[n] + part[n, self.l_tok[x]]
        text, version = np.unique(np.concatenate([inner, outer]), return_inverse=True)
        return text, np.bincount(
            version, np.concatenate([self.mass[s], share[x]]), len(text)
        )

    def _drop(self, position: int, turn: int, bits: int, value: int) -> None:
        share = np.exp2((self.l_bel - self.l_bel.max()).astype(np.float64))
        share /= share.sum()
        text, q = self._versions(position, share)
        self.notes.append((position, turn, bits, value, text, q))
        super()._drop(position, turn, bits, value)

    def _judge(self, position, turn, bits, value, text, q) -> list:
        """After the talk, once the text is known: what was expected and what was learned."""
        bucket = huh.answer(text, position, turn, bits).astype(np.int64)
        p = q[bucket == value].sum() + max(0.0, 1 - q.sum()) / 2**bits
        true = np.flatnonzero(text == np.uint64(huh.rolling(self.last[:position])))
        reached = float(q[true[0]]) if len(true) else 0.0
        gain = -np.log2(p) - (0 if reached else bits)
        wrong = int((bucket == value).sum()) - len(true)
        row = (bound(q, bits), exact(q, bucket, bits), gain, reached, q.sum())
        return [position, bits, *(round(float(v), 4) for v in row), len(q), wrong]


class Entropy(Noted):
    """Rival rule: the entropy of the versions, at most b. Ignores that wrong versions collide."""

    def _useful(self, length, bits, share):
        _, q = self._versions(length, share)
        q = q[q > 0]
        return float((q * np.minimum(bits, -np.log2(q))).sum())


class Collision(Noted):
    """Rival rule: the collision bound, close to version 1 of the listener."""

    def _useful(self, length, bits, share):
        _, q = self._versions(length, share)
        return collision(q, bits) if q.sum() > 0 else 0.0


class Plain(Noted):
    """Rival rule without a formula: 10 bytes on, once most belief has got there. Lost: 10 back.
    It gives up after 15 minutes."""

    def _where(self, share, demand):
        lost = demand == 0.0 and self.at > 10
        if lost:
            return -10
        if self.at + 10 >= self.size:
            return 0
        there = self._versions(self.at + 10, share)[1].sum()
        return 10 if there >= 0.7 or demand < 2.5 else None


class Ladder(Noted):
    """No positions at all. The speaker sends hashes in a fixed public order, in growing batches,
    and the listener only says "more" or "done": one bit per batch."""

    grow, effort, opening = 1.35, 400, 2

    @staticmethod
    def schedule(size: int) -> list[int]:
        """The end of the text, its middle, its quarters and so on."""
        out, step = [size], size / 2
        while step >= 1:
            k = np.arange(1, size / step, 2) * step
            out += [int(p) for p in k if int(p) not in out and int(p) > 0]
            step /= 2
        return out

    def hear(self, speaker) -> dict:
        m, self.size = self.manner, len(speaker.text)
        self.notes, self.last = [], b""
        self.asked, self.useful, self.restarts = [], 0.0, 0
        self._begin()
        queue, total, batches, count, text = self.schedule(self.size), 0, 0, 0, None
        while queue and total < m.patience and text is None:
            count = max(
                self.opening if not count else count + 1, int(count * self.grow)
            )
            batch, new = [], count - len(self.asked)
            for position in queue[:new]:
                bits, turn = (m.seal if not self.asked and not batch else m.reply), 0
                turn = len(self.asked) + len(batch)
                batch.append(
                    (position, turn, bits, speaker.reply(position, turn, bits))
                )
            queue, batches, used = queue[new:], batches + 1, 0
            self._take(batch)
            while used < self.effort and len(self.l_bel):
                share = np.exp2((self.l_bel - self.l_bel.max()).astype(np.float64))
                share /= share.sum()
                leaf, heard, _ = self._leader(share)
                if leaf is not None and heard == self.size:
                    texts = self._texts()
                    same = (self.l_len == self.size) & (texts == texts[leaf])
                    if 1 - share[same].sum() < 2.0**-m.sure:
                        text = self._bytes(leaf)
                        break
                used += self._think(self.l_len < self.size, m.batch)
                if not len(self.l_bel):
                    self._look(0)
            total += used
        return {
            "heard": text is not None,
            "answer_bits": huh.LENGTH_BITS + sum(a[2] for a in self.asked),
            "question_bits": batches,  # one bit each: "more" or "done"
            "questions": [0] * batches,
            "useful": 0.0,
            "stories": total,
            "restarts": 0,
            "text": text,
            "log": [],
        }

    def _take(self, batch: list[tuple]) -> None:
        """Take in several answers at once, then look at every next word again."""
        for one in batch:
            self.asked.append(one)
        size, up = np.array(self.s_len), np.array(self.parent)
        token, state = np.array(self.token), np.array(self.s_hash, np.uint64)
        start = np.where(up < 0, 0, size[up])
        for position, turn, bits, value in batch:
            cross = np.flatnonzero((size >= position) & (start < position))
            k = position - start[cross]
            h = state[up[cross]] * self.mind.power[k] + self.mind.part[k, token[cross]]
            self.dead[cross[huh.answer(h, position, turn, bits) != value]] = True
        for s in range(1, len(up)):
            self.dead[s] |= self.dead[up[s]]
        self._forget()
        self._look(0)


KINDS = {
    "G": Noted,
    "G, 15 minutes": partial(Noted, minutes=15),
    "entropy": Entropy,
    "collision": Collision,
    "plain": partial(Plain, minutes=15),  # as in the ablation of Experiment 17
    "ladder": Ladder,
    # the same listener with other sizes: more bits per answer, and more reading before it asks
    "4 bits": partial(Noted, enough=2.0, reply=4, asks=400, minutes=15),
    "12 bits": partial(
        Noted, enough=8.0, reply=12, dream=6000, most=60_000, minutes=30
    ),
    "16 bits": partial(
        Noted, enough=11.0, reply=16, dream=12_000, most=120_000, minutes=30
    ),
}


# ---------------------------------------------------------------- two processes


class Length:
    """All that the listener's process knows about the text."""

    def __init__(self, size: int):
        self.size = size

    def __len__(self) -> int:
        return self.size


class Remote:
    def __init__(self, line, size: int):
        self.line, self.text = line, Length(size)

    def reply(self, position: int, turn: int, bits: int) -> int:
        self.line.send(("ask", (position, turn, bits)))
        return self.line.recv()


def listen(line) -> None:
    """The listener's process."""
    torch.set_num_threads(1)
    np.seterr(over="ignore", divide="ignore")
    while (job := line.recv()) is not None:
        name, kind, context, size = job
        listener = KINDS[kind](huh.mind(name), context)
        line.send(("done", listener.hear(Remote(line, size))))


def talk(line, name: str, kind: str, context: str, text: str) -> dict:
    """The speaker's side. It counts the bits it sends by itself."""
    speaker, sent = huh.Speaker(text), huh.LENGTH_BITS
    line.send((name, kind, context, len(speaker.text)))
    while True:
        what, data = line.recv()
        if what == "done":
            break
        sent += data[2]
        line.send(speaker.reply(*data))
    found = data.pop("text")
    if found is not None and found != speaker.text:
        data["accepted"] = found.decode(errors="replace")
    data.pop("right", None)
    assert data["answer_bits"] == sent
    return data | {"right": found == speaker.text}


# ---------------------------------------------------------------- the jobs


def decoy(message: str) -> str | None:
    """The same message with one digit changed, or None if it has no number."""
    spots = [m.start() for m in re.finditer(r"\d", message)]
    if not spots:
        return None
    at = spots[len(spots) // 2]
    return message[:at] + str((int(message[at]) + 3) % 10) + message[at + 1 :]


def news(
    split: str, spots: range, minds: list, kinds: list, cases: list
) -> list[tuple]:
    pairs = huh.stories(split, 72)
    return [
        (split, name, kind, case, i, huh.knowledge(case, i, pairs), " " + pairs[i][1])
        for i in spots
        for name in minds
        for case in cases
        for kind in kinds
    ]


def replay() -> list[tuple]:
    """17b again, for the first 4 messages."""
    return news("test", range(24, 28), ["smol", "gpt2"], ["G"], list(huh.CASES))


def decoys() -> list[tuple]:
    pairs, out = huh.stories("test", 72), []
    for i, (_, message) in enumerate(pairs):
        if i >= 24 and (copy := decoy(message)) and len(out) < 20:
            context = f"First version: {copy}\n\nFinal version:"
            out.append(("test", "smol", "G", "decoy", i, context, " " + message))
    return out


def endings() -> list[tuple]:
    """A stress test of the last check. The listener holds the message, but the real one ends in
    8 random letters and digits, which the model finds almost impossible."""
    out = []
    for i, (_, message) in enumerate(huh.stories("val", 40)):
        code = random.Random(i).choices(string.ascii_lowercase + string.digits, k=8)
        text = f" {message.rsplit(' ', 1)[0]} {''.join(code)}"
        context = f"First version: {message}\n\nFinal version:"
        out.append(("val", "smol", "G, 15 minutes", "ending", i, context, text))
    return out


def papers() -> list[tuple]:
    """Abstracts that are newer than all three models. See Experiment 18."""
    out = []
    lines = Path("results/rows/huh_papers.jsonl").read_text().splitlines()
    for i, row in enumerate(map(json.loads, lines)):
        message, words = row["message"], f"{row['title']} {row['rest']}"
        copy = huh.roughen(message, words, i)
        for case, context in (
            ("nothing", "Paper abstract:"),
            ("article", f"{row['title']}\n\n{row['rest']}\n\nThe abstract begins:"),
            ("rough copy", f"First version: {copy}\n\nFinal version:"),
            ("exact copy", f"First version: {message}\n\nFinal version:"),
        ):
            out.append(("arxiv", "smol", "G", case, i, context, " " + message))
    return out


JOBS = {
    "replay": replay,
    "decoys": decoys,
    "papers": papers,
    "endings": endings,
    "rules": lambda: news(
        "test",
        range(48, 56),
        ["smol"],
        ["G", "entropy", "collision", "plain"],
        ["article", "rough copy", "nothing"],
    ),
    "replay_qwen": lambda: news(
        "test", range(24, 28), ["qwen"], ["G"], list(huh.CASES)
    ),
    "sizes": lambda: news(
        "val",
        range(4),
        ["smol"],
        ["G", "4 bits", "12 bits", "16 bits"],
        ["article", "rough copy", "nothing"],
    ),
    "ladder_dev": lambda: news("val", range(4), ["smol"], ["ladder"], list(huh.CASES)),
}


def run(job: str, part: int, parts: int, out: Path) -> None:
    torch.set_num_threads(1)
    np.seterr(over="ignore")
    rows = [json.loads(x) for x in out.read_text().splitlines()] if out.exists() else []
    keys = ("job", "split", "mind", "kind", "case", "i")
    done = {tuple(r[k] for k in keys) for r in rows}
    ours, theirs = get_context("spawn").Pipe()
    child = get_context("spawn").Process(target=listen, args=(theirs,), daemon=True)
    child.start()
    theirs.close()
    for split, name, kind, case, i, context, text in JOBS[job]()[part::parts]:
        if (job, split, name, kind, case, i) in done:
            continue
        start = time.time()
        got = talk(ours, name, kind, context, text)
        row = dict(zip(keys, (job, split, name, kind, case, i), strict=True))
        row |= {"bytes": len(text.encode()), "brotli_bits": huh.zipped(text.strip())}
        row |= got | {"seconds": round(time.time() - start, 1)}
        with out.open("a") as file:
            file.write(json.dumps(row) + "\n")
        bits = row["answer_bits"] + row["question_bits"]
        print(job, name, kind, case, i, round(bits), len(row["questions"]), end=" ")
        print(row["heard"], row["right"], row["seconds"], flush=True)
    ours.send(None)
    child.join()


# ---------------------------------------------------------------- ideal prices


def prompts(part: int, parts: int) -> None:
    """The surprise of the new papers, and a better prompt for the shared model: three summaries
    of the development split, which both sides could agree on beforehand."""
    torch.set_num_threads(1)
    shots = "\n\n".join(f"News summary: {m}" for _, m in huh.stories("val", 40)[-3:])
    pairs, out = huh.stories("test", 48), Path("results/rows/huh_prompts.jsonl")
    jobs = [("arxiv", n, i, case, c, t) for _, n, _, case, i, c, t in papers()]
    for name, end in (("smol", 48), ("gpt2", 48), ("qwen", 36)):
        for i in range(24, end):
            context, text = f"{shots}\n\nNews summary:", " " + pairs[i][1]
            jobs.append(("test", name, i, "three shots", context, text))
    done = out.read_text() if out.exists() else ""
    for split, name, i, prompt, context, text in jobs[part::parts]:
        row = json.dumps({"split": split, "mind": name, "i": i, "prompt": prompt})[:-1]
        if row not in done:
            bits = float(huh.mind(name).surprise(context, text).sum())
            with out.open("a") as file:
                file.write(f'{row}, "bits": {bits:.2f}}}\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("maths", "run", "prompts"))
    parser.add_argument("job", nargs="?", choices=tuple(JOBS))
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.what == "maths":
        maths()
    elif args.what == "prompts":
        prompts(args.part, args.parts)
    else:
        run(args.job, args.part, args.parts, args.out)
