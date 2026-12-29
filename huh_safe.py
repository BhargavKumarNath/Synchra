"""Hash Until Heard, safe version (Experiment 19). Imports huh.py and changes nothing in it.

Two things are new. A text is accepted only after a tag: a 20-bit hash of the whole text that is
never used to search, so a wrong text passes with probability 2**-20, whatever the model believes.
And a listener that makes no progress can ask for the next few bytes as they are.

    uv run huh_safe.py JOB --part 0 --parts 4      # JOB is one of the names in JOBS
    uv run huh_safe.py report
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import string
import time
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

import huh
from huh_audit import Length, Noted

OUT = Path("results/huh_safe.jsonl")
TAG_BITS = 20
TAGS = 4  # tags per text at most, so a wrong text is accepted with probability <= 4 / 2**20
# Two new questions join the price table: "the tag", about once per text, and "spell it out".
TAG, SPELL = "tag", "spell"
COUNTS = {**huh.COUNTS, TAG: 85, SPELL: 17}


def price(question) -> float:
    return float(np.log2(sum(COUNTS.values()) / COUNTS[question]))


def tag(text: bytes, turn: int) -> int:
    """A fresh hash for every try, unrelated to the hashes that guide the search."""
    digest = hashlib.blake2b(text, digest_size=8, key=b"tag %d" % turn).digest()
    return int.from_bytes(digest) >> (64 - TAG_BITS)


class Speaker(huh.Speaker):
    """Still no model. It can hash a prefix, hash everything for the tag, and copy bytes."""

    def tag(self, turn: int) -> int:
        return tag(self.text, turn)

    def spell(self, start: int, n: int) -> bytes:
        return self.text[start : start + n]


@dataclass(frozen=True)
class Care:
    """The new settings. Chosen on development messages only."""

    tag: bool = True
    # When hashes stop paying, it asks for bytes. It looks at the bits that its last `window`
    # questions cost (0: never spells) for each byte that became known. More than `waste` is too
    # much. Right after bytes it looks at two questions and wants 8 bits, the price of a copy.
    window: int = 6
    waste: float = 24.0
    opening: int = 4  # bytes that it asks for first. Doubles while hashes do not pay
    worth: float = (
        0.05  # lost, and no question teaches this many bits: ask for bytes too
    )
    known: float = 0.9  # share of belief that makes a beginning count as known
    again: int = (
        2400  # stories that it reads, few at a time, to find back after a new start
    )
    work: float = 1e8  # words that it tests in one look at everything. Noise needs more


class Listener(Noted):
    def __init__(self, mind, context, care: Care = Care(), **changes):
        # The tag carries the safety now, so the answers may be less strict: a first hash of the
        # whole text of 8 bits and not 14, and a guess is worth a tag at a doubt of 1/64.
        super().__init__(mind, context, **{"seal": 8, "sure": 6.0, **changes})
        self.care, self.work = care, 0
        if not hasattr(mind, "letter"):  # letter[k][t] is the k-th byte of token t
            mind.letter = np.zeros((huh.LONGEST + 1, len(mind.bytes)), np.uint8)
            for t, b in enumerate(mind.bytes):
                mind.letter[1 : len(b) + 1, t] = list(b)

    def hear(self, speaker) -> dict:
        m, care, self.size = self.manner, self.care, len(speaker.text)
        self.asked, self.notes, self.last = [], [], b""
        self.spelled: dict[int, int] = {}  # position after the byte: its value
        self.refuted: set[int] = set()  # texts that failed a tag
        self.at, self.useful, self.restarts = 0, 0.0, 0
        self._begin()
        questions, sent, paid = [], huh.LENGTH_BITS, 0.0
        settling = looking = total = tags = 0
        length, text, sealed = care.opening, None, False
        path = [(0.0, 0)]  # bits paid and bytes known, before each question
        window = care.window
        end = time.time() + 60 * m.minutes
        while total < m.patience and len(questions) < m.asks and time.time() < end:
            if not len(self.l_bel):
                self._look(0)
            if not len(self.l_bel):
                if self.restarts == 4:
                    break
                self.restarts += 1
                self._begin()
                settling, looking = -care.again, 0
                path, window, length = [(sent + paid, 0)], care.window, care.opening
            last = max((p for p, *_ in self.asked), default=0)
            share = np.exp2((self.l_bel - self.l_bel.max()).astype(np.float64))
            share /= share.sum()
            behind = self.l_len < last
            lost = share[behind].sum() > m.settled
            if lost and settling < m.think:
                used = self._think(behind, m.ahead if settling < 0 else m.batch)
                settling, total = settling + used, total + used
                continue
            leaf, heard, doubt = self._leader(share)
            finished = leaf is not None and heard == self.size and not lost
            if finished:
                texts = self._texts()
                same = (self.l_len == self.size) & (texts == texts[leaf])
                doubt = 1 - share[same].sum()
            if finished and sealed and doubt < 2.0**-m.sure:
                guess = self._bytes(leaf)
                if care.tag:
                    questions.append(TAG)
                    sent, paid, tags = sent + TAG_BITS, paid + price(TAG), tags + 1
                    if speaker.tag(tags) != tag(guess, tags):
                        self.refuted.add(huh.rolling(guess))
                        if tags == TAGS:
                            break
                        self._forget()
                        self._look(0)
                        continue
                text = guess
                break
            if finished and sealed and behind.any() and settling < m.think:
                used = self._think(behind, m.batch)
                settling, total = settling + used, total + used
                continue
            # huh.py asks for 0 bits when lost. Rounding can make G a hair less than 0, and then
            # it never asks again. Here it wants `worth` bits, or it asks for bytes.
            worth = care.worth if care.window else -1.0
            demand = worth if lost else m.enough * (1 - looking / m.dream)
            step = 0 if finished else self._where(share, demand)
            if step is None and not lost:
                among = self.l_len >= last
                used = self._think(among if among.any() else behind, m.ahead)
                looking, total = looking + used, total + used
                continue
            now = self._known(share)
            path = [*path, (sent + paid, now)][-window - 1 :]
            most = care.waste if window == care.window else 8
            slow = path[-1][0] - path[0][0] > most * (now - min(k for _, k in path))
            slow = slow and care.window and len(path) > window
            if step is None or (slow and now < self.size):
                while now + 1 in self.spelled:
                    now += 1
                piece = speaker.spell(now, length)
                questions.append([now, len(piece)])
                sent += 8 * len(piece)
                paid += price(SPELL) + np.log2(self.size)
                self._copy(now, piece)
                self.at = now + len(piece)
                path, window, length = [(sent + paid, self.at)], 2, 2 * length
            else:
                if len(path) > window:  # hashes pay again
                    window, length = care.window, care.opening
                self.at = self.at + step if step else self.size
                bits = m.seal if not step and not sealed else m.reply
                sealed |= not step
                turn = len(questions)
                self._drop(self.at, turn, bits, speaker.reply(self.at, turn, bits))
                questions.append(step)
                sent, paid = sent + bits, paid + price(step)
            settling = looking = 0
        return {
            "heard": text is not None,
            "answer_bits": sent,
            "question_bits": paid,
            "questions": questions,
            "tags": tags,
            "stories": total,
            "restarts": self.restarts,
            "text": text,
        }

    def _known(self, share: np.ndarray) -> int:
        """How many bytes at the start of the text it is nearly sure of."""
        low, high = 0, self.size
        while low < high:
            middle = (low + high + 1) // 2
            if self._versions(middle, share)[1].max(initial=0) >= self.care.known:
                low = middle
            else:
                high = middle - 1
        return low

    def _copy(self, start: int, piece: bytes) -> None:
        """Take in bytes. Each one is an answer of 8 bits that only stories with it can pass."""
        size, up = np.array(self.s_len), np.array(self.parent)
        token, begin = np.array(self.token), np.where(up < 0, 0, size[up])
        for position, value in enumerate(piece, start + 1):
            if position in self.spelled:
                continue
            self.spelled[position] = value
            self.asked.append((position, -1, 8, value))
            cross = np.flatnonzero((size >= position) & (begin < position))
            letter = self.mind.letter[position - begin[cross], token[cross]]
            self.dead[cross[letter != value]] = True
        for s in range(1, len(up)):
            self.dead[s] |= self.dead[up[s]]
        self._forget()
        self._look(0)

    def _look(self, first: int, top: float = -np.inf) -> None:
        self.work = 0
        super()._look(first, top)

    def _leaves(self, belief, begin, state, first: int, floor: float) -> tuple:
        """As in huh.py, but it stops going deeper when that takes too much work."""
        if first or self.work < self.care.work:
            self.found = super()._leaves(belief, begin, state, first, floor)
        return self.found

    def _test(self, row, tok, bel, belief, begin, state, floor: float) -> tuple:
        """As in huh.py, but an answer can also be a byte, and refuted texts are left out."""
        self.work += len(row)
        mind, length = self.mind, self.mind.length[tok]
        fits = begin[row] + length <= self.size
        row, tok, length = row[fits], tok[fits], length[fits]
        bel = bel[fits] + belief[row]
        for position, turn, bits, value in self.asked:
            k = position - begin[row]
            reach = np.flatnonzero((k > 0) & (k <= length))
            if not len(reach):
                continue
            k, r, t = k[reach], row[reach], tok[reach]
            if turn < 0:
                good = mind.letter[k, t] == value
            else:
                h = state[r] * mind.power[k] + mind.part[k, t]
                good = huh.answer(h, position, turn, bits) == value
            bel[reach] += np.where(good, bits, -np.inf).astype(np.float32)
        if self.refuted:
            text = state[row] * mind.power[length] + mind.part[length, tok]
            wrong = np.isin(text, np.array(list(self.refuted), np.uint64))
            bel[wrong & (begin[row] + length == self.size)] = -np.inf
        good = np.flatnonzero(bel > floor)
        good = good[np.argsort(row[good], kind="stable")]
        return row[good], tok[good], (begin[row] + length)[good], bel[good]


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
        mind, changes = huh.mind(name), KINDS.get(kind) if isinstance(kind, str) else {}
        if changes is None:
            listener = Noted(mind, context, minutes=minutes)
        else:
            if isinstance(kind, dict):  # settings to try, from the command line
                care = {k: v for k, v in kind.items() if k in Care.__annotations__}
                rest = {k: v for k, v in kind.items() if k not in care}
                changes = rest | {"care": Care(**care)}
            listener = Listener(mind, context, **{"minutes": minutes, **changes})
        got = listener.hear(Remote(line, size))
        got.pop("log", None)
        line.send(("done", got))


def talk(line, name: str, kind, context: str, text: str, minutes: float) -> dict:
    """The speaker's side. It counts the bits it sends by itself."""
    speaker, sent = Speaker(text), huh.LENGTH_BITS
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
    pairs, out = huh.stories(split, spots.stop), []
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
    pairs = huh.stories(split, spots.stop + 1)
    return [
        (split, mind, case, i, huh.knowledge(case, i, pairs), " " + pairs[i][1])
        for i in spots
        for case in huh.CASES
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
            row |= {"brotli_bits": huh.zipped(text.strip())} | got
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
