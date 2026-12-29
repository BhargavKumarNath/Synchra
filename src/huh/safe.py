"""Hash Until Heard, safe version (Experiment 19).

Two things are new. A text is accepted only after a tag: a 20-bit hash of the whole text that is
never used to search, so a wrong text passes with probability 2**-20, whatever the model believes.
And a listener that makes no progress can ask for the next few bytes as they are.

The probability is proved for an ideal hash. BLAKE2b is treated as one, with keys that everybody
knows: this is a guard against accidents and not against an attacker.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from huh.listener import Listener, Manner
from huh.model import LONGEST
from huh.protocol import (
    LENGTH_BITS,
    SPELL,
    TAG,
    TAG_BITS,
    TAGS,
    answer,
    rolling,
    safe_price,
    tag,
)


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


class SafeListener(Listener):
    def __init__(self, mind, context, care: Care = Care(), **changes):
        # The tag carries the safety now, so the answers may be less strict: a first hash of the
        # whole text of 8 bits and not 14, and a guess is worth a tag at a doubt of 1/64.
        super().__init__(mind, context, Manner(**{"seal": 8, "sure": 6.0, **changes}))
        self.care, self.work = care, 0
        if not hasattr(mind, "letter"):  # letter[k][t] is the k-th byte of token t
            mind.letter = np.zeros((LONGEST + 1, len(mind.bytes)), np.uint8)
            for t, b in enumerate(mind.bytes):
                mind.letter[1 : len(b) + 1, t] = list(b)

    def hear(self, speaker) -> dict:
        m, care, self.size = self.manner, self.care, len(speaker.text)
        self.asked = []
        self.spelled: dict[int, int] = {}  # position after the byte: its value
        self.refuted: set[int] = set()  # texts that failed a tag
        self.at, self.useful, self.restarts = 0, 0.0, 0
        self._begin()
        questions, sent, paid = [], LENGTH_BITS, 0.0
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
                    sent, paid, tags = sent + TAG_BITS, paid + safe_price(TAG), tags + 1
                    if speaker.tag(tags) != tag(guess, tags):
                        self.refuted.add(rolling(guess))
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
            # Listener asks for 0 bits when lost. Rounding can make G a hair less than 0, and then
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
                paid += safe_price(SPELL) + np.log2(self.size)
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
                sent, paid = sent + bits, paid + safe_price(step)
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
        """As in Listener, but it stops going deeper when that takes too much work."""
        if first or self.work < self.care.work:
            self.found = super()._leaves(belief, begin, state, first, floor)
        return self.found

    def _test(self, row, tok, bel, belief, begin, state, floor: float) -> tuple:
        """As in Listener, but an answer can also be a byte, and refuted texts are left out."""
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
                good = answer(h, position, turn, bits) == value
            bel[reach] += np.where(good, bits, -np.inf).astype(np.float32)
        if self.refuted:
            text = state[row] * mind.power[length] + mind.part[length, tok]
            wrong = np.isin(text, np.array(list(self.refuted), np.uint64))
            bel[wrong & (begin[row] + length == self.size)] = -np.inf
        good = np.flatnonzero(bel > floor)
        good = good[np.argsort(row[good], kind="stable")]
        return row[good], tok[good], (begin[row] + length)[good], bel[good]
