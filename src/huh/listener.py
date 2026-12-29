"""Hash Until Heard (HUH): the listener leads, the speaker only answers with short hashes.

The speaker has a text and no model. The listener has a language model and private knowledge that
the speaker cannot see. The listener keeps every story it still believes in. It names the position
where an answer is expected to teach it most, and the speaker answers with a short hash of the
text up to that position. Stories that do not fit are dropped.

This is the listener of Experiment 17. The safe version in huh.safe builds on it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from huh.model import FAMILY, LONGEST, Cache, Mind
from huh.protocol import LENGTH_BITS, STEPS, Speaker, answer, price

VERSION = 2  # version 1, the listener of Experiment 17a, is at the git tag huh-v1


@dataclass(frozen=True)
class Manner:
    """How the listener behaves. Chosen on development messages only."""

    enough: float = 5.0  # it asks as soon as an answer should teach it this many bits
    reply: int = 8  # bits per answer
    seal: int = 14  # bits of the first answer that confirms the whole text
    sure: float = 10.0  # it accepts when its doubt is below 2**-sure
    think: int = 300  # stories it reads to settle past answers before it asks again
    dream: int = (
        1500  # stories it reads ahead at most. Its demand sinks to 0 on the way
    )
    settled: float = 0.3  # share of belief that may still be short of the last answer
    batch: int = 96  # stories read at once
    ahead: int = 24  # the same, when it only looks ahead
    hope: float = 22.0  # stories this many bits behind the best one are forgotten
    most: int = 30_000  # leaves it looks at, at once
    patience: int = 40_000  # stories in total before it gives up
    asks: int = 120  # questions before it gives up
    stream: int = 0  # ablation: no questions, a hash comes every so many bytes
    minutes: float = (
        np.inf
    )  # the ablation gives up after 15. With questions it needed at most 8


class Listener:
    """Knows a context, and follows many stories about what the speaker's text may be.

    A "slot" is a story that the model has read. A "leaf" is a slot plus one more token that it
    has not read yet. The leaves share out all of the listener's belief. Belief is in log2, and a
    story that fits an answer of b bits gains b.
    """

    def __init__(self, mind: Mind, context: str, manner: Manner, room: int = 4000):
        self.mind, self.manner, self.room = mind, manner, room
        ids = mind.before(context)
        self.fixed = len(ids)
        self.cache = Cache(mind.lm.config.num_hidden_layers, self.fixed + room)
        self.first = self._read(ids, list(range(len(ids))))
        self.odds = np.zeros((room, self.first.shape[1]), np.float16)
        self.order = np.argsort(
            mind.length, kind="stable"
        )  # columns: short words first
        self.place = np.argsort(self.order)
        self.ends = np.searchsorted(mind.length[self.order], range(LONGEST + 2))
        self.peak = np.zeros(room, np.float32)  # the best odds in each row, or more

    @torch.no_grad()
    def _read(self, ids: list[int], places: list[int], rows=None) -> torch.Tensor:
        """Run tokens through the model. Returns log2 probabilities of the next token."""
        n = len(ids)
        mask = torch.ones(n, n, dtype=torch.bool).tril()[None, None]
        if rows is not None:
            most = max(map(len, rows))
            full = torch.tensor([r + [r[-1]] * (most - len(r)) for r in rows])
            empty = torch.tensor(
                [[False] * len(r) + [True] * (most - len(r)) for r in rows]
            )
            FAMILY.update(fixed=self.fixed, rows=full, empty=empty)
        out = self.mind.lm(
            input_ids=torch.tensor([ids]),
            position_ids=torch.tensor([places]).clamp(max=self.mind.places - 1),
            attention_mask=mask,
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1 if rows is None else 0,
        )
        FAMILY.clear()
        self.cache.used += n
        logits = out.logits[0].float().masked_fill_(self.mind.banned, -torch.inf)
        return logits.log_softmax(-1) / np.log(2)

    def hear(self, speaker: Speaker) -> dict:
        """Find out what the speaker's text is. Every bit that is sent, both ways, is counted."""
        m = self.manner
        self.size = len(speaker.text)
        self.asked: list[tuple[int, int, int, int]] = []  # position, turn, bits, answer
        self.questions: list[int] = []  # steps
        self.at = 0  # position of the last question
        self.useful = 0.0  # what it expected to learn from all answers, in bits
        self.restarts = 0
        self._begin()
        settling = looking = total = 0
        text = None
        end = time.time() + 60 * m.minutes
        while total < m.patience and len(self.asked) < m.asks and time.time() < end:
            if not len(self.l_bel):
                self._look(0)
            if not len(self.l_bel):
                if self.restarts == 4:
                    break
                # think it all through again, with every answer at hand
                self.restarts += 1
                self._begin()
                settling = looking = 0
            last = max((p for p, *_ in self.asked), default=0)
            share = np.exp2((self.l_bel - self.l_bel.max()).astype(np.float64))
            share /= share.sum()
            behind = self.l_len < last
            lost = share[behind].sum() > m.settled
            if lost and settling < m.think:
                used = self._think(behind, m.batch)  # first settle past answers
                settling, total = settling + used, total + used
                continue
            leaf, heard, doubt = self._leader(share)
            finished = leaf is not None and heard == self.size and not lost
            sealed = any(p == self.size for p, *_ in self.asked)
            if finished:  # the same text can be cut into tokens in more than one way
                texts = self._texts()
                doubt = (
                    1 - share[(self.l_len == self.size) & (texts == texts[leaf])].sum()
                )
            if finished and sealed and doubt < 2.0**-m.sure:
                text = self._bytes(leaf)
                break
            limit = m.patience if m.stream else m.think
            if finished and sealed and behind.any() and settling < limit:
                used = self._think(behind, m.batch)  # read the rest before asking
                settling, total = settling + used, total + used
                continue
            demand = 0.0 if lost else m.enough * (1 - looking / m.dream)
            if not m.stream:
                step = 0 if finished else self._where(share, demand)
            elif finished and sealed:
                break
            elif lost or finished or heard > last or looking >= m.think:
                step = m.stream if last + m.stream < self.size else 0
            else:
                step = None
            if step is None:
                among = self.l_len >= last
                used = self._think(among if among.any() else behind, m.ahead)
                looking, total = looking + used, total + used
                continue
            self.at = self.at + step if step else self.size
            bits = m.seal if not step and not sealed else m.reply
            turn = len(self.asked)
            self.useful += self._useful(self.at, bits, share)
            self._drop(self.at, turn, bits, speaker.reply(self.at, turn, bits))
            self.questions.append(step)
            settling = looking = 0
        return {
            "heard": text is not None,
            "right": text == speaker.text,
            "answer_bits": LENGTH_BITS + sum(bits for _, _, bits, _ in self.asked),
            "question_bits": 0 if m.stream else sum(price(q) for q in self.questions),
            "questions": self.questions,
            "useful": round(self.useful, 2),
            "stories": total,
            "restarts": self.restarts,
        }

    def _begin(self) -> None:
        """Start with no story at all. Each new start looks further than the one before."""
        self.hope = self.manner.hope + 6 * self.restarts
        self.cache.used = self.fixed
        # slots. Slot 0 is the context itself
        self.parent, self.depth, self.token = [-1], [self.fixed - 1], [-1]
        self.s_len, self.s_hash = [0], [0]
        self.s_odds = [0.0]  # log2 of the model's probability of the story
        self.dead = np.zeros(1, bool)  # does not fit an answer
        self.rows: list[list[int]] = [
            []
        ]  # where a slot and its ancestors sit in the cache
        self._keep(
            0, self.first
        )  # what may come next. A word that was read becomes -inf
        self._forget()
        self.read: set[tuple[int, int]] = set()  # texts that the model has read
        self._look(0)

    def _forget(self) -> None:
        """Leaves, always sorted by slot. They can be made again from `odds`."""
        self.l_slot = np.zeros(0, np.int32)
        self.l_tok = np.zeros(0, np.int32)
        self.l_len = np.zeros(0, np.int32)
        self.l_bel = np.zeros(0, np.float32)

    def _texts(self) -> np.ndarray:
        """The rolling hash of every leaf's text."""
        size = self.l_len - np.array(self.s_len)[self.l_slot]
        state = np.array(self.s_hash, np.uint64)[self.l_slot]
        return state * self.mind.power[size] + self.mind.part[size, self.l_tok]

    def _bytes(self, leaf: int) -> bytes:
        parts, slot = [self.mind.bytes[self.l_tok[leaf]]], self.l_slot[leaf]
        while slot > 0:
            parts.append(self.mind.bytes[self.token[slot]])
            slot = self.parent[slot]
        return b"".join(reversed(parts))

    def _leader(self, share: np.ndarray) -> tuple[int | None, int, float]:
        """The most believed story, followed from the root by the belief of whole branches.
        Returns its leaf, its length and the doubt about it."""
        slots = len(self.parent)
        edge = np.searchsorted(self.l_slot, np.arange(slots + 1))
        mass = np.bincount(self.l_slot, share, minlength=slots).tolist()
        best: dict[int, int] = {}
        for s in range(slots - 1, 0, -1):  # children come after their parent
            p = self.parent[s]
            mass[p] += mass[s]
            if p not in best or mass[s] > mass[best[p]]:
                best[p] = s
        self.mass = np.array(mass)
        s = 0
        while True:
            child, leaf = best.get(s), None
            if edge[s] < edge[s + 1]:
                leaf = int(edge[s] + share[edge[s] : edge[s + 1]].argmax())
            if leaf is not None and (child is None or share[leaf] >= mass[child]):
                return leaf, int(self.l_len[leaf]), 1 - float(share[leaf])
            if child is None:
                return None, self.s_len[s], 1 - mass[s]
            s = child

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

    def _useful(self, length: int, bits: int, share: np.ndarray) -> float:
        """How many bits an answer about the text up to `length` is expected to teach.

        Let q be the share of belief in one version of the text up to there. A `bits`-bit answer
        lifts the share of the true version by 2**bits / (1 + q * (2**bits - 1)). A story that
        has not got that far cannot use the answer. So the expected useful bits are

            G = sum over versions of q * (bits - log2(1 + q * (2**bits - 1)))
        """
        part, power, up = self.mind.part, self.mind.power, np.array(self.parent)
        s_len, s_hash = np.array(self.s_len), np.array(self.s_hash, np.uint64)
        start, begin = s_len[up], s_len[self.l_slot]
        start[0] = self.size  # the context itself crosses nothing
        s = np.flatnonzero((start < length) & (s_len >= length))
        x = np.flatnonzero((begin < length) & (self.l_len >= length))
        k, n = length - start[s], length - begin[x]
        inner = s_hash[up[s]] * power[k] + part[k, np.array(self.token)[s]]
        outer = s_hash[self.l_slot[x]] * power[n] + part[n, self.l_tok[x]]
        # versions are texts: it does not matter how they are cut into tokens
        _, version = np.unique(np.concatenate([inner, outer]), return_inverse=True)
        q = np.bincount(version, np.concatenate([self.mass[s], share[x]]))
        return float((q * (bits - np.log2(1 + q * (2**bits - 1)))).sum())

    def _where(self, share: np.ndarray, demand: float) -> int | None:
        """The nearest question that is expected to teach enough, else the best one there is if
        that meets the present demand, else None."""
        options = {}
        for step in STEPS:
            if 0 < self.at + step < self.size:
                options[step] = self._useful(self.at + step, self.manner.reply, share)
                if options[step] >= self.manner.enough:
                    return step
        best = max(options, key=options.get, default=0)
        return best if options.get(best, 0.0) >= demand else None

    def _drop(self, position: int, turn: int, bits: int, value: int) -> None:
        """Take in an answer. Then look at every possible next word again, so that a word which
        was too unlikely before can come back now that its rivals are gone."""
        self.asked.append((position, turn, bits, value))
        part, power = self.mind.part, self.mind.power
        size = np.array(self.s_len)
        up = np.array(self.parent)
        cross = np.flatnonzero(
            (size >= position) & (np.where(up < 0, 0, size[up]) < position)
        )
        k = position - size[up[cross]]
        h = np.array(self.s_hash, np.uint64)[up[cross]] * power[k]
        h = h + part[k, np.array(self.token)[cross]]
        self.dead[cross[answer(h, position, turn, bits) != value]] = True
        for s in range(1, len(up)):
            if self.dead[up[s]]:
                self.dead[s] = True
        begin = size[
            self.l_slot
        ]  # the best old leaf that fits is a start for the new look
        inside = (begin < position) & (self.l_len >= position)
        k = np.where(inside, position - begin, 0)
        h = (
            np.array(self.s_hash, np.uint64)[self.l_slot] * power[k]
            + part[k, self.l_tok]
        )
        fits = ~self.dead[self.l_slot] & (
            ~inside | (answer(h, position, turn, bits) == value)
        )
        lifted = self.l_bel + bits * (self.l_len >= position)
        top = float(lifted[fits].max(initial=-np.inf))
        self._forget()
        self._look(0, top)

    def _select(self, rows) -> None:
        for name in ("l_slot", "l_tok", "l_len", "l_bel"):
            setattr(self, name, getattr(self, name)[rows])

    def _think(self, among: np.ndarray, batch: int) -> int:
        """Let the model read the most believed leaves out of `among`."""
        if len(self.parent) + batch > self.room:
            for within in (
                24,
                20,
                16,
                12,
                8,
                4,
            ):  # forget the least believed stories first
                self._tidy(within)
                if len(self.parent) + batch <= self.room * 0.7:
                    break
            return 1  # the caller comes back with fresh leaves
        open_ = np.flatnonzero(among & (self.l_len < self.size))
        if not len(open_):
            return batch
        n = min(2 * batch, len(open_))
        best = open_[np.argpartition(-self.l_bel[open_], n - 1)[:n]]
        best = best[np.argsort(-self.l_bel[best])]
        used, gone = len(self.parent), []
        texts, slots, words = self._texts()[best], self.l_slot[best], self.l_tok[best]
        for leaf, s, w, h in zip(
            best, slots.tolist(), words.tolist(), texts.tolist(), strict=True
        ):
            length = int(self.l_len[leaf])
            if (
                length,
                h,
            ) not in self.read:  # else: the same text, cut into other tokens
                if len(self.parent) - used == batch:
                    continue
                self.read.add((length, h))
                self.rows.append([*self.rows[s], self.fixed + len(self.parent) - 1])
                self.parent.append(s)
                self.token.append(w)
                self.depth.append(self.depth[s] + 1)
                self.s_len.append(length)
                self.s_hash.append(h)
                self.s_odds.append(self.s_odds[s] + float(self.odds[s, self.place[w]]))
            self.odds[s, self.place[w]] = -np.inf
            gone.append(leaf)
        rest = self.l_bel > self.l_bel.max() - self.hope
        rest[gone] = False
        self._select(rest)
        now = len(self.parent)
        self.dead = np.concatenate([self.dead, np.zeros(now - used, bool)])
        if now > used:
            next_ = self._read(self.token[used:], self.depth[used:], self.rows[used:])
            self._keep(used, next_)
            self._look(used)
        return max(now - used, 1)

    def _keep(self, first: int, next_: torch.Tensor) -> None:
        end = first + len(next_)
        self.odds[first:end] = next_.clamp(max=0).numpy()[:, self.order]
        self.peak[first:end] = next_.max(-1).values.numpy()

    def _look(self, first: int, top: float = -np.inf) -> None:
        """Make the leaves of all slots from `first` on, and test them against all answers."""
        begin = np.array(self.s_len[first:], np.int32)
        state = np.array(self.s_hash[first:], np.uint64)
        belief = np.array(self.s_odds[first:], np.float32)
        for position, _, bits, _ in self.asked:
            belief += bits * (position <= begin)
        belief[self.dead[first:]] = -np.inf
        if first:
            top = max(self.l_bel.max(initial=-np.inf), belief.max())
            floor = max(top - self.hope, self.floor)
            found = self._leaves(belief, begin, state, first, floor)
        else:  # look at everything again, only as deep as it takes to find enough
            found, deepest = ((), (), (), ()), top - self.hope
            if top == -np.inf:
                top = belief.max() + LONGEST
                deepest = top - self.hope - LONGEST
            floor = top - 4
            while len(found[0]) < self.manner.most / 10 and floor > deepest:
                floor -= 4
                found = self._leaves(belief, begin, state, 0, floor)
            self.floor = floor
        new = (np.asarray(found[0]) + first, *found[1:])
        for name, part in zip(("l_slot", "l_tok", "l_len", "l_bel"), new, strict=True):
            old = getattr(self, name)
            setattr(self, name, np.concatenate([old, part]).astype(old.dtype))
        if len(self.l_bel) > self.manner.most:
            self.floor = np.partition(self.l_bel, -self.manner.most)[-self.manner.most]
            self._select(self.l_bel >= self.floor)

    def _leaves(self, belief, begin, state, first: int, floor: float) -> tuple:
        """All next words with a belief above `floor`, after every answer they reach."""
        gain = np.zeros(
            (len(begin), LONGEST + 1), np.float32
        )  # by the length of the word
        for position, _, bits, _ in self.asked:
            for size in range(1, LONGEST + 1):
                gain[:, size] += bits * (
                    (begin < position) & (position <= begin + size)
                )
        gain[begin[:, None] + np.arange(LONGEST + 1) > self.size] = -np.inf
        need = floor - belief[:, None] - gain
        some = np.flatnonzero(self.peak[first : first + len(begin)] > need.min(1))
        # All odds are negative, and negative half precision numbers sort like whole numbers.
        limit = np.maximum(np.minimum(need[some], -1e-6), -60000).astype(np.float16)
        limit, codes = limit.view(np.uint16), self.odds.view(np.uint16)
        found = [[np.zeros(0, np.int32)] * 3 + [np.zeros(0, np.float32)]]
        for at in range(0, len(some), 64):  # in blocks, to keep the memory small
            block, rows, columns = codes[first + some[at : at + 64]], [], []
            for size in range(1, LONGEST + 1):
                a, b = self.ends[size], self.ends[size + 1]
                hit = np.flatnonzero(block[:, a:b] < limit[at : at + 64, size, None])
                if len(hit):
                    r, c = np.divmod(hit, b - a)
                    rows.append(some[at + r])
                    columns.append(a + c)
            if rows:
                row, column = np.concatenate(rows), np.concatenate(columns)
                odds = self.odds[first + row, column].astype(np.float32)
                found.append(
                    self._test(
                        row, self.order[column], odds, belief, begin, state, floor
                    )
                )
        return tuple(np.concatenate(x) for x in zip(*found, strict=True))

    def _test(self, row, tok, bel, belief, begin, state, floor: float) -> tuple:
        """Keep the words that fit every answer they reach and stay above `floor`."""
        mind, length = self.mind, self.mind.length[tok]
        fits = begin[row] + length <= self.size
        row, tok, length, bel = (
            row[fits],
            tok[fits],
            length[fits],
            bel[fits] + belief[row[fits]],
        )
        for position, turn, bits, value in self.asked:
            k = position - begin[row]
            reach = np.flatnonzero((k > 0) & (k <= length))
            if not len(reach):
                continue
            k, r = k[reach], row[reach]
            h = state[r] * mind.power[k] + mind.part[k, tok[reach]]
            good = answer(h, position, turn, bits) == value
            bel[reach] += np.where(good, bits, -np.inf).astype(np.float32)
        good = np.flatnonzero(bel > floor)
        good = good[np.argsort(row[good], kind="stable")]
        return row[good], tok[good], (begin[row] + length)[good], bel[good]

    def _tidy(self, within: float) -> None:
        """Keep only stories that are at most `within` bits behind the best leaf."""
        belief, size = np.array(self.s_odds), np.array(self.s_len)
        for position, _, bits, _ in self.asked:
            belief += bits * (position <= size)
        alive = ~self.dead & (belief > self.l_bel.max() - within)
        for s in range(len(self.parent) - 1, 0, -1):
            alive[self.parent[s]] |= alive[s]
        alive[0] = True
        self._select(alive[self.l_slot])
        kept, place = np.flatnonzero(alive), np.cumsum(alive) - 1
        self.l_slot = place[self.l_slot].astype(np.int32)
        for name in ("token", "depth", "s_len", "s_hash", "s_odds"):
            setattr(self, name, [getattr(self, name)[i] for i in kept])
        self.dead = self.dead[kept]
        for a, b in enumerate(kept):  # upwards, so nothing is lost
            if a != b:
                self.odds[a], self.peak[a] = self.odds[b], self.peak[b]
        self.parent = [-1] + [int(place[self.parent[i]]) for i in kept[1:]]
        self.rows = [[]]
        for s in range(1, len(kept)):
            self.rows.append([*self.rows[self.parent[s]], self.fixed + s - 1])
        moved = torch.from_numpy(kept)[1:] + self.fixed - 1
        self.cache.keep(torch.cat([torch.arange(self.fixed), moved]))
