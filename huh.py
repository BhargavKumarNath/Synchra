"""Hash Until Heard (HUH): the listener leads, the speaker only answers with short hashes.

The speaker has a text and no model. The listener has a language model and private knowledge that
the speaker cannot see. The listener keeps every story it still believes in. Where its stories
disagree by about `split` bits it names a position, and the speaker answers with a short hash of
the text up to that position. Stories that do not fit are dropped.

    uv run huh.py --split test --part 0 --parts 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import brotli
import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

HF = Path("hf_cache")
MODELS = {  # name: (folder, id of the token that starts a text)
    "gpt2": ("gpt2", 50256),
    "smol": ("smollm2-135m", 0),
    "smol360": ("smollm2-360m", 0),
    "qwen": ("qwen2.5-0.5b", 151643),
}
LENGTH_BITS = 9  # the speaker opens with the length of the text, up to 511 bytes
FORTH = (3, 6, 10, 16, 26, 42, 80)
# A question moves this many bytes from the last one.
STEPS = (*(-s for s in reversed(FORTH)), *FORTH)
# How often each question was asked on development messages, plus one. Its price is -log2 of its
# share. Step 0 means the end of the text.
ASKED = (10, 6, 5, 15, 20, 34, 72, 41, 247, 130, 75, 45, 26, 14, 10)
COUNTS = dict(zip(sorted((0, *STEPS)), ASKED, strict=True))


def price(step: int) -> float:
    """Bits for one question, with a code that both sides know."""
    return float(np.log2(sum(COUNTS.values()) / COUNTS[step]))


WORD = 2**64
STEP = 0x9E3779B97F4A7C15 | 1  # multiplier of the rolling hash
LONGEST = 24  # bytes of the longest token that is used
CONTEXT = 900  # tokens of context at most, so that GPT-2 with its 1,024 places has room


# ---------------------------------------------------------------- the hash, known to both sides


def rolling(text: bytes, h: int = 0) -> int:
    for byte in text:
        h = (h * STEP + byte + 1) % WORD
    return h


def scramble(h: np.ndarray, position: int, turn: int) -> np.ndarray:
    """Turn rolling hashes into independent looking bits. `turn` makes every answer fresh."""
    key = int.from_bytes(
        hashlib.blake2b(b"%d %d" % (position, turn), digest_size=8).digest()
    )
    h = np.asarray(h, dtype=np.uint64) ^ np.uint64(key)
    for shift, factor in ((30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)):
        h = (h ^ (h >> np.uint64(shift))) * np.uint64(factor)
    return h ^ (h >> np.uint64(31))


def answer(h: np.ndarray, position: int, turn: int, bits: int) -> np.ndarray:
    return scramble(h, position, turn) >> np.uint64(64 - bits)


class Speaker:
    """Holds the text. Needs no model, no training and no idea of what the listener knows."""

    def __init__(self, text: str):
        self.text = text.encode()

    def reply(self, position: int, turn: int, bits: int) -> int:
        h = np.array([rolling(self.text[:position])], dtype=np.uint64)
        return int(answer(h, position, turn, bits)[0])


# ---------------------------------------------------------------- the listener's language model


def byte_values() -> dict[str, int]:
    """The table that byte level tokenizers use to write bytes as printable characters."""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    other = [b for b in range(256) if b not in plain]
    return {chr(b): b for b in plain} | {chr(256 + i): b for i, b in enumerate(other)}


FAMILY: dict = {}  # set while stories are read: where the context ends and who the ancestors are


def family_attention(module, query, key, value, mask, scaling=None, **kwargs):
    """Every story looks at the context and at its own ancestors, and at nothing else.

    All stories sit in one long sequence. Plain attention with a mask gives the same result, but
    compares each story with thousands of unrelated ones.
    """
    if not FAMILY:
        return ALL_ATTENTION_FUNCTIONS["sdpa"](
            module, query, key, value, mask, **kwargs
        )
    fixed, rows, empty = FAMILY["fixed"], FAMILY["rows"], FAMILY["empty"]
    groups = query.shape[1] // key.shape[1]
    q, k, v = query[0], key[0], value[0]
    k_far, v_far = (x[:, :fixed].repeat_interleave(groups, 0) for x in (k, v))
    k_own, v_own = (x[:, rows].repeat_interleave(groups, 0) for x in (k, v))
    far = q @ k_far.transpose(1, 2)  # heads, stories, context
    own = (k_own @ q[..., None])[..., 0].masked_fill(empty, -torch.inf)
    scale = scaling if scaling is not None else q.shape[-1] ** -0.5
    weight = (torch.cat([far, own], -1).float() * scale).softmax(-1).to(q.dtype)
    out = weight[..., :fixed] @ v_far + (weight[..., None, fixed:] @ v_own)[..., 0, :]
    return out.transpose(0, 1)[None], None


ALL_ATTENTION_FUNCTIONS.register("family", family_attention)


class Cache:
    """The cache interface that the models call. Room is taken once, so growing does not copy."""

    is_compileable = False

    def __init__(self, layers: int, room: int):
        self.keys, self.values = [None] * layers, [None] * layers
        self.room, self.used = room, 0

    def update(self, keys, values, layer_idx, *args, **kwargs):
        i, end = layer_idx, self.used + keys.shape[-2]
        if self.keys[i] is None:
            shape = (*keys.shape[:2], self.room, keys.shape[-1])
            self.keys[i], self.values[i] = (
                keys.new_zeros(shape),
                values.new_zeros(shape),
            )
        self.keys[i][:, :, self.used : end] = keys
        self.values[i][:, :, self.used : end] = values
        return self.keys[i][:, :, :end], self.values[i][:, :, :end]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.used

    def keep(self, rows: torch.Tensor) -> None:
        for store in (*self.keys, *self.values):
            store[:, :, : len(rows)] = store[:, :, rows]
        self.used = len(rows)


class Mind:
    """A language model with what it needs to test hashes: the bytes of every token."""

    def __init__(self, name: str):
        folder, self.start = MODELS[name]
        self.name = name
        self.lm = AutoModelForCausalLM.from_pretrained(
            HF / folder, dtype=torch.bfloat16, attn_implementation="family"
        ).eval()
        self.places = self.lm.config.max_position_embeddings
        self.tok = Tokenizer.from_file(str(HF / folder / "tokenizer.json"))
        size = self.lm.config.vocab_size
        special = set(self.tok.get_added_tokens_decoder())
        table, self.bytes = byte_values(), [b""] * size
        for i in range(size):
            piece = None if i in special else self.tok.id_to_token(i)
            if piece and all(c in table for c in piece) and len(piece) <= LONGEST:
                self.bytes[i] = bytes(table[c] for c in piece)
        self.length = np.array([len(b) for b in self.bytes], dtype=np.int32)
        self.banned = torch.from_numpy(self.length == 0)
        # part[k][t] is the rolling hash of the first k bytes of token t
        self.part = np.zeros((LONGEST + 1, size), dtype=np.uint64)
        for t, b in enumerate(self.bytes):
            h = 0
            for k, byte in enumerate(b, 1):
                h = (h * STEP + byte + 1) % WORD
                self.part[k, t] = h
        self.power = np.array(
            [pow(STEP, k, WORD) for k in range(LONGEST + 1)], dtype=np.uint64
        )

    def ids(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    @torch.no_grad()
    def before(self, context: str) -> list[int]:
        return [self.start, *self.ids(context)[-CONTEXT:]]

    @torch.no_grad()
    def surprise(self, context: str, text: str) -> np.ndarray:
        """Bits of surprise per token: the ideal code length if both sides had this model."""
        before, after = self.before(context), self.ids(text)
        logits = self.lm(torch.tensor([before + after])).logits[0, len(before) - 1 : -1]
        logits = logits.float().masked_fill(self.banned, -torch.inf)
        return -logits.log_softmax(-1)[range(len(after)), after].numpy() / np.log(2)


# ---------------------------------------------------------------- the listener


@dataclass(frozen=True)
class Manner:
    """How the listener behaves. Chosen on development messages only."""

    split: float = 6.0  # it asks where its stories disagree by about this many bits
    reply: int = 6  # bits per answer
    seal: int = 12  # bits of the first answer that confirms the whole text
    sure: float = 10.0  # it accepts when its doubt is below 2**-sure
    think: int = 600  # stories it may read between two questions
    settled: float = 0.3  # share of belief that may still be short of the last answer
    batch: int = 96  # stories read at once
    ahead: int = 12  # the same, when it only looks ahead
    hope: float = 22.0  # stories this many bits behind the best one are forgotten
    most: int = 400_000  # leaves it can remember
    patience: int = 20_000  # stories in total before it gives up
    asks: int = 120  # questions before it gives up
    stream: int = 0  # ablation: no questions, a hash comes every so many bytes


class Listener:
    """Knows a context, and follows many stories about what the speaker's text may be.

    A "slot" is a story that the model has read. A "leaf" is a slot plus one more token that it
    has not read yet. The leaves share out all of the listener's belief. Belief is in log2, and a
    story that fits an answer of b bits gains b.
    """

    def __init__(self, mind: Mind, context: str, manner: Manner, room: int = 3000):
        self.mind, self.manner, self.room = mind, manner, room
        ids = mind.before(context)
        self.fixed = len(ids)
        self.cache = Cache(mind.lm.config.num_hidden_layers, self.fixed + room)
        self.first = self._read(ids, list(range(len(ids))))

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
        self.restarts = 0
        self._begin()
        settling = looking = total = 0
        text = None
        while total < m.patience and len(self.asked) < m.asks:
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
            must = lost or looking >= m.think
            if not m.stream:
                step = 0 if finished else self._where(heard, share, must)
            elif finished and sealed:
                break
            elif must or finished or heard > last:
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
            self._drop(self.at, turn, bits, speaker.reply(self.at, turn, bits))
            self.questions.append(step)
            settling = looking = 0
        return {
            "heard": text is not None,
            "right": text == speaker.text,
            "answer_bits": LENGTH_BITS + sum(bits for _, _, bits, _ in self.asked),
            "question_bits": 0 if m.stream else sum(price(q) for q in self.questions),
            "questions": self.questions,
            "stories": total,
            "restarts": self.restarts,
        }

    def _begin(self) -> None:
        """Start with no story at all. Each new start forgets less than the one before."""
        self.hope = self.manner.hope + 6 * self.restarts
        self.most = self.manner.most * 2**self.restarts
        self.cache.used = self.fixed
        # slots. Slot 0 is the context itself
        self.parent, self.depth, self.token = [-1], [self.fixed - 1], [-1]
        self.s_len, self.s_hash = [0], [0]
        self.rows: list[list[int]] = [
            []
        ]  # where a slot and its ancestors sit in the cache
        # leaves, always sorted by slot
        self.l_slot = np.zeros(0, np.int32)
        self.l_tok = np.zeros(0, np.int32)
        self.l_len = np.zeros(0, np.int32)
        self.l_bel = np.zeros(0, np.float32)
        self.read: set[tuple[int, int]] = set()  # texts that the model has read
        self._branch([0], self.first)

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

    def _where(self, heard: int, share: np.ndarray, must: bool) -> int | None:
        """The step to where the stories disagree by about `split` bits.
        No step if they agree more than that as far as the leader goes, unless it `must` ask.

        Disagreement at a position is the collision entropy of the text up to there. A short
        answer teaches the listener about that much, and never more than its own length.
        """
        s_len = np.array(self.s_len)
        start = np.concatenate([[-1], s_len[np.array(self.parent[1:], int)]])
        begin, options, enough = s_len[self.l_slot], {}, False
        for step in STEPS:
            length = self.at + step
            if not 0 < length < self.size or (length > heard and options):
                continue
            whole = self.mass[(start < length) & (s_len >= length)]
            single = share[(begin < length) & (self.l_len >= length)]
            same = float((whole**2).sum() + (single**2).sum())
            options[step] = -np.log2(max(same, 1e-300))
            if options[step] >= self.manner.split:
                enough = length <= heard
                break
        if not (enough or must):
            return None
        return min(
            options, key=lambda s: abs(options[s] - self.manner.split), default=0
        )

    def _drop(self, position: int, turn: int, bits: int, value: int) -> None:
        """Drop the stories that do not fit the answer. The others gain `bits` of belief."""
        self.asked.append((position, turn, bits, value))
        part, power = self.mind.part, self.mind.power
        ok = [False] * len(self.parent)
        past = [False] * len(self.parent)
        for s in range(1, len(self.parent)):
            p = self.parent[s]
            if self.s_len[p] >= position:
                past[s], ok[s] = True, ok[p]
            elif self.s_len[s] >= position:
                k = position - self.s_len[p]
                h = (
                    self.s_hash[p] * int(power[k]) + int(part[k, self.token[s]])
                ) % WORD
                past[s] = True
                ok[s] = (
                    int(answer(np.array([h], np.uint64), position, turn, bits)[0])
                    == value
                )
        past_, ok_ = np.array(past), np.array(ok)
        begin = np.array(self.s_len, np.int32)[self.l_slot]
        state = np.array(self.s_hash, np.uint64)[self.l_slot]
        inside = (begin < position) & (self.l_len >= position)
        k = np.where(inside, position - begin, 0)
        h = state * power[k] + part[k, self.l_tok]
        fits = answer(h, position, turn, bits) == value
        good = (inside & fits) | (past_[self.l_slot] & ok_[self.l_slot])
        self.l_bel = self.l_bel + np.where(good, bits, 0).astype(np.float32)
        self._select(good | (self.l_len < position))

    def _select(self, rows) -> None:
        for name in ("l_slot", "l_tok", "l_len", "l_bel"):
            setattr(self, name, getattr(self, name)[rows])

    def _think(self, among: np.ndarray, batch: int) -> int:
        """Let the model read the most believed leaves out of `among`."""
        if len(self.parent) + batch > self.room:
            for within in (16, 12, 8, 4):  # forget the least believed stories first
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
        k, parent = self.mind.length[self.l_tok[best]], self.l_slot[best]
        state = np.array(self.s_hash, np.uint64)[parent]
        state = state * self.mind.power[k] + self.mind.part[k, self.l_tok[best]]
        used, fresh, old = len(self.parent), [], []
        for leaf, s, length, h in zip(
            best, parent.tolist(), self.l_len[best].tolist(), state.tolist()
        ):
            if (
                length,
                h,
            ) in self.read:  # the same text, cut into tokens in another way
                old.append(leaf)
            elif len(fresh) < batch:
                self.read.add((length, h))
                fresh.append(leaf)
                self.rows.append([*self.rows[s], self.fixed + len(self.parent) - 1])
                self.parent.append(s)
                self.token.append(int(self.l_tok[leaf]))
                self.depth.append(self.depth[s] + 1)
                self.s_len.append(length)
                self.s_hash.append(h)
        belief = self.l_bel[fresh]
        rest = self.l_bel > self.l_bel.max() - self.hope
        rest[fresh] = rest[old] = False
        self._select(rest)
        if fresh:
            next_ = self._read(self.token[used:], self.depth[used:], self.rows[used:])
            self._branch(list(range(used, len(self.parent))), next_, belief)
        return max(len(fresh), 1)

    def _branch(self, slots: list[int], next_: torch.Tensor, belief=(0.0,)) -> None:
        """Make the leaves of slots that were just read, and test them against past answers."""
        mind, longest = self.mind, LONGEST
        begin = np.array([self.s_len[s] for s in slots], np.int32)
        state = np.array([self.s_hash[s] for s in slots], np.uint64)
        belief = np.array(belief, np.float32)
        gain = np.zeros(len(slots), np.float32)  # the most that past answers can add
        for position, _, bits, _ in self.asked:
            gain += bits * ((begin < position) & (position <= begin + longest))
        floor = max(belief.max(), self.l_bel.max(initial=-np.inf)) - self.hope
        if len(self.l_bel) > self.most * 0.9:
            floor = max(floor, self.l_bel.min())
        need = torch.from_numpy(floor - belief - gain)
        row, tok = (x.numpy() for x in (next_ > need[:, None]).nonzero(as_tuple=True))
        length = mind.length[tok]
        fits = begin[row] + length <= self.size
        row, tok, length = row[fits], tok[fits], length[fits]
        bel = next_[row, tok].numpy() + belief[row]
        for position, turn, bits, value in self.asked:
            k = position - begin[row]
            reach = np.flatnonzero((k > 0) & (k <= length))
            if not len(reach):
                continue
            k, r = k[reach], row[reach]
            h = state[r] * mind.power[k] + mind.part[k, tok[reach]]
            good = answer(h, position, turn, bits) == value
            bel[reach] += np.where(good, bits, -np.inf).astype(np.float32)
        good = bel > floor
        slot = np.array(slots, np.int32)[row[good]]
        new = (slot, tok[good], (begin[row] + length)[good], bel[good])
        for name, part in zip(("l_slot", "l_tok", "l_len", "l_bel"), new):
            old = getattr(self, name)
            setattr(self, name, np.concatenate([old, part]).astype(old.dtype))
        if len(self.l_bel) > self.most:
            cut = np.partition(self.l_bel, -self.most)[-self.most]
            self._select(self.l_bel >= cut)

    def _tidy(self, within: float) -> None:
        """Keep only stories with a leaf at most `within` bits behind the best one."""
        alive = np.zeros(len(self.parent), bool)
        alive[np.unique(self.l_slot[self.l_bel > self.l_bel.max() - within])] = True
        for s in range(len(self.parent) - 1, 0, -1):
            alive[self.parent[s]] |= alive[s]
        alive[0] = True
        self._select(alive[self.l_slot])
        kept, place = np.flatnonzero(alive), np.cumsum(alive) - 1
        self.l_slot = place[self.l_slot].astype(np.int32)
        for name in ("token", "depth", "s_len", "s_hash"):
            setattr(self, name, [getattr(self, name)[i] for i in kept])
        self.parent = [-1] + [int(place[self.parent[i]]) for i in kept[1:]]
        self.rows = [[]]
        for s in range(1, len(kept)):
            self.rows.append([*self.rows[self.parent[s]], self.fixed + s - 1])
        moved = torch.from_numpy(kept)[1:] + self.fixed - 1
        self.cache.keep(torch.cat([torch.arange(self.fixed), moved]))


@lru_cache(maxsize=1)
def mind(name: str) -> Mind:
    return Mind(name)


# ---------------------------------------------------------------- the experiment

CASES = ("nothing", "wrong article", "article", "rough copy", "exact copy")


def stories(split: str, n: int) -> list[tuple[str, str]]:
    """The first `n` pairs of article and summary that fit. The summary is the message."""
    table = pq.read_table(HF / "data" / f"cnn_{split}.parquet")
    out = []
    for row in table.slice(0, 4000).to_pylist():
        if (
            1500 < len(row["article"]) < 4000
            and 200 <= len(row["highlights"].encode()) <= 400
        ):
            message = " ".join(row["highlights"].replace(" .", ".").split())
            out.append((" ".join(row["article"].split()), message))
        if len(out) == n:
            break
    return out


def roughen(message: str, article: str, seed: int, share: float = 0.15) -> str:
    """Replace a share of the words by random words of the article."""
    rng, words = random.Random(seed), message.split()
    for i in rng.sample(range(len(words)), max(1, round(share * len(words)))):
        words[i] = rng.choice(article.split())
    return " ".join(words)


def knowledge(case: str, i: int, pairs: list[tuple[str, str]]) -> str:
    """What the listener has read before the talk. The speaker never learns which case it is."""
    article, message = pairs[i]
    if case == "nothing":
        return "News summary:"
    if case == "wrong article":
        return pairs[(i + 1) % len(pairs)][0][:3500] + "\n\nSummary:"
    if case == "article":
        return article[:3500] + "\n\nSummary:"
    copy = roughen(message, article, i) if case == "rough copy" else message
    return f"First version: {copy}\n\nFinal version:"


def zipped(message: str) -> int:
    return 8 * len(brotli.compress(message.encode(), quality=11, mode=brotli.MODE_TEXT))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--minds", default="smol,qwen,gpt2")
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--stream", type=int, default=0)
    parser.add_argument("--out", default="results/huh.jsonl")
    args = parser.parse_args()
    torch.set_num_threads(1)
    np.seterr(over="ignore")
    out, done = Path(args.out), set()
    if out.exists():
        rows = map(json.loads, out.read_text().splitlines())
        done = {(r["split"], r["mind"], r["case"], r["i"], r["stream"]) for r in rows}
    pairs = stories(args.split, args.n)
    for name in args.minds.split(","):
        for i in range(args.part, len(pairs), args.parts):
            for case in args.cases.split(","):
                if (args.split, name, case, i, args.stream) in done:
                    continue
                text, context = " " + pairs[i][1], knowledge(case, i, pairs)
                start = time.time()
                got = Listener(mind(name), context, Manner(stream=args.stream)).hear(
                    Speaker(text)
                )
                row = {
                    "split": args.split,
                    "mind": name,
                    "case": case,
                    "i": i,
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
