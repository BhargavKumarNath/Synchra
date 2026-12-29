"""What both sides agree on: the hashes, the price of a question, and the speaker.

Nothing here needs a language model. This file, with NumPy, is all that a speaker runs.
"""

from __future__ import annotations

import hashlib

import numpy as np

LENGTH_BITS = 9  # the speaker opens with the length of the text, up to 511 bytes
FORTH = (3, 6, 10, 16, 26, 42, 80)
# A question moves this many bytes from the last one.
STEPS = (*(-s for s in reversed(FORTH)), *FORTH)
# How often each question was asked on development messages, plus one. Its price is -log2 of its
# share. Step 0 means the end of the text.
ASKED = (12, 8, 15, 30, 49, 78, 113, 85, 325, 382, 322, 207, 78, 17, 2)
COUNTS = dict(zip(sorted((0, *STEPS)), ASKED, strict=True))


def price(step: int) -> float:
    """Bits for one question, with a code that both sides know."""
    return float(np.log2(sum(COUNTS.values()) / COUNTS[step]))


# The safe version adds two questions to the price table: "the tag", about once per text, and
# "spell it out".
TAG, SPELL = "tag", "spell"
SAFE_COUNTS = {**COUNTS, TAG: 85, SPELL: 17}
TAG_BITS = 20
TAGS = 4  # tags per text at most, so a wrong text is accepted with probability <= 4 / 2**20


def safe_price(question) -> float:
    return float(np.log2(sum(SAFE_COUNTS.values()) / SAFE_COUNTS[question]))


WORD = 2**64
STEP = 0x9E3779B97F4A7C15 | 1  # multiplier of the rolling hash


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


def tag(text: bytes, turn: int) -> int:
    """A fresh hash for every try, unrelated to the hashes that guide the search."""
    digest = hashlib.blake2b(text, digest_size=8, key=b"tag %d" % turn).digest()
    return int.from_bytes(digest) >> (64 - TAG_BITS)


class SafeSpeaker(Speaker):
    """Still no model. It can hash a prefix, hash everything for the tag, and copy bytes."""

    def tag(self, turn: int) -> int:
        return tag(self.text, turn)

    def spell(self, start: int, n: int) -> bytes:
        return self.text[start : start + n]
