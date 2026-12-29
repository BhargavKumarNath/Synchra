"""The texts of Experiments 17 to 19, and what the listener has read before each talk."""

import random

import brotli
import pyarrow.parquet as pq

from experiments.paths import MODELS

CASES = ("nothing", "wrong article", "article", "rough copy", "exact copy")


def stories(split: str, n: int) -> list[tuple[str, str]]:
    """The first `n` pairs of article and summary that fit. The summary is the message."""
    table = pq.read_table(MODELS / "data" / f"cnn_{split}.parquet")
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
